"""LeRobot 0.7.1 eval policy wrapper and checkpoint/log pretrained-backbone checks (heavy deps lazy)."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_BACKBONE_WEIGHTS = "ResNet18_Weights.IMAGENET1K_V1"


class PolicyLoadError(RuntimeError):
    """Raised when a checkpoint cannot be loaded or is missing required config."""


def _find_checkpoint_config(checkpoint: str | Path) -> Path | None:
    path = Path(checkpoint)
    candidates = [path / "config.json", path / "pretrained_model" / "config.json"]
    if path.is_file() and path.name == "config.json":
        candidates.insert(0, path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _find_key(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


def checkpoint_pretrained_backbone_loaded(
    checkpoint: str | Path,
    expected: str = EXPECTED_BACKBONE_WEIGHTS,
) -> bool:
    """True when the checkpoint config records the pretrained ResNet-18 ImageNet weights."""
    cfg_path = _find_checkpoint_config(checkpoint)
    if cfg_path is None:
        return False
    try:
        data = json.loads(cfg_path.read_text())
    except Exception:  # noqa: BLE001
        return False
    return _find_key(data, "pretrained_backbone_weights") == expected


def check_pretrained_backbone_log(log_path: str | Path, expected: str = EXPECTED_BACKBONE_WEIGHTS) -> dict[str, Any]:
    """Scan a lerobot-train log for the pretrained ResNet-18 weight setting and policy creation."""
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    weight_hits = [ln.strip() for ln in text.splitlines() if expected in ln]
    policy_create = [ln.strip() for ln in text.splitlines() if "Creating policy" in ln]
    return {
        "loaded": bool(weight_hits) and bool(policy_create),
        "weight_config_hits": len(weight_hits),
        "policy_creation_hits": len(policy_create),
        "predicted_backbone": re.search(r"'pretrained_backbone_weights':\s*'([^']+)'", text).group(1)
        if re.search(r"'pretrained_backbone_weights':\s*'([^']+)'", text)
        else None,
        "evidence": (weight_hits[:2] + policy_create[:2]),
    }


class LeRobotEvalPolicy:
    """Eval wrapper around a LeRobot checkpoint: select_action and stateless-per-slot chunk prediction."""

    def __init__(
        self,
        checkpoint: str | Path,
        obs_variant: str,
        *,
        device: str = "cpu",
        task: str = "pick up the cube and place it on the plate",
        robot_type: str = "go2_arx5",
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.obs_variant = obs_variant
        self.device = device
        self.task = task
        self.robot_type = robot_type
        self._loaded = False
        self._policy: Any = None
        self._preprocessor: Any = None
        self._postprocessor: Any = None
        self._policy_type: str | None = None
        self._n_obs_steps = 1
        self._n_action_steps = 1
        self._history: dict[int, deque[dict[str, Any]]] = {}

    @property
    def pretrained_backbone_loaded(self) -> bool:
        return checkpoint_pretrained_backbone_loaded(self.checkpoint)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import torch  # noqa: F401 - verify torch available
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class
        from lerobot.processor import load_pretrained_policy_processors

        try:
            cfg = PreTrainedConfig.from_pretrained(self.checkpoint)
            policy_cls = get_policy_class(cfg.type)
            policy = policy_cls.from_pretrained(self.checkpoint, config=cfg)
        except Exception as exc:
            raise PolicyLoadError(f"could not load LeRobot policy from {self.checkpoint}: {exc}") from exc
        policy.eval()
        try:
            pre, post = load_pretrained_policy_processors(self.checkpoint)
        except Exception as exc:
            raise PolicyLoadError(f"checkpoint {self.checkpoint} lacks saved processors: {exc}") from exc
        self._policy = policy
        self._preprocessor = pre
        self._postprocessor = post
        self._policy_type = getattr(getattr(policy, "config", None), "type", None)
        self._n_obs_steps = int(getattr(policy.config, "n_obs_steps", 1))
        self._n_action_steps = int(getattr(policy.config, "n_action_steps", 1))
        self._loaded = True

    def _to_device_batch(self, obs_batch: Mapping[str, Any]) -> dict[str, Any]:
        import torch

        out: dict[str, Any] = {}
        for key, value in obs_batch.items():
            tensor = value if torch.is_tensor(value) else torch.as_tensor(np.asarray(value))
            if tensor.dtype not in (torch.float32, torch.float64, torch.int64, torch.bool):
                tensor = tensor.float()
            if tensor.is_floating_point():
                tensor = tensor.float()
            out[key] = tensor.to(self.device)
        out["task"] = self.task
        out["robot_type"] = self.robot_type
        return out

    def _preprocess(self, obs_batch: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_loaded()
        return self._preprocessor(self._to_device_batch(obs_batch))

    def _postprocess_action(self, raw: Any) -> np.ndarray:
        import torch
        from lerobot.processor import (
            policy_output_to_transition,
            transition_to_policy_action,
        )

        if not torch.is_tensor(raw):
            raw = torch.as_tensor(raw, device=self.device)
        action = transition_to_policy_action(policy_output_to_transition(raw))
        action = self._postprocessor(action)
        return action.detach().to("cpu").float().numpy()

    def reset_slots(self, slot_indices: Sequence[int], seeds: Sequence[int] | None = None) -> None:
        for idx in slot_indices:
            self._history.pop(int(idx), None)

    def select_action(self, obs_batch: Mapping[str, Any]) -> np.ndarray:
        """Single-step action for a batched eval-side observation dict (B, ...) -> (B, action_dim)."""
        import torch

        self._ensure_loaded()
        processed = self._preprocess(obs_batch)
        with torch.inference_mode():
            out = self._policy.select_action(processed)
        return self._postprocess_action(out)

    def predict_action_chunk(self, obs_batch: Mapping[str, Any]) -> np.ndarray:
        """Return an action chunk (B, n_action_steps, action_dim) with per-slot observation history."""
        import torch

        self._ensure_loaded()
        processed = self._preprocess(obs_batch)
        if self._policy_type == "diffusion":
            batch_size = int(next(iter(obs_batch.values())).shape[0])
            tensor_keys = [k for k, v in processed.items() if torch.is_tensor(v)]
            for slot in range(batch_size):
                hist = self._history.get(slot)
                if hist is None:
                    hist = deque(maxlen=self._n_obs_steps)
                    self._history[slot] = hist
                current = {k: self._slice_batch(processed[k], slot) for k in tensor_keys}
                if len(hist) == 0:
                    for _ in range(self._n_obs_steps):
                        hist.append(current)
                else:
                    hist.append(current)
            stacked = {}
            for key in tensor_keys:
                per_slot = []
                for slot in range(batch_size):
                    hist = self._history[slot]
                    per_slot.append(torch.stack([step[key] for step in hist], dim=1))
                stacked[key] = torch.cat(per_slot, dim=0)
            # Chunk prediction is driven by our per-slot history; clear LeRobot's internal select_action queues
            # so predict_action_chunk takes the offline-batch path.
            if hasattr(self._policy, "reset"):
                self._policy.reset()
            with torch.inference_mode():
                raw_chunk = self._policy.predict_action_chunk(stacked)
        else:
            with torch.inference_mode():
                raw_chunk = self._policy.predict_action_chunk(processed)
        if raw_chunk.ndim == 3:
            raw_chunk = raw_chunk[:, : self._n_action_steps]
        else:
            raw_chunk = raw_chunk[:, None, :]
        actions = [self._postprocess_action(raw_chunk[:, t]) for t in range(raw_chunk.shape[1])]
        return np.stack(actions, axis=1).astype(np.float32)

    @staticmethod
    def _slice_batch(value: Any, slot: int) -> Any:
        return value[slot : slot + 1].detach().clone()

    def __call__(self, obs_batch: Mapping[str, Any]) -> np.ndarray:
        return self.predict_action_chunk(obs_batch)
