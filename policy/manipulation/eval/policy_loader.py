"""LeRobot 0.7.1 eval policy wrapper and checkpoint/log pretrained-backbone checks (heavy deps lazy)."""

from __future__ import annotations

import json
import math
import re
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

EXPECTED_BACKBONE_WEIGHTS = "ResNet18_Weights.IMAGENET1K_V1"
EVAL_CONFIG_PATH = Path(__file__).with_name("config.yaml")


def default_eval_n_action_steps() -> int:
    """Executed steps per prediction from eval/config.yaml (explicit, documented value)."""
    with EVAL_CONFIG_PATH.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    value = (cfg.get("eval") or {}).get("n_action_steps")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PolicyLoadError(f"eval.n_action_steps must be a positive int, got {value!r}")
    return value


def validate_n_action_steps(value: Any, chunk_size: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PolicyLoadError(f"n_action_steps must be a positive int, got {value!r}")
    if chunk_size is not None and value > int(chunk_size):
        raise PolicyLoadError(f"n_action_steps {value} must be <= chunk_size {chunk_size}")
    return value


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


def _contains_global_camera_reference(obj: Any) -> bool:
    global_keys = {"observation.images.global", "global_cam_rgb", "global_cam", "global_cam_depth"}
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if str(key) in global_keys:
                return True
            if isinstance(value, str) and value in global_keys:
                return True
            if _contains_global_camera_reference(value):
                return True
    elif isinstance(obj, list):
        return any(_contains_global_camera_reference(v) for v in obj)
    return False


def assert_checkpoint_arm_camera_only(checkpoint: str | Path) -> None:
    """Raise a clear parity error for checkpoints trained with a global/front camera."""
    cfg_path = _find_checkpoint_config(checkpoint)
    if cfg_path is None:
        return
    try:
        data = json.loads(cfg_path.read_text())
    except Exception as exc:  # noqa: BLE001
        raise PolicyLoadError(f"could not read checkpoint config {cfg_path}: {exc}") from exc
    if _contains_global_camera_reference(data):
        raise PolicyLoadError(
            f"checkpoint {checkpoint} was trained with a legacy global/front camera "
            "(observation.images.global or global_cam_rgb in its config); policy cameras are ARM-mounted only "
            "now (observation.images.wrist from the selected arm camera): re-record and retrain"
        )


def validate_temporal_ensemble_coeff(value: float | None) -> float | None:
    """Validate the optional ACT temporal-ensembling coefficient (None = off)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"temporal_ensemble_coeff must be a finite number or None, got {value!r}")
    return float(value)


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
        temporal_ensemble_coeff: float | None = None,
        n_action_steps: int | None = None,
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.obs_variant = obs_variant
        self.device = device
        self.task = task
        self.robot_type = robot_type
        self.temporal_ensemble_coeff = validate_temporal_ensemble_coeff(temporal_ensemble_coeff)
        self.n_action_steps_override = (
            validate_n_action_steps(default_eval_n_action_steps() if n_action_steps is None else n_action_steps)
        )
        self._loaded = False
        self._policy: Any = None
        self._preprocessor: Any = None
        self._postprocessor: Any = None
        self._policy_type: str | None = None
        self._n_obs_steps = 1
        self._n_action_steps = 1
        self._history: dict[int, deque[dict[str, Any]]] = {}
        self._temporal_ensemblers: dict[int, Any] = {}

    @property
    def pretrained_backbone_loaded(self) -> bool:
        return checkpoint_pretrained_backbone_loaded(self.checkpoint)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        assert_checkpoint_arm_camera_only(self.checkpoint)
        import torch  # noqa: F401 - verify torch available
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class
        from lerobot.processor import load_pretrained_policy_processors

        try:
            cfg = PreTrainedConfig.from_pretrained(self.checkpoint)
            chunk = int(getattr(cfg, "chunk_size", 0) or 0)
            if self.temporal_ensemble_coeff is not None:
                # LeRobot ACT builds its temporal ensembler in __init__ only when the coeff is set, and
                # requires n_action_steps == 1; both must be applied to the config before construction.
                cfg.temporal_ensemble_coeff = self.temporal_ensemble_coeff
                cfg.n_action_steps = 1
            else:
                cfg.n_action_steps = validate_n_action_steps(
                    self.n_action_steps_override, chunk if chunk > 0 else None
                )
            policy_cls = get_policy_class(cfg.type)
            policy = policy_cls.from_pretrained(self.checkpoint, config=cfg)
        except Exception as exc:
            raise PolicyLoadError(f"could not load LeRobot policy from {self.checkpoint}: {exc}") from exc
        policy.eval()
        if self.temporal_ensemble_coeff is not None:
            if getattr(policy.config, "temporal_ensemble_coeff", None) is None:
                raise PolicyLoadError("temporal_ensemble_coeff was not applied to the loaded policy config")
            if int(getattr(policy.config, "n_action_steps", 1)) != 1:
                raise PolicyLoadError("temporal ensembling requires policy.config.n_action_steps == 1")
            if getattr(policy, "temporal_ensembler", None) is None:
                raise PolicyLoadError("temporal_ensemble_coeff requires an ACT policy with temporal_ensembler")
            if int(getattr(policy.config, "chunk_size", 0)) < 1:
                raise PolicyLoadError("temporal ensembling requires a positive policy.config.chunk_size")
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
            slot = int(idx)
            self._history.pop(slot, None)
            ensembler = self._temporal_ensemblers.get(slot)
            if ensembler is not None:
                ensembler.reset()

    @staticmethod
    def _batch_size(obs_batch: Mapping[str, Any]) -> int:
        for value in obs_batch.values():
            shape = getattr(value, "shape", None)
            if shape is not None and len(shape) > 0:
                return int(shape[0])
        raise ValueError("observation batch is empty")

    def _temporal_ensembler_for(self, slot: int) -> Any:
        ensembler = self._temporal_ensemblers.get(slot)
        if ensembler is None:
            template = self._policy.temporal_ensembler
            coeff = float(self._policy.config.temporal_ensemble_coeff)
            chunk_size = int(self._policy.config.chunk_size)
            ensembler = type(template)(coeff, chunk_size)
            self._temporal_ensemblers[slot] = ensembler
        return ensembler

    def _temporal_action(self, processed: Mapping[str, Any], batch_size: int) -> np.ndarray:
        """One temporally ensembled action per slot, with an independent ensembler state per slot."""
        import torch

        with torch.inference_mode():
            raw_chunk = self._policy.predict_action_chunk(processed)
        if raw_chunk.ndim == 2:
            raw_chunk = raw_chunk[:, None, :]
        actions = []
        for slot in range(batch_size):
            ensembler = self._temporal_ensembler_for(slot)
            actions.append(ensembler.update(raw_chunk[slot : slot + 1]))
        if torch.is_tensor(actions[0]):
            raw_action = torch.cat(actions, dim=0)
        else:
            raw_action = np.concatenate([np.asarray(a) for a in actions], axis=0)
        return self._postprocess_action(raw_action)

    def select_action(self, obs_batch: Mapping[str, Any]) -> np.ndarray:
        """Single-step action for a batched eval-side observation dict (B, ...) -> (B, action_dim)."""
        import torch

        self._ensure_loaded()
        processed = self._preprocess(obs_batch)
        if self.temporal_ensemble_coeff is not None:
            return self._temporal_action(processed, self._batch_size(obs_batch))
        with torch.inference_mode():
            out = self._policy.select_action(processed)
        return self._postprocess_action(out)

    def predict_action_chunk(self, obs_batch: Mapping[str, Any]) -> np.ndarray:
        """Return an action chunk (B, n_action_steps, action_dim) with per-slot observation history."""
        import torch

        self._ensure_loaded()
        processed = self._preprocess(obs_batch)
        if self.temporal_ensemble_coeff is not None:
            action = self._temporal_action(processed, self._batch_size(obs_batch))
            return action[:, None, :].astype(np.float32)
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
