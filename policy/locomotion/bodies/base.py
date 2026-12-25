"""Base protocol for batched torch body backends (load by card, reset, act -> 18 joint targets).

No torch import at module level; action order is ``POLICY_JOINT_NAMES`` (12 leg) then the 6 arm joints.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
ACCEPTED_LAYERS = ("backbone", "encoder", "critic", "estimator", "optimizer")

_CACHE: dict[str, Any] = {}


def load_module_by_path(name: str, path: Path):
    module = _CACHE.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _CACHE[name] = module
    return module


def body_common():
    return load_module_by_path("_whole_body_eval_common", REPO_ROOT / "policy/locomotion/eval/body_common.py")


def split_observation(obs: Any, extras: Any = None) -> tuple[Any, Any]:
    """(policy_obs, depth_or_None) from TensorDict/dict/plain tensor, like the runner helper."""
    policy_obs = None
    depth = None
    if obs is not None and hasattr(obs, "keys"):
        try:
            keys = list(obs.keys())
        except Exception:  # noqa: BLE001 - exotic mapping
            keys = []
        if "policy" in keys:
            policy_obs = obs["policy"]
            if "depth" in keys:
                depth = obs["depth"]
    if policy_obs is None:
        policy_obs = obs
    if depth is None and isinstance(extras, Mapping):
        observations = extras.get("observations")
        if isinstance(observations, Mapping):
            depth = observations.get("depth")
        elif observations is not None and hasattr(observations, "keys") and "depth" in observations:
            depth = observations["depth"]
        if depth is None:
            depth = extras.get("depth")
    return policy_obs, depth


def normalize_command(command: Any, torch, num_envs: int, device: Any):
    """HAND_POSE_BASE_VEL command as a (N, 10) float32 tensor (dict or tensor input)."""
    if isinstance(command, Mapping):
        parts = []
        for key in ("hand_pos", "hand_quat", "base_lin_vel", "base_yaw_rate"):
            parts.append(torch.as_tensor(command[key], dtype=torch.float32))
        if parts[0].ndim == 1:
            parts = [p.reshape(1, -1) for p in parts]
        out = torch.cat(parts, dim=-1)
    else:
        out = torch.as_tensor(command, dtype=torch.float32)
    if out.ndim == 1:
        out = out.reshape(1, -1)
    if out.shape[-1] != 10:
        raise ValueError(f"command last dim must be 10, got {tuple(out.shape)}")
    if out.shape[0] == 1 and int(num_envs) > 1:
        out = out.expand(int(num_envs), 10)
    if out.shape[0] != int(num_envs):
        raise ValueError(f"command batch {out.shape[0]} != num_envs {num_envs}")
    return out.to(device=device)


class BodyBackend:
    """Duck-typed body protocol: ``reset(env_ids)`` and ``act(obs, command) -> (N, 18) targets``."""

    card_name: str = ""
    rate_hz: float = 50.0

    def __init__(
        self,
        *,
        card_path: str | None = None,
        checkpoint: str | None = None,
        device: str | None = None,
        random_init: bool = False,
        policy_path: str = "student",
        **kwargs: Any,
    ) -> None:
        if kwargs:
            raise TypeError(f"{type(self).__name__} got unexpected arguments {sorted(kwargs)}")
        if policy_path not in ("student", "teacher"):
            raise ValueError(f"policy_path must be 'student' or 'teacher', got {policy_path!r}")
        self._card_path = card_path
        self._checkpoint = checkpoint
        self._device_arg = device or "cpu"
        self.random_init = bool(random_init)
        self._policy_path = policy_path
        self._card: dict[str, Any] | None = None
        self._loaded = False

    @property
    def card(self) -> dict[str, Any]:
        if self._card is None:
            common = body_common()
            card = common.load_card(self.card_name, Path(self._card_path).parent if self._card_path else None)
            # An explicit card path still has to carry the registry name.
            if self._card_path is not None and card["name"] != self.card_name:
                raise ValueError(f"card {self._card_path} is {card['name']!r}, expected {self.card_name!r}")
            self._card = card
        return self._card

    @property
    def device(self):
        import torch

        return torch.device(self._device_arg)

    def reset(self, env_ids: Any = None) -> None:
        raise NotImplementedError

    def act(self, obs: Any, command: Any) -> Any:
        raise NotImplementedError
