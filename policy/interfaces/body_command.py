"""Whole-body command specification shared by the policy, simulator env and learner.

All frames are right-handed with x forward and y left; quaternions are xyzw.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:  # torch is optional on CPU-only test hosts
    import torch
except ImportError:  # pragma: no cover - exercised where torch is absent
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CommandField:
    """One named slice of a command vector."""

    name: str
    dim: int
    unit: str
    frame: str
    low: float
    high: float


@dataclass(frozen=True)
class CommandSpec:
    """Ordered fields of a fixed-width command vector, with validation."""

    name: str
    fields: tuple[CommandField, ...]

    @property
    def dim(self) -> int:
        return sum(field.dim for field in self.fields)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(field.name for field in self.fields)

    @property
    def slices(self) -> dict[str, slice]:
        out: dict[str, slice] = {}
        start = 0
        for field in self.fields:
            out[field.name] = slice(start, start + field.dim)
            start += field.dim
        return out

    def validate(self, value: Any) -> Any:
        """Return ``value`` unchanged after checking shape, finiteness, bounds and unit quaternions."""
        is_torch = torch is not None and isinstance(value, torch.Tensor)
        if is_torch:
            arr = value
            if arr.ndim < 1 or arr.shape[-1] != self.dim:
                raise ValueError(f"{self.name} last dimension must be {self.dim}, got shape {tuple(arr.shape)}")
            if not bool(torch.isfinite(arr).all()):
                raise ValueError(f"{self.name} contains non-finite values")
        else:
            arr = np.asarray(value, dtype=float)
            if arr.ndim < 1 or arr.shape[-1] != self.dim:
                raise ValueError(f"{self.name} last dimension must be {self.dim}, got shape {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{self.name} contains non-finite values")

        for field in self.fields:
            sl = self.slices[field.name]
            part = arr[..., sl]
            if is_torch:
                bad = (part < field.low) | (part > field.high)
                if bool(bad.any()):
                    raise ValueError(f"{self.name}.{field.name} out of bounds [{field.low}, {field.high}]")
            else:
                if np.any(part < field.low) or np.any(part > field.high):
                    raise ValueError(f"{self.name}.{field.name} out of bounds [{field.low}, {field.high}]")
            if field.name == "hand_quat":
                norm = torch.linalg.norm(part, dim=-1) if is_torch else np.linalg.norm(part, axis=-1)
                if is_torch:
                    if bool(((norm - 1.0).abs() > 1e-2).any()):
                        raise ValueError(f"{self.name}.hand_quat must have unit length")
                elif np.any(np.abs(norm - 1.0) > 1e-2):
                    raise ValueError(f"{self.name}.hand_quat must have unit length")
        return value


HAND_POSE_BASE_VEL = CommandSpec(
    name="hand_pose_base_vel",
    fields=(
        CommandField("hand_pos", 3, "m", "heading", -1.5, 1.5),
        CommandField("hand_quat", 4, "-", "heading", -1.0, 1.0),
        CommandField("base_lin_vel", 2, "m/s", "base", -1.5, 1.5),
        CommandField("base_yaw_rate", 1, "rad/s", "base", -3.0, 3.0),
    ),
)

# Ranges are PROPOSED from the joint body's real use: arm targets cover the soft-limit envelope
# [-1.6, 3.0] rad, body height the v1 standing band [0.20, 0.42] m, tilt up to 25 deg.
PRECISE_BODY_COMMAND = CommandSpec(
    name="precise_body_command",
    fields=(
        CommandField("arm_joint_pos", 6, "rad", "joint", -1.6, 3.0),
        CommandField("gripper", 1, "-", "hand", -1.0, 1.0),
        CommandField("base_lin_vel", 2, "m/s", "base", -1.5, 1.5),
        CommandField("base_yaw_rate", 1, "rad/s", "base", -3.0, 3.0),
        CommandField("body_roll", 1, "rad", "world", -0.436332, 0.436332),
        CommandField("body_pitch", 1, "rad", "world", -0.436332, 0.436332),
        CommandField("body_height", 1, "m", "world", 0.20, 0.42),
    ),
)

ARM_MODES = ("lock", "reach")
DEFAULT_ARM_MODE = "reach"


def arm_mode(value: Any) -> str:
    """Return the validated arm mode: lock (held stowed on hard ground) or reach (policy drives it)."""
    mode = str(value)
    if mode not in ARM_MODES:
        raise ValueError(f"arm_mode must be one of {ARM_MODES}, got {value!r}")
    return mode


__all__ = [
    "ARM_MODES",
    "DEFAULT_ARM_MODE",
    "HAND_POSE_BASE_VEL",
    "PRECISE_BODY_COMMAND",
    "CommandField",
    "CommandSpec",
    "arm_mode",
]
