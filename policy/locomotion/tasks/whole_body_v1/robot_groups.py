"""Robot group description and action mapping (joint names resolved to runtime ids once)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass(frozen=True)
class RobotGroups:
    """Named robot groups; action order is ``leg_joints + arm_joints``."""

    leg_joints: tuple[str, ...]
    arm_joints: tuple[str, ...]
    hand_body: str
    foot_bodies: tuple[str, ...]
    arm_bodies: tuple[str, ...]
    runtime_joint_names: tuple[str, ...]
    runtime_body_names: tuple[str, ...] | None = None
    runtime_joint_ids: torch.Tensor = field(init=False, repr=False)
    leg_runtime_joint_ids: torch.Tensor = field(init=False, repr=False)
    arm_runtime_joint_ids: torch.Tensor = field(init=False, repr=False)
    foot_body_ids: torch.Tensor | None = field(init=False, repr=False)
    arm_body_ids: torch.Tensor | None = field(init=False, repr=False)
    hand_body_id: int | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        names = tuple(self.runtime_joint_names)
        action_names = self.action_joint_names
        unknown = sorted(set(action_names) - set(names))
        if unknown:
            raise ValueError(f"action joints missing from runtime_joint_names: {unknown}")
        ids = torch.tensor([names.index(name) for name in action_names], dtype=torch.long)
        n_leg = len(self.leg_joints)
        object.__setattr__(self, "runtime_joint_ids", ids)
        object.__setattr__(self, "leg_runtime_joint_ids", ids[:n_leg])
        object.__setattr__(self, "arm_runtime_joint_ids", ids[n_leg:])
        if self.runtime_body_names is None:
            object.__setattr__(self, "foot_body_ids", None)
            object.__setattr__(self, "arm_body_ids", None)
            object.__setattr__(self, "hand_body_id", None)
        else:
            bodies = tuple(self.runtime_body_names)
            object.__setattr__(
                self, "foot_body_ids", torch.tensor([bodies.index(n) for n in self.foot_bodies], dtype=torch.long)
            )
            object.__setattr__(
                self, "arm_body_ids", torch.tensor([bodies.index(n) for n in self.arm_bodies], dtype=torch.long)
            )
            object.__setattr__(self, "hand_body_id", bodies.index(self.hand_body))

    @property
    def action_joint_names(self) -> tuple[str, ...]:
        return tuple(self.leg_joints) + tuple(self.arm_joints)

    @property
    def n_leg(self) -> int:
        return len(self.leg_joints)

    @property
    def n_arm(self) -> int:
        return len(self.arm_joints)

    @property
    def n_action(self) -> int:
        return self.n_leg + self.n_arm

    def select_action_joints(self, runtime_values: torch.Tensor) -> torch.Tensor:
        """Extract action joints in action order from a runtime-order joint tensor."""
        return runtime_values[..., self.runtime_joint_ids]


def _robot_cfg(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    return cfg.get("robot", cfg)


def _arm_soft_limits(
    robot: RobotGroups,
    cfg: Mapping[str, Any],
    arm_soft_limits: Mapping[str, tuple[float, float]] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    robot_cfg = _robot_cfg(cfg)
    limits = dict(robot_cfg.get("arm_soft_limits", {}))
    if arm_soft_limits:
        limits.update(arm_soft_limits)
    low = torch.tensor([float(limits.get(name, (-float("inf"), float("inf")))[0]) for name in robot.arm_joints])
    high = torch.tensor([float(limits.get(name, (-float("inf"), float("inf")))[1]) for name in robot.arm_joints])
    return low, high


def arm_offset(
    robot: RobotGroups,
    cfg: Mapping[str, Any],
    *,
    arm_soft_limits: Mapping[str, tuple[float, float]] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Nominal arm pose in action (arm) order, clipped to the soft joint limits."""
    robot_cfg = _robot_cfg(cfg)
    offsets = robot_cfg.get("arm_offset", {})
    values = torch.tensor([float(offsets.get(name, 0.0)) for name in robot.arm_joints], dtype=dtype, device=device)
    low, high = _arm_soft_limits(robot, cfg, arm_soft_limits)
    return torch.minimum(torch.maximum(values, low.to(device=device, dtype=dtype)), high.to(device=device, dtype=dtype))


def action_scale(
    robot: RobotGroups,
    cfg: Mapping[str, Any],
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-action scale vector in action order (legs then arm)."""
    robot_cfg = _robot_cfg(cfg)
    leg = torch.full((robot.n_leg,), float(robot_cfg["leg_action_scale"]), dtype=dtype, device=device)
    arm = torch.full((robot.n_arm,), float(robot_cfg["arm_action_scale"]), dtype=dtype, device=device)
    return torch.cat([leg, arm], dim=0)


def action_targets(
    action: torch.Tensor,
    leg_offset: torch.Tensor,
    robot: RobotGroups,
    cfg: Mapping[str, Any],
    *,
    arm_soft_limits: Mapping[str, tuple[float, float]] | None = None,
) -> torch.Tensor:
    """Joint position targets in action order: offset + scale * action."""
    if action.shape[-1] != robot.n_action:
        raise ValueError(f"action last dimension must be {robot.n_action}, got {tuple(action.shape)}")
    if leg_offset.shape[-1] != robot.n_leg:
        raise ValueError(f"leg_offset last dimension must be {robot.n_leg}, got {tuple(leg_offset.shape)}")
    scale = action_scale(robot, cfg, device=action.device, dtype=action.dtype)
    batch_shape = tuple(action.shape[:-1])
    leg = torch.broadcast_to(leg_offset.to(device=action.device, dtype=action.dtype), batch_shape + (robot.n_leg,))
    arm = torch.broadcast_to(
        arm_offset(robot, cfg, arm_soft_limits=arm_soft_limits, device=action.device, dtype=action.dtype),
        batch_shape + (robot.n_arm,),
    )
    return torch.cat([leg, arm], dim=-1) + scale * action


__all__ = ["RobotGroups", "action_scale", "action_targets", "arm_offset"]
