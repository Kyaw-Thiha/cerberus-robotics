# Unitree actuator class that implements a torque-speed curve for the actuators.
# source: https://github.com/unitreerobotics/unitree_rl_lab
#
# Part of JEPLO-derived plugin (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0.
"""Port of JEPLO ``assets/unitree_actuator.py`` (Unitree Go2HV torque-speed curve).

UNTESTED IN SIMULATOR.  Changes vs JEPLO (Lab 3.0, see breakage_env.md rows 15-17):
- ``_parse_joint_parameter`` was removed from ``ActuatorBase``; Lab 3.0 provides
  ``actuator_base.resolve_joint_parameter(cfg_value, default, joint_names, num_envs, device)``.
- ``_clip_effort`` receives ``joint_vel`` from ``IdealPDActuator.compute`` in Lab 3.0
  (``actuator_pd.py:319-336,421``); the override accepts it optionally and falls back to the
  stored joint velocity from ``compute``.
- Go2HV gains/delays: stiffness 25, damping 0.5, friction 0.01, X1=13.5, X2=30, Y1=20.2, Y2=23.4
  (same numbers as JEPLO).
"""

from __future__ import annotations

from dataclasses import MISSING

import torch
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.actuators.actuator_base import resolve_joint_parameter
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


class UnitreeActuator(DelayedPDActuator):
    """Unitree actuator implementing a four-quadrant torque-speed curve plus friction."""

    cfg: UnitreeActuatorCfg

    armature: torch.Tensor

    def __init__(self, cfg: UnitreeActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._effort_y1 = self._resolve_param(cfg.Y1, 1e9)
        self._effort_y2 = self._resolve_param(cfg.Y2, cfg.Y1)
        self._velocity_x1 = self._resolve_param(cfg.X1, 1e9)
        self._velocity_x2 = self._resolve_param(cfg.X2, 1e9)
        self._friction_static = self._resolve_param(cfg.Fs, 0.0)
        self._friction_dynamic = self._resolve_param(cfg.Fd, 0.0)
        self._activation_vel = self._resolve_param(cfg.Va, 0.01)

    def _resolve_param(self, cfg_value, default) -> torch.Tensor:
        return resolve_joint_parameter(
            cfg_value,
            default,
            self._joint_names,
            self._num_envs,
            self._device,
        )

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        self._joint_vel[:] = joint_vel
        control_action = super().compute(control_action, joint_pos, joint_vel)
        self.applied_effort -= (
            self._friction_static * torch.tanh(joint_vel / self._activation_vel)
            + self._friction_dynamic * joint_vel
        )
        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort
        return control_action

    def _clip_effort(self, effort: torch.Tensor, joint_vel: torch.Tensor | None = None) -> torch.Tensor:
        joint_vel = self._joint_vel if joint_vel is None else joint_vel
        same_direction = (joint_vel * effort) > 0
        max_effort = torch.where(same_direction, self._effort_y1, self._effort_y2)
        max_effort = torch.where(
            joint_vel.abs() < self._velocity_x1, max_effort, self._compute_effort_limit(max_effort, joint_vel)
        )
        return torch.clip(effort, -max_effort, max_effort)

    def _compute_effort_limit(self, max_effort: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
        k = -max_effort / (self._velocity_x2 - self._velocity_x1)
        limit = k * (joint_vel.abs() - self._velocity_x1) + max_effort
        return limit.clip(min=0.0)


@configclass
class UnitreeActuatorCfg(DelayedPDActuatorCfg):
    """Configuration for Unitree actuators (torque-speed curve + friction)."""

    class_type: type = UnitreeActuator

    X1: float = 1e9
    """Maximum speed at full torque (T-N curve knee point), rad/s."""
    X2: float = 1e9
    """No-load speed, rad/s."""
    Y1: float = MISSING
    """Peak torque (torque and speed same direction), N*m."""
    Y2: float | None = None
    """Peak torque (opposite direction), N*m."""
    Fs: float = 0.0
    """Static friction coefficient."""
    Fd: float = 0.0
    """Dynamic friction coefficient."""
    Va: float = 0.01
    """Velocity at which friction is fully activated."""


@configclass
class UnitreeActuatorCfg_Go2HV(UnitreeActuatorCfg):
    X1 = 13.5
    X2 = 30
    Y1 = 20.2
    Y2 = 23.4


__all__ = ["UnitreeActuator", "UnitreeActuatorCfg", "UnitreeActuatorCfg_Go2HV"]
