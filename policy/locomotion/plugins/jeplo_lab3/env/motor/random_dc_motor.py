# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0 actuator API.
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Port of JEPLO ``motor/random_dc_motor.py`` to Isaac Lab 3.0.

UNTESTED IN SIMULATOR.  Changes vs JEPLO:
- ``DCMotor._clip_effort`` takes ``joint_vel`` in Lab 3.0 (``actuator_pd.py:421``), so the
  per-env random motor strength is applied before the 2-argument clip call.
- ``DCMotorCfg`` fields renamed to ``actuator_effort_limit`` / ``actuator_velocity_limit``
  (``actuator_base_cfg.py:39-52``); the legacy names remain accepted by 3.0 as deprecated aliases.
"""

from __future__ import annotations

import torch
from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


class RandomDCMotor(DCMotor):
    def __init__(self, cfg: RandomDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._motor_strengths = (
            torch.rand(self._num_envs, self.num_joints, device=self._device)
            * (cfg.motor_strengths_range[1] - cfg.motor_strengths_range[0])
            + cfg.motor_strengths_range[0]
        )

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        self._joint_vel[:] = joint_vel
        error_pos = control_action.joint_positions - joint_pos
        error_vel = control_action.joint_velocities - joint_vel
        self.computed_effort = self.stiffness * error_pos + self.damping * error_vel + control_action.joint_efforts
        self.computed_effort *= self._motor_strengths
        # Lab 3.0 DCMotor._clip_effort(effort, joint_vel)
        self.applied_effort = self._clip_effort(self.computed_effort, joint_vel)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


@configclass
class RandomDCMotorCfg(DCMotorCfg):
    """Configuration for a random DC motor actuator model."""

    class_type: type = RandomDCMotor

    motor_strengths_range: tuple[float, float] = (1.0, 1.0)


__all__ = ["RandomDCMotor", "RandomDCMotorCfg"]
