"""Simulator-side env subclass for the arm-aware v2 task (Isaac Lab 3.0 ManagerBasedRLEnv).

Why a subclass: the policy contract stays the 12-D leg action, while the arm is moved internally by
the existing Isaac Lab ``DifferentialInverseKinematicsAction`` (relative, dls) driven by the sampled
reachable-pose goals (or by ``JointPositionAction`` for the joint-target-interface eval variant).
The Lab ActionManager therefore contains two terms (``joint_pos`` 12-D at the front, ``arm_action``
6-D after it); this subclass exposes the 12-D leg action to RSL-RL and appends the internally
computed 6-D arm action before delegating to ``ManagerBasedRLEnv.step``.
"""

from __future__ import annotations

import gymnasium as gym
import torch
from isaaclab.envs import ManagerBasedRLEnv

from common.cerberus_compat.isaac_data import as_tensor
from common.cerberus_description.go2_arx5_spec import TCP_BODY_NAME

from . import torch_ops
from .env_terms import ensure_arm_goal_buffers


class ArmAwareGo2Arx5Env(ManagerBasedRLEnv):
    """ManagerBasedRLEnv with a 12-D policy action and an internally driven 6-D arm action."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        ensure_arm_goal_buffers(self)
        asset = self.scene["robot"]
        body_ids, body_names = asset.find_bodies(TCP_BODY_NAME)
        if len(body_ids) != 1:
            raise ValueError(f"expected exactly one TCP body named {TCP_BODY_NAME!r}, got {body_names}")
        self._arm_eef_body_idx = int(body_ids[0])

    def _configure_gym_env_spaces(self) -> None:
        super()._configure_gym_env_spaces()
        leg_dim = int(getattr(self.cfg, "leg_action_dim", 12))
        # The action manager's total is leg + internal arm (18); the policy sees only the 12 leg dims.
        self.single_action_space = gym.spaces.Box(low=-float("inf"), high=float("inf"), shape=(leg_dim,))
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)

    def _arm_action_command(self) -> torch.Tensor:
        """6-D command consumed by the internal arm action term."""
        ensure_arm_goal_buffers(self)
        mode = str(getattr(self.cfg, "arm_control_mode", "ee_ik"))
        goal_q = self.arm_goal_q.to(device=self.device, dtype=torch.float32)
        if mode == "joint_target":
            # JointPositionActionCfg(scale=1, offset=0, use_default_offset=False) turns this directly
            # into the arm joint position target (joint PD).
            return goal_q
        if mode != "ee_ik":
            raise ValueError(f"unknown arm_control_mode {mode!r}; expected 'ee_ik' or 'joint_target'")
        asset = self.scene["robot"]
        root_pos = as_tensor(asset.data.root_pos_w).to(device=self.device, dtype=torch.float32)
        root_quat = as_tensor(asset.data.root_quat_w).to(device=self.device, dtype=torch.float32)
        eef_pos_w = as_tensor(asset.data.body_pos_w)[:, self._arm_eef_body_idx].to(
            device=self.device, dtype=torch.float32
        )
        eef_quat_w = as_tensor(asset.data.body_quat_w)[:, self._arm_eef_body_idx].to(
            device=self.device, dtype=torch.float32
        )
        cur_pos_b = torch_ops.quat_rotate_inverse(root_quat, eef_pos_w - root_pos)
        root_rot = torch_ops.quat_to_matrix(root_quat)
        eef_rot = torch_ops.quat_to_matrix(eef_quat_w)
        cur_rot_b = root_rot.transpose(-1, -2) @ eef_rot
        return torch_ops.relative_pose_action(
            self.arm_goal_pos_b.to(device=self.device, dtype=torch.float32),
            self.arm_goal_rot_b.to(device=self.device, dtype=torch.float32),
            cur_pos_b,
            cur_rot_b,
            ik_scale=float(self.cfg.arm_ik_scale),
            max_step_m=float(self.cfg.arm_max_command_step_m),
            max_step_rad=float(self.cfg.arm_max_command_rot_rad),
        )

    def step(self, action: torch.Tensor):
        leg_dim = int(getattr(self.cfg, "leg_action_dim", 12))
        arm_dim = int(getattr(self.cfg, "arm_action_dim", 6))
        action = action.to(self.device)
        if action.shape[-1] == leg_dim:
            arm_cmd = self._arm_action_command().to(dtype=action.dtype, device=action.device)
            full_action = torch.cat([action, arm_cmd], dim=-1)
        elif action.shape[-1] == leg_dim + arm_dim:
            full_action = action
        else:
            raise ValueError(
                f"policy action must have {leg_dim} leg dims (or {leg_dim + arm_dim} with the internal arm block), "
                f"got shape {tuple(action.shape)}"
            )
        return super().step(full_action)


__all__ = ["ArmAwareGo2Arx5Env"]
