# Copyright (c) 2026 Cerberus (glue; plugin GPL-3.0, see README.md).
"""Arm-aware extension on top of the ported JEPLO DirectRLEnv (item 3).

UNTESTED IN SIMULATOR.

What it adds (on top of ``Go2LocoEnv``):
- arm joints (joint1..joint6 by name) are driven according to ``cfg.arm_interface``:
  * ``"ik"`` (default): Lab 3.0 ``DifferentialInverseKinematicsActionCfg`` (pose,
    ``use_relative_mode=True``, ``ik_method="dls"``, scale from ``arm_aware_v2.yaml``) toward an
    end-effector pose goal sampled from the reachable-pose-set npz;
  * ``"joint_targets"``: Lab 3.0 ``JointPositionActionCfg`` (preserve_order, absolute targets) whose
    targets are the joint-space goals sampled from the reachable pose set; the 5-D DCPC goal is the
    FORWARD KINEMATICS of those commanded joints (torch_ops.forward_kinematics; INFERRED rule).
  Goals/events are shared (reusing ``policy/locomotion/tasks/arm_aware_v2`` env_terms event +
  torch_ops FK/Jacobian/DCPC helpers) and resampled every 3-6 s (per-env interval event).  The
  policy action stays the 12-D leg joint targets; the observation layout is identical in both modes.
- observation per frame = JEPLO 45-D proprio + arm joint pos (6, by name) + arm joint vel (6) +
  DCPC 5-D message = 62-D (history 10 -> 620); privileged block gets the same 17-D arm addition
  (50 -> 69: 17-D arm obs block + 2-D arm-body contact forces); critic proprio is the
  noise-free 62-D frame; total 1051, all slices from ``env/layout.py`` (``ARM_AWARE_V2_LAYOUT``).
- reward = JEPLO terms + HIT graded manipulability penalty (reusing arm_aware_v2 torch_ops mirror of
  ``rewards.py``) + disabled base-tilt-tolerance slot; weights/params from
  ``policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml``.
- commands are unchanged JEPLO adapted-v1 base-velocity ranges (no roll/pitch command).
"""

from __future__ import annotations

from typing import Any

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from common.cerberus_compat.isaac_data import as_tensor
from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS, TCP_BODY_NAME

from ..layout import ARM_AWARE_V2_LAYOUT, layout_for
from .go2_loco_env import Go2LocoEnv
from .go2_loco_env_cfg import Go2LocoEnvCfg, _make_play


def _arm_aware_v2_config() -> dict[str, Any]:
    from policy.locomotion.tasks.arm_aware_v2.config import load_config, validate_config

    cfg = load_config()
    validate_config(cfg)
    return cfg


@configclass
class ArmAwareEnvCfg(Go2LocoEnvCfg):
    """Arm-aware v2 task config (62-D frame, 1051-D policy obs, arm goal events)."""

    arm_aware: bool = True
    arm_occlusion_mask: bool = True
    arm_config: dict | None = None

    def __post_init__(self):
        from policy.locomotion.tasks.arm_aware_v2.config import resolve_repo_path

        arm_cfg = _arm_aware_v2_config()
        self.arm_config = arm_cfg
        super().__post_init__()
        layout = layout_for(True)
        assert layout is ARM_AWARE_V2_LAYOUT
        assert self.observation_space == layout.observation_space

        # Arm goal resampling events: reset + per-env interval every 3-6 s (same helpers as v2).
        from policy.locomotion.tasks.arm_aware_v2 import env_terms

        rps = arm_cfg["reachable_pose_set"]
        npz_path = str(resolve_repo_path(rps["npz_path"]))
        interval = tuple(float(v) for v in rps["resample_interval_s"])
        if len(interval) != 2 or interval[0] > interval[1]:
            raise ValueError(f"invalid resample_interval_s {interval}")
        self.events.arm_pose_goal_reset = EventTerm(
            func=env_terms.resample_arm_goal,
            mode="reset",
            params={"npz_path": npz_path},
        )
        self.events.arm_pose_goal_interval = EventTerm(
            func=env_terms.resample_arm_goal,
            mode="interval",
            interval_range_s=interval,
            params={"npz_path": npz_path},
        )


class Go2LocoArmAwareEnv(Go2LocoEnv):
    """DirectRLEnv with the arm-aware observation/reward layer and internal arm IK action."""

    cfg: ArmAwareEnvCfg

    def __init__(self, cfg: ArmAwareEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
        from isaaclab.envs.mdp.actions.actions_cfg import (
            DifferentialInverseKinematicsActionCfg,
        )
        from isaaclab.utils import instantiate

        from policy.locomotion.tasks.arm_aware_v2 import env_terms, torch_ops

        self._torch_ops = torch_ops
        self._arm_cfg = cfg.arm_config or _arm_aware_v2_config()
        self._arm_interface = str(getattr(cfg, "arm_interface", "ik"))
        if self._arm_interface not in ("ik", "joint_targets"):
            raise ValueError(f"unknown arm_interface {self._arm_interface!r}")
        env_terms.ensure_arm_goal_buffers(self)

        action_cfg = self._arm_cfg["action"]
        obs_cfg = self._arm_cfg["observation"]
        self._arm_ik_scale = float(action_cfg["arm_ik_scale"])
        self._arm_max_step_m = float(action_cfg["arm_max_command_step_m"])
        self._arm_max_step_rad = float(action_cfg["arm_max_command_rot_rad"])
        self._arm_pos_scale = float(obs_cfg["arm_joint_pos_scale"])
        self._arm_vel_scale = float(obs_cfg["arm_joint_vel_scale"])
        self._dcpc_scale = float(obs_cfg["dcpc_scale"])
        self._arm_extra_dim = ARM_AWARE_V2_LAYOUT.frame_dim - layout_for(False).frame_dim
        self._arm_reward_cfg = dict(self._arm_cfg["rewards"])
        self._hit_cfg = dict(self._arm_cfg["hit"])
        self._reference_manipulability = float(self._arm_cfg["reference_manipulability"])
        self._tilt_cfg = dict(self._arm_cfg["base_tilt_tolerance"])

        body_ids, body_names = self._robot.find_bodies(TCP_BODY_NAME)
        if len(body_ids) != 1:
            raise ValueError(f"expected exactly one TCP body {TCP_BODY_NAME!r}, got {body_names}")
        self._eef_body_idx = int(body_ids[0])

        if self._arm_interface == "joint_targets":
            from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg

            self._arm_action_term_cfg = JointPositionActionCfg(
                asset_name="robot",
                joint_names=list(ARX5_ARM_JOINTS),
                preserve_order=True,
                scale=1.0,
                offset=0.0,
                use_default_offset=False,
            )
        else:
            self._arm_action_term_cfg = DifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=list(ARX5_ARM_JOINTS),
                body_name=TCP_BODY_NAME,
                controller=DifferentialIKControllerCfg(
                    command_type="pose", use_relative_mode=True, ik_method="dls"
                ),
                scale=self._arm_ik_scale,
                body_offset=None,
            )
        self._arm_action = instantiate(self._arm_action_term_cfg, self)

    # ---- reward hooks ---------------------------------------------------
    def _extra_reward_weights(self) -> dict:
        arm_cfg = getattr(self.cfg, "arm_config", None) or _arm_aware_v2_config()
        rew = arm_cfg["rewards"]
        return {
            "manipulability_penalty": -float(rew["manipulability_penalty_weight"]),
            "base_tilt_penalty": -float(rew.get("base_tilt_penalty_weight", 0.0)),
        }

    def _arm_q(self):
        import torch

        return as_tensor(self._robot.data.joint_pos).torch[:, self._arm_joint_ids_t].to(torch.float32)

    def _extra_reward_rates(self) -> dict:
        import torch

        torch_ops = self._torch_ops
        q = self._arm_q()
        jac = torch_ops.geometric_jacobian(q)
        manip = torch_ops.yoshikawa_manipulability(jac)
        ref = float(self._reference_manipulability)
        rho = manip / ref
        hit = self._hit_cfg
        penalty = torch_ops.graded_manipulability_penalty(
            rho,
            rho_critical=float(hit["rho_critical"]),
            rho_soft=float(hit["rho_soft"]),
            kappa=float(hit["kappa"]),
            lam=float(hit["lambda"]),
        )
        tilt_cfg = self._tilt_cfg
        if bool(tilt_cfg.get("enabled", False)):
            root_quat_w = as_tensor(self._robot.data.root_quat_w).torch.to(torch.float32)
            roll, pitch, _ = torch_ops.euler_xyz_from_quat_xyzw(root_quat_w)
            tilt = torch.maximum(roll.abs(), pitch.abs())
            tilt_pen = torch.clamp(tilt - float(tilt_cfg["tolerance_rad"]), min=0.0)
        else:
            tilt_pen = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        return {
            "manipulability_penalty": penalty.to(device=self.device, dtype=torch.float32),
            "base_tilt_penalty": tilt_pen.to(device=self.device, dtype=torch.float32),
        }

    # ---- observation hooks ----------------------------------------------
    def _arm_block_obs(self):
        """17-D arm obs block: joint pos (rel default) 6 + joint vel 6 + DCPC 5 (by joint name)."""
        import torch

        torch_ops = self._torch_ops
        q = self._arm_q()
        default_q = as_tensor(self._robot.data.default_joint_pos).torch[:, self._arm_joint_ids_t].to(torch.float32)
        qd = as_tensor(self._robot.data.joint_vel).torch[:, self._arm_joint_ids_t].to(torch.float32)
        pos = (q - default_q) * self._arm_pos_scale
        vel = qd * self._arm_vel_scale
        pos_cur, _ = torch_ops.forward_kinematics(q)
        jac = torch_ops.geometric_jacobian(q)
        goal_pos = self._dcpc_goal_pos_b(device=pos_cur.device, dtype=pos_cur.dtype)
        dcpc = torch_ops.dcpc_message(goal_pos, pos_cur, jac) * self._dcpc_scale
        return torch.cat([pos, vel, dcpc.to(pos.dtype)], dim=-1)

    def _dcpc_goal_pos_b(self, device, dtype):
        """5-D DCPC goal position: sampled pose goal (ik) or FK of commanded joints (joint_targets)."""
        if self._arm_interface == "joint_targets":
            # INFERRED rule: DCPC goal = forward kinematics of the commanded joint targets.
            goal_pos, _ = self._torch_ops.forward_kinematics(
                self.arm_goal_q.to(device=device, dtype=dtype)
            )
            return goal_pos.to(device=device, dtype=dtype)
        return self.arm_goal_pos_b.to(device=device, dtype=dtype)

    def _proprio_extra(self):
        return self._arm_block_obs()

    def _proprio_noise_extra(self):
        import torch

        return torch.zeros(self._arm_extra_dim, device=self.device)  # 17-D arm block: zero noise (logged decision)

    def _privileged_extra(self):
        """Privileged arm block: 17-D arm proprio/DCPC + 2-D arm-body contact forces."""
        import torch

        arm_block = self._arm_block_obs()
        contact = self._arm_contact_forces().to(device=arm_block.device, dtype=arm_block.dtype)
        return torch.cat([arm_block, contact], dim=-1)

    # ---- arm action hooks -----------------------------------------------
    def _arm_pre_physics_step(self):
        import torch

        torch_ops = self._torch_ops
        robot = self._robot
        root_pos_w = as_tensor(robot.data.root_pos_w).torch.to(torch.float32)
        root_quat_w = as_tensor(robot.data.root_quat_w).torch.to(torch.float32)
        eef_pos_w = as_tensor(robot.data.body_pos_w).torch[:, self._eef_body_idx].to(torch.float32)
        eef_quat_w = as_tensor(robot.data.body_quat_w).torch[:, self._eef_body_idx].to(torch.float32)
        cur_pos_b = torch_ops.quat_rotate_inverse(root_quat_w, eef_pos_w - root_pos_w)
        root_rot = torch_ops.quat_to_matrix(root_quat_w)
        eef_rot = torch_ops.quat_to_matrix(eef_quat_w)
        cur_rot_b = root_rot.transpose(-1, -2) @ eef_rot
        if self._arm_interface == "joint_targets":
            # Joint-space goals from the reachable pose set; JointPositionActionCfg processes
            # the absolute target (scale 1, zero offset, preserve_order).
            targets = self.arm_goal_q.to(device=self.device, dtype=torch.float32)
            self._arm_action.process_actions(targets)
            return
        goal_pos = self.arm_goal_pos_b.to(device=self.device, dtype=torch.float32)
        goal_rot = self.arm_goal_rot_b.to(device=self.device, dtype=torch.float32)
        arm_cmd = torch_ops.relative_pose_action(
            goal_pos,
            goal_rot,
            cur_pos_b,
            cur_rot_b,
            ik_scale=self._arm_ik_scale,
            max_step_m=self._arm_max_step_m,
            max_step_rad=self._arm_max_step_rad,
        )
        self._arm_action.process_actions(arm_cmd)

    def _arm_apply_action(self):
        self._arm_action.apply_actions()

    def _arm_reset(self, env_ids):
        import torch

        if env_ids.numel() == 0:
            return
        try:
            self._arm_action.reset(env_ids)
        except Exception:  # noqa: BLE001 - optional term state reset
            pass
        # Put arm joints back at their default stowed pose on episode reset.
        robot = self._robot
        default_pos = as_tensor(robot.data.default_joint_pos).torch[:, self._arm_joint_ids_t]
        default_pos = default_pos[env_ids].clone().to(torch.float32)
        zeros = torch.zeros_like(default_pos)
        try:
            robot.write_joint_position_to_sim_index(
                position=default_pos, joint_ids=self._arm_joint_ids_t, env_ids=env_ids
            )
            robot.write_joint_velocity_to_sim_index(
                velocity=zeros, joint_ids=self._arm_joint_ids_t, env_ids=env_ids
            )
        except Exception:  # noqa: BLE001 - fall back to deprecated combined writer
            robot.write_joint_state_to_sim(default_pos, zeros, joint_ids=self._arm_joint_ids_t, env_ids=env_ids)


@configclass
class ArmAwareJointTargetsEnvCfg(ArmAwareEnvCfg):
    """Arm-aware v2 variant with arm joint-target interface (JointPositionActionCfg goals)."""

    arm_interface: str = "joint_targets"


@configclass
class ArmAwareEnvCfg_PLAY(ArmAwareEnvCfg):
    """Play/eval variant of the arm-aware JEPLO Lab 3.0 task (arm goal events kept active)."""

    is_play_env: bool = True

    def __post_init__(self):
        super().__post_init__()
        _make_play(self)


@configclass
class ArmAwareJointTargetsEnvCfg_PLAY(ArmAwareJointTargetsEnvCfg):
    """Play/eval variant of the arm-aware joint-targets task."""

    is_play_env: bool = True

    def __post_init__(self):
        super().__post_init__()
        _make_play(self)


__all__ = [
    "ArmAwareEnvCfg",
    "ArmAwareEnvCfg_PLAY",
    "ArmAwareJointTargetsEnvCfg",
    "ArmAwareJointTargetsEnvCfg_PLAY",
    "Go2LocoArmAwareEnv",
]
