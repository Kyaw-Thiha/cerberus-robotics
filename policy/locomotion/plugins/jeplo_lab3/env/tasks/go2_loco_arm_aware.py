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

from pathlib import Path
from typing import Any

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS, TCP_BODY_NAME

from ..layout import ARM_AWARE_V2_LAYOUT, layout_for
from .go2_loco_env import Go2LocoEnv, _to_torch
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
    # v2.1 widened sampler switch (default off keeps the v2 pose-set events/IK controller).
    arm_sampler: bool = False
    arm_sampler_config_path: str = (
        "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2_1.yaml"
    )

    def __post_init__(self):
        from policy.locomotion.tasks.arm_aware_v2 import widened_sampler
        from policy.locomotion.tasks.arm_aware_v2.config import resolve_repo_path

        if widened_sampler.sampler_enabled():
            self.arm_sampler = True
            self.arm_interface = "joint_targets"
        arm_cfg = _arm_aware_v2_config()
        self.arm_config = arm_cfg
        super().__post_init__()
        layout = layout_for(True)
        assert layout is ARM_AWARE_V2_LAYOUT
        assert self.observation_space == layout.observation_space

        if self.arm_sampler:
            sampler_path = widened_sampler.resolve_config_path(self.arm_sampler_config_path)
            if not sampler_path.is_file():
                raise FileNotFoundError(f"v2.1 sampler config not found: {sampler_path}")
            sampler_cfg = widened_sampler.load_config(sampler_path)
            widened_sampler.validate_config(sampler_cfg)
            npz_path = str(resolve_repo_path(sampler_cfg["ik_goals"]["npz_path"]))
            if not Path(npz_path).is_file():
                raise FileNotFoundError(
                    f"reachable pose set npz not found: {npz_path}. Generate it on the GPU box with "
                    "policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py (Box A step in the runbook)."
                )
            for source in sampler_cfg["demo_replay"]["sources"]:
                if bool(source.get("optional", False)):
                    continue
                src_path = Path(str(source["hdf5_path"]))
                if not src_path.is_absolute():
                    src_path = resolve_repo_path(src_path)
                if not src_path.is_file():
                    raise FileNotFoundError(
                        f"v2.1 sampler required demo HDF5 not found: {src_path} "
                        f"(source {source.get('name')!r})"
                    )
            self.arm_sampler_config_path = str(sampler_path)
            return

        # Arm goal resampling events: reset + per-env interval every 3-6 s (same helpers as v2).
        from policy.locomotion.tasks.arm_aware_v2 import env_terms

        rps = arm_cfg["reachable_pose_set"]
        npz_path = str(resolve_repo_path(rps["npz_path"]))
        # Pre-flight: fail on config construction, before simulator/env reset.
        if not Path(npz_path).is_file():
            raise FileNotFoundError(
                f"reachable pose set npz not found: {npz_path}. Generate it on the GPU box with "
                "policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py (Box A step in the runbook)."
            )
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
        self._v21_sampler = None
        self._v21_manifest = None
        self._v21_time_s = 0.0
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

        if bool(getattr(cfg, "arm_sampler", False)):
            if self._arm_interface != "joint_targets":
                raise ValueError("arm_sampler requires arm_interface='joint_targets'")
            from policy.locomotion.tasks.arm_aware_v2 import widened_sampler

            sampler_path = widened_sampler.resolve_config_path(
                getattr(cfg, "arm_sampler_config_path", None)
            )
            sampler_cfg = widened_sampler.load_config(sampler_path)
            self._v21_sampler = widened_sampler.WidenedArmSampler(
                sampler_cfg,
                num_envs=self.num_envs,
                seed=int(sampler_cfg["sampler"]["seed"]),
            )
            self._v21_manifest = self._v21_sampler.manifest()
            print(f"[v21-sampler] enabled config={sampler_path} modes={self._v21_manifest['mixture_weights']}")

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

        return _to_torch(self._robot.data.joint_pos)[:, self._arm_joint_ids_t].to(torch.float32)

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
            root_quat_w = _to_torch(self._robot.data.root_quat_w).to(torch.float32)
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
        default_q = _to_torch(self._robot.data.default_joint_pos)[:, self._arm_joint_ids_t].to(torch.float32)
        qd = _to_torch(self._robot.data.joint_vel)[:, self._arm_joint_ids_t].to(torch.float32)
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
        # Same 0.01 scale as the 19-slot JEPLO contact-force block in the base privileged vector
        # (round-4 SHOULD-FIX 2; the two new columns were zero-initialised in the warm start so the
        # warm-start weights are unchanged).
        contact = (self._arm_contact_forces() * 0.01).to(device=arm_block.device, dtype=arm_block.dtype)
        return torch.cat([arm_block, contact], dim=-1)

    # ---- arm action hooks -----------------------------------------------
    def _apply_v21_base_command(self, base_vel_cmd):
        import torch

        cmd = torch.as_tensor(base_vel_cmd, device=self.device, dtype=torch.float32)
        carry = cmd[:, 0] != 0.0
        if bool(carry.any()):
            self._cmd_lin_vel[carry, 0] = cmd[carry, 0]
            self._cmd_lin_vel[carry, 1] = 0.0
            self._cmd_ang_vel[carry, 0] = 0.0

    def _apply_v21_ee_pushes(self, active, force_base):
        import torch

        n = self.num_envs
        active_t = torch.as_tensor(active, device=self.device, dtype=torch.bool)
        force_base_t = torch.as_tensor(force_base, device=self.device, dtype=torch.float32)
        root_quat = _to_torch(self._robot.data.root_quat_w).to(torch.float32)
        root_rot = self._torch_ops.quat_to_matrix(root_quat)
        world = torch.einsum("nij,nj->ni", root_rot, force_base_t)
        world = torch.where(active_t.unsqueeze(-1), world, torch.zeros_like(world))
        forces = world.reshape(n, 1, 3)
        torques = torch.zeros_like(forces)
        env_ids = torch.arange(n, device=self.device)
        robot = self._robot
        composer = getattr(robot, "permanent_wrench_composer", None)
        if composer is not None and hasattr(composer, "set_forces_and_torques_index"):
            composer.set_forces_and_torques_index(
                forces=forces,
                torques=torques,
                body_ids=[int(self._eef_body_idx)],
                env_ids=env_ids,
                is_global=True,
            )
        else:
            robot.set_external_force_and_torque(
                forces, torques, body_ids=[int(self._eef_body_idx)], env_ids=env_ids, is_global=True
            )
        if hasattr(robot, "write_data_to_sim"):
            robot.write_data_to_sim()

    def _arm_pre_physics_step(self):
        import torch

        torch_ops = self._torch_ops
        robot = self._robot
        if getattr(self, "_v21_sampler", None) is not None:
            self._v21_time_s += float(self.step_dt)
            out = self._v21_sampler.step(self._v21_time_s)
            goal = torch.as_tensor(out["arm_goal_q"], device=self.device, dtype=torch.float32)
            self.arm_goal_q.copy_(goal)
            goal_pos, goal_rot = torch_ops.forward_kinematics(goal)
            self.arm_goal_pos_b.copy_(goal_pos.to(self.arm_goal_pos_b.dtype))
            self.arm_goal_rot_b.copy_(goal_rot.to(self.arm_goal_rot_b.dtype))
            self._apply_v21_base_command(out["base_vel_cmd"])
            self._apply_v21_ee_pushes(out["ee_push_active"], out["ee_push_force_n"])
        root_pos_w = _to_torch(robot.data.root_pos_w).to(torch.float32)
        root_quat_w = _to_torch(robot.data.root_quat_w).to(torch.float32)
        eef_pos_w = _to_torch(robot.data.body_pos_w)[:, self._eef_body_idx].to(torch.float32)
        eef_quat_w = _to_torch(robot.data.body_quat_w)[:, self._eef_body_idx].to(torch.float32)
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
        if env_ids.numel() == 0:
            return
        try:
            self._arm_action.reset(env_ids)
        except Exception:  # noqa: BLE001 - optional term state reset
            pass
        if getattr(self, "_v21_sampler", None) is not None:
            import torch

            ids = env_ids.detach().cpu().numpy().astype("int64")
            default_q = _to_torch(self._robot.data.default_joint_pos)[
                :, self._arm_joint_ids_t
            ].detach().cpu().numpy().astype("float64")
            out = self._v21_sampler.reset(ids, now_s=self._v21_time_s, initial_q=default_q)
            goal = torch.as_tensor(out["arm_goal_q"], device=self.device, dtype=torch.float32)
            self.arm_goal_q[env_ids] = goal
            goal_pos, goal_rot = self._torch_ops.forward_kinematics(goal)
            self.arm_goal_pos_b[env_ids] = goal_pos.to(self.arm_goal_pos_b.dtype)
            self.arm_goal_rot_b[env_ids] = goal_rot.to(self.arm_goal_rot_b.dtype)
            cmd = torch.as_tensor(out["base_vel_cmd"], device=self.device, dtype=torch.float32)
            carry = cmd[:, 0] != 0.0
            if bool(carry.any()):
                target_ids = env_ids[carry]
                self._cmd_lin_vel[target_ids, 0] = cmd[carry, 0]
                self._cmd_lin_vel[target_ids, 1] = 0.0
                self._cmd_ang_vel[target_ids, 0] = 0.0
        # Joint state reset for ALL non-leg joints (arm 1..6 + gripper fingers) happens in the
        # base Go2LocoEnv._reset_non_leg_joints (called from _reset_idx).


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
