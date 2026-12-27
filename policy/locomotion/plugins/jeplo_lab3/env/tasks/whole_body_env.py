# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Derived for the whole-body joint controller task.
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Whole-body (legs + arm) joint controller env on the JEPLO Lab 3.0 port.

Extends ``Go2LocoArmAwareEnv`` by hooks: 18-D joint-offset actions (12 legs + 6 arm), the 77-D
``joint_body_layout`` frame with a 15-D hand block, and ``whole_body_v1.rewards`` per-term logging.
UNTESTED IN SIMULATOR (CPU-only tests run the real methods on a faked simulator).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import torch

from common.cerberus_description.go2_arx5_spec import (
    ARX5_BODY_NAMES,
    TCP_BODY_NAME,
    arm_gravity_compensation_active,
    policy_arm_gravity_compensation,
)
from policy.interfaces.body_command import DEFAULT_ARM_MODE, HAND_POSE_BASE_VEL, arm_mode
from policy.locomotion.jeplo_layout.whole_body_layout import joint_body_layout
from policy.locomotion.tasks.arm_aware_v2.config import (
    load_config as load_arm_aware_config,
)
from policy.locomotion.tasks.arm_aware_v2.config import (
    resolve_repo_path,
)
from policy.locomotion.tasks.whole_body_v1 import (
    base_commands,
    disturbances,
    gravity as arm_gravity,
    hand_targets,
    robot_groups,
    stages,
)
from policy.locomotion.tasks.whole_body_v1 import (
    config as body_config,
)
from policy.locomotion.tasks.whole_body_v1 import (
    observation as body_observation,
)
from policy.locomotion.tasks.whole_body_v1 import (
    rewards as body_rewards,
)
from policy.locomotion.tasks.whole_body_v1.hand_targets import quat_mul, quat_to_matrix

from ..joint_names import (
    ARM_JOINT_NAMES,
    FEET_NAMES,
    POLICY_JOINT_NAMES,
    select_indices_or_zero_pad,
)
from .go2_loco_arm_aware import Go2LocoArmAwareEnv
from .go2_loco_env import Go2LocoEnv, _to_torch
from .go2_loco_rewards import (
    action_smoothness_l2,
    base_height,
    feet_regulation,
    hip_pos_penalty_l1,
    joint_pos_penalty_l1,
    track_ang_vel_z_exp,
    track_lin_vel_xy_exp,
    undesired_contacts,
)
from .whole_body_env_cfg import WholeBodyEnvCfg

_REPO_ROOT = Path(__file__).resolve().parents[6]
_ANALYSIS_DIR = _REPO_ROOT / "policy" / "locomotion" / "analysis" / "arm_lidar_blocking"
_TRUNK_CONTACT_THRESHOLD_N = 1.0
_QUICK_WALK_SPEED_MPS = 0.5
_GROUND_HIT_THRESHOLD_M = 0.15
_LOCAL_SLOPE_RADIUS_M = 0.5


def _normalize_quat(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def _quat_inv(q: torch.Tensor) -> torch.Tensor:
    q = _normalize_quat(q)
    return torch.stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]], dim=-1)


def _quat_from_matrix(rot: torch.Tensor) -> torch.Tensor:
    """xyzw quaternion from rotation matrix(ces) (..., 3, 3)."""
    m = rot
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    w = torch.sqrt(torch.clamp(1.0 + trace, min=1e-12)) * 0.5
    x = (m[..., 2, 1] - m[..., 1, 2]) / (4.0 * w)
    y = (m[..., 0, 2] - m[..., 2, 0]) / (4.0 * w)
    z = (m[..., 1, 0] - m[..., 0, 1]) / (4.0 * w)
    q = torch.stack([x, y, z, w], dim=-1)
    # Near 180 deg rotations have a small w: fall back to the largest diagonal branch.
    small = trace < -0.99
    if bool(small.any()):
        m_s = m[small]
        diag = torch.stack([m_s[..., 0, 0], m_s[..., 1, 1], m_s[..., 2, 2]], dim=-1)
        largest = diag.argmax(dim=-1)
        q_s = torch.zeros(m_s.shape[:-2] + (4,), dtype=m.dtype, device=m.device)
        for axis in range(3):
            sel = largest == axis
            if not bool(sel.any()):
                continue
            sub = m_s[sel]
            i = axis
            j = (axis + 1) % 3
            k = (axis + 2) % 3
            r = torch.sqrt(torch.clamp(1.0 + sub[..., i, i] - sub[..., j, j] - sub[..., k, k], min=1e-12)) * 0.5
            q_s[sel, i] = r
            q_s[sel, j] = (sub[..., j, i] + sub[..., i, j]) / (4.0 * r)
            q_s[sel, k] = (sub[..., k, i] + sub[..., i, k]) / (4.0 * r)
            q_s[sel, 3] = (sub[..., k, j] - sub[..., j, k]) / (4.0 * r)
        q[small] = q_s  # q_s holds only the rows that need the fallback
    return _normalize_quat(q)


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def _quat_angle(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    dot = (q0 * q1).sum(dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot)


class _ZeroDepthGenerator:
    """terrain_sensor=none: no Mid360 sensor, zero depth of the configured shape."""

    def __init__(self, num_envs: int, vertical: int, horizontal: int, device):
        self.num_envs = int(num_envs)
        self.vertical = int(vertical)
        self.horizontal = int(horizontal)
        self.device = device

    def update(self, step_counter: int) -> None:
        return None

    def get_depth_image(self) -> torch.Tensor:
        return torch.zeros((self.num_envs, self.vertical, self.horizontal), device=self.device)

    def set_occlusion_level(self, env_ids, levels) -> None:
        return None

    def reset(self, env_ids) -> None:
        return None


def _load_module_file(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class WholeBodyEnv(Go2LocoArmAwareEnv):
    cfg: WholeBodyEnvCfg
    supports_arm_replay: bool = False

    def __init__(self, cfg: WholeBodyEnvCfg, render_mode: str | None = None, **kwargs):
        layout = joint_body_layout(history_length=int(cfg.num_obs_hist), height_scan_dim=300)
        if layout.observation_space != int(cfg.observation_space):
            raise RuntimeError(
                f"observation_space {cfg.observation_space} != whole-body layout {layout.observation_space}"
            )
        self._whole_body_layout = layout
        self._body_cfg = dict(cfg.body_config or body_config.load_config(cfg.config_name))
        body_config.validate_config(self._body_cfg)
        self._ground_cfg = dict(self._body_cfg.get("ground") or {})
        self._ground_hard_share = float(self._ground_cfg.get("hard_share", 0.0))
        self._flat_terrain_name = str(self._ground_cfg.get("flat_terrain", "parkour_flat"))
        self._stowed_jitter_rad = float(self._ground_cfg.get("stowed_jitter_rad", 0.0))
        self._stage = str(cfg.stage)
        stages.stage_spec(self._body_cfg, self._stage)
        self._disturbances_allowed = False
        self._quick_active = False
        self._quick_saved_stage = self._stage
        self._quick_saved_disturb = False
        super().__init__(cfg, render_mode, **kwargs)
        self._after_init()

    # ------------------------------------------------------------------ setup
    def _refresh_ground_masks(self) -> None:
        names = getattr(self, "_env_terrain_names", None)
        if names is None:
            hard = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            tiles = names[:, -1] if getattr(names, "ndim", 0) > 1 else names
            hard = torch.tensor(
                [str(name) != self._flat_terrain_name for name in tiles],
                dtype=torch.bool,
                device=self.device,
            )
        self.hard_ground_mask = hard
        self.flat_ground_mask = ~hard

    def _setup_rewards(self):
        super()._setup_rewards()
        self._refresh_ground_masks()

    def _command_curriculum_mask(self) -> torch.Tensor:
        if getattr(self, "_quick_active", False) or getattr(self, "_suppress_curriculum_reset", False):
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return self.hard_ground_mask.clone()

    def terrain_level_summary(self) -> dict[str, Any]:
        terrain = getattr(self, "_terrain", None)
        if terrain is None or not hasattr(terrain, "terrain_levels"):
            return {}
        levels = terrain.terrain_levels.to(torch.float32)
        names = getattr(self, "_env_terrain_names", None)
        tiles = (
            [str(v) for v in names[:, -1]]
            if names is not None
            else [self._flat_terrain_name] * self.num_envs
        )
        by_type: dict[str, float] = {}
        for name in sorted(set(tiles)):
            mask = torch.tensor([tile == name for tile in tiles], device=self.device)
            if bool(mask.any()):
                by_type[name] = float(levels[mask].mean())
        hard = self.hard_ground_mask
        return {
            "mean": float(levels.mean()),
            "by_type": by_type,
            "mean_hard": float(levels[hard].mean()) if bool(hard.any()) else 0.0,
            "mean_flat": float(levels[~hard].mean()) if bool((~hard).any()) else 0.0,
        }

    def get_curriculum_state(self) -> dict:
        state: dict[str, Any] = {}
        if getattr(self, "_arm_gravity_ramp_updates", 0) > 0:
            state["arm_gravity_train_steps"] = int(self._arm_gravity_train_steps)
        terrain = getattr(self, "_terrain", None)
        if terrain is None or not hasattr(terrain, "terrain_levels"):
            return state
        names = getattr(self, "_env_terrain_names", None)
        tiles = (
            [str(v) for v in names[:, -1]]
            if names is not None
            else [self._flat_terrain_name] * self.num_envs
        )
        state.update(
            {
                "common_step_counter": int(self.common_step_counter),
                "terrain_levels": terrain.terrain_levels.detach().cpu(),
                "terrain_names": tiles,
            }
        )
        return state

    def load_curriculum_state(self, state: dict) -> None:
        # A checkpoint from before this config's ramp (or from v4) starts the ramp at 0.
        self._arm_gravity_train_steps = arm_gravity.gravity_ramp_steps_from_state(state)
        saved_levels = state.get("terrain_levels")
        if saved_levels is None:
            return
        saved = torch.as_tensor(saved_levels, dtype=torch.long).reshape(-1)
        saved_names = state.get("terrain_names")
        if saved_names is not None and len(saved_names) == saved.numel() and saved.numel() == self.num_envs:
            by_type: dict[str, list[int]] = {}
            for name, level in zip(saved_names, saved.tolist()):
                by_type.setdefault(str(name), []).append(int(level))
            names = getattr(self, "_env_terrain_names", None)
            current_tiles = (
                [str(v) for v in names[:, -1]]
                if names is not None
                else [self._flat_terrain_name] * self.num_envs
            )
            picked = []
            for name in current_tiles:
                pool = by_type.get(name)
                if not pool:
                    picked.append(0)
                    continue
                index = int(torch.randint(0, len(pool), (1,), device=self.device, generator=self._reset_generator).item())
                picked.append(pool[index])
            state = dict(state)
            state["terrain_levels"] = torch.tensor(
                picked, dtype=self._terrain.terrain_levels.dtype, device=self.device
            )
        super().load_curriculum_state(state)

    def _after_init(self):
        layout = getattr(self, "_whole_body_layout", self._layout)
        self._layout = layout
        if not hasattr(self, "_ground_cfg"):
            self._ground_cfg = dict(self._body_cfg.get("ground") or {})
            self._ground_hard_share = float(self._ground_cfg.get("hard_share", 0.0))
            self._flat_terrain_name = str(self._ground_cfg.get("flat_terrain", "parkour_flat"))
            self._stowed_jitter_rad = float(self._ground_cfg.get("stowed_jitter_rad", 0.0))
        requested_mode = getattr(self.cfg, "arm_mode", "") or self._ground_cfg.get("arm_mode", DEFAULT_ARM_MODE)
        self._arm_mode = arm_mode(requested_mode)
        if not hasattr(self, "_suppress_curriculum_reset"):
            self._suppress_curriculum_reset = False
        self._arm_driver = str(
            getattr(self.cfg, "arm_driver", None)
            or self._body_cfg["switches"].get("arm_driver", "policy")
        )
        self._arm_gravity_active = arm_gravity_compensation_active(self._arm_driver)
        # Policy arms opt into the help through the task config switch (v1-v4 leave it off).
        if self._arm_driver == "policy" and policy_arm_gravity_compensation(self._body_cfg):
            self._arm_gravity_active = True
        self._arm_gravity_ramp_updates = int((self._body_cfg.get("arm_gravity") or {}).get("ramp_updates", 0))
        self._arm_gravity_steps_per_update = 0
        self._arm_gravity_train_steps = 0
        self._arm_gravity_scale = 1.0
        self._weight_estimator = None
        self._weight_payload_kg = 0.0
        self._weight_scale = 1.0
        if self._arm_driver == "replay" and not bool(getattr(self, "supports_arm_replay", False)):
            raise NotImplementedError(
                "arm_driver=replay is not implemented in WholeBodyEnv; subclasses that drive the "
                "arm themselves set supports_arm_replay=True"
            )
        self._body_cmd_cfg = self._body_cfg.get("body_commands")
        self._body_cmd_enabled = self._body_cmd_cfg is not None
        self._refresh_ground_masks()
        if layout.frame_slices["arm_extra"] != slice(45, 62) or layout.frame_slices["hand"] != slice(62, 77):
            raise RuntimeError(f"unexpected whole-body frame slices: {layout.frame_slices}")
        if layout.priv_slices["payload_mass"] != slice(84, 85) or layout.priv_slices["mode"] != slice(88, 89):
            raise RuntimeError(f"unexpected whole-body privileged slices: {layout.priv_slices}")
        if layout.observation_space != int(self.cfg.observation_space):
            raise RuntimeError("observation layout mismatch")

        self._leg_action_slice = slice(0, len(POLICY_JOINT_NAMES))
        self._arm_action_slice = slice(len(POLICY_JOINT_NAMES), len(POLICY_JOINT_NAMES) + len(ARM_JOINT_NAMES))
        # Base env sized action buffers from action_space (18); JEPLO 45-D block still uses 12 legs.
        self._num_actions = len(POLICY_JOINT_NAMES)
        self._motor_zero_offset = torch.zeros(self.num_envs, self._num_actions, device=self.device)
        self._actions = self._actions.to(torch.float32)
        self._previous_actions = self._previous_actions.to(torch.float32)
        self._previous_previous_actions = self._previous_previous_actions.to(torch.float32)
        self._frame_dim = layout.frame_dim

        robot = self._robot
        self._robot_groups = robot_groups.RobotGroups(
            leg_joints=POLICY_JOINT_NAMES,
            arm_joints=ARM_JOINT_NAMES,
            hand_body=TCP_BODY_NAME,
            foot_bodies=FEET_NAMES,
            arm_bodies=ARX5_BODY_NAMES,
            runtime_joint_names=tuple(robot.joint_names),
        )
        robot_cfg = self._body_cfg["robot"]
        self._arm_soft_low = torch.tensor(
            [float(robot_cfg["arm_soft_limits"][name][0]) for name in ARM_JOINT_NAMES],
            device=self.device,
            dtype=torch.float32,
        )
        self._arm_soft_high = torch.tensor(
            [float(robot_cfg["arm_soft_limits"][name][1]) for name in ARM_JOINT_NAMES],
            device=self.device,
            dtype=torch.float32,
        )
        self._arm_offset_nominal = robot_groups.arm_offset(
            self._robot_groups, self._body_cfg, device=self.device
        ).to(torch.float32)
        self._action_scale_vec = robot_groups.action_scale(
            self._robot_groups, self._body_cfg, device=self.device
        ).to(torch.float32)
        self._arm_action_scale = float(robot_cfg["arm_action_scale"])
        self._leg_action_scale = float(robot_cfg["leg_action_scale"])
        self._nominal_height = float(self._body_cfg["observation"]["nominal_base_height_m"])
        self._base_height_target = float(self._body_cfg["rewards"]["base_height_target_m"])
        self._step_dt_body = float(self._body_cfg["rewards"]["step_dt"])

        self._episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            for name in body_rewards.reward_weights(self._body_cfg)
        }
        self._reward_weights = body_rewards.reward_weights(self._body_cfg)

        self._payload_term = self._find_payload_term()
        self._payload_mass_fallback = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._hand_force_base = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=self.device)
        self._fall_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_feet_contact = torch.zeros(self.num_envs, len(FEET_NAMES), dtype=torch.bool, device=self.device)

        self._external_cmd = torch.zeros(self.num_envs, HAND_POSE_BASE_VEL.dim, device=self.device)
        self._external_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._arm_override_q = torch.zeros(self.num_envs, len(ARM_JOINT_NAMES), device=self.device)
        self._arm_override_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._arm_lock_owned = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._target_pos_h = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_quat_h = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device).repeat(self.num_envs, 1)
        self._arm_reset_q = self._arm_offset_nominal.unsqueeze(0).repeat(self.num_envs, 1)
        self._arm_reset_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._arm_reset_quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device).repeat(self.num_envs, 1)
        if self._body_cmd_enabled:
            bc = self._body_cmd_cfg
            self._body_cmd_generator = self._make_generator(45)
            self._body_cmd_resample = (float(bc["resample_interval_s"][0]), float(bc["resample_interval_s"][1]))
            self._body_cmd_move_duration = float(bc["move_duration_s"])
            self._body_cmd_current = torch.zeros(self.num_envs, 3, device=self.device)
            self._body_cmd_start = torch.zeros(self.num_envs, 3, device=self.device)
            self._body_cmd_goal = torch.zeros(self.num_envs, 3, device=self.device)
            self._body_cmd_elapsed = torch.zeros(self.num_envs, device=self.device)
            self._body_cmd_timer = torch.zeros(self.num_envs, device=self.device)
            self._body_cmd_wait = torch.full(
                (self.num_envs,), self._body_cmd_resample[0], device=self.device
            )
            self._body_cmd_initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._body_cmd_held = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.body_roll_cmd = self._body_cmd_current[:, 0]
            self.body_pitch_cmd = self._body_cmd_current[:, 1]
            self.body_height_cmd = self._body_cmd_current[:, 2]
        self.quick_test_groups = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self._quick_saved_stage = self._stage
        self._quick_saved_disturb = self._disturbances_allowed

        cs_names = list(self._contact_sensor.body_names or [])
        arm_map = select_indices_or_zero_pad(cs_names, ARX5_BODY_NAMES)
        self._arm_reward_contact_valid = torch.tensor(
            [i for i, src in enumerate(arm_map) if src >= 0], device=self.device, dtype=torch.long
        )
        self._arm_reward_contact_src = torch.tensor(
            [src for src in arm_map if src >= 0], device=self.device, dtype=torch.long
        )

        leg_gains_cfg = robot_cfg["leg_gains"]
        self._leg_gain_stiffness = float(leg_gains_cfg["stiffness"])
        self._leg_gain_damping = float(leg_gains_cfg["damping"])
        self._leg_gain_relative_range = float(leg_gains_cfg["relative_range"])

        self._hard_target_pos_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._hard_target_quat_b = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device).repeat(
            self.num_envs, 1
        )
        self._reset_generator = torch.Generator(device=self.device)
        self._reset_generator.manual_seed(1234)
        self._default_arm_q = (
            _to_torch(robot.data.default_joint_pos)[0, self._arm_joint_ids_t].to(torch.float32).clone()
        )
        arm_aware_cfg = load_arm_aware_config()
        self._poses_q = self._build_reachable_poses(arm_aware_cfg)
        self._trunk_geometry_data = self._build_trunk_geometry(arm_aware_cfg)
        if self._arm_driver == "random":
            self._arm_random_generator = self._make_generator(46)
            self._arm_random_resample = (
                float(self._body_cfg["targets"]["resample_interval_s"][0]),
                float(self._body_cfg["targets"]["resample_interval_s"][1]),
            )
            self._arm_random_move_duration = float(self._body_cfg["targets"]["move_duration_s"])
            self._arm_random_current = self._arm_reset_q.clone()
            self._arm_random_start = self._arm_reset_q.clone()
            self._arm_random_goal = self._arm_reset_q.clone()
            self._arm_random_elapsed = torch.zeros(self.num_envs, device=self.device)
            self._arm_random_timer = torch.zeros(self.num_envs, device=self.device)
            self._arm_random_wait = torch.full(
                (self.num_envs,), self._arm_random_resample[0], device=self.device
            )
            self._arm_random_initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._arm_random_hold = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._hand_target_sampler = hand_targets.HandTargetSampler(
            self._body_cfg,
            self._poses_q,
            self._fk_pose,
            self.num_envs,
            self.device,
            generator=self._make_generator(42),
            default_arm_q=self._default_arm_q,
        )
        self._cmd_sampler = base_commands.BaseCommandSampler(
            self._body_cfg, self.num_envs, self.device, generator=self._make_generator(43)
        )
        self._disturbance_sampler = disturbances.DisturbanceSampler(
            self._body_cfg, self.num_envs, self.device, generator=self._make_generator(44)
        )

        if self.cfg.terrain_sensor == "none":
            v, h = self._depth_buffer.shape[2], self._depth_buffer.shape[3]
            self._spherical_depth_gen = _ZeroDepthGenerator(self.num_envs, v, h, self.device)
            self._mid360 = None

    def _make_generator(self, seed: int) -> torch.Generator:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        return gen

    def _find_payload_term(self):
        manager = getattr(self, "event_manager", None)
        if manager is None:
            return None
        try:
            term_cfg = manager.get_term_cfg("randomize_payload_mass")
        except (ValueError, KeyError):
            return None
        func = getattr(term_cfg, "func", None)
        if func is None or not hasattr(func, "payload_mass"):
            return None
        return func

    def _build_reachable_poses(self, arm_aware_cfg: dict) -> torch.Tensor:
        import numpy as np

        npz_path = resolve_repo_path(arm_aware_cfg["reachable_pose_set"]["npz_path"])
        if not npz_path.is_file():
            raise FileNotFoundError(
                f"reachable pose set npz not found: {npz_path}. Generate it on the GPU box with "
                "policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py."
            )
        with np.load(npz_path) as loaded:
            if "poses" not in loaded:
                raise ValueError(f"{npz_path}: missing 'poses' array")
            poses = torch.as_tensor(loaded["poses"], device=self.device, dtype=torch.float32)
        if poses.ndim != 2 or poses.shape[1] != len(ARM_JOINT_NAMES):
            raise ValueError(
                f"{npz_path}: poses must have shape (M, {len(ARM_JOINT_NAMES)}), got {tuple(poses.shape)}"
            )
        if poses.shape[0] == 0:
            raise ValueError(f"{npz_path}: reachable pose set is empty")
        if not bool(torch.isfinite(poses).all()):
            raise ValueError(f"{npz_path}: poses contain non-finite values")
        return poses

    def _fk_pose(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """TCP pose in the heading/upright base frame: position (...,3) and xyzw quat (...,4)."""
        q = torch.as_tensor(q, device=self.device, dtype=torch.float32)
        pos, rot = self._torch_ops.forward_kinematics(q)
        return pos, _quat_from_matrix(rot)

    def _apply_arm_occlusion_mask(self, depth_image: torch.Tensor) -> torch.Tensor:
        if self.cfg.terrain_sensor == "none":
            return depth_image
        return super()._apply_arm_occlusion_mask(depth_image)

    # ------------------------------------------------------------------ frame / pose helpers
    def _measured_base_height(self) -> torch.Tensor:
        root_pos_w = _to_torch(self._robot.data.root_pos_w).to(torch.float32)
        ray_hits_w = _to_torch(self._height_scanner_small.data.ray_hits_w).to(torch.float32)
        return base_height(root_pos_w, ray_hits_w, self._base_height_target)

    def _heading_frame(self):
        root_pos_w = _to_torch(self._robot.data.root_pos_w).to(torch.float32)
        root_quat_w = _to_torch(self._robot.data.root_quat_w).to(torch.float32)
        roll, pitch, yaw = self._torch_ops.euler_xyz_from_quat_xyzw(root_quat_w)
        zeros = torch.zeros_like(yaw)
        yaw_q = torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)
        rot_yaw = quat_to_matrix(yaw_q)
        measured = self._measured_base_height()
        origin = torch.cat(
            [root_pos_w[:, :2], (root_pos_w[:, 2] - measured + self._nominal_height).unsqueeze(-1)], dim=-1
        )
        return root_pos_w, root_quat_w, yaw_q, rot_yaw, origin

    def _hand_and_target_frames(self) -> dict[str, torch.Tensor]:
        root_pos_w, root_quat_w, yaw_q, rot_yaw, origin = self._heading_frame()
        hand_w = _to_torch(self._robot.data.body_pos_w)[:, self._eef_body_idx].to(torch.float32)
        hand_qw = _normalize_quat(_to_torch(self._robot.data.body_quat_w)[:, self._eef_body_idx].to(torch.float32))
        hard = self.hard_ground_mask
        hard_col = hard.unsqueeze(-1)

        flat_target_w = origin + (rot_yaw @ self._target_pos_h.unsqueeze(-1)).squeeze(-1)
        flat_target_qw = _normalize_quat(quat_mul(yaw_q, self._target_quat_h))
        rot_root = quat_to_matrix(root_quat_w)
        hard_target_w = root_pos_w + (rot_root @ self._hard_target_pos_b.unsqueeze(-1)).squeeze(-1)
        hard_target_qw = _normalize_quat(quat_mul(root_quat_w, self._hard_target_quat_b))
        target_w = torch.where(hard_col, hard_target_w, flat_target_w)
        target_qw = torch.where(hard_col, hard_target_qw, flat_target_qw)

        rot_yaw_t = rot_yaw.transpose(-1, -2)
        hand_h = (rot_yaw_t @ (hand_w - origin).unsqueeze(-1)).squeeze(-1)
        hand_qh = _normalize_quat(quat_mul(_quat_inv(yaw_q), hand_qw))
        flat_target_h = self._target_pos_h
        hard_target_h = (rot_yaw_t @ (hard_target_w - origin).unsqueeze(-1)).squeeze(-1)
        target_h = torch.where(hard_col, hard_target_h, flat_target_h)
        flat_target_qh = _normalize_quat(self._target_quat_h)
        hard_target_qh = _normalize_quat(quat_mul(_quat_inv(yaw_q), hard_target_qw))
        target_qh = torch.where(hard_col, hard_target_qh, flat_target_qh)

        hand_b = self._torch_ops.quat_rotate_inverse(root_quat_w, hand_w - root_pos_w)
        base_inv = _quat_inv(root_quat_w)
        flat_target_b = self._torch_ops.quat_rotate_inverse(root_quat_w, flat_target_w - root_pos_w)
        flat_target_qb = _normalize_quat(quat_mul(base_inv, flat_target_qw))
        target_b = torch.where(hard_col, self._hard_target_pos_b, flat_target_b)
        target_qb = torch.where(hard_col, self._hard_target_quat_b, flat_target_qb)
        hand_qb = _normalize_quat(quat_mul(base_inv, hand_qw))
        return {
            "hand_pos_w": hand_w,
            "hand_quat_w": hand_qw,
            "target_pos_w": target_w,
            "target_quat_w": target_qw,
            "hand_pos_h": hand_h,
            "hand_quat_h": hand_qh,
            "target_pos_h": target_h,
            "target_quat_h": target_qh,
            "hand_pos_b": hand_b,
            "hand_quat_b": hand_qb,
            "target_pos_b": target_b,
            "target_quat_b": target_qb,
        }

    def _local_ground_roll(self) -> torch.Tensor:
        """Left-right local ground slope angle (roll that aligns the body with the height scan plane)."""
        zeros = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        if not bool(self.hard_ground_mask.any()):
            return zeros
        scanner = getattr(self, "_height_scanner", None)
        if scanner is None:
            return zeros
        hits = _to_torch(scanner.data.ray_hits_w).to(device=self.device, dtype=torch.float32)
        root_pos_w, _, _, rot_yaw, _ = self._heading_frame()
        rel = hits[..., :2] - root_pos_w[:, None, :2]
        rot_xy = rot_yaw[:, :2, :2]
        xy = torch.einsum("nij,nkj->nki", rot_xy.transpose(-1, -2), rel)
        valid = torch.isfinite(hits).all(dim=-1) & (
            torch.linalg.norm(xy, dim=-1) <= _LOCAL_SLOPE_RADIUS_M
        )
        w = valid.to(torch.float32)
        x = torch.where(valid, xy[..., 0], torch.zeros_like(w))
        y = torch.where(valid, xy[..., 1], torch.zeros_like(w))
        z = torch.where(valid, hits[..., 2], torch.zeros_like(w))
        sxx = (w * x * x).sum(dim=1)
        sxy = (w * x * y).sum(dim=1)
        sx = (w * x).sum(dim=1)
        syy = (w * y * y).sum(dim=1)
        sy = (w * y).sum(dim=1)
        s1 = w.sum(dim=1)
        bx = (w * x * z).sum(dim=1)
        by = (w * y * z).sum(dim=1)
        bz = (w * z).sum(dim=1)
        matrix = torch.stack(
            [
                torch.stack([sxx, sxy, sx], dim=-1),
                torch.stack([sxy, syy, sy], dim=-1),
                torch.stack([sx, sy, s1], dim=-1),
            ],
            dim=-2,
        )
        matrix = matrix + torch.eye(3, device=matrix.device, dtype=matrix.dtype).unsqueeze(0) * 1e-6
        rhs = torch.stack([bx, by, bz], dim=-1)
        solution = torch.linalg.solve(matrix, rhs.unsqueeze(-1)).squeeze(-1)
        enough = (valid.sum(dim=1) >= 3) & self.hard_ground_mask
        slope_y = torch.where(enough, solution[:, 1], torch.zeros_like(zeros))
        return torch.atan(slope_y)

    def _arm_block_obs(self, frames=None) -> torch.Tensor:
        arch = self._arm_q()
        default_q = _to_torch(self._robot.data.default_joint_pos)[:, self._arm_joint_ids_t].to(torch.float32)
        qd = _to_torch(self._robot.data.joint_vel)[:, self._arm_joint_ids_t].to(torch.float32)
        pos = (arch - default_q) * self._arm_pos_scale
        vel = qd * self._arm_vel_scale
        pos_cur, _ = self._torch_ops.forward_kinematics(arch)
        jac = self._torch_ops.geometric_jacobian(arch)
        goal_pos = self._dcpc_goal_pos_b(
            device=pos_cur.device, dtype=pos_cur.dtype, frames=frames
        )
        dcpc = self._torch_ops.dcpc_message(goal_pos, pos_cur, jac) * self._dcpc_scale
        return torch.cat([pos, vel, dcpc.to(pos.dtype)], dim=-1)

    def _dcpc_goal_pos_b(self, device, dtype, frames=None):
        if frames is None:
            frames = self._hand_and_target_frames()
        goal = frames["target_pos_b"].to(device=device, dtype=dtype)
        if bool(self._arm_override_mask.any()):
            q = self._arm_override_q.to(device=device, dtype=dtype).clamp(
                min=self._arm_soft_low.to(device=device, dtype=dtype),
                max=self._arm_soft_high.to(device=device, dtype=dtype),
            )
            override_pos, _ = self._fk_pose(q)
            mask = self._arm_override_mask.to(device=device).unsqueeze(-1)
            goal = torch.where(mask, override_pos.to(dtype), goal)
        return goal

    def _hand_block_obs(self, frames=None) -> torch.Tensor:
        if frames is None:
            frames = self._hand_and_target_frames()
        block = body_observation.hand_block(
            frames["hand_pos_b"],
            frames["hand_quat_b"],
            frames["target_pos_b"],
            frames["target_quat_b"],
            self._actions[:, self._arm_action_slice],
            goal_seen=bool(self.cfg.hand_goal_seen),
            action_scale=0.1,
        )
        if not bool(self.cfg.hand_goal_seen) and self._body_cmd_enabled:
            block = torch.zeros_like(block)
            # Visible body commands are flat-only; hard robots see neutral columns.
            flat = ~self.hard_ground_mask
            zeros = torch.zeros_like(self.body_roll_cmd)
            block[:, 0] = torch.where(flat, self.body_roll_cmd, zeros)
            block[:, 1] = torch.where(flat, self.body_pitch_cmd, zeros)
            block[:, 2] = torch.where(flat, self.body_height_cmd - self._nominal_height, zeros)
        return block

    # ------------------------------------------------------------------ observation hooks
    def _get_observations(self, pure: bool = False) -> dict:
        # Arm/hand blocks are identical for the proprio and privileged vectors of one call.
        self._extra_cache = None
        try:
            return super()._get_observations(pure=pure)
        finally:
            self._extra_cache = None

    def _proprio_extra(self):
        frames = self._hand_and_target_frames()
        arm_block = self._arm_block_obs(frames)
        hand_block = self._hand_block_obs(frames)
        extra = torch.cat([arm_block, hand_block], dim=-1)
        if extra.shape[1] != self._layout.frame_dim - 45:
            raise RuntimeError(f"proprio extra width {extra.shape[1]} != {self._layout.frame_dim - 45}")
        self._extra_cache = (arm_block, hand_block)
        return extra

    def _proprio_noise_extra(self):
        return torch.zeros(self._layout.frame_dim - 45, device=self.device)

    def _privileged_extra(self):
        cache = getattr(self, "_extra_cache", None)
        if cache is None:
            frames = self._hand_and_target_frames()
            arm_block = self._arm_block_obs(frames)
            hand = self._hand_block_obs(frames)
            self._extra_cache = (arm_block, hand)
        else:
            arm_block, hand = cache
        contact = (self._arm_contact_forces() * 0.01).to(device=arm_block.device, dtype=arm_block.dtype)
        hand = hand.to(device=arm_block.device, dtype=arm_block.dtype)
        payload = self.payload_mass().to(device=arm_block.device, dtype=arm_block.dtype).unsqueeze(-1)
        hand_force = (
            self._hand_force_base.to(device=arm_block.device, dtype=arm_block.dtype) / 30.0
        )
        mode = self._standing_mask().to(device=arm_block.device, dtype=arm_block.dtype).unsqueeze(-1)
        return torch.cat([arm_block, contact, hand, payload, hand_force, mode], dim=-1)

    def _proprio_frame(self) -> torch.Tensor:
        robot = self._robot
        joint_pos = _to_torch(robot.data.joint_pos)[:, self._leg_joint_ids_t]
        default_joint_pos = _to_torch(robot.data.default_joint_pos)[:, self._leg_joint_ids_t]
        joint_vel = _to_torch(robot.data.joint_vel)[:, self._leg_joint_ids_t]
        frame = torch.cat(
            [
                _to_torch(robot.data.root_com_ang_vel_b) * 0.25,
                _to_torch(robot.data.projected_gravity_b),
                self._cmd_lin_vel * 2.0,
                self._cmd_ang_vel * 0.25,
                joint_pos - default_joint_pos,
                joint_vel * 0.05,
                self._actions[:, self._leg_action_slice] * 0.1,
            ],
            dim=-1,
        )
        extra = self._proprio_extra()
        frame = torch.cat([frame, extra.to(device=frame.device, dtype=frame.dtype)], dim=-1)
        if frame.shape[1] != self._layout.frame_dim:
            raise RuntimeError(f"proprio frame width {frame.shape[1]} != {self._layout.frame_dim}")
        return frame

    def _extra_reward_weights(self) -> dict:
        return {}

    def _extra_reward_rates(self) -> dict:
        return {}

    def _update_reward_weights(self) -> None:
        # JEPLO leg weights stay at their final schedule values from the task config.
        return None

    # ------------------------------------------------------------------ actions / physics hooks
    def arm_gravity_scale(self) -> float:
        """Gravity-help scale: ramped by training updates, always 1 outside training."""
        return arm_gravity.gravity_ramp_scale_from_steps(
            getattr(self, "_arm_gravity_train_steps", 0),
            int(getattr(self, "_arm_gravity_steps_per_update", 0)),
            int(getattr(self, "_arm_gravity_ramp_updates", 0)),
        )

    def configure_arm_gravity_training(self, steps_per_update: int) -> None:
        """Enable the training-update ramp clock (training runner only; play envs leave it off)."""
        if int(steps_per_update) <= 0:
            raise ValueError(f"steps_per_update must be positive, got {steps_per_update}")
        self._arm_gravity_steps_per_update = int(steps_per_update)

    def _pre_physics_step(self, actions: torch.Tensor):
        super()._pre_physics_step(actions)
        if self._weight_estimator is not None:
            self._weight_payload_kg, self._weight_scale = self._weight_estimator.update(
                self._robot, self._arm_joint_ids_t, float(self.step_dt)
            )
        if self._arm_gravity_ramp_updates > 0:
            self._arm_gravity_scale = self.arm_gravity_scale()
            if self._arm_gravity_steps_per_update > 0 and not self._quick_active:
                self._arm_gravity_train_steps += 1

    def _reset_speed(self, masks: torch.Tensor | None = None):
        ids = self._env_ids_from_mask(masks)
        if ids.numel() == 0:
            return
        hard_sel = self.hard_ground_mask[ids]
        hard_ids = ids[hard_sel]
        if hard_ids.numel() > 0:
            hard_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            hard_mask[hard_ids] = True
            Go2LocoEnv._reset_speed(self, hard_mask)
        flat_ids = ids[~hard_sel]
        if flat_ids.numel() == 0:
            return
        self._cmd_sampler.sample(flat_ids, self._stage)
        lin, yaw = self._cmd_sampler.current()
        self._cmd_lin_vel[flat_ids] = lin[flat_ids]
        self._cmd_ang_vel[flat_ids] = yaw[flat_ids]
        self._cmd_in_place_rotation[flat_ids] = False
        self._cmd_in_place_ang_vel[flat_ids] = 0.0
        self._cmd_speed[flat_ids] = 0.0

    def _write_leg_gains(self, env_ids, kp, kd) -> None:
        """Base-reset hook: write the one configured gain setting instead of the curriculum ramp."""
        self._apply_leg_gains(self._env_ids(env_ids))

    def set_leg_gains(
        self,
        stiffness: float,
        damping: float,
        relative_range: float,
        env_ids=None,
    ) -> None:
        """Set configured leg-gain centres/range for future resets and write them to ``env_ids`` now."""
        stiffness = float(stiffness)
        damping = float(damping)
        relative_range = float(relative_range)
        if stiffness <= 0.0 or damping <= 0.0:
            raise ValueError("stiffness and damping must be positive")
        if not 0.0 <= relative_range < 1.0:
            raise ValueError(f"relative_range must be in [0, 1), got {relative_range}")
        self._leg_gain_stiffness = stiffness
        self._leg_gain_damping = damping
        self._leg_gain_relative_range = relative_range
        self._apply_leg_gains(self._env_ids(env_ids))

    def _apply_leg_gains(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        n = ids.numel()
        n_leg = len(self._leg_joint_ids)
        relative = float(self._leg_gain_relative_range)
        if relative > 0.0:
            rand_kp = torch.rand(n, n_leg, device=self.device, generator=self._reset_generator)
            rand_kd = torch.rand(n, n_leg, device=self.device, generator=self._reset_generator)
            kp = (1.0 - relative + 2.0 * relative * rand_kp) * float(self._leg_gain_stiffness)
            kd = (1.0 - relative + 2.0 * relative * rand_kd) * float(self._leg_gain_damping)
        else:
            kp = torch.full((n, n_leg), float(self._leg_gain_stiffness), device=self.device)
            kd = torch.full((n, n_leg), float(self._leg_gain_damping), device=self.device)
        actuator = self._robot.actuators["base_legs"]
        stiffness = actuator.stiffness
        damping = actuator.damping
        stiffness[ids, :] = kp.to(device=stiffness.device, dtype=stiffness.dtype)
        damping[ids, :] = kd.to(device=damping.device, dtype=damping.dtype)

    def leg_gains(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current leg stiffness/damping tensors (N, 12) from the explicit leg actuator."""
        actuator = self._robot.actuators["base_legs"]
        stiffness = _to_torch(actuator.stiffness)
        damping = _to_torch(actuator.damping)
        return stiffness.clone(), damping.clone()

    def _apply_action(self):
        default_leg = _to_torch(self._robot.data.default_joint_pos)[:, self._leg_joint_ids_t]
        joint_pos_target = (
            self._actions[:, self._leg_action_slice] * self._leg_action_scale
            + default_leg
            + self._motor_zero_offset
        )
        joint_pos_target = joint_pos_target.clamp(*self.cfg.action_target_clip)
        if hasattr(self._robot, "set_joint_position_target_index"):
            self._robot.set_joint_position_target_index(
                target=joint_pos_target, joint_ids=self._leg_joint_ids_t
            )
        else:
            self._robot.set_joint_position_target(joint_pos_target, joint_ids=self._leg_joint_ids)
        self._arm_apply_action()
        if self._arm_gravity_active:
            arm_gravity.apply_arm_gravity_compensation(
                self._robot,
                self._arm_joint_ids_t,
                payload_kg=self._weight_payload_kg,
                scale=self._arm_gravity_scale * self._weight_scale,
            )

    def _body_command_values(self, ids: torch.Tensor) -> torch.Tensor:
        cfg = self._body_cmd_cfg
        n = ids.numel()
        gen = self._body_cmd_generator
        cols = []
        for lo, hi in (cfg["roll_rad"], cfg["pitch_rad"], cfg["height_m"]):
            cols.append(
                float(lo)
                + (float(hi) - float(lo))
                * torch.rand(n, device=self.device, generator=gen, dtype=torch.float32)
            )
        return torch.stack(cols, dim=-1)

    def _reset_body_commands(self, ids: torch.Tensor) -> None:
        if not self._body_cmd_enabled or ids.numel() == 0:
            return
        # Externally held body commands (IK-driven bodies) survive env resets.
        held = self._body_cmd_held[ids]
        if bool(held.any()):
            ids = ids[~held]
            if ids.numel() == 0:
                return
        n = ids.numel()
        values = self._body_command_values(ids)
        self._body_cmd_current[ids] = values
        self._body_cmd_start[ids] = values
        self._body_cmd_goal[ids] = values
        self._body_cmd_elapsed[ids] = self._body_cmd_move_duration
        self._body_cmd_timer[ids] = 0.0
        lo, hi = self._body_cmd_resample
        self._body_cmd_wait[ids] = lo + (hi - lo) * torch.rand(
            n, device=self.device, generator=self._body_cmd_generator, dtype=torch.float32
        )
        self._body_cmd_initialized[ids] = True

    def _body_command_step(self, dt: float) -> None:
        if not self._body_cmd_enabled or float(dt) <= 0.0:
            return
        dt_f = float(dt)
        active = self._body_cmd_initialized & ~self._body_cmd_held
        self._body_cmd_elapsed[active] += dt_f
        alpha = (self._body_cmd_elapsed / self._body_cmd_move_duration).clamp(0.0, 1.0)
        moving = self._body_cmd_start + alpha.unsqueeze(-1) * (
            self._body_cmd_goal - self._body_cmd_start
        )
        done = self._body_cmd_elapsed >= self._body_cmd_move_duration
        moving = torch.where(done.unsqueeze(-1), self._body_cmd_goal, moving)
        self._body_cmd_current[active] = moving[active]
        self._body_cmd_timer[active] += dt_f
        due = active & (self._body_cmd_timer >= self._body_cmd_wait)
        if bool(due.any()):
            due_ids = torch.nonzero(due, as_tuple=False).squeeze(-1)
            values = self._body_command_values(due_ids)
            self._body_cmd_start[due_ids] = self._body_cmd_current[due_ids]
            self._body_cmd_goal[due_ids] = values
            self._body_cmd_elapsed[due_ids] = 0.0
            self._body_cmd_timer[due_ids] -= self._body_cmd_wait[due_ids]
            lo, hi = self._body_cmd_resample
            self._body_cmd_wait[due_ids] = lo + (hi - lo) * torch.rand(
                due_ids.numel(), device=self.device, generator=self._body_cmd_generator, dtype=torch.float32
            )

    def _arm_random_sample(self, count: int) -> torch.Tensor:
        index = torch.randint(
            0,
            self._poses_q.shape[0],
            (count,),
            device=self.device,
            generator=self._arm_random_generator,
        )
        return self._poses_q[index].clamp(min=self._arm_soft_low, max=self._arm_soft_high)

    def _arm_random_step(self, dt: float) -> torch.Tensor:
        dt_f = float(dt)
        if dt_f > 0.0:
            active = self._arm_random_initialized
            self._arm_random_elapsed[active] += dt_f
            alpha = (self._arm_random_elapsed / self._arm_random_move_duration).clamp(0.0, 1.0)
            moving = self._arm_random_start + alpha.unsqueeze(-1) * (
                self._arm_random_goal - self._arm_random_start
            )
            done = self._arm_random_elapsed >= self._arm_random_move_duration
            moving = torch.where(done.unsqueeze(-1), self._arm_random_goal, moving)
            self._arm_random_current[active] = moving[active]
            self._arm_random_timer[active] += dt_f
            due = active & (~self._arm_random_hold) & (self._arm_random_timer >= self._arm_random_wait)
            if bool(due.any()):
                due_ids = torch.nonzero(due, as_tuple=False).squeeze(-1)
                self._arm_random_start[due_ids] = self._arm_random_current[due_ids]
                self._arm_random_goal[due_ids] = self._arm_random_sample(due_ids.numel())
                self._arm_random_elapsed[due_ids] = 0.0
                self._arm_random_timer[due_ids] -= self._arm_random_wait[due_ids]
                lo, hi = self._arm_random_resample
                self._arm_random_wait[due_ids] = lo + (hi - lo) * torch.rand(
                    due_ids.numel(), device=self.device, generator=self._arm_random_generator, dtype=torch.float32
                )
        return self._arm_random_current.clone()

    def _arm_pre_physics_step(self):
        dt = float(self.step_dt)
        self._body_command_step(dt)
        allowed = bool(self._disturbances_allowed) and not self._quick_active
        hand_force = self._disturbance_sampler.step(dt, allowed=allowed)
        self._hand_force_base = hand_force.to(device=self.device, dtype=torch.float32)
        self._apply_v21_ee_pushes(
            (torch.linalg.norm(self._hand_force_base, dim=-1) > 0.0), self._hand_force_base
        )

        flat = self.flat_ground_mask
        hard = self.hard_ground_mask
        lin_vel, yaw_rate = self._cmd_sampler.step(dt)
        cmd_lin = self._cmd_lin_vel.to(device=self.device, dtype=torch.float32).clone()
        cmd_yaw = self._cmd_ang_vel.to(device=self.device, dtype=torch.float32).clone()
        cmd_lin[flat] = lin_vel[flat]
        cmd_yaw[flat] = yaw_rate[flat]
        ext = self._external_mask
        if bool(ext.any()):
            cmd_lin[ext] = self._external_cmd[ext, 7:9]
            cmd_yaw[ext, 0] = self._external_cmd[ext, 9]
        quick = self.quick_test_groups
        if self._quick_active and bool((quick >= 0).any()):
            stand_groups = (quick == 0) | (quick == 1)
            cmd_lin[stand_groups] = 0.0
            cmd_yaw[stand_groups] = 0.0
            walk = quick == 2
            cmd_lin[walk, 0] = _QUICK_WALK_SPEED_MPS
            cmd_lin[walk, 1] = 0.0
            cmd_yaw[walk] = 0.0
        self._cmd_lin_vel.copy_(cmd_lin)
        self._cmd_ang_vel.copy_(cmd_yaw)

        pos_h, quat_h = self._hand_target_sampler.step(dt)
        pos_h = pos_h.to(device=self.device, dtype=torch.float32).clone()
        quat_h = _normalize_quat(quat_h.to(device=self.device, dtype=torch.float32).clone())
        if bool((ext & hard).any()):
            he = ext & hard
            self._hard_target_pos_b[he] = self._external_cmd[he, 0:3]
            self._hard_target_quat_b[he] = _normalize_quat(self._external_cmd[he, 3:7])
        flat_ext = ext & flat & ~((quick >= 0) & self._quick_active)
        if bool(flat_ext.any()):
            pos_h[flat_ext] = self._external_cmd[flat_ext, 0:3]
            quat_h[flat_ext] = self._external_cmd[flat_ext, 3:7]
        if bool(flat.any()):
            self._target_pos_h[flat] = pos_h[flat]
            self._target_quat_h[flat] = quat_h[flat]
        if bool(hard.any()):
            frames = self._hand_and_target_frames()
            self._target_pos_h[hard] = frames["target_pos_h"][hard]
            self._target_quat_h[hard] = frames["target_quat_h"][hard]

        arm_target = (
            self._arm_offset_nominal.unsqueeze(0)
            + self._arm_action_scale * self._actions[:, self._arm_action_slice]
        )
        arm_target = arm_target.clamp(min=self._arm_soft_low, max=self._arm_soft_high)
        if self._arm_driver == "random":
            arm_target = self._arm_random_step(dt).clamp(min=self._arm_soft_low, max=self._arm_soft_high)
        override = self._arm_override_mask
        if bool(override.any()):
            override_q = self._arm_override_q.clamp(min=self._arm_soft_low, max=self._arm_soft_high)
            arm_target = torch.where(override.unsqueeze(-1), override_q, arm_target)
            effective_arm_action = (
                arm_target - self._arm_offset_nominal.unsqueeze(0)
            ) / self._arm_action_scale
            self._actions[override, self._arm_action_slice] = effective_arm_action[override]
        self._arm_action.process_actions(arm_target)

    # ------------------------------------------------------------------ rewards / dones
    def _arm_trunk_overlap_fn(self, arm_joint_pos: torch.Tensor) -> torch.Tensor:
        trunk_geometry = self._trunk_geometry_data
        if trunk_geometry is None or not trunk_geometry[-1]:
            return torch.zeros(arm_joint_pos.shape[0], dtype=torch.bool, device=arm_joint_pos.device)
        (
            torch_mask,
            kin,
            capsules,
            box_min,
            box_max,
            gripper_m,
            excluded_links,
            clearance_m,
            _enabled,
        ) = trunk_geometry
        q = arm_joint_pos.to(torch.float64)
        n = q.shape[0]
        gripper = {
            name: torch.full((n,), value, dtype=torch.float64, device=q.device)
            for name, value in gripper_m.items()
        }
        transforms = torch_mask._link_transforms_torch(q, kin, gripper, torch)
        hits = torch.zeros(n, dtype=torch.bool, device=q.device)
        alphas = torch.linspace(0.0, 1.0, 5, dtype=torch.float64, device=q.device)
        for cap in capsules:
            link = str(cap["link"])
            if link in excluded_links:
                continue
            transform = transforms[link]
            rot = transform[:, :3, :3]
            pos = transform[:, :3, 3]
            p0 = torch.tensor(cap["p0"], dtype=torch.float64, device=q.device)
            p1 = torch.tensor(cap["p1"], dtype=torch.float64, device=q.device)
            starts = pos + torch.einsum("eij,j->ei", rot, p0)
            ends = pos + torch.einsum("eij,j->ei", rot, p1)
            points = starts.unsqueeze(1) * (1.0 - alphas.view(1, -1, 1)) + ends.unsqueeze(1) * alphas.view(1, -1, 1)
            clamped = torch.minimum(torch.maximum(points, box_min), box_max)
            dist = torch.linalg.norm(points - clamped, dim=-1)
            hits |= (dist <= float(cap["radius_m"]) + clearance_m).any(dim=-1)
        return hits

    def _build_trunk_geometry(self, arm_aware_cfg: dict):
        sc_cfg = arm_aware_cfg["reachable_pose_set"]["self_collision_filter"]
        dynamic_mask = _load_module_file(
            "_jenv_wb_al_dynamic_mask", _ANALYSIS_DIR / "dynamic_mask.py"
        )
        torch_mask = _load_module_file("_jenv_wb_al_torch_mask", _ANALYSIS_DIR / "torch_mask.py")
        capsule_cfg_path = resolve_repo_path(sc_cfg["capsule_config_path"])
        cfg = dynamic_mask.load_config(str(capsule_cfg_path))
        kin = dynamic_mask._load_kin()
        capsules = list(cfg["capsules"])
        gripper = cfg["gripper"]
        gripper_m = {"joint7": float(gripper["joint7_m"]), "joint8": float(gripper["joint8_m"])}
        size = torch.tensor(
            [float(v) for v in sc_cfg["trunk_box_size_m"]], dtype=torch.float64, device=self.device
        )
        center = torch.tensor(
            [float(v) for v in sc_cfg.get("trunk_box_center_m", (0.0, 0.0, 0.0))],
            dtype=torch.float64,
            device=self.device,
        )
        if size.shape != (3,) or not bool((size > 0.0).all()):
            raise ValueError(f"trunk_box_size_m must be 3 positive values, got {tuple(size.tolist())}")
        if center.shape != (3,):
            raise ValueError(f"trunk_box_center_m must be 3 values, got {tuple(center.tolist())}")
        box_min = center - 0.5 * size
        box_max = center + 0.5 * size
        excluded = {str(v) for v in sc_cfg.get("excluded_links", ())}
        clearance = float(sc_cfg.get("clearance_m", 0.0))
        return (
            torch_mask,
            kin,
            capsules,
            box_min,
            box_max,
            gripper_m,
            excluded,
            clearance,
            bool(sc_cfg.get("enabled", True)),
        )

    def _arm_reward_contact_forces(self) -> torch.Tensor:
        forces = _to_torch(self._contact_sensor.data.net_forces_w)
        norms = torch.linalg.norm(forces, dim=-1)
        out = torch.zeros(
            self.num_envs, len(ARX5_BODY_NAMES), device=self.device, dtype=torch.float32
        )
        if self._arm_reward_contact_valid.numel() > 0:
            out[:, self._arm_reward_contact_valid] = norms[:, self._arm_reward_contact_src].to(torch.float32)
        return out

    def _reward_inputs(self) -> dict[str, torch.Tensor]:
        robot = self._robot
        dt = float(self.step_dt)
        root_pos_w = _to_torch(robot.data.root_pos_w).to(torch.float32)
        root_quat_w = _to_torch(robot.data.root_quat_w).to(torch.float32)
        root_lin_vel_b = _to_torch(robot.data.root_lin_vel_b).to(torch.float32)
        root_ang_vel_b = _to_torch(robot.data.root_ang_vel_b).to(torch.float32)
        joint_pos = _to_torch(robot.data.joint_pos).to(torch.float32)
        default_joint_pos = _to_torch(robot.data.default_joint_pos).to(torch.float32)
        joint_vel = _to_torch(robot.data.joint_vel).to(torch.float32)
        joint_acc = _to_torch(robot.data.joint_acc).to(torch.float32)
        applied_torque = _to_torch(robot.data.applied_torque).to(torch.float32)
        soft_limits = _to_torch(robot.data.soft_joint_pos_limits).to(torch.float32)
        body_pos_w = _to_torch(robot.data.body_pos_w).to(torch.float32)
        body_lin_vel_w = _to_torch(robot.data.body_lin_vel_w).to(torch.float32)

        roll, pitch, _ = self._torch_ops.euler_xyz_from_quat_xyzw(root_quat_w)
        tilt = torch.maximum(roll.abs(), pitch.abs())
        measured_base_height = self._measured_base_height()

        net_forces_w = _to_torch(self._contact_sensor.data.net_forces_w).to(torch.float32)
        foot_contact_force = torch.linalg.norm(net_forces_w[:, self._feet_ids_cs, :], dim=-1)
        feet_contact = foot_contact_force > 0.1
        first_contact = feet_contact & ~self._prev_feet_contact
        foot_vel = body_lin_vel_w[:, self._feet_ids_bd, :]
        foot_xy_speed = torch.linalg.norm(foot_vel[..., :2], dim=-1)
        feet_pos_w = body_pos_w[:, self._feet_ids_bd, :]
        foot_height = body_pos_w[:, self._feet_ids_bd, 2] - (
            root_pos_w[:, 2:3] - measured_base_height.unsqueeze(-1)
        )

        frames = self._hand_and_target_frames()
        hand_pos_err = torch.linalg.norm(frames["target_pos_b"] - frames["hand_pos_b"], dim=-1)
        hand_rot_err = _quat_angle(frames["hand_quat_b"], frames["target_quat_b"])

        arm_ids = self._arm_joint_ids_t
        leg_ids = self._leg_joint_ids_t
        arm_q = joint_pos[:, arm_ids]
        leg_q = joint_pos[:, leg_ids]
        leg_default = default_joint_pos[:, leg_ids]
        leg_soft = soft_limits[:, leg_ids, :]
        leg_actions = self._actions[:, self._leg_action_slice]
        leg_prev_actions = self._previous_actions[:, self._leg_action_slice]
        arm_actions = self._actions[:, self._arm_action_slice]
        arm_prev_actions = self._previous_actions[:, self._arm_action_slice]
        leg_torque = applied_torque[:, leg_ids]
        arm_torque = applied_torque[:, arm_ids]

        gait_freq = float(self._body_cfg["rewards"]["paper_params"]["gait_frequency_hz"])
        gait_phase = torch.remainder(self.episode_length_buf.to(torch.float32) * dt * gait_freq, 1.0)

        last_air_time = _to_torch(self._contact_sensor.data.last_air_time).to(torch.float32)
        feet_last_air_time = last_air_time[:, self._feet_ids_cs]

        undesired_ids = self._undesired_contact_body_ids_cs
        undesired_forces = net_forces_w[:, undesired_ids, :]
        rear_hip_torque = leg_torque[:, [2, 3]]

        inputs = {
            "standing": self._standing_mask(),
            "target_family": self._current_target_family(),
            "hard_ground": self.hard_ground_mask,
            "ground_roll": self._local_ground_roll(),
            "base_height": measured_base_height,
            "base_tilt_rad": tilt,
            "hand_pos_err": hand_pos_err,
            "hand_rot_err": hand_rot_err,
            "feet_contact": feet_contact,
            "foot_xy_speed": foot_xy_speed,
            "foot_contact_force": foot_contact_force,
            "arm_actions": arm_actions,
            "arm_prev_actions": arm_prev_actions,
            "arm_torque": arm_torque,
            "arm_acc": joint_acc[:, arm_ids],
            "arm_joint_pos": arm_q,
            "arm_soft_lower": self._arm_soft_low.unsqueeze(0).expand(self.num_envs, -1),
            "arm_soft_upper": self._arm_soft_high.unsqueeze(0).expand(self.num_envs, -1),
            "arm_contact_forces": self._arm_reward_contact_forces(),
            "command_xy": self._cmd_lin_vel,
            "base_lin_vel_xy": _to_torch(robot.data.root_com_lin_vel_b).to(torch.float32)[:, :2],
            "command_yaw_rate": self._cmd_ang_vel[:, 0],
            "base_yaw_rate": root_ang_vel_b[:, 2],
            "last_air_time": feet_last_air_time,
            "first_contact": first_contact,
            "gait_phase": gait_phase,
            "foot_height": foot_height,
            "base_roll": roll,
            "base_pitch": pitch,
            "base_roll_rate": root_ang_vel_b[:, 0],
            "base_pitch_rate": root_ang_vel_b[:, 1],
            "base_lin_vel_z": root_lin_vel_b[:, 2],
            "leg_joint_pos": leg_q,
            "leg_default_pos": leg_default,
            "leg_soft_lower": leg_soft[..., 0],
            "leg_soft_upper": leg_soft[..., 1],
            "leg_actions": leg_actions,
            "leg_prev_actions": leg_prev_actions,
            "leg_torque": leg_torque,
            "leg_acc": joint_acc[:, leg_ids],
            "rear_hip_torque": rear_hip_torque,
            "undesired_contact_forces": undesired_forces,
        }
        if self._body_cmd_enabled:
            inputs["command_roll"] = self.body_roll_cmd
            inputs["command_pitch"] = self.body_pitch_cmd
            inputs["command_height"] = self.body_height_cmd
        return inputs

    def _jeplo_reward_rates(self) -> dict[str, torch.Tensor]:
        robot = self._robot
        command = torch.cat([self._cmd_lin_vel, self._cmd_ang_vel], dim=-1)
        root_pos_w = _to_torch(robot.data.root_pos_w).to(torch.float32)
        root_lin_vel_b = _to_torch(robot.data.root_lin_vel_b).to(torch.float32)
        root_ang_vel_b = _to_torch(robot.data.root_ang_vel_b).to(torch.float32)
        root_com_lin_vel_b = _to_torch(robot.data.root_com_lin_vel_b).to(torch.float32)
        joint_pos = _to_torch(robot.data.joint_pos).to(torch.float32)
        default_joint_pos = _to_torch(robot.data.default_joint_pos).to(torch.float32)
        joint_vel = _to_torch(robot.data.joint_vel).to(torch.float32)
        joint_acc = _to_torch(robot.data.joint_acc).to(torch.float32)
        applied_torque = _to_torch(robot.data.applied_torque).to(torch.float32)
        soft_limits = _to_torch(robot.data.soft_joint_pos_limits).to(torch.float32)
        body_pos_w = _to_torch(robot.data.body_pos_w).to(torch.float32)
        body_lin_vel_w = _to_torch(robot.data.body_lin_vel_w).to(torch.float32)

        measured_base_height = self._measured_base_height()
        out_of_limits = -(joint_pos - soft_limits[:, :, 0]).clip(max=0.0)
        out_of_limits = out_of_limits + (joint_pos - soft_limits[:, :, 1]).clip(min=0.0)
        leg_ids = self._leg_joint_ids_t

        return {
            "track_lin_vel_xy_exp": track_lin_vel_xy_exp(command, root_com_lin_vel_b),
            "track_ang_vel_z_exp": track_ang_vel_z_exp(command, root_ang_vel_b),
            "lin_vel_z_l2": torch.square(root_lin_vel_b[:, 2]),
            "ang_vel_xy_l2": torch.sum(torch.square(root_ang_vel_b[:, :2]), dim=1),
            "joint_acc_l2": torch.sum(torch.square(joint_acc[:, leg_ids]), dim=1),
            "joint_power": torch.sum(
                torch.abs(joint_vel[:, leg_ids] * applied_torque[:, leg_ids]), dim=1
            ),
            "joint_torques_l2": torch.sum(torch.square(applied_torque[:, leg_ids]), dim=1),
            "base_height_l2": torch.square(measured_base_height - self._base_height_target)
            * (~self._gap_terrain_mask),
            "action_rate_l2": torch.sum(
                torch.square(self._actions[:, self._leg_action_slice] - self._previous_actions[:, self._leg_action_slice]),
                dim=1,
            ),
            "action_smoothness_l2": action_smoothness_l2(
                self._actions[:, self._leg_action_slice],
                self._previous_actions[:, self._leg_action_slice],
                self._previous_previous_actions[:, self._leg_action_slice],
            ),
            "undesired_contacts": undesired_contacts(
                _to_torch(self._contact_sensor.data.net_forces_w_history)[
                    :, :, self._undesired_contact_body_ids_cs
                ],
                self.cfg.rewards.undesired_contact_threshold,
            ),
            "joint_pos_limits": torch.sum(out_of_limits[:, leg_ids], dim=1),
            "feet_regulation": feet_regulation(
                body_pos_w[:, self._feet_ids_bd],
                root_pos_w,
                body_lin_vel_w[:, self._feet_ids_bd],
                measured_base_height,
                self.cfg.sim.gravity,
                self._base_height_target,
            ),
            "hip_pos_penalty_l1": hip_pos_penalty_l1(
                joint_pos[:, self._hip_ids_jt],
                default_joint_pos[:, self._hip_ids_jt],
                command,
            ),
            "joint_pos_penalty_l1": joint_pos_penalty_l1(
                joint_pos[:, self._thigh_calf_ids_jt],
                default_joint_pos[:, self._thigh_calf_ids_jt],
                command,
                root_lin_vel_b,
            ),
        }

    def _get_rewards(self) -> torch.Tensor:
        jeplo_rates = self._jeplo_reward_rates()
        inputs = self._reward_inputs()
        table = str(self._body_cfg["switches"]["reward_table"])
        rates = body_rewards.compute_reward_rates(
            table,
            inputs,
            self._body_cfg,
            jeplo_rates=jeplo_rates if table == "jeplo_plus_hand" else None,
            trunk_overlap_fn=self._arm_trunk_overlap_fn,
        )
        self._prev_feet_contact.copy_(inputs["feet_contact"])
        weights = self._reward_weights
        lock_mask = self.arm_lock_mask()
        hard_lock_mask = lock_mask if lock_mask is not None and bool(lock_mask.any()) else None
        total, heads, per_term = body_rewards.combine_rewards(
            rates,
            weights,
            body_rewards.TERM_HEAD,
            self._step_dt_body,
            hard_lock_mask=hard_lock_mask,
        )
        self.extras["reward_heads"] = heads
        for name, value in per_term.items():
            if name not in self._episode_sums:
                self._episode_sums[name] = torch.zeros(self.num_envs, dtype=value.dtype, device=value.device)
            self._episode_sums[name] += value
        if self._ground_hard_share > 0.0:
            names = list(per_term)
            values = torch.stack([per_term[name].to(self.device, torch.float32) for name in names], dim=1)
            roll = inputs["base_roll"].to(self.device, torch.float32)
            values = torch.cat([values, roll.unsqueeze(1), roll.abs().unsqueeze(1)], dim=1)
            moving_flat = self.flat_ground_mask & (~self._standing_mask())
            masks = torch.stack(
                [
                    self.flat_ground_mask.to(torch.float32),
                    self.hard_ground_mask.to(torch.float32),
                    moving_flat.to(torch.float32),
                ],
                dim=0,
            )
            counts = masks.sum(dim=1, keepdim=True).clamp_min(1.0)
            means = (masks @ values) / counts
            roll_offset = len(names)
            group_log = {}
            for row, label in enumerate(("flat", "hard")):
                for column, name in enumerate(names):
                    group_log[f"reward_term/{label}/{name}"] = means[row, column]
            group_log["roll_flat_moving/signed_mean"] = means[2, roll_offset]
            group_log["roll_flat_moving/abs_mean"] = means[2, roll_offset + 1]
            self.extras["group_reward_log"] = group_log
        return total

    def _trunk_contact_ground(self) -> torch.Tensor:
        forces = _to_torch(self._contact_sensor.data.net_forces_w).to(torch.float32)
        base_ids = list(self._base_id_cs)
        if len(base_ids) == 0:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if torch.is_tensor(self._base_id_cs):
            ids = self._base_id_cs.to(device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(base_ids, device=self.device, dtype=torch.long)
        norms = torch.linalg.norm(forces[:, ids, :], dim=-1)
        return (norms > _TRUNK_CONTACT_THRESHOLD_N).any(dim=-1)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        reach_goal_cutoff = (
            self._env_next_goals_idx >= self._terrain.terrain_generator_class.num_goals
        ) & self._waypoint_command_terrain_mask
        time_out = time_out | reach_goal_cutoff
        root_pos_w = _to_torch(self._robot.data.root_pos_w).to(torch.float32)
        root_quat_w = _to_torch(self._robot.data.root_quat_w).to(torch.float32)
        roll, pitch, _ = self._torch_ops.euler_xyz_from_quat_xyzw(root_quat_w)
        roll_abs = torch.abs(_wrap_to_pi(roll))
        pitch_abs = torch.abs(_wrap_to_pi(pitch))
        height_cutoff = root_pos_w[:, 2] < -5.0
        jeplo_fall = (roll_abs > 1.5) | (pitch_abs > 1.5) | height_cutoff
        flat_died = jeplo_fall | self._trunk_contact_ground()
        died = torch.where(self.hard_ground_mask, jeplo_fall, flat_died)
        measured_height = self._measured_base_height()
        flat_fall = died | (measured_height < _GROUND_HIT_THRESHOLD_M)
        hard_fall = (roll_abs > 1.0) | (pitch_abs > 1.0) | height_cutoff
        self._fall_mask = torch.where(self.hard_ground_mask, hard_fall, flat_fall)
        self._reset_buf[:] = died
        if bool(died.any() or time_out.any()):
            self._terminal_obs[:] = self._get_observations(pure=True)["policy"]
        return died, time_out

    # ------------------------------------------------------------------ reset
    def _env_ids_from_mask(self, masks) -> torch.Tensor:
        if masks is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if torch.is_tensor(masks):
            if masks.dtype == torch.bool:
                if masks.ndim == 1 and masks.numel() == self.num_envs:
                    return torch.nonzero(masks, as_tuple=False).squeeze(-1).long()
                return masks.to(device=self.device, dtype=torch.long).reshape(-1)
            return masks.to(device=self.device, dtype=torch.long).reshape(-1)
        return torch.as_tensor(list(masks), device=self.device, dtype=torch.long)

    def _env_ids(self, env_ids) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if torch.is_tensor(env_ids):
            return env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        return torch.as_tensor(list(env_ids), device=self.device, dtype=torch.long)

    def _standing_mask(self) -> torch.Tensor:
        standing = self._cmd_sampler.standing_mask.clone()
        standing[self.hard_ground_mask] = False
        if self._quick_active:
            quick = self.quick_test_groups
            standing[(quick == 0) | (quick == 1)] = True
            standing[quick == 2] = False
        return standing

    def _current_target_family(self) -> torch.Tensor:
        families = hand_targets.FAMILIES
        reachable = families.index("reachable")
        low = families.index("low")
        stowed = families.index("stowed")
        family = self._hand_target_sampler.current_family().clone()
        # External ops and quick-test groups override the sampler's family.
        family[self._external_mask] = reachable
        family[self.hard_ground_mask] = stowed
        if self._quick_active:
            quick = self.quick_test_groups
            family[quick == 0] = reachable
            family[quick == 1] = low
            family[quick == 2] = reachable
        return family

    def _arm_lock_mask_tensor(self) -> torch.Tensor:
        if getattr(self, "_arm_mode", DEFAULT_ARM_MODE) != "lock":
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return self.hard_ground_mask

    def arm_lock_mask(self) -> torch.Tensor | None:
        """Hard-ground rows whose arm is held by the config lock, or None for reach mode."""
        if getattr(self, "_arm_mode", DEFAULT_ARM_MODE) != "lock":
            return None
        return self.hard_ground_mask

    def _arm_reset(self, env_ids: torch.Tensor):
        ids = self._env_ids(env_ids)
        if ids.numel() == 0:
            return
        try:
            self._arm_action.reset(ids)
        except Exception:  # noqa: BLE001 - optional action-term state reset
            pass
        n = ids.numel()
        gen = self._reset_generator
        hard = self.hard_ground_mask[ids]
        if self._arm_driver == "random":
            q = self._arm_reset_q[ids].clone()
            flat_sel = ~hard
            if bool(flat_sel.any()):
                flat_q = self._arm_random_sample(int(flat_sel.sum()))
                q[flat_sel] = flat_q
            if bool(hard.any()):
                jitter = (
                    torch.rand((int(hard.sum()), self._default_arm_q.numel()), device=self.device, generator=self._arm_random_generator) * 2.0
                    - 1.0
                ) * self._stowed_jitter_rad
                q = q.clone()
                q[hard] = (self._default_arm_q.unsqueeze(0) + jitter).clamp(
                    min=self._arm_soft_low, max=self._arm_soft_high
                )
        else:
            stowed = torch.rand(n, device=self.device, generator=gen) < 0.1
            idx = torch.randint(
                0, self._poses_q.shape[0], (n,), device=self.device, generator=gen
            )
            q = torch.where(
                stowed.unsqueeze(-1), self._default_arm_q.unsqueeze(0), self._poses_q[idx]
            )
            if bool(hard.any()):
                jitter = (
                    torch.rand((int(hard.sum()), self._default_arm_q.numel()), device=self.device, generator=gen) * 2.0
                    - 1.0
                ) * self._stowed_jitter_rad
                q = q.clone()
                q[hard] = (self._default_arm_q.unsqueeze(0) + jitter).clamp(
                    min=self._arm_soft_low, max=self._arm_soft_high
                )
        lock_mask_all = self._arm_lock_mask_tensor()
        lock_sub = lock_mask_all[ids]
        owned = getattr(self, "_arm_lock_owned", torch.zeros_like(lock_mask_all))
        owned_sub = owned[ids]
        clear = owned_sub & ~lock_sub
        if bool(clear.any()):
            clear_ids = ids[clear]
            self._arm_override_mask[clear_ids] = False
            owned[clear_ids] = False
        if bool(lock_sub.any()):
            lock_ids = ids[lock_sub]
            self._arm_override_q[lock_ids] = q[lock_sub].clamp(
                min=self._arm_soft_low, max=self._arm_soft_high
            )
            self._arm_override_mask[lock_ids] = True
            owned[lock_ids] = True
        self._arm_lock_owned = owned
        override = self._arm_override_mask[ids]
        if bool(override.any()):
            override_q = self._arm_override_q[ids].clamp(min=self._arm_soft_low, max=self._arm_soft_high)
            q = torch.where(override.unsqueeze(-1), override_q, q)
        if self._arm_driver == "random":
            self._arm_random_current[ids] = q
            self._arm_random_start[ids] = q
            self._arm_random_goal[ids] = q
            self._arm_random_elapsed[ids] = self._arm_random_move_duration
            self._arm_random_timer[ids] = 0.0
            lo, hi = self._arm_random_resample
            self._arm_random_wait[ids] = lo + (hi - lo) * torch.rand(
                n, device=self.device, generator=self._arm_random_generator, dtype=torch.float32
            )
            self._arm_random_initialized[ids] = True
            self._arm_random_hold[ids] = hard
        pos, quat = self._fk_pose(q)
        self._arm_reset_q[ids] = q
        self._arm_reset_pos[ids] = pos.to(torch.float32)
        self._arm_reset_quat[ids] = _normalize_quat(quat.to(torch.float32))
        if bool(hard.any()):
            hard_ids = ids[hard]
            self._hard_target_pos_b[hard_ids] = pos[hard].to(torch.float32)
            self._hard_target_quat_b[hard_ids] = _normalize_quat(quat[hard].to(torch.float32))

        robot = self._robot
        default_pos = _to_torch(robot.data.default_joint_pos)[:, self._arm_joint_ids_t]
        zeros = torch.zeros_like(default_pos[ids])
        try:
            robot.write_joint_position_to_sim_index(
                position=q.to(default_pos.dtype), joint_ids=self._arm_joint_ids_t, env_ids=ids
            )
            robot.write_joint_velocity_to_sim_index(
                velocity=zeros, joint_ids=self._arm_joint_ids_t, env_ids=ids
            )
        except Exception:  # noqa: BLE001 - deprecated combined writer fallback
            robot.write_joint_state_to_sim(
                q.to(default_pos.dtype), zeros, joint_ids=self._arm_joint_ids_t, env_ids=ids
            )

    def _reset_idx(self, env_ids):
        ids = self._env_ids(env_ids)
        if ids.numel() == 0:
            return
        super()._reset_idx(ids)
        if getattr(self, "_arm_gravity_active", False) and arm_gravity.has_effort_writer(self._robot):
            arm_gravity.clear_arm_gravity_compensation(
                self._robot, self._arm_joint_ids_t, env_ids=ids
            )
        if getattr(self, "_weight_estimator", None) is not None:
            self._weight_estimator.reset(ids)
        self._reset_episode(ids)

    def _family_names_for(self, ids: torch.Tensor) -> list[str]:
        quick = self.quick_test_groups[ids]
        out: list[str] = []
        for g in quick.tolist():
            if g == 0:
                out.append("reachable")
            elif g == 1:
                out.append("low")
            elif g == 2:
                out.append("reachable")
            else:
                out.append("")
        return out

    def _reset_episode(self, ids: torch.Tensor):
        self._prev_feet_contact[ids] = False
        self._hand_force_base[ids] = 0.0
        self._reset_body_commands(ids)
        self._disturbance_sampler.sample_episode(ids, self._stage)

        quick = self.quick_test_groups[ids]
        quick_mask = (quick >= 0) & self._quick_active
        reset_pos = self._arm_reset_pos[ids]
        reset_quat = self._arm_reset_quat[ids]
        hard_mask = self.hard_ground_mask[ids]

        if bool(quick_mask.any()):
            qids = ids[quick_mask]
            families = self._family_names_for(qids)
            self._hand_target_sampler.set_target(
                qids, reset_pos[quick_mask], reset_quat[quick_mask], family=families
            )
        rest_mask = ~quick_mask
        flat_rest = rest_mask & ~hard_mask
        if bool(flat_rest.any()):
            rids = ids[flat_rest]
            standing = self._cmd_sampler.standing_mask[rids]
            spec = stages.stage_spec(self._body_cfg, self._stage)
            for subset_mask, weights in (
                (standing, spec["standing_families"]),
                (~standing, spec["moving_families"]),
            ):
                if bool(subset_mask.any()):
                    sids = rids[subset_mask]
                    sel = torch.zeros(ids.numel(), dtype=torch.bool, device=self.device)
                    sel[flat_rest] = subset_mask
                    self._hand_target_sampler.set_target(
                        sids,
                        reset_pos[sel],
                        reset_quat[sel],
                        family=weights,
                    )
        hard_rest = rest_mask & hard_mask
        if bool(hard_rest.any()):
            hids = ids[hard_rest]
            self._hand_target_sampler.set_target(
                hids, reset_pos[hard_rest], reset_quat[hard_rest], family="stowed"
            )
            self._hand_target_sampler.freeze(hids)

        flat_ids = ids[~hard_mask]
        if bool(flat_ids.numel() > 0):
            pos_h, quat_h = self._hand_target_sampler.current()
            self._target_pos_h[flat_ids] = pos_h[flat_ids]
            self._target_quat_h[flat_ids] = quat_h[flat_ids]
        hard_ids = ids[hard_mask]
        if bool(hard_ids.numel() > 0):
            frames = self._hand_and_target_frames()
            self._target_pos_h[hard_ids] = frames["target_pos_h"][hard_ids]
            self._target_quat_h[hard_ids] = frames["target_quat_h"][hard_ids]

        # Quick-test commands take precedence over sampler/external commands on reset.
        if bool(quick_mask.any()):
            stand_groups = quick_mask & ((quick == 0) | (quick == 1))
            walk = quick_mask & (quick == 2)
            if bool(stand_groups.any()):
                sids = ids[stand_groups]
                self._cmd_lin_vel[sids] = 0.0
                self._cmd_ang_vel[sids] = 0.0
            if bool(walk.any()):
                wids = ids[walk]
                self._cmd_lin_vel[wids, 0] = _QUICK_WALK_SPEED_MPS
                self._cmd_lin_vel[wids, 1] = 0.0
                self._cmd_ang_vel[wids] = 0.0

        quick_override = quick_mask if self._quick_active else torch.zeros_like(quick_mask)
        ext = self._external_mask[ids] & ~quick_override
        if bool(ext.any()):
            eids = ids[ext]
            ext_cmd = self._external_cmd[eids]
            self._cmd_lin_vel[eids] = ext_cmd[:, 7:9]
            self._cmd_ang_vel[eids, 0] = ext_cmd[:, 9]
            hard_ext = self.hard_ground_mask[eids]
            if bool(hard_ext.any()):
                he = eids[hard_ext]
                self._hard_target_pos_b[he] = ext_cmd[hard_ext, 0:3]
                self._hard_target_quat_b[he] = _normalize_quat(ext_cmd[hard_ext, 3:7])
                frames = self._hand_and_target_frames()
                self._target_pos_h[he] = frames["target_pos_h"][he]
                self._target_quat_h[he] = frames["target_quat_h"][he]
            flat_ext = ~hard_ext
            if bool(flat_ext.any()):
                fe = eids[flat_ext]
                self._target_pos_h[fe] = ext_cmd[flat_ext, 0:3]
                self._target_quat_h[fe] = ext_cmd[flat_ext, 3:7]

    # ------------------------------------------------------------------ test / logging interface
    def hand_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current hand body pose in the heading frame: pos (N,3), quat xyzw (N,4)."""
        frames = self._hand_and_target_frames()
        return frames["hand_pos_h"], frames["hand_quat_h"]

    def hand_error(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Position error (m) and rotation error (rad) against the smoothed target."""
        frames = self._hand_and_target_frames()
        pos_err = torch.linalg.norm(frames["target_pos_b"] - frames["hand_pos_b"], dim=-1)
        rot_err = _quat_angle(frames["hand_quat_b"], frames["target_quat_b"])
        return pos_err, rot_err

    def fall_mask(self) -> torch.Tensor:
        """This step's (N,) fall mask (flat: terminates/base height/trunk; hard: tilt 1.0 rad or off-world)."""
        return self._fall_mask

    def payload_mass(self) -> torch.Tensor:
        """Current payload mass at the hand body (N,) kg."""
        term = getattr(self, "_payload_term", None)
        if term is not None:
            return term.payload_mass.to(device=self.device, dtype=torch.float32)
        if hasattr(self, "_payload_mass_fallback"):
            return self._payload_mass_fallback.to(device=self.device, dtype=torch.float32)
        return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    def set_payload_mass(self, mass_kg, env_ids=None) -> None:
        """Set the absolute payload mass (kg) added to the hand body on ``env_ids``."""
        ids = self._env_ids(env_ids)
        if ids.numel() == 0:
            return
        mass = torch.as_tensor(mass_kg, device=self.device, dtype=torch.float32)
        if mass.ndim == 0:
            mass = mass.expand(ids.numel())
        mass = mass.reshape(-1)
        if mass.numel() != ids.numel():
            raise ValueError(f"mass_kg has {mass.numel()} values for {ids.numel()} envs")
        if not bool(torch.isfinite(mass).all()):
            raise ValueError("mass_kg must be finite")
        mass = mass.clamp(min=0.0)
        term = getattr(self, "_payload_term", None)
        if term is not None:
            term.set_payload_mass(self, ids, mass)
            return
        robot = self._robot
        eef = int(self._eef_body_idx)
        old = self._payload_mass_fallback[ids]
        masses = _to_torch(robot.data.body_mass).clone()
        new_mass = masses[ids, eef] - old + mass
        masses[ids, eef] = new_mass
        body_ids = torch.tensor([eef], device=self.device, dtype=torch.long)
        robot.set_masses_index(
            masses=masses[ids, eef : eef + 1], body_ids=body_ids, env_ids=ids
        )
        self._payload_mass_fallback[ids] = mass

    def disturbances_allowed(self) -> bool:
        return bool(self._disturbances_allowed)

    def body_state(self) -> dict[str, Any]:
        robot = self._robot
        joint_pos = _to_torch(robot.data.joint_pos).to(torch.float32)
        joint_vel = _to_torch(robot.data.joint_vel).to(torch.float32)
        frames = self._hand_and_target_frames()
        state = {
            "root_pos_w": _to_torch(robot.data.root_pos_w).to(torch.float32),
            "root_quat_w": _to_torch(robot.data.root_quat_w).to(torch.float32),
            "root_lin_vel_b": _to_torch(robot.data.root_lin_vel_b).to(torch.float32),
            "root_ang_vel_b": _to_torch(robot.data.root_ang_vel_b).to(torch.float32),
            "joint_pos": joint_pos,
            "leg_joint_pos": joint_pos[:, self._leg_joint_ids_t],
            "arm_joint_pos": joint_pos[:, self._arm_joint_ids_t],
            "leg_joint_vel": joint_vel[:, self._leg_joint_ids_t],
            "arm_joint_vel": joint_vel[:, self._arm_joint_ids_t],
            "hand_pos_heading": frames["hand_pos_h"],
            "hand_quat_heading": frames["hand_quat_h"],
            "target_pos_heading": frames["target_pos_h"],
            "target_quat_heading": frames["target_quat_h"],
            "hand_pos_base": frames["hand_pos_b"],
            "hand_quat_base": frames["hand_quat_b"],
            "target_pos_base": frames["target_pos_b"],
            "target_quat_base": frames["target_quat_b"],
            "standing": self._standing_mask(),
            "stage": self._stage,
            "base_lin_vel_cmd": self._cmd_lin_vel,
            "base_yaw_rate_cmd": self._cmd_ang_vel,
            "payload_mass": self.payload_mass(),
            "hand_force_base": self._hand_force_base,
            "arm_override": self._arm_override_mask,
            "external_command": self._external_mask,
        }
        if self._body_cmd_enabled:
            state["body_roll_cmd"] = self.body_roll_cmd
            state["body_pitch_cmd"] = self.body_pitch_cmd
            state["body_height_cmd"] = self.body_height_cmd
        return state

    def set_stage(self, name: str, disturb: bool) -> None:
        spec = stages.stage_spec(self._body_cfg, name)
        self._stage = str(name)
        self._disturbances_allowed = (
            bool(disturb) and bool(spec["pushes"]) and bool(spec["hand_forces"])
        )

    def begin_quick_test(self, n_per_group: int) -> None:
        """Assign 3*n flat envs to the three quick-test groups and reset all envs."""
        if self._quick_active:
            raise RuntimeError("quick test already active")
        n = int(n_per_group)
        if n <= 0:
            raise ValueError(f"n_per_group must be positive, got {n_per_group}")
        flat_ids = torch.nonzero(~self.hard_ground_mask, as_tuple=False).squeeze(-1)
        n = min(n, flat_ids.numel() // 3)
        if n <= 0:
            raise ValueError(
                f"quick test needs at least 3 flat envs but only {int(flat_ids.numel())} exist"
            )
        self._quick_saved_stage = self._stage
        self._quick_saved_disturb = self._disturbances_allowed
        quick_ids = flat_ids[: 3 * n]
        self._quick_saved_quick_ids = quick_ids
        self._quick_saved_payload = self.payload_mass().clone()
        self._quick_active = True
        groups = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        groups[quick_ids[:n]] = 0
        groups[quick_ids[n : 2 * n]] = 1
        groups[quick_ids[2 * n : 3 * n]] = 2
        self.quick_test_groups = groups
        # Clean episode: zero payload on the quick groups; targets start from the reset arm pose.
        self.set_payload_mass(0.0, env_ids=quick_ids)
        self.reset()

    def end_quick_test(self) -> None:
        """Restore pre-quick-test state (stage, payload, commands) and reset all environments."""
        if not self._quick_active:
            raise RuntimeError("quick test is not active")
        quick_ids = self._quick_saved_quick_ids
        saved_payload = self._quick_saved_payload
        self._quick_active = False
        # Replace (do not mutate) the tensor: callers hold it as their group snapshot.
        self.quick_test_groups = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self._stage = self._quick_saved_stage
        self._disturbances_allowed = self._quick_saved_disturb
        if quick_ids is not None and quick_ids.numel() > 0:
            self.set_payload_mass(saved_payload[quick_ids], env_ids=quick_ids)
        self._suppress_curriculum_reset = True
        try:
            self.reset()
        finally:
            self._suppress_curriculum_reset = False

    def set_body_command(self, command, env_ids=None) -> None:
        """Hold the body pose command (roll, pitch, height) until cleared; resampling skips it."""
        if not self._body_cmd_enabled:
            raise RuntimeError("set_body_command needs config.body_commands")
        ids = self._env_ids(env_ids)
        n = ids.numel()
        if n == 0:
            return
        t = torch.as_tensor(command, dtype=torch.float32, device=self.device)
        if t.ndim == 1:
            t = t.reshape(1, 3)
        if t.ndim != 2 or t.shape[1] != 3:
            raise ValueError(f"body command must be (N,3), got {tuple(t.shape)}")
        if t.shape[0] == 1 and n > 1:
            t = t.expand(n, 3)
        if t.shape[0] != n:
            raise ValueError(f"body command has {t.shape[0]} rows for {n} envs")
        bc = self._body_cmd_cfg
        lo = torch.tensor([bc["roll_rad"][0], bc["pitch_rad"][0], bc["height_m"][0]], dtype=t.dtype, device=self.device)
        hi = torch.tensor([bc["roll_rad"][1], bc["pitch_rad"][1], bc["height_m"][1]], dtype=t.dtype, device=self.device)
        t = t.clamp(min=lo, max=hi)
        self._body_cmd_current[ids] = t
        self._body_cmd_start[ids] = t
        self._body_cmd_goal[ids] = t
        self._body_cmd_elapsed[ids] = self._body_cmd_move_duration
        self._body_cmd_timer[ids] = 0.0
        self._body_cmd_wait[ids] = 1e9
        self._body_cmd_initialized[ids] = True
        self._body_cmd_held[ids] = True

    def clear_body_command(self, env_ids=None) -> None:
        ids = self._env_ids(env_ids)
        self._body_cmd_held[ids] = False

    def clear_arm_joint_targets(self, env_ids=None) -> None:
        """Drop external arm joint-target overrides for these envs (locked arms stay locked)."""
        ids = self._env_ids(env_ids)
        self._arm_override_mask[ids] = self._arm_lock_owned[ids]

    def set_command(
        self,
        hand_pos,
        hand_quat,
        base_lin_vel,
        base_yaw_rate,
        env_ids=None,
    ) -> None:
        """External command for tests (heading-frame hand pose + base velocity), until released."""
        ids = self._env_ids(env_ids)
        n = ids.numel()
        if n == 0:
            return

        def _part(value, dim: int) -> torch.Tensor:
            t = torch.as_tensor(value, device=self.device, dtype=torch.float32)
            if dim == 1 and t.ndim == 0:
                t = t.reshape(1, 1)
            elif dim == 1 and t.ndim == 1 and t.numel() == n:
                t = t.reshape(n, 1)
            elif t.ndim == 1 and t.numel() == dim:
                t = t.reshape(1, dim)
            if t.ndim != 2 or t.shape[1] != dim:
                raise ValueError(f"set_command part must be (N,{dim}) or ({dim},), got {tuple(t.shape)}")
            if t.shape[0] == 1 and n != 1:
                t = t.expand(n, dim)
            if t.shape[0] != n:
                raise ValueError(f"set_command part has {t.shape[0]} rows for {n} envs")
            return t

        cmd = torch.cat(
            [
                _part(hand_pos, 3),
                _part(hand_quat, 4),
                _part(base_lin_vel, 2),
                _part(base_yaw_rate, 1),
            ],
            dim=-1,
        )
        HAND_POSE_BASE_VEL.validate(cmd)
        cmd = torch.cat([cmd[:, :3], _normalize_quat(cmd[:, 3:7]), cmd[:, 7:]], dim=-1)
        hard = self.hard_ground_mask[ids]
        if bool(hard.any()):
            he = ids[hard]
            self._hard_target_pos_b[he] = cmd[hard, 0:3]
            self._hard_target_quat_b[he] = cmd[hard, 3:7]
            frames = self._hand_and_target_frames()
            self._target_pos_h[he] = frames["target_pos_h"][he]
            self._target_quat_h[he] = frames["target_quat_h"][he]
        flat = ~hard
        if bool(flat.any()):
            fe = ids[flat]
            self._target_pos_h[fe] = cmd[flat, 0:3]
            self._target_quat_h[fe] = cmd[flat, 3:7]
        self._external_cmd[ids] = cmd
        self._external_mask[ids] = True
        self._cmd_lin_vel[ids] = cmd[:, 7:9]
        self._cmd_ang_vel[ids, 0] = cmd[:, 9]

    def set_arm_joint_targets(self, q, env_ids=None) -> None:
        """Follow these absolute arm joint targets (soft-limit clipped) until release_command()."""
        ids = self._env_ids(env_ids)
        n = ids.numel()
        if n == 0:
            return
        q_t = torch.as_tensor(q, device=self.device, dtype=torch.float32)
        if q_t.ndim == 1 and q_t.numel() == len(ARM_JOINT_NAMES):
            q_t = q_t.reshape(1, -1)
        if q_t.ndim != 2 or q_t.shape[1] != len(ARM_JOINT_NAMES):
            raise ValueError(
                f"arm targets must be (N,{len(ARM_JOINT_NAMES)}) or ({len(ARM_JOINT_NAMES)},), got {tuple(q_t.shape)}"
            )
        if q_t.shape[0] == 1 and n != 1:
            q_t = q_t.expand(n, -1)
        if q_t.shape[0] != n:
            raise ValueError(f"arm targets have {q_t.shape[0]} rows for {n} envs")
        if not bool(torch.isfinite(q_t).all()):
            raise ValueError("arm targets must be finite")
        q_t = q_t.clamp(min=self._arm_soft_low, max=self._arm_soft_high)
        self._arm_override_q[ids] = q_t
        self._arm_override_mask[ids] = True

    def release_command(self) -> None:
        """Drop external commands and arm joint-target overrides; locked arms stay locked."""
        hard = self.hard_ground_mask
        self._external_mask.fill_(False)
        locked = self._arm_lock_owned
        self._arm_override_mask.copy_(locked)
        self._arm_override_q[locked] = self._arm_reset_q[locked]
        lin, yaw = self._cmd_sampler.current()
        pos_h, quat_h = self._hand_target_sampler.current()
        keep_sampler = self.quick_test_groups < 0
        flat_keep = keep_sampler & ~hard
        self._cmd_lin_vel[flat_keep] = lin[flat_keep]
        self._cmd_ang_vel[flat_keep] = yaw[flat_keep]
        self._target_pos_h[flat_keep] = pos_h[flat_keep]
        self._target_quat_h[flat_keep] = quat_h[flat_keep]
        if bool(hard.any()):
            # Hard robots return to the pose they were reset to; JEPLO commands resume normally.
            self._hard_target_pos_b[hard] = self._arm_reset_pos[hard]
            self._hard_target_quat_b[hard] = self._arm_reset_quat[hard]
            frames = self._hand_and_target_frames()
            self._target_pos_h[hard] = frames["target_pos_h"][hard]
            self._target_quat_h[hard] = frames["target_quat_h"][hard]


__all__ = ["WholeBodyEnv"]
