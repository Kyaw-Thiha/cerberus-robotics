# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0 / GO2_ARX5.
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""JEPLO Go2 parkour DirectRLEnv port for Isaac Lab 3.0 on the GO2_ARX5 embodiment.

UNTESTED IN SIMULATOR (CPU-only session; only pure helper parts have CPU tests).

Structure follows JEPLO ``tasks/go2_loco_env.py`` with the breakage fixes listed in
``docs/jeplo_lab3_port/breakage_env.md``:
- scene entities come from ``Go2LocoSceneCfg`` (Lab 3.0 clone lifecycle); ``_setup_scene`` only
  binds references and assigns terrain columns;
- all robot state accesses unwrap Lab 3.0 ``ProxyArray`` via ``as_tensor(...)``;
- policy leg tensors/actions/observations are sliced by joint NAME (``POLICY_JOINT_NAMES``) because
  the 20-DoF fused robot interleaves arm joints between leg groups;
- JEPLO's 50-D privileged block keeps an explicit 19-D contact-force vector built by body name
  (``joint_names.JEPLO_CONTACT_BODY_NAMES``; missing names zero-padded);
- quaternions are xyzw throughout (Lab 3.0 ``math_utils``);
- hooks ``_proprio_extra()``, ``_proprio_noise_extra()``, ``_privileged_extra()`` allow the
  arm-aware subclass (``tasks/go2_loco_arm_aware.py``) to append the arm block without touching
  the base JEPLO math.
"""

from __future__ import annotations

import math

import gymnasium as gym
import isaaclab.utils.math as math_utils
import numpy as np
import torch
from isaaclab.envs import DirectRLEnv

from common.cerberus_compat.isaac_data import as_tensor

from ..joint_names import (
    ARM_CONTACT_BODY_NAMES,
    ARM_JOINT_NAMES,
    FEET_NAMES,
    JEPLO_CONTACT_BODY_NAMES,
    POLICY_JOINT_NAMES,
    select_indices_or_zero_pad,
)
from ..sensor.arm_occlusion import ArmOcclusionMasker
from ..sensor.spherical_depth_generator import SphericalDepthGenerator
from .command_curriculum import (
    direct_command_curriculum_moves,
    update_direct_command_max_distance,
)
from .go2_loco_env_cfg import Go2LocoEnvCfg
from .go2_loco_events import nominal_base_mass_from_event
from .go2_loco_rewards import (
    action_smoothness_l2,
    base_height,
    feet_regulation,
    hip_pos_penalty_l1,
    joint_pos_penalty_l1,
    linear_schedule,
    track_ang_vel_z_exp,
    track_lin_vel_xy_exp,
    undesired_contacts,
)
from .height_scan_math import height_scan_features

DIRECT_COMMAND_TERRAIN_NAMES = (
    "parkour_flat",
    "parkour_pyramid_stairs",
    "parkour_inverted_pyramid_stairs",
    "parkour_discrete_grid",
)


def _to_torch(values):
    """ProxyArray/tensor/warp array -> torch tensor (simulator only)."""
    if hasattr(values, "torch") and not callable(values):
        return values.torch
    return as_tensor(values)


class Go2LocoEnv(DirectRLEnv):
    cfg: Go2LocoEnvCfg

    def __init__(self, cfg: Go2LocoEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # ---- named joint ids (fused robot: 12 legs + 6 arm + 2 fingers in interleaved order) ----
        leg_ids, leg_names = self._robot.find_joints(list(POLICY_JOINT_NAMES), preserve_order=True)
        if list(leg_names) != list(POLICY_JOINT_NAMES):
            raise RuntimeError(
                "Robot leg joint order does not match the policy joint order by name."
                f"\nExpected: {list(POLICY_JOINT_NAMES)}"
                f"\nActual:   {list(leg_names)}"
            )
        self._leg_joint_ids = list(leg_ids)
        self._leg_joint_ids_t = torch.tensor(self._leg_joint_ids, device=self.device, dtype=torch.long)
        arm_ids, arm_names = self._robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)
        if list(arm_names) != list(ARM_JOINT_NAMES):
            raise RuntimeError(f"arm joints by name mismatch: {list(arm_names)}")
        self._arm_joint_ids = list(arm_ids)
        self._arm_joint_names = list(arm_names)
        self._arm_joint_ids_t = torch.tensor(self._arm_joint_ids, device=self.device, dtype=torch.long)

        self._reset_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # UI/playback state expected by the Play branch (no window in headless 3.0)
        self._ui_in_place_rotation = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._ui_in_place_ang_vel = torch.zeros(self.num_envs, device=self.device)
        self._track_env_id = 0

        # ---- privileged summaries of startup-randomized physics ----
        base_body_ids, _ = self._robot.find_bodies("base")
        base_body_id = int(base_body_ids[0])
        masses = _to_torch(self._robot.data.body_mass).to(self.device)
        # Nominal mass comes from the startup mass-randomization event term (it owns the
        # pre-randomization snapshot); the articulation data default-mass lazy clone would be
        # sampled after startup events and equal the already-randomized mass.
        nominal_mass = nominal_base_mass_from_event(
            self.event_manager, base_body_id, self.num_envs, self.device
        )
        if nominal_mass is None:
            if not self.cfg.is_play_env:
                raise RuntimeError(
                    "mass-randomization event 'randomize_rigid_body_mass_base' has no nominal snapshot"
                )
            nominal_mass = masses[:, base_body_id : base_body_id + 1]
        self._delta_masses = (
            masses[:, base_body_id : base_body_id + 1] - nominal_mass.to(device=self.device)
        ).to(self.device)
        if not self.cfg.is_play_env and float(self._delta_masses.abs().max()) <= 0.0:
            raise RuntimeError(
                "delta_mass privileged signal is identically zero after startup mass randomization"
            )
        try:
            import warp as wp

            materials = wp.to_torch(self._robot.root_view.get_material_properties()).to(self.device)
            self._physics_parameters = materials.reshape(self.num_envs, -1, 3).mean(dim=1)
        except Exception:  # noqa: BLE001 - privileged-only feature; zero if backend lacks material view
            self._physics_parameters = torch.zeros(self.num_envs, 3, device=self.device)

        self._first_reset = True
        self._actions = torch.zeros(
            self.num_envs, gym.spaces.flatdim(self.single_action_space), device=self.device
        )
        self._previous_actions = torch.zeros_like(self._actions)
        self._previous_previous_actions = torch.zeros_like(self._actions)
        self._num_actions = self._actions.shape[1]
        self._motor_zero_offset = torch.zeros_like(self._actions)

        from ..layout import layout_for

        self._layout = layout_for(bool(getattr(self.cfg, "arm_aware", False)))
        self._frame_dim = int(self.cfg.obs_proprio_dim)
        self._obs_buffer = torch.zeros(
            self.num_envs, self.cfg.num_obs_hist, self._frame_dim, device=self.device
        )
        self._terminal_obs = torch.zeros(self.num_envs, self.cfg.observation_space, device=self.device)

        # contact sensor body orders differ from the robot's order in JEPLO; resolve by name.
        self._base_id_cs, _ = self._contact_sensor.find_sensors(["base"])
        # Feet pinned by name in canonical FL, FR, RL, RR order on BOTH sensor and articulation.
        self._feet_ids_cs, self._feet_names_cs = self._contact_sensor.find_sensors(
            list(FEET_NAMES), preserve_order=True
        )
        if list(self._feet_names_cs) != list(FEET_NAMES):
            raise RuntimeError(
                f"contact sensor feet order mismatch: expected {list(FEET_NAMES)}, got {list(self._feet_names_cs)}"
            )
        self._undesired_contact_body_ids_cs, _ = self._contact_sensor.find_sensors([".*thigh", ".*calf"])
        self._feet_ids_bd, self._feet_names_bd = self._robot.find_bodies(
            list(FEET_NAMES), preserve_order=True
        )
        if list(self._feet_names_bd) != list(FEET_NAMES):
            raise RuntimeError(
                f"robot feet body order mismatch: expected {list(FEET_NAMES)}, got {list(self._feet_names_bd)}"
            )
        self._hip_ids_jt, _ = self._robot.find_joints(".*hip.*")
        self._thigh_calf_ids_jt, _ = self._robot.find_joints(".*(thigh|calf).*")

        # 19-D JEPLO contact force channels (by name, zero-pad missing head links) and the 2-D
        # arm-body contact forces for the privileged arm block.
        cs_names = list(self._contact_sensor.body_names or [])
        self._contact_force_map = select_indices_or_zero_pad(cs_names, JEPLO_CONTACT_BODY_NAMES)
        self._contact_force_valid = torch.tensor(
            [i for i, src in enumerate(self._contact_force_map) if src >= 0], device=self.device, dtype=torch.long
        )
        self._contact_force_src = torch.tensor(
            [src for src in self._contact_force_map if src >= 0], device=self.device, dtype=torch.long
        )
        self._arm_contact_force_map = select_indices_or_zero_pad(cs_names, ARM_CONTACT_BODY_NAMES)
        self._arm_contact_force_valid = torch.tensor(
            [i for i, src in enumerate(self._arm_contact_force_map) if src >= 0],
            device=self.device,
            dtype=torch.long,
        )
        self._arm_contact_force_src = torch.tensor(
            [src for src in self._arm_contact_force_map if src >= 0],
            device=self.device,
            dtype=torch.long,
        )

        self._reward_weights = {
            "track_lin_vel_xy_exp": self.cfg.rewards.track_lin_vel_xy_exp,
            "track_ang_vel_z_exp": self.cfg.rewards.track_ang_vel_z_exp,
            "lin_vel_z_l2": self.cfg.rewards.lin_vel_z_l2_initial,
            "ang_vel_xy_l2": self.cfg.rewards.ang_vel_xy_l2,
            "joint_acc_l2": self.cfg.rewards.joint_acc_l2,
            "joint_power": self.cfg.rewards.joint_power,
            "joint_torques_l2": self.cfg.rewards.joint_torques_l2,
            "base_height_l2": self.cfg.rewards.base_height_l2_initial,
            "action_rate_l2": self.cfg.rewards.action_rate_l2,
            "action_smoothness_l2": self.cfg.rewards.action_smoothness_l2,
            "undesired_contacts": self.cfg.rewards.undesired_contacts,
            "joint_pos_limits": self.cfg.rewards.joint_pos_limits,
            "feet_regulation": self.cfg.rewards.feet_regulation,
            "hip_pos_penalty_l1": self.cfg.rewards.hip_pos_penalty_l1,
            "joint_pos_penalty_l1": self.cfg.rewards.joint_pos_penalty_l1,
        }
        self._reward_weights.update(self._extra_reward_weights())
        self._episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for name in self._reward_weights
        }
        # commands (same as adapted JEPLO v1: magnitude ranges + random sign, no roll/pitch command)
        self._cmd_lin_vel = torch.zeros(self.num_envs, 2, device=self.device)
        self._cmd_ang_vel = torch.zeros(self.num_envs, 1, device=self.device)
        self._cmd_resample_intervals = torch.zeros(self.num_envs, 1, device=self.device)
        self._cmd_resample_accums = torch.zeros(self.num_envs, 1, device=self.device)
        self._cmd_commands_low = torch.tensor([0.5, 0.5, -2.0], device=self.device)
        self._cmd_commands_high = torch.tensor([1.0, 1.0, 2.0], device=self.device)
        self._cmd_not_zero_out_prob = torch.tensor([0.9, 0.75, 0.5], device=self.device)
        self._cmd_goal_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._cmd_goal_b = torch.zeros(self.num_envs, 3, device=self.device)
        self._cmd_speed = torch.zeros(self.num_envs, 1, device=self.device)
        self._cmd_in_place_rotation = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._cmd_in_place_ang_vel = torch.zeros(self.num_envs, device=self.device)
        self._commands_xy_accumulation = torch.zeros(self.num_envs, 2, device=self.device)
        self._max_move_distance = torch.zeros(self.num_envs, device=self.device)
        self._cmd_heading_offset = torch.zeros(self.num_envs, device=self.device)

        self._spherical_scan_clip_distance = 3.0
        self._invalidate_prob_scale = torch.ones(self.num_envs, device=self.device)

        # -- setup terrain goals --
        terrain_generator = self._terrain.terrain_generator_class
        self._terrain_names = terrain_generator.terrain_names
        direct_terrain_cells_np = np.isin(self._terrain_names[:, :, -1], DIRECT_COMMAND_TERRAIN_NAMES)
        terrain_generator.goals[direct_terrain_cells_np] = 0.0
        terrain_generator.goal_heights[direct_terrain_cells_np] = 0
        terrain_generator.goal_y_shift_ranges[direct_terrain_cells_np] = 0.0

        self._terrain_goals = torch.from_numpy(terrain_generator.goals).to(self.device).to(torch.float32)
        self._terrain_goals += self._terrain.terrain_origins[:, :, None, :]

        terrain_goal_heights = terrain_generator.goal_heights * self.cfg.scene.terrain.terrain_generator.vertical_scale
        self._terrain_goals[:, :, :, 2] = torch.from_numpy(terrain_goal_heights).to(self.device).to(torch.float32)
        direct_terrain_cells = torch.from_numpy(direct_terrain_cells_np).to(self.device)
        self._terrain_goals[direct_terrain_cells] = 0.0

        self._terrain_goal_y_shift_ranges = (
            torch.from_numpy(terrain_generator.goal_y_shift_ranges).to(self.device).to(torch.float32)
        )
        self._env_next_goals_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._env_goals = self._terrain_goals[self._terrain.terrain_levels, self._env_terrain_cols, :, :]
        self._apply_goal_y_shifts(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

        print("terrain goals shape:", self._terrain_goals.shape)
        print("env goals shape:", self._env_goals.shape)

        self._cmd_goal_w = self._env_goals[torch.arange(self.num_envs), self._env_next_goals_idx, :]
        self._env_terrain_names = self._terrain_names[
            self._terrain.terrain_levels.cpu().numpy(), self._env_terrain_cols.cpu().numpy()
        ]
        self._non_flat_terrain_mask = torch.from_numpy(self._env_terrain_names != "parkour_flat")[:, -1]
        self._flat_terrain_mask = ~self._non_flat_terrain_mask

        self._setup_rewards()

        self._occlusion_level = math_utils.sample_uniform(0.0, 0.4, self.num_envs, device=self.device)
        self._spherical_depth_gen = SphericalDepthGenerator(
            scanner=self._mid360,
            robot=self._robot,
            num_envs=self.num_envs,
            device=self.device,
            num_stacked=self.cfg.lidar_num_stacked,
            update_freq=self.cfg.depth_update_freq,
            noise_std=self.cfg.lidar_noise_std,
            bottom_dropout_fraction=self.cfg.lidar_bottom_dropout_fraction,
            occlusion_level=self._occlusion_level,
        )
        self._arm_occlusion_masker = ArmOcclusionMasker.from_pattern_cfg(
            enabled=bool(getattr(self.cfg, "arm_occlusion_mask", False)),
            pattern_cfg=self.cfg.scene.mid360.pattern_cfg,
            offset_pos=self.cfg.scene.mid360.offset.pos,
            offset_rot_xyzw=self.cfg.scene.mid360.offset.rot,
            max_range_m=float(self.cfg.scene.mid360.max_distance),
        )
        print(f"[jenv] arm_occlusion_mask={self._arm_occlusion_masker.enabled}")
        self._depth_buffer = torch.zeros(
            self.num_envs,
            self.cfg.num_depth_stack + self.cfg.depth_delay,
            self.cfg.scene.mid360.pattern_cfg.vertical_num_rays,
            self.cfg.scene.mid360.pattern_cfg.horizontal_num_rays,
            device=self.device,
        )
        self._height_map_shape = (
            math.ceil(
                self.cfg.scene.height_scanner.pattern_cfg.size[0]
                / self.cfg.scene.height_scanner.pattern_cfg.resolution
            ),
            math.ceil(
                self.cfg.scene.height_scanner.pattern_cfg.size[1]
                / self.cfg.scene.height_scanner.pattern_cfg.resolution
            ),
        )
        print(f"Height map shape: {self._height_map_shape}")
        self._show_debug_viz = False
        self._pred_height_map = None
        # Non-policy joints (arm + gripper on GO2_ARX5_CFG): hold their default (stowed/open) targets.
        self._non_leg_joint_ids = [i for i in range(self._robot.num_joints) if i not in self._leg_joint_ids]
        self._non_leg_joint_ids_t = torch.tensor(
            self._non_leg_joint_ids, device=self.device, dtype=torch.long
        )
        self._write_hold_targets(None)

    # ------------------------------------------------------------------ hooks for arm-aware subclass
    def _proprio_extra(self) -> torch.Tensor | None:
        """Optional extra per-frame observation block (arm-aware subclass overrides)."""
        return None

    def _proprio_noise_extra(self) -> torch.Tensor | None:
        """Noise magnitude matching ``_proprio_extra`` (same dtype/device as base noise)."""
        return

    def _privileged_extra(self) -> torch.Tensor | None:
        """Optional extra privileged observation block."""
        return None

    def _arm_apply_action(self) -> None:
        """Called once per physics substep after the leg targets are written."""
        return

    def _arm_pre_physics_step(self) -> None:
        """Called once per env step before physics (arm action processing)."""
        return

    def _arm_reset(self, env_ids: torch.Tensor) -> None:
        return

    def _extra_reward_weights(self) -> dict:
        return {}

    def _extra_reward_rates(self) -> dict:
        return {}

    def _reset_non_leg_joints(self, env_ids: torch.Tensor) -> None:
        """Reset ALL non-leg joints (arm 1..6 + gripper fingers) to default pos / zero vel."""
        if self._non_leg_joint_ids_t.numel() == 0 or env_ids.numel() == 0:
            return
        robot = self._robot
        default_pos = _to_torch(robot.data.default_joint_pos)[:, self._non_leg_joint_ids_t]
        default_pos = default_pos[env_ids].clone().to(torch.float32)
        zeros = torch.zeros_like(default_pos)
        try:
            robot.write_joint_position_to_sim_index(
                position=default_pos, joint_ids=self._non_leg_joint_ids_t, env_ids=env_ids
            )
            robot.write_joint_velocity_to_sim_index(
                velocity=zeros, joint_ids=self._non_leg_joint_ids_t, env_ids=env_ids
            )
        except Exception:  # noqa: BLE001 - deprecated combined writer fallback
            robot.write_joint_state_to_sim(
                default_pos, zeros, joint_ids=self._non_leg_joint_ids_t, env_ids=env_ids
            )

    def _write_hold_targets(self, env_ids) -> None:
        """Set position targets of non-policy joints (arm/gripper) to their default pose."""
        if self._non_leg_joint_ids_t.numel() == 0:
            return
        defaults = _to_torch(self._robot.data.default_joint_pos)[:, self._non_leg_joint_ids_t]
        if env_ids is not None:
            defaults = defaults[env_ids]
        try:
            self._robot.set_joint_position_target_index(
                target=defaults.clone(), joint_ids=self._non_leg_joint_ids_t, env_ids=env_ids
            )
        except Exception:  # noqa: BLE001 - deprecated fallback
            self._robot.set_joint_position_target(
                defaults.clone(), joint_ids=self._non_leg_joint_ids, env_ids=env_ids
            )

    # ------------------------------------------------------------------ scene / reset
    def _setup_scene(self):
        # In Lab 3.0 InteractiveScene already instantiated every entity declared in Go2LocoSceneCfg.
        self._terrain = self.scene.terrain
        self._robot = self.scene.articulations["robot"]
        self._contact_sensor = self.scene.sensors["contact_sensor"]
        self._height_scanner = self.scene.sensors["height_scanner"]
        self._height_scanner_small = self.scene.sensors["height_scanner_small"]
        self._mid360 = self.scene.sensors["mid360"]

        self.num_terrain_rows = self.cfg.scene.terrain.terrain_generator.num_rows
        self.num_terrain_cols = self.cfg.scene.terrain.terrain_generator.num_cols
        print(f"Terrain rows: {self.num_terrain_rows}, cols: {self.num_terrain_cols}")

        # Assign every prefix of environment IDs according to configured terrain proportions.
        sub_terrains = self.cfg.scene.terrain.terrain_generator.sub_terrains
        terrain_order = list(sub_terrains)
        proportions = np.asarray([sub_terrains[name].proportion for name in terrain_order], dtype=np.float64)
        proportions /= proportions.sum()

        column_terrain_names = np.asarray(self._terrain.terrain_generator_class.terrain_names)[0, :, -1]
        columns_by_terrain = [np.flatnonzero(column_terrain_names == name) for name in terrain_order]
        for terrain_name, proportion, columns in zip(terrain_order, proportions, columns_by_terrain):
            if proportion > 0.0 and len(columns) == 0:
                raise RuntimeError(f"No terrain column was generated for subterrain '{terrain_name}'.")

        assigned_counts = np.zeros(len(terrain_order), dtype=np.int64)
        env_terrain_cols = np.empty(self.num_envs, dtype=np.int64)
        for env_id in range(self.num_envs):
            deficits = (env_id + 1) * proportions - assigned_counts
            terrain_idx = int(np.argmax(deficits))
            terrain_columns = columns_by_terrain[terrain_idx]
            env_terrain_cols[env_id] = terrain_columns[assigned_counts[terrain_idx] % len(terrain_columns)]
            assigned_counts[terrain_idx] += 1

        self._env_terrain_cols = torch.as_tensor(env_terrain_cols, device=self.device)
        self._terrain.env_origins[:] = self._terrain.terrain_origins[0, self._env_terrain_cols]
        self._terrain.terrain_levels[:] = 0
        self._height_scan_shape = (
            math.ceil(self.cfg.scene.height_scanner.pattern_cfg.size[0] / self.cfg.scene.height_scanner.pattern_cfg.resolution),
            math.ceil(self.cfg.scene.height_scanner.pattern_cfg.size[1] / self.cfg.scene.height_scanner.pattern_cfg.resolution),
        )
        print("Height scan shape:", self._height_scan_shape)

    def _command_curriculum_mask(self) -> torch.Tensor:
        """Envs whose commands and terrain curriculum follow the JEPLO schedule (all by default)."""
        return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._previous_previous_actions.copy_(self._previous_actions)
        self._previous_actions.copy_(self._actions)
        self._actions = actions.clone()
        active = self._command_curriculum_mask()
        if not bool(active.any()):
            self._arm_pre_physics_step()
            return

        self._cmd_resample_accums[active] += self.step_dt
        self._reset_speed((self._cmd_resample_accums >= self._cmd_resample_intervals) & active)
        in_place = self._ui_in_place_rotation & active
        if self.cfg.is_play_env and torch.any(in_place):
            self._cmd_in_place_rotation[in_place] = True
            self._cmd_in_place_ang_vel[in_place] = self._ui_in_place_ang_vel[in_place]

        update_direct_command_max_distance(
            self._max_move_distance,
            _to_torch(self._robot.data.root_pos_w)[:, :2],
            self._terrain.env_origins[:, :2],
            self._direct_command_terrain_mask & active,
        )

        root_pos_w = _to_torch(self._robot.data.root_pos_w)
        root_quat_w = _to_torch(self._robot.data.root_quat_w)
        waypoint_mask = self._waypoint_command_terrain_mask & active
        dist_to_goals = torch.norm(self._cmd_goal_w[:, :2] - root_pos_w[:, :2], dim=1)
        goal_reached = (dist_to_goals < 0.5) & waypoint_mask
        self._env_next_goals_idx[goal_reached] += 1
        clipped_next_goals_idx = self._env_next_goals_idx.clip(min=0, max=self._terrain_goals.shape[2] - 1)
        self._cmd_goal_w[goal_reached] = self._env_goals[torch.arange(self.num_envs), clipped_next_goals_idx, :][
            goal_reached
        ]

        self._cmd_goal_b = math_utils.quat_apply_inverse(
            math_utils.yaw_quat(root_quat_w), self._cmd_goal_w - root_pos_w
        )
        goal_dir = self._cmd_goal_b[:, :2] / (torch.norm(self._cmd_goal_b[:, :2], dim=1, keepdim=True) + 1e-6)
        goal_angle_b = torch.atan2(goal_dir[:, 1], goal_dir[:, 0])
        desired_yaw_error = math_utils.wrap_to_pi(goal_angle_b + self._cmd_heading_offset)
        desired_yaw_rate = desired_yaw_error.clip(min=-1.0, max=1.0)

        self._cmd_lin_vel[waypoint_mask, :] = goal_dir[waypoint_mask] * self._cmd_speed[waypoint_mask]
        self._cmd_ang_vel[waypoint_mask, 0] = desired_yaw_rate[waypoint_mask]

        dist_to_goal = torch.norm(self._cmd_goal_b[:, :2], dim=1)
        stopped_at_goal = (dist_to_goal < 0.5) & waypoint_mask
        self._cmd_lin_vel[stopped_at_goal, :] = 0.0
        self._cmd_ang_vel[stopped_at_goal, :] = 0.0

        in_place_cmd = self._cmd_in_place_rotation & active
        self._cmd_lin_vel[in_place_cmd, :] = 0.0
        self._cmd_ang_vel[in_place_cmd, 0] = self._cmd_in_place_ang_vel[in_place_cmd]

        self._arm_pre_physics_step()

    def _apply_action(self):
        default_leg = _to_torch(self._robot.data.default_joint_pos)[:, self._leg_joint_ids_t]
        joint_pos_target = self._actions * self.cfg.action_scale + default_leg + self._motor_zero_offset
        joint_pos_target = joint_pos_target.clamp(*self.cfg.action_target_clip)
        if hasattr(self._robot, "set_joint_position_target_index"):
            self._robot.set_joint_position_target_index(target=joint_pos_target, joint_ids=self._leg_joint_ids_t)
        else:  # Lab 2.x fallback
            self._robot.set_joint_position_target(joint_pos_target, joint_ids=self._leg_joint_ids)
        self._arm_apply_action()

    # ------------------------------------------------------------------ observations
    def _contact_forces_19(self) -> torch.Tensor:
        """19-D JEPLO-order contact force norms by name (Head_* zero-filled on fused USD)."""
        forces = _to_torch(self._contact_sensor.data.net_forces_w)
        norms = torch.norm(forces[:, :, :], dim=-1)
        out = torch.zeros(self.num_envs, len(JEPLO_CONTACT_BODY_NAMES), device=self.device, dtype=norms.dtype)
        if self._contact_force_valid.numel() > 0:
            out[:, self._contact_force_valid] = norms[:, self._contact_force_src]
        return out

    def _arm_contact_forces(self) -> torch.Tensor:
        """2-D arm-body contact force norms (base_link, eef_link), zero-filled when absent."""
        forces = _to_torch(self._contact_sensor.data.net_forces_w)
        norms = torch.norm(forces[:, :, :], dim=-1)
        out = torch.zeros(self.num_envs, len(ARM_CONTACT_BODY_NAMES), device=self.device, dtype=norms.dtype)
        if self._arm_contact_force_valid.numel() > 0:
            out[:, self._arm_contact_force_valid] = norms[:, self._arm_contact_force_src]
        return out

    def _proprio_frame(self) -> torch.Tensor:
        """JEPLO 45-D proprio frame (plus subclass extras)."""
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
                self._actions * 0.1,
            ],
            dim=-1,
        )
        extra = self._proprio_extra()
        if extra is not None:
            frame = torch.cat([frame, extra], dim=-1)
        return frame

    def _proprio_noise(self, like: torch.Tensor) -> torch.Tensor:
        noise = torch.cat(
            [
                torch.ones(3, device=self.device) * 0.05,
                torch.ones(3, device=self.device) * 0.05,
                torch.zeros(3, device=self.device),
                torch.ones(12, device=self.device) * 0.01,
                torch.ones(12, device=self.device) * 0.01,
                torch.zeros(self._num_actions, device=self.device),
            ],
            dim=0,
        ).to(device=self.device, dtype=like.dtype)
        extra = self._proprio_noise_extra()
        if extra is not None:
            noise = torch.cat([noise, extra.to(device=self.device, dtype=like.dtype)], dim=0)
        return noise

    def _apply_arm_occlusion_mask(self, depth_image: torch.Tensor) -> torch.Tensor:
        """Mask arm-occluded depth pixels to the JEPLO no-hit value (1.0); no-op when flag is false."""
        if not self._arm_occlusion_masker.enabled:
            return depth_image
        arm_pos = _to_torch(self._robot.data.joint_pos)[:, self._arm_joint_ids_t]
        if arm_pos.shape[1] != len(self._arm_joint_names):
            raise RuntimeError("arm joint id order mismatch for arm occlusion mask")
        # Map BY NAME (joint order from the articulation is interleaved).
        arm_by_name = {name: arm_pos[:, i] for i, name in enumerate(self._arm_joint_names)}
        return self._arm_occlusion_masker.apply(depth_image, arm_by_name)

    def _get_observations(self, pure: bool = False) -> dict:
        feet_contact = torch.norm(
            _to_torch(self._contact_sensor.data.net_forces_w)[:, self._feet_ids_cs, :], dim=-1
        ) > 0.1
        feet_contact = feet_contact.float()
        contact_forces = self._contact_forces_19()

        scan_hits_w = _to_torch(self._height_scanner.data.ray_hits_w)
        root_pos_w = _to_torch(self._robot.data.root_pos_w)
        height_data = height_scan_features(scan_hits_w, root_pos_w)

        foot_pos_w = _to_torch(self._robot.data.body_pos_w)[:, self._feet_ids_bd, :]
        xy_dist = torch.norm(foot_pos_w[:, :, None, :2] - scan_hits_w[:, None, :, :2], dim=-1)
        nearest_idx = xy_dist.argmin(dim=-1)
        terrain_z = torch.gather(scan_hits_w[:, :, 2].nan_to_num(nan=-100.0), dim=1, index=nearest_idx)
        if not pure:
            self._foot_clearance = (foot_pos_w[:, :, 2] - terrain_z).clamp(min=0.0)

        self._spherical_depth_gen.update(self.common_step_counter)
        if self.common_step_counter % self.cfg.depth_update_freq == 0:
            depth_image = self._spherical_depth_gen.get_depth_image()
            depth_image = self._apply_arm_occlusion_mask(depth_image)
            self._depth_buffer = torch.cat([self._depth_buffer[:, 1:, :, :], depth_image[:, None, :, :]], dim=1)

        flat_terrain = self._flat_terrain_mask.to(device=self.device)
        terrain_flat_one_hot = torch.stack([flat_terrain, ~flat_terrain], dim=-1).float()
        proprio_buf = self._proprio_frame()
        noise_buf = self._proprio_noise(proprio_buf)
        noisy_proprio_buf = proprio_buf + (torch.rand_like(proprio_buf) * 2.0 - 1.0) * noise_buf
        obs_buffer = torch.cat([noisy_proprio_buf[:, None, :], self._obs_buffer[:, :-1, :]], dim=1)
        if not pure:
            self._obs_buffer = torch.cat([noisy_proprio_buf[:, None, :], self._obs_buffer[:, :-1, :]], dim=1)

        robot = self._robot
        # Leg-only 12-D vector in policy joint order (GO2_ARX5_CFG has 20 joints: 12 legs + arm/fingers).
        applied_torque = _to_torch(robot.data.applied_torque)[:, self._leg_joint_ids_t]
        if applied_torque.shape[1] != len(POLICY_JOINT_NAMES):
            raise RuntimeError(
                f"applied_torque leg slice width {applied_torque.shape[1]} != {len(POLICY_JOINT_NAMES)}"
            )
        try:
            stiffness = _to_torch(robot.actuators["base_legs"].stiffness)[:, 0:1]
            damping = _to_torch(robot.actuators["base_legs"].damping)[:, 0:1]
        except Exception:  # noqa: BLE001 - fall back to articulation data
            stiffness = _to_torch(robot.data.joint_stiffness)[:, self._leg_joint_ids_t[0:1]]
            damping = _to_torch(robot.data.joint_damping)[:, self._leg_joint_ids_t[0:1]]

        priv = torch.cat(
            [
                _to_torch(robot.data.root_com_lin_vel_b),  # 3
                self._foot_clearance,  # 4
                feet_contact,  # 4
                terrain_flat_one_hot,  # 2
                contact_forces * 0.01,  # 19
                applied_torque * 0.01,  # 12
                stiffness * 0.01,  # 1
                damping * 0.25,  # 1
                self._physics_parameters,  # 3
                self._delta_masses * 0.2,  # 1
            ],
            dim=-1,
        )
        extra_priv = self._privileged_extra()
        if extra_priv is not None:
            priv = torch.cat([priv, extra_priv.to(device=self.device, dtype=priv.dtype)], dim=-1)

        obs_buf = torch.cat(
            [
                obs_buffer.reshape(self.num_envs, -1),
                height_data,
                priv,
                proprio_buf,  # noise-free current proprioception for the critic only
            ],
            dim=-1,
        )
        depth_buf = self._depth_buffer[:, : self.cfg.num_depth_stack, :, :]
        if obs_buf.shape[1] != self.cfg.observation_space:
            raise RuntimeError(f"Expected obs: {self.cfg.observation_space}, got {obs_buf.shape[1]}")
        return {"policy": obs_buf, "depth": depth_buf}

    # ------------------------------------------------------------------ rewards / dones / reset
    def _setup_rewards(self):
        self._terrain_names = self._terrain.terrain_generator_class.terrain_names
        self._env_terrain_names = self._terrain_names[
            self._terrain.terrain_levels.cpu().numpy(), self._env_terrain_cols.cpu().numpy()
        ]
        self._non_flat_terrain_mask = torch.from_numpy(self._env_terrain_names != "parkour_flat")[:, -1].to(self.device)
        self._gap_terrain_mask = torch.from_numpy(self._env_terrain_names[:, -1] == "parkour_gap").to(self.device)
        self._reduced_lin_vel_z_terrain_mask = torch.from_numpy(
            np.isin(self._env_terrain_names[:, -1], ("parkour_box", "parkour_discrete_obstacles", "parkour_gap"))
        ).to(self.device)
        self._non_flat_direct_command_terrain_mask = torch.from_numpy(
            np.isin(self._env_terrain_names[:, -1], DIRECT_COMMAND_TERRAIN_NAMES[1:])
        ).to(self.device)
        self._flat_terrain_mask = ~self._non_flat_terrain_mask
        self._direct_command_terrain_mask = self._flat_terrain_mask | self._non_flat_direct_command_terrain_mask
        self._waypoint_command_terrain_mask = ~self._direct_command_terrain_mask

    def _get_rewards(self) -> torch.Tensor:
        command = torch.cat([self._cmd_lin_vel, self._cmd_ang_vel], dim=-1)
        robot = self._robot
        root_pos_w = _to_torch(robot.data.root_pos_w)
        joint_pos = _to_torch(robot.data.joint_pos)
        default_joint_pos = _to_torch(robot.data.default_joint_pos)
        measured_base_height = base_height(
            root_pos_w,
            _to_torch(self._height_scanner_small.data.ray_hits_w),
            self.cfg.rewards.base_height_target,
        )
        soft_limits = _to_torch(robot.data.soft_joint_pos_limits)
        out_of_limits = -(joint_pos - soft_limits[:, :, 0]).clip(max=0.0)
        out_of_limits += (joint_pos - soft_limits[:, :, 1]).clip(min=0.0)

        root_lin_vel_b = _to_torch(robot.data.root_lin_vel_b)
        root_ang_vel_b = _to_torch(robot.data.root_ang_vel_b)
        joint_acc = _to_torch(robot.data.joint_acc)
        joint_vel = _to_torch(robot.data.joint_vel)
        applied_torque = _to_torch(robot.data.applied_torque)
        reward_rates = {
            "track_lin_vel_xy_exp": track_lin_vel_xy_exp(command, _to_torch(robot.data.root_com_lin_vel_b)),
            "track_ang_vel_z_exp": track_ang_vel_z_exp(command, root_ang_vel_b),
            "lin_vel_z_l2": torch.square(root_lin_vel_b[:, 2]),
            "ang_vel_xy_l2": torch.sum(torch.square(root_ang_vel_b[:, :2]), dim=1),
            "joint_acc_l2": torch.sum(torch.square(joint_acc[:, self._leg_joint_ids_t]), dim=1),
            "joint_power": torch.sum(torch.abs(joint_vel[:, self._leg_joint_ids_t] * applied_torque[:, self._leg_joint_ids_t]), dim=1),
            "joint_torques_l2": torch.sum(torch.square(applied_torque[:, self._leg_joint_ids_t]), dim=1),
            "base_height_l2": torch.square(measured_base_height - self.cfg.rewards.base_height_target)
            * (~self._gap_terrain_mask),
            "action_rate_l2": torch.sum(torch.square(self._actions - self._previous_actions), dim=1),
            "action_smoothness_l2": action_smoothness_l2(
                self._actions, self._previous_actions, self._previous_previous_actions
            ),
            "undesired_contacts": undesired_contacts(
                _to_torch(self._contact_sensor.data.net_forces_w_history)[:, :, self._undesired_contact_body_ids_cs],
                self.cfg.rewards.undesired_contact_threshold,
            ),
            "joint_pos_limits": torch.sum(out_of_limits[:, self._leg_joint_ids_t], dim=1),
            "feet_regulation": feet_regulation(
                _to_torch(robot.data.body_pos_w)[:, self._feet_ids_bd],
                root_pos_w,
                _to_torch(robot.data.body_lin_vel_w)[:, self._feet_ids_bd],
                measured_base_height,
                self.cfg.sim.gravity,
                self.cfg.rewards.base_height_target,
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
        reward_rates.update(self._extra_reward_rates())

        reward_buf = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        for name, rate in reward_rates.items():
            weight = self._reward_weights.get(name, 0.0)
            if weight == 0.0:
                continue
            value = rate * weight * self.step_dt
            reward_buf += value
            self._episode_sums[name] += value
        return reward_buf

    def _update_reward_weights(self) -> None:
        iteration = self.common_step_counter // 24
        cfg = self.cfg.rewards
        self._reward_weights["lin_vel_z_l2"] = linear_schedule(
            iteration,
            cfg.lin_vel_z_l2_initial,
            cfg.lin_vel_z_l2_final,
            cfg.lin_vel_z_l2_start_iteration,
            cfg.lin_vel_z_l2_end_iteration,
        )
        self._reward_weights["base_height_l2"] = linear_schedule(
            iteration,
            cfg.base_height_l2_initial,
            cfg.base_height_l2_final,
            cfg.base_height_l2_start_iteration,
            cfg.base_height_l2_end_iteration,
        )

    def get_curriculum_state(self) -> dict:
        return {
            "common_step_counter": int(self.common_step_counter),
            "terrain_levels": self._terrain.terrain_levels.detach().cpu(),
        }

    def load_curriculum_state(self, state: dict) -> None:
        common_step_counter = int(state["common_step_counter"])
        if common_step_counter < 0:
            raise ValueError("common_step_counter must be non-negative.")
        self.common_step_counter = common_step_counter
        terrain_levels = state.get("terrain_levels")
        if terrain_levels is not None:
            terrain_levels = torch.as_tensor(
                terrain_levels, dtype=self._terrain.terrain_levels.dtype, device=self.device
            )
            if terrain_levels.shape == self._terrain.terrain_levels.shape:
                if torch.any((terrain_levels < 0) | (terrain_levels >= self.num_terrain_rows)):
                    raise ValueError("Checkpoint contains invalid terrain curriculum levels.")
                self._terrain.terrain_levels.copy_(terrain_levels)
                self._terrain.env_origins.copy_(
                    self._terrain.terrain_origins[self._terrain.terrain_levels, self._env_terrain_cols]
                )
                self._env_goals = self._terrain_goals[
                    self._terrain.terrain_levels, self._env_terrain_cols, :, :
                ].clone()
                all_envs = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                self._apply_goal_y_shifts(all_envs)
                self._setup_rewards()
            else:
                print(
                    "[WARNING] Not restoring terrain curriculum because the checkpoint has "
                    f"{terrain_levels.numel()} environments but the current run has {self.num_envs}."
                )
        self._first_reset = True
        self.reset()

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        reach_goal_cutoff = (
            self._env_next_goals_idx >= self._terrain.terrain_generator_class.num_goals
        ) & self._waypoint_command_terrain_mask
        time_out |= reach_goal_cutoff
        root_pos_w = _to_torch(self._robot.data.root_pos_w)
        root_quat_w = _to_torch(self._robot.data.root_quat_w)
        roll, pitch, _ = math_utils.euler_xyz_from_quat(root_quat_w)
        roll_cutoff = torch.abs(math_utils.wrap_to_pi(roll)) > 1.5
        pitch_cutoff = torch.abs(math_utils.wrap_to_pi(pitch)) > 1.5
        height_cutoff = root_pos_w[:, 2] < -5.0
        died = roll_cutoff | pitch_cutoff | height_cutoff
        self._reset_buf[:] = died
        self._terminal_obs[:] = self._get_observations(pure=True)["policy"]
        return died, time_out

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        env_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        env_mask[env_ids] = True
        self._update_reward_weights()
        self._obs_buffer[env_ids, ...] = 0.0

        if not self._first_reset:
            curriculum_ids = env_ids[self._command_curriculum_mask()[env_ids]]
            if curriculum_ids.numel() > 0:
                num_goals = self._terrain.terrain_generator_class.num_goals
                goals_covered = self._env_next_goals_idx[curriculum_ids]
                move_up = goals_covered >= num_goals
                move_down = goals_covered * 2 < num_goals
                direct_resets = self._direct_command_terrain_mask[curriculum_ids]
                if torch.any(direct_resets):
                    direct_env_ids = curriculum_ids[direct_resets]
                    terrain_cfg = self.cfg.scene.terrain.terrain_generator
                    sub_terrain_border_width = terrain_cfg.sub_terrain_border_width or 0.0
                    terrain_length = max(0.0, terrain_cfg.size[0] - 2.0 * sub_terrain_border_width)
                    direct_move_up, direct_move_down = direct_command_curriculum_moves(
                        self._max_move_distance[direct_env_ids],
                        self._commands_xy_accumulation[direct_env_ids],
                        terrain_length,
                        self.cfg.cmd_resample_interval[0],
                        self._cmd_not_zero_out_prob[0],
                    )
                    move_up[direct_resets] = direct_move_up
                    move_down[direct_resets] = direct_move_down
                self._terrain.terrain_levels[curriculum_ids] += 1 * move_up - 1 * move_down
                self._terrain.terrain_levels[curriculum_ids] = torch.where(
                    self._terrain.terrain_levels[curriculum_ids] >= self.num_terrain_rows,
                    torch.randint_like(self._terrain.terrain_levels[curriculum_ids], self.num_terrain_rows),
                    torch.clip(self._terrain.terrain_levels[curriculum_ids], 0),
                )
                self._terrain.env_origins[curriculum_ids, :] = self._terrain.terrain_origins[
                    self._terrain.terrain_levels[curriculum_ids], self._env_terrain_cols[curriculum_ids], :
                ]
                self._env_goals[curriculum_ids, :, :] = self._terrain_goals[
                    self._terrain.terrain_levels[curriculum_ids], self._env_terrain_cols[curriculum_ids], :, :
                ]
                shift_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                shift_mask[curriculum_ids] = True
                self._apply_goal_y_shifts(shift_mask)
        else:
            self._first_reset = False

        self._commands_xy_accumulation[env_ids] = 0.0
        self._max_move_distance[env_ids] = 0.0

        super()._reset_idx(env_ids)
        self._reset_non_leg_joints(env_ids)
        self._write_hold_targets(env_ids)

        # Gain curriculum (starts after iteration 5000): applied to the LEG actuator tensors only
        # (explicit UnitreeActuator model; never the articulation/sim stiffness writers).
        training_iteration = self.common_step_counter // 24
        gain_curriculum_progress = min(max((training_iteration - 5000) / 5000, 0.0), 1.0)
        if self.cfg.is_play_env:
            gain_curriculum_progress = 1.0
        stiffness_center = 25.0 + 5.0 * gain_curriculum_progress
        damping_center = 0.5 + 0.5 * gain_curriculum_progress
        gain_half_range = 0.1 + 0.2 * gain_curriculum_progress
        gain_scale_min = 1.0 - gain_half_range
        gain_scale_width = 2.0 * gain_half_range
        kp = stiffness_center * (
            torch.rand(len(env_ids), len(self._leg_joint_ids), device=self.device) * gain_scale_width + gain_scale_min
        )
        kd = damping_center * (
            torch.rand(len(env_ids), len(self._leg_joint_ids), device=self.device) * gain_scale_width + gain_scale_min
        )
        self._write_leg_gains(env_ids, kp, kd)

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0
        self._previous_previous_actions[env_ids] = 0.0
        self._invalidate_prob_scale[env_ids] = math_utils.sample_uniform(0.0, 2.0, len(env_ids), self.device)
        self._occlusion_level[env_ids] = math_utils.sample_uniform(0.0, 0.4, len(env_ids), device=self.device)
        self._spherical_depth_gen.set_occlusion_level(env_ids, self._occlusion_level[env_ids])

        self._reset_goals(env_mask)
        self._reset_speed(env_mask)
        self._arm_reset(env_ids)

        extras = {}
        for key in self._episode_sums:
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        extras["Episode_Termination/died"] = torch.count_nonzero(self.reset_terminated[env_ids]).item()
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids]).item()
        extras["Episode/average_speed"] = torch.mean(_to_torch(self._robot.data.root_com_lin_vel_b).norm(dim=1))
        extras["Episode/average_terrain_level"] = torch.mean(self._terrain.terrain_levels.to(torch.float))
        extras["Episode/max_terrain_level"] = torch.max(self._terrain.terrain_levels.to(torch.float))
        for terrain_name in self.cfg.scene.terrain.terrain_generator.sub_terrains:
            mask = (self._env_terrain_names == terrain_name)[:, -1]
            extras[f"Episode/avg_terrain_level_{terrain_name}"] = torch.mean(
                self._terrain.terrain_levels[mask].to(torch.float)
            )
        # Leg gains live on the explicit actuator group tensors (NOT the articulation sim data).
        try:
            leg_actuator = self._robot.actuators["base_legs"]
            kp_all = _to_torch(leg_actuator.stiffness)
            kd_all = _to_torch(leg_actuator.damping)
        except Exception:  # noqa: BLE001 - fallback for implicit actuator backends
            kp_all = _to_torch(self._robot.data.joint_stiffness)[:, self._leg_joint_ids_t]
            kd_all = _to_torch(self._robot.data.joint_damping)[:, self._leg_joint_ids_t]
        extras["Episode/max_kp"] = torch.max(kp_all).item()
        extras["Episode/max_kd"] = torch.max(kd_all).item()
        extras["Episode/min_kp"] = torch.min(kp_all).item()
        extras["Episode/min_kd"] = torch.min(kd_all).item()
        self.extras["log"] = extras

    def _write_leg_gains(self, env_ids: torch.Tensor, kp: torch.Tensor, kd: torch.Tensor) -> None:
        """Write leg gain curriculum/randomisation to the explicit actuator tensors only.

        Lab 3.0 explicit actuators (UnitreeActuator) compute torques from
        ``actuator.stiffness`` / ``actuator.damping``; the articulation sim writers do not reach
        them and would instead enable a PhysX PD drive on the leg DOFs.  The property getter
        returns the construction tensor for explicit actuators, so slice assignment mutates it
        in place (JEPLO go2_loco_env.py:928-936 does the same).
        """
        robot = self._robot
        actuator = robot.actuators["base_legs"]
        actuator.stiffness[env_ids, :] = kp.to(device=actuator.stiffness.device, dtype=actuator.stiffness.dtype)
        actuator.damping[env_ids, :] = kd.to(device=actuator.damping.device, dtype=actuator.damping.dtype)

    def _reset_goals(self, masks: torch.Tensor | None = None):
        if masks is None:
            masks = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        masks = masks.reshape(-1)  # squeeze() would drop the only axis of a one-robot scene
        if torch.count_nonzero(masks).item() == 0:
            return
        self._env_next_goals_idx[masks] = 0
        self._cmd_goal_w[masks, :] = self._env_goals[masks, self._env_next_goals_idx[masks], :]

    def _apply_goal_y_shifts(self, masks: torch.Tensor):
        masks = masks.reshape(-1)  # squeeze() would drop the only axis of a one-robot scene
        env_ids = masks.nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        shift_ranges = self._terrain_goal_y_shift_ranges[
            self._terrain.terrain_levels[env_ids], self._env_terrain_cols[env_ids], :
        ]
        choice = torch.randint(0, 3, shift_ranges.shape, device=self.device)
        multiplier = (choice - 1).float()
        multiplier *= 0.2
        terrain_names = self._terrain.terrain_generator_class.terrain_names[
            self._terrain.terrain_levels[env_ids].cpu().numpy(), self._env_terrain_cols[env_ids].cpu().numpy()
        ]
        discrete_obstacles = torch.from_numpy(terrain_names[:, -1] == "parkour_discrete_obstacles").to(self.device)
        if torch.any(discrete_obstacles):
            multiplier[discrete_obstacles, :] = torch.randint(
                0, 2, shift_ranges[discrete_obstacles].shape, device=self.device
            ).float()
        random_shifts = multiplier * shift_ranges
        self._env_goals[env_ids, :, 1] += random_shifts

    def _reset_speed(self, masks: torch.Tensor | None = None):
        if masks is None:
            masks = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        masks = masks.reshape(-1)  # squeeze() would drop the only axis of a one-robot scene
        num_resets = torch.count_nonzero(masks).item()
        if num_resets == 0:
            return
        self._cmd_speed[masks, 0] = (
            math_utils.sample_uniform(0.5, 1.0, num_resets, self.device)
            * (math_utils.sample_uniform(0.0, 1.0, num_resets, self.device) < 0.95).float()
        )
        direct_resets = masks & self._direct_command_terrain_mask
        num_direct_resets = torch.count_nonzero(direct_resets).item()
        if num_direct_resets > 0:
            direct_commands = math_utils.sample_uniform(
                self._cmd_commands_low, self._cmd_commands_high, (num_direct_resets, 3), self.device
            )
            linear_signs = torch.where(
                torch.rand(num_direct_resets, 2, device=self.device) < 0.5, -1.0, 1.0
            )
            direct_commands[:, :2] *= linear_signs
            direct_commands *= (
                torch.rand(num_direct_resets, 3, device=self.device) < self._cmd_not_zero_out_prob
            ).float()
            self._cmd_lin_vel[direct_resets, :] = direct_commands[:, :2]
            self._cmd_ang_vel[direct_resets, 0] = direct_commands[:, 2]

        self._cmd_in_place_rotation[masks] = False
        self._cmd_in_place_ang_vel[masks] = 0.0
        if self.common_step_counter // 24 >= 1000:
            in_place_resets = masks & self._direct_command_terrain_mask
            num_in_place_resets = torch.count_nonzero(in_place_resets).item()
            if num_in_place_resets > 0:
                self._cmd_in_place_rotation[in_place_resets] = torch.rand(num_in_place_resets, device=self.device) < 0.2
            rotation_resets = masks & self._cmd_in_place_rotation
            num_rotation_resets = torch.count_nonzero(rotation_resets).item()
            if num_rotation_resets > 0:
                self._cmd_in_place_ang_vel[rotation_resets] = math_utils.sample_uniform(
                    -2.0, 2.0, num_rotation_resets, self.device
                )
                self._cmd_lin_vel[rotation_resets, :] = 0.0
                self._cmd_ang_vel[rotation_resets, 0] = self._cmd_in_place_ang_vel[rotation_resets]

        if num_direct_resets > 0:
            self._commands_xy_accumulation[direct_resets] += self._cmd_lin_vel[direct_resets]

        self._cmd_resample_intervals[masks] = math_utils.sample_uniform(
            self.cfg.cmd_resample_interval[0], self.cfg.cmd_resample_interval[1], (num_resets, 1), self.device
        )
        self._cmd_resample_accums[masks] = torch.zeros(num_resets, 1, device=self.device)
        flat_resets = masks & self._flat_terrain_mask.to(masks.device)
        num_flat = torch.count_nonzero(flat_resets).item()
        if num_flat > 0:
            self._cmd_heading_offset[flat_resets] = math_utils.sample_uniform(
                -torch.pi, torch.pi, num_flat, self.device
            )
        non_flat_resets = masks & self._non_flat_terrain_mask.to(masks.device)
        self._cmd_heading_offset[non_flat_resets] = 0.0
        self._cmd_heading_offset[:] = 0.0

    # ------------------------------------------------------------------ helpers / interface
    def get_sensor_size(self):
        pcfg = self.cfg.scene.mid360.pattern_cfg
        return (pcfg.vertical_num_rays, pcfg.horizontal_num_rays, self.cfg.num_depth_stack)

    def get_height_map_size(self):
        return self._height_map_shape

    def get_terminal_observations(self):
        return self._terminal_obs

    def set_predicted_height_map(self, pred_height_map: torch.Tensor):
        self._pred_height_map = pred_height_map


__all__ = ["DIRECT_COMMAND_TERRAIN_NAMES", "Go2LocoEnv"]
