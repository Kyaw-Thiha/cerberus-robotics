"""Loader, validation and content hash for the whole-body task configs."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR: Path = Path(__file__).with_name("configs")

_TOP = {
    "schema",
    "name",
    "switches",
    "observation",
    "robot",
    "targets",
    "commands",
    "stages",
    "disturbances",
    "rewards",
}
_TOP_OPTIONAL_KEYS = {"ground", "body_commands", "arm_gravity"}
_ARM_GRAVITY_KEYS = {"ramp_updates"}
_GROUND_KEYS = {"hard_share", "hard_terrains", "flat_terrain", "stowed_jitter_rad"}
_GROUND_OPTIONAL_KEYS = {"arm_mode"}
_BODY_COMMAND_KEYS = {
    "roll_rad",
    "pitch_rad",
    "height_m",
    "resample_interval_s",
    "move_duration_s",
}
_SWITCH_KEYS = {
    "hand_goal_seen",
    "hand_rewards",
    "arm_driver",
    "terrain_sensor",
    "network",
    "warm_start",
    "reward_table",
    "arm_gravity_compensation",
}
_OBS_KEYS = {"nominal_base_height_m", "history_length"}
_ROBOT_KEYS = {
    "leg_action_scale",
    "arm_action_scale",
    "arm_joint_names",
    "arm_offset",
    "arm_soft_limits",
    "leg_gains",
}
_TARGET_KEYS = {
    "resample_interval_s",
    "move_duration_s",
    "reachable",
    "low",
    "high",
    "radius_m",
    "psi_deg",
    "orientation_deg",
    "x_min_m",
    "body_box_min_m",
    "body_box_max_m",
    "body_box_margin_m",
    "max_tries",
    "pool_npz",
    "look_pose_file",
    "floor",
}
_TARGET_OPTIONAL_KEYS = {"pool_npz", "look_pose_file", "floor"}
_FLOOR_TARGET_KEYS = {"height_m", "radius_m", "psi_deg", "orientation_deg"}
_REACHABLE_TARGET_KEYS = {"position_radius_m", "rotation_radius_deg"}
_REACHABLE_TARGET_OPTIONAL_KEYS = {"joint1_limit_deg"}
_STAGE_KEYS = {
    "standing_share",
    "speed_max_mps",
    "standing_families",
    "moving_families",
    "payload_probability",
    "pushes",
    "hand_forces",
}
_STAGES_KEYS = {
    "order",
    "advance_no_fall_rate",
    "max_stage_time_h",
    "full_disturbance_start_fraction",
    "long_start",
    "short",
    "slow",
    "reach",
    "full",
}
_COMMAND_KEYS = {
    "resample_interval_s",
    "stop_rate_hz",
    "stop_duration_s",
    "vy_scale",
    "yaw_rate_max_rad_s",
}
_COMMAND_OPTIONAL_KEYS = {"slow_practice"}
_SLOW_PRACTICE_KEYS = {"share", "speed_mps", "straight_share"}
_DISTURBANCE_KEYS = {
    "payload_mass_kg",
    "hand_force_probability",
    "hand_force_max_n",
    "hand_force_interval_s",
    "hand_force_duration_s",
}
_REWARD_KEYS = {
    "step_dt",
    "height_band_standing_m",
    "base_height_target_m",
    "hand_pose_tracking",
    "base_tilt_tolerance",
    "arm_contact",
    "paper_params",
    "tables",
}
_REWARD_OPTIONAL_KEYS = {
    "hand_position_tracking",
    "hand_angle_tracking",
    "level_body",
    "body_commands",
    "track_lin_vel_xy_narrow",
    "body_height_tracking",
}
_NARROW_SPEED_KEYS = {"amplitude", "width_mps"}
_NARROW_SPEED_OPTIONAL_KEYS = {"flat_walking", "flat_walking_amplitude"}
_HAND_POSITION_KEYS = {"wide_amplitude", "wide_scale_m", "narrow_amplitude", "narrow_scale_m"}
_HAND_ANGLE_KEYS = {"wide_amplitude", "wide_scale_rad", "narrow_amplitude", "narrow_scale_rad"}
_LEVEL_BODY_KEYS = {"off_when_standing_families"}
_REWARD_BODY_COMMAND_KEYS = {"roll_pitch_std_rad"}
_BODY_HEIGHT_TRACKING_KEYS = {"cap_m"}
_PAPER_PARAM_KEYS = {
    "planar_vel_std",
    "yaw_rate_std",
    "feet_air_time_threshold",
    "undesired_contact_threshold",
    "gait_frequency_hz",
    "stance_fraction",
    "swing_clearance_m",
    "gait_force_sigma_n",
    "gait_velocity_sigma_mps",
}
_FAMILIES = {"reachable", "low", "high", "stowed", "floor", "look"}
_JEPLO_TABLE_TERMS = {
    "track_lin_vel_xy_exp",
    "track_lin_vel_xy_narrow",
    "track_ang_vel_z_exp",
    "lin_vel_z_l2",
    "ang_vel_xy_l2",
    "joint_acc_l2",
    "joint_power",
    "joint_torques_l2",
    "base_height_l2",
    "action_rate_l2",
    "action_smoothness_l2",
    "undesired_contacts",
    "joint_pos_limits",
    "feet_regulation",
    "hip_pos_penalty_l1",
    "joint_pos_penalty_l1",
    "hand_pose_tracking",
    "hand_position_tracking",
    "hand_angle_tracking",
    "level_body",
    "level_roll_hard",
    "body_roll_pitch_tracking",
    "body_height_tracking",
    "feet_on_ground",
    "base_tilt_tolerance",
    "arm_action_rate",
    "arm_torque",
    "arm_acc",
    "arm_joint_limits",
    "arm_contact",
    "foot_sliding",
}
_PAPER_TABLE_TERMS = {
    "planar_velocity_tracking",
    "yaw_rate_tracking",
    "end_effector_pose_tracking",
    "feet_air_time",
    "gait_contact_force_shaping",
    "gait_contact_velocity_shaping",
    "swing_foot_clearance_error",
    "flat_base_orientation",
    "leg_posture_deviation_during_locomotion",
    "foot_contact_during_manipulation",
    "standing_leg_posture_deviation",
    "base_tilt_tolerance_during_manipulation",
    "base_height_error",
    "vertical_base_velocity",
    "base_roll_pitch_rate",
    "leg_action_rate",
    "arm_action_rate",
    "leg_torque",
    "rear_hip_torque_extra",
    "arm_torque",
    "leg_joint_acc",
    "arm_acc",
    "undesired_body_contacts",
    "foot_sliding",
    "leg_joint_limits",
    "arm_joint_limits",
}
_TABLE_TERMS = {"jeplo_plus_hand": _JEPLO_TABLE_TERMS, "paper": _PAPER_TABLE_TERMS}


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ValueError(message)


def _check_keys(node: Any, allowed: set[str], path: str) -> None:
    _require(isinstance(node, Mapping), f"{path} must be a mapping")
    unknown = sorted(set(node) - allowed)
    _require(not unknown, f"unknown config key(s) at {path}: {unknown}")
    missing = sorted(allowed - set(node))
    _require(not missing, f"missing config key(s) at {path}: {missing}")


def _check_optional_keys(node: Any, required: set[str], optional: set[str], path: str) -> None:
    _require(isinstance(node, Mapping), f"{path} must be a mapping")
    unknown = sorted(set(node) - required - optional)
    _require(not unknown, f"unknown config key(s) at {path}: {unknown}")
    missing = sorted(required - set(node))
    _require(not missing, f"missing config key(s) at {path}: {missing}")


def _pair(value: Any, path: str) -> None:
    _require(isinstance(value, (list, tuple)) and len(value) == 2, f"{path} must be a two-element list")
    _require(float(value[0]) <= float(value[1]), f"{path} low must not exceed high")


def _families_weights(value: Any, path: str) -> None:
    _require(isinstance(value, Mapping) and value, f"{path} must be a non-empty mapping")
    unknown = sorted(set(value) - _FAMILIES)
    _require(not unknown, f"{path} has unknown families: {unknown}")
    total = 0.0
    for name, weight in value.items():
        w = float(weight)
        _require(0.0 <= w <= 1.0, f"{path}.{name} must be in [0, 1]")
        total += w
    _require(abs(total - 1.0) < 1e-6, f"{path} weights must sum to 1, got {total}")


def ground_terrain_proportions(ground: Mapping[str, Any]) -> dict[str, float]:
    """Flat proportion is 1 - hard_share; the hard terrains share the rest equally."""
    hard_share = float(ground["hard_share"])
    proportions = {str(ground["flat_terrain"]): 1.0 - hard_share}
    hard_terrains = list(ground["hard_terrains"])
    for name in hard_terrains:
        proportions[str(name)] = hard_share / len(hard_terrains)
    return proportions


def validate_config(config: Mapping[str, Any]) -> None:
    """Raise ValueError on unknown keys, bad types or out-of-domain switches."""
    _check_optional_keys(config, _TOP, _TOP_OPTIONAL_KEYS, "config")
    _require(config["schema"] == 1, "config.schema must be 1")
    _require(isinstance(config["name"], str) and config["name"], "config.name must be a non-empty string")

    switches = config["switches"]
    _check_optional_keys(
        switches, _SWITCH_KEYS - {"arm_gravity_compensation"}, {"arm_gravity_compensation"}, "switches"
    )
    for key in ("hand_goal_seen", "hand_rewards", "warm_start", "arm_gravity_compensation"):
        if key in switches:
            _require(isinstance(switches[key], bool), f"switches.{key} must be a boolean")
    _require(
        switches["arm_driver"] in ("policy", "random", "replay"),
        "switches.arm_driver must be policy, random or replay",
    )
    _require(switches["terrain_sensor"] in ("lidar", "none"), "switches.terrain_sensor must be lidar or none")
    _require(switches["network"] in ("jeplo_cts", "shared_mlp"), "switches.network must be jeplo_cts or shared_mlp")
    _require(
        switches["reward_table"] in ("jeplo_plus_hand", "paper"),
        "switches.reward_table must be jeplo_plus_hand or paper",
    )
    if "arm_gravity" in config:
        arm_gravity = config["arm_gravity"]
        _check_keys(arm_gravity, _ARM_GRAVITY_KEYS, "arm_gravity")
        ramp_updates = arm_gravity["ramp_updates"]
        _require(
            not isinstance(ramp_updates, bool)
            and isinstance(ramp_updates, (int, float))
            and float(ramp_updates).is_integer()
            and ramp_updates >= 0,
            "arm_gravity.ramp_updates must be a non-negative integer",
        )

    obs = config["observation"]
    _check_keys(obs, _OBS_KEYS, "observation")
    _require(float(obs["nominal_base_height_m"]) > 0.0, "observation.nominal_base_height_m must be positive")
    _require(int(obs["history_length"]) >= 1, "observation.history_length must be >= 1")

    robot = config["robot"]
    _check_keys(robot, _ROBOT_KEYS, "robot")
    _require(float(robot["leg_action_scale"]) > 0.0, "robot.leg_action_scale must be positive")
    _require(float(robot["arm_action_scale"]) > 0.0, "robot.arm_action_scale must be positive")
    _require(
        isinstance(robot["arm_joint_names"], list)
        and len(robot["arm_joint_names"]) == len(set(robot["arm_joint_names"])),
        "robot.arm_joint_names must be a list of unique names",
    )
    _require(isinstance(robot["arm_offset"], Mapping), "robot.arm_offset must be a mapping")
    for name, value in robot["arm_offset"].items():
        _require(isinstance(name, str), "robot.arm_offset keys must be joint names")
        float(value)
    _require(isinstance(robot["arm_soft_limits"], Mapping), "robot.arm_soft_limits must be a mapping")
    for name, limits in robot["arm_soft_limits"].items():
        _pair(limits, f"robot.arm_soft_limits.{name}")
    gains = robot["leg_gains"]
    _check_keys(gains, {"stiffness", "damping", "relative_range"}, "robot.leg_gains")
    _require(float(gains["stiffness"]) > 0.0, "robot.leg_gains.stiffness must be positive")
    _require(float(gains["damping"]) > 0.0, "robot.leg_gains.damping must be positive")
    _require(
        0.0 <= float(gains["relative_range"]) < 1.0, "robot.leg_gains.relative_range must be in [0, 1)"
    )

    targets = config["targets"]
    _check_optional_keys(
        targets, _TARGET_KEYS - _TARGET_OPTIONAL_KEYS, _TARGET_OPTIONAL_KEYS, "targets"
    )
    _pair(targets["resample_interval_s"], "targets.resample_interval_s")
    _require(float(targets["move_duration_s"]) > 0.0, "targets.move_duration_s must be positive")
    _check_optional_keys(
        targets["reachable"], _REACHABLE_TARGET_KEYS, _REACHABLE_TARGET_OPTIONAL_KEYS, "targets.reachable"
    )
    _require(float(targets["reachable"]["position_radius_m"]) >= 0.0, "targets.reachable.position_radius_m < 0")
    _require(float(targets["reachable"]["rotation_radius_deg"]) >= 0.0, "targets.reachable.rotation_radius_deg < 0")
    if "joint1_limit_deg" in targets["reachable"]:
        _require(
            float(targets["reachable"]["joint1_limit_deg"]) > 0.0,
            "targets.reachable.joint1_limit_deg must be positive",
        )
    for key in ("pool_npz", "look_pose_file"):
        if key in targets:
            _require(
                isinstance(targets[key], str) and bool(targets[key]),
                f"targets.{key} must be a non-empty path string",
            )
    if "floor" in targets:
        floor = targets["floor"]
        _check_keys(floor, _FLOOR_TARGET_KEYS, "targets.floor")
        _pair(floor["height_m"], "targets.floor.height_m")
        _pair(floor["radius_m"], "targets.floor.radius_m")
        _pair(floor["psi_deg"], "targets.floor.psi_deg")
        _pair(floor["orientation_deg"], "targets.floor.orientation_deg")
    for family in ("low", "high"):
        _check_keys(targets[family], {"height_m"}, f"targets.{family}")
        _pair(targets[family]["height_m"], f"targets.{family}.height_m")
    _pair(targets["radius_m"], "targets.radius_m")
    _pair(targets["psi_deg"], "targets.psi_deg")
    _pair(targets["orientation_deg"], "targets.orientation_deg")
    _require(len(targets["body_box_min_m"]) == 3 and len(targets["body_box_max_m"]) == 3, "body box needs 3 corners")
    _require(float(targets["body_box_margin_m"]) >= 0.0, "targets.body_box_margin_m must be >= 0")
    _require(int(targets["max_tries"]) >= 1, "targets.max_tries must be >= 1")

    commands = config["commands"]
    _check_optional_keys(commands, _COMMAND_KEYS, _COMMAND_OPTIONAL_KEYS, "commands")
    _require(float(commands["resample_interval_s"]) > 0.0, "commands.resample_interval_s must be positive")
    _require(float(commands["stop_rate_hz"]) >= 0.0, "commands.stop_rate_hz must be >= 0")
    _pair(commands["stop_duration_s"], "commands.stop_duration_s")
    _require(0.0 < float(commands["vy_scale"]) <= 1.0, "commands.vy_scale must be in (0, 1]")
    _require(float(commands["yaw_rate_max_rad_s"]) >= 0.0, "commands.yaw_rate_max_rad_s must be >= 0")
    if "slow_practice" in commands:
        slow = commands["slow_practice"]
        _check_keys(slow, _SLOW_PRACTICE_KEYS, "commands.slow_practice")
        _require(0.0 <= float(slow["share"]) <= 1.0, "commands.slow_practice.share out of range")
        _require(
            0.0 <= float(slow["straight_share"]) <= 1.0,
            "commands.slow_practice.straight_share out of range",
        )
        _pair(slow["speed_mps"], "commands.slow_practice.speed_mps")
        _require(float(slow["speed_mps"][0]) > 0.0, "commands.slow_practice.speed_mps must be positive")

    stages = config["stages"]
    _check_optional_keys(stages, _STAGES_KEYS - {"long_start"}, {"long_start"}, "stages")
    order = list(stages["order"])
    _require(order == ["short", "slow", "reach", "full"], "stages.order must be [short, slow, reach, full]")
    _require(0.0 <= float(stages["advance_no_fall_rate"]) <= 1.0, "stages.advance_no_fall_rate out of range")
    _require(float(stages["max_stage_time_h"]) > 0.0, "stages.max_stage_time_h must be positive")
    frac = float(stages["full_disturbance_start_fraction"])
    _require(0.0 <= frac <= 1.0, "stages.full_disturbance_start_fraction out of range")
    if "long_start" in stages:
        _require(stages["long_start"] in order, "stages.long_start must be one of the configured stages")
    for stage_name in order:
        stage = stages[stage_name]
        _check_keys(stage, _STAGE_KEYS, f"stages.{stage_name}")
        _require(0.0 <= float(stage["standing_share"]) <= 1.0, f"stages.{stage_name}.standing_share out of range")
        _require(float(stage["speed_max_mps"]) >= 0.0, f"stages.{stage_name}.speed_max_mps must be >= 0")
        _families_weights(stage["standing_families"], f"stages.{stage_name}.standing_families")
        _families_weights(stage["moving_families"], f"stages.{stage_name}.moving_families")
        _require(0.0 <= float(stage["payload_probability"]) <= 1.0, f"stages.{stage_name}.payload_probability")
        _require(isinstance(stage["pushes"], bool), f"stages.{stage_name}.pushes must be bool")
        _require(isinstance(stage["hand_forces"], bool), f"stages.{stage_name}.hand_forces must be bool")

    disturbances = config["disturbances"]
    _check_keys(disturbances, _DISTURBANCE_KEYS, "disturbances")
    _pair(disturbances["payload_mass_kg"], "disturbances.payload_mass_kg")
    _require(0.0 <= float(disturbances["hand_force_probability"]) <= 1.0, "hand_force_probability out of range")
    _require(float(disturbances["hand_force_max_n"]) > 0.0, "hand_force_max_n must be positive")
    _pair(disturbances["hand_force_interval_s"], "disturbances.hand_force_interval_s")
    _require(float(disturbances["hand_force_duration_s"]) > 0.0, "hand_force_duration_s must be positive")

    rewards = config["rewards"]
    _check_optional_keys(rewards, _REWARD_KEYS, _REWARD_OPTIONAL_KEYS, "rewards")
    _require(float(rewards["step_dt"]) > 0.0, "rewards.step_dt must be positive")
    _pair(rewards["height_band_standing_m"], "rewards.height_band_standing_m")
    _require(float(rewards["base_height_target_m"]) > 0.0, "rewards.base_height_target_m must be positive")
    _check_keys(
        rewards["hand_pose_tracking"],
        {"position_scale_m", "rotation_scale_rad", "position_weight", "rotation_weight"},
        "rewards.hand_pose_tracking",
    )
    _check_keys(rewards["base_tilt_tolerance"], {"tolerance_rad", "width_rad"}, "rewards.base_tilt_tolerance")
    _check_keys(rewards["arm_contact"], {"contact_force_threshold_n"}, "rewards.arm_contact")
    _require(
        ("hand_position_tracking" in rewards) == ("hand_angle_tracking" in rewards),
        "rewards.hand_position_tracking and rewards.hand_angle_tracking must be given together",
    )
    if "hand_position_tracking" in rewards:
        hp = rewards["hand_position_tracking"]
        _check_keys(hp, _HAND_POSITION_KEYS, "rewards.hand_position_tracking")
        for key in ("wide_scale_m", "narrow_scale_m"):
            _require(float(hp[key]) > 0.0, f"rewards.hand_position_tracking.{key} must be positive")
        for key in ("wide_amplitude", "narrow_amplitude"):
            _require(float(hp[key]) >= 0.0, f"rewards.hand_position_tracking.{key} must be >= 0")
        ha = rewards["hand_angle_tracking"]
        _check_keys(ha, _HAND_ANGLE_KEYS, "rewards.hand_angle_tracking")
        for key in ("wide_scale_rad", "narrow_scale_rad"):
            _require(float(ha[key]) > 0.0, f"rewards.hand_angle_tracking.{key} must be positive")
        for key in ("wide_amplitude", "narrow_amplitude"):
            _require(float(ha[key]) >= 0.0, f"rewards.hand_angle_tracking.{key} must be >= 0")
    if "level_body" in rewards:
        lb = rewards["level_body"]
        _check_keys(lb, _LEVEL_BODY_KEYS, "rewards.level_body")
        families = lb["off_when_standing_families"]
        _require(
            isinstance(families, (list, tuple)) and sorted(families) == sorted(set(families)),
            "rewards.level_body.off_when_standing_families must be a list of unique families",
        )
        unknown = sorted(set(families) - _FAMILIES)
        _require(not unknown, f"rewards.level_body has unknown families: {unknown}")
    if "body_height_tracking" in rewards:
        bht = rewards["body_height_tracking"]
        _check_keys(bht, _BODY_HEIGHT_TRACKING_KEYS, "rewards.body_height_tracking")
        cap = bht["cap_m"]
        _require(
            not isinstance(cap, bool)
            and isinstance(cap, (int, float))
            and float(cap) > 0.0
            and float(cap) < float("inf"),
            "rewards.body_height_tracking.cap_m must be a positive finite number",
        )
    if "body_commands" in rewards:
        rbc = rewards["body_commands"]
        _check_keys(rbc, _REWARD_BODY_COMMAND_KEYS, "rewards.body_commands")
        _require(
            float(rbc["roll_pitch_std_rad"]) > 0.0,
            "rewards.body_commands.roll_pitch_std_rad must be positive",
        )
    if "track_lin_vel_xy_narrow" in rewards:
        narrow = rewards["track_lin_vel_xy_narrow"]
        _check_optional_keys(
            narrow, _NARROW_SPEED_KEYS, _NARROW_SPEED_OPTIONAL_KEYS, "rewards.track_lin_vel_xy_narrow"
        )
        _require(
            float(narrow["amplitude"]) > 0.0,
            "rewards.track_lin_vel_xy_narrow.amplitude must be positive",
        )
        _require(
            float(narrow["width_mps"]) > 0.0,
            "rewards.track_lin_vel_xy_narrow.width_mps must be positive",
        )
        if "flat_walking" in narrow:
            _require(
                isinstance(narrow["flat_walking"], bool),
                "rewards.track_lin_vel_xy_narrow.flat_walking must be a boolean",
            )
        if "flat_walking_amplitude" in narrow:
            _require(
                float(narrow["flat_walking_amplitude"]) > 0.0,
                "rewards.track_lin_vel_xy_narrow.flat_walking_amplitude must be positive",
            )
    if "ground" in config:
        ground = config["ground"]
        _check_optional_keys(ground, _GROUND_KEYS, _GROUND_OPTIONAL_KEYS, "ground")
        if "arm_mode" in ground:
            from policy.interfaces.body_command import arm_mode

            arm_mode(ground["arm_mode"])
        _require(
            0.0 <= float(ground["hard_share"]) <= 1.0, "ground.hard_share must be in [0, 1]"
        )
        _require(
            isinstance(ground["flat_terrain"], str) and bool(ground["flat_terrain"]),
            "ground.flat_terrain must be a non-empty string",
        )
        hard_terrains = ground["hard_terrains"]
        _require(
            isinstance(hard_terrains, (list, tuple))
            and all(isinstance(name, str) and name for name in hard_terrains)
            and len(hard_terrains) == len(set(hard_terrains)),
            "ground.hard_terrains must be a list of unique terrain names",
        )
        _require(
            ground["flat_terrain"] not in hard_terrains,
            "ground.hard_terrains must not contain ground.flat_terrain",
        )
        _require(bool(hard_terrains), "ground.hard_terrains must not be empty")
        _require(
            float(ground["stowed_jitter_rad"]) >= 0.0,
            "ground.stowed_jitter_rad must be >= 0",
        )
    if "body_commands" in config:
        _require(
            not bool(switches["hand_goal_seen"]),
            "body_commands requires switches.hand_goal_seen false",
        )
        bc = config["body_commands"]
        _check_keys(bc, _BODY_COMMAND_KEYS, "body_commands")
        for key in ("roll_rad", "pitch_rad", "height_m", "resample_interval_s"):
            _pair(bc[key], f"body_commands.{key}")
        _require(
            float(bc["resample_interval_s"][0]) > 0.0,
            "body_commands.resample_interval_s must be positive",
        )
        _require(
            float(bc["move_duration_s"]) > 0.0,
            "body_commands.move_duration_s must be positive",
        )
    else:
        uses_body_commands = any(
            "body_roll_pitch_tracking" in table or "body_height_tracking" in table
            for table in rewards["tables"].values()
        )
        _require(
            not uses_body_commands,
            "rewards.tables body_roll_pitch_tracking/body_height_tracking need config.body_commands",
        )
    if any("body_roll_pitch_tracking" in table for table in rewards["tables"].values()):
        _require(
            "body_commands" in rewards,
            "rewards.body_commands.roll_pitch_std_rad is required for body_roll_pitch_tracking",
        )
    _check_keys(rewards["paper_params"], _PAPER_PARAM_KEYS, "rewards.paper_params")
    _require(float(rewards["paper_params"]["gait_force_sigma_n"]) > 0.0, "gait_force_sigma_n must be positive")
    _require(
        float(rewards["paper_params"]["gait_velocity_sigma_mps"]) > 0.0,
        "gait_velocity_sigma_mps must be positive",
    )
    _require(isinstance(rewards["tables"], Mapping), "rewards.tables must be a mapping")
    unknown_tables = sorted(set(rewards["tables"]) - set(_TABLE_TERMS))
    _require(not unknown_tables, f"unknown config key(s) at rewards.tables: {unknown_tables}")
    for table_name, table in rewards["tables"].items():
        _require(isinstance(table, Mapping) and table, f"rewards.tables.{table_name} must be a non-empty mapping")
        unknown_terms = sorted(set(table) - _TABLE_TERMS[table_name])
        _require(
            not unknown_terms,
            f"unknown config key(s) at rewards.tables.{table_name}: {unknown_terms}",
        )
        for weight in table.values():
            float(weight)
    _require("jeplo_plus_hand" in rewards["tables"], "rewards.tables.jeplo_plus_hand is required")
    _require("paper" in rewards["tables"], "rewards.tables.paper is required")
    uses_narrow = any("track_lin_vel_xy_narrow" in table for table in rewards["tables"].values())
    _require(
        uses_narrow == ("track_lin_vel_xy_narrow" in rewards),
        "rewards.track_lin_vel_xy_narrow parameters and table term must be given together",
    )


_PRECISE_CONFIG_DIR: Path = Path(__file__).resolve().parents[1] / "precise_body_v1" / "configs"


def _resolve_path(name_or_path: str | Path) -> Path:
    path = Path(name_or_path)
    if path.suffix:
        if path.is_file():
            return path
        raise FileNotFoundError(f"whole-body config not found at {path}")
    candidates = [CONFIG_DIR / f"{name_or_path}.yaml", _PRECISE_CONFIG_DIR / f"{name_or_path}.yaml"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"whole-body config not found at {candidates[0]}")


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Deep merge ``overlay`` on ``base`` (mappings merge, other values replace)."""
    merged = {key: copy.deepcopy(value) for key, value in base.items()}
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(name_or_path: str | Path = "joint_body_v1") -> dict[str, Any]:
    """Load and validate a task config by name (``joint_body_v1``) or YAML path; ``extends`` overlays."""
    path = _resolve_path(name_or_path)
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"config {path} did not parse to a mapping")
    if "extends" in data:
        extends = data.pop("extends")
        _require(isinstance(extends, str) and bool(extends), f"config {path} extends must be a config name")
        data = deep_merge(load_config(extends), data)
    validate_config(data)
    return data


def config_hash(config: Mapping[str, Any]) -> str:
    """First 12 hex characters of the sha256 of the canonical JSON form."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


__all__ = ["CONFIG_DIR", "config_hash", "deep_merge", "ground_terrain_proportions", "load_config", "validate_config"]
