"""Reward rates, term-to-head map and combination for the whole-body task.

Inputs map keys to per-env tensors with leading batch dimension N: heights in m, angles in rad,
speeds in m/s, forces in N. Contact arrays are (N,4) for feet, (N,L) or (N,L,3) for arm contacts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from policy.locomotion.tasks.whole_body_v1.hand_targets import FAMILIES

TERM_HEAD: dict[str, str] = {
    # JEPLO leg terms
    "track_lin_vel_xy_exp": "loco",
    "track_lin_vel_xy_narrow": "loco",
    "track_ang_vel_z_exp": "loco",
    "lin_vel_z_l2": "loco",
    "ang_vel_xy_l2": "loco",
    "joint_acc_l2": "loco",
    "joint_power": "loco",
    "joint_torques_l2": "loco",
    "base_height_l2": "loco",
    "action_rate_l2": "loco",
    "action_smoothness_l2": "loco",
    "undesired_contacts": "loco",
    "joint_pos_limits": "loco",
    "feet_regulation": "loco",
    "hip_pos_penalty_l1": "loco",
    "joint_pos_penalty_l1": "loco",
    # Added terms
    "hand_pose_tracking": "hand",
    "hand_position_tracking": "hand",
    "hand_angle_tracking": "hand",
    "level_body": "loco",
    "level_roll_hard": "loco",
    "body_roll_pitch_tracking": "loco",
    "body_height_tracking": "loco",
    "feet_on_ground": "loco",
    "base_tilt_tolerance": "loco",
    "arm_action_rate": "hand",
    "arm_torque": "hand",
    "arm_acc": "hand",
    "arm_joint_limits": "hand",
    "arm_contact": "hand",
    "foot_sliding": "loco",
    # Paper table terms
    "planar_velocity_tracking": "loco",
    "yaw_rate_tracking": "loco",
    "end_effector_pose_tracking": "hand",
    "feet_air_time": "loco",
    "gait_contact_force_shaping": "loco",
    "gait_contact_velocity_shaping": "loco",
    "swing_foot_clearance_error": "loco",
    "flat_base_orientation": "loco",
    "leg_posture_deviation_during_locomotion": "loco",
    "foot_contact_during_manipulation": "loco",
    "standing_leg_posture_deviation": "loco",
    "base_tilt_tolerance_during_manipulation": "loco",
    "base_height_error": "loco",
    "vertical_base_velocity": "loco",
    "base_roll_pitch_rate": "loco",
    "leg_action_rate": "loco",
    "leg_torque": "loco",
    "rear_hip_torque_extra": "loco",
    "leg_joint_acc": "loco",
    "undesired_body_contacts": "loco",
    "leg_joint_limits": "loco",
}


def _standing(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    if "standing" not in inputs:
        raise KeyError("reward inputs missing 'standing' (N,) bool")
    standing = inputs["standing"]
    if standing.dtype != torch.bool:
        standing = standing > 0.5
    if standing.ndim != 1:
        raise ValueError(f"standing must be (N,), got {tuple(standing.shape)}")
    return standing


def _contact(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    contact = inputs["feet_contact"]
    if contact.dtype != torch.bool:
        contact = contact > 0.5
    return contact


def height_rate(
    base_height: torch.Tensor,
    standing: torch.Tensor,
    cfg: Mapping[str, Any],
) -> torch.Tensor:
    """Height penalty rate: JEPLO squared error when moving, squared distance outside the band when standing."""
    rewards_cfg = cfg["rewards"]
    nominal = float(rewards_cfg["base_height_target_m"])
    lo, hi = (float(v) for v in rewards_cfg["height_band_standing_m"])
    standing = standing.bool()
    moving_rate = torch.square(base_height - nominal)
    below = torch.clamp(lo - base_height, min=0.0)
    above = torch.clamp(base_height - hi, min=0.0)
    standing_rate = torch.square(below) + torch.square(above)
    return torch.where(standing, standing_rate, moving_rate)


def _arm_action_rate(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return torch.sum(torch.square(inputs["arm_actions"] - inputs["arm_prev_actions"]), dim=-1)


def _arm_torque(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return torch.sum(torch.square(inputs["arm_torque"]), dim=-1)


def _arm_acc(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return torch.sum(torch.square(inputs["arm_acc"]), dim=-1)


def _arm_joint_limits(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    q = inputs["arm_joint_pos"]
    low = inputs["arm_soft_lower"]
    high = inputs["arm_soft_upper"]
    return torch.sum(torch.clamp(low - q, min=0.0) + torch.clamp(q - high, min=0.0), dim=-1)


def _foot_sliding(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    contact = _contact(inputs)
    if "foot_xy_speed" in inputs:
        speed = inputs["foot_xy_speed"]
    else:
        velocity = inputs["foot_velocity"]
        speed = torch.linalg.norm(velocity[..., :2], dim=-1)
    return torch.sum(torch.abs(speed) * contact.to(speed.dtype), dim=-1)


def _hand_pose_tracking(inputs: Mapping[str, torch.Tensor], cfg: Mapping[str, Any]) -> torch.Tensor:
    hp = cfg["rewards"]["hand_pose_tracking"]
    pos_err = inputs["hand_pos_err"]
    rot_err = inputs["hand_rot_err"]
    return float(hp["position_weight"]) * torch.exp(-pos_err / float(hp["position_scale_m"])) + float(
        hp["rotation_weight"]
    ) * torch.exp(-rot_err / float(hp["rotation_scale_rad"]))


def _hard_ground(inputs: Mapping[str, torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    if "hard_ground" not in inputs:
        return torch.zeros_like(like, dtype=torch.bool)
    return inputs["hard_ground"].bool()


def arm_lock_mask(inputs: Mapping[str, torch.Tensor], cfg: Mapping[str, Any]) -> torch.Tensor | None:
    """Hard-ground rows whose arm is held by the config lock; None when the arm mode is reach."""
    ground = cfg.get("ground") or {}
    if str(ground.get("arm_mode", "reach")) != "lock":
        return None
    like = inputs.get("standing")
    if like is None:
        return None
    return _hard_ground(inputs, like)


def _level_body(inputs: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], standing: torch.Tensor) -> torch.Tensor:
    if "target_family" not in inputs:
        raise KeyError("reward inputs missing 'target_family' (N,) while rewards.level_body is configured")
    off_names = cfg["rewards"]["level_body"]["off_when_standing_families"]
    family = inputs["target_family"].long()
    off_family = torch.zeros_like(standing)
    for name in off_names:
        off_family |= family == FAMILIES.index(name)
    # Standing poses in exempt families skip the flat-body penalty; hard robots never see it.
    rate = torch.square(inputs["base_roll"]) + torch.square(inputs["base_pitch"])
    rate = torch.where(standing & off_family, torch.zeros_like(rate), rate)
    return torch.where(_hard_ground(inputs, standing), torch.zeros_like(rate), rate)


def _level_roll_hard(inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    hard = _hard_ground(inputs, inputs["base_roll"])
    ground_roll = inputs.get("ground_roll")
    if ground_roll is None:
        ground_roll = torch.zeros_like(inputs["base_roll"])
    # Roll relative to the local ground's left-right slope; pitch is free on hard ground.
    rate = torch.square(inputs["base_roll"] - ground_roll)
    return torch.where(hard, rate, torch.zeros_like(rate))


def _narrow_speed_rate(inputs: Mapping[str, torch.Tensor], cfg: Mapping[str, Any]) -> torch.Tensor | None:
    narrow = cfg.get("rewards", {}).get("track_lin_vel_xy_narrow")
    if narrow is None:
        return None
    # A configured narrow-speed term needs its inputs: a missing command must raise, not silently zero.
    err = torch.sum(torch.square(inputs["command_xy"] - inputs["base_lin_vel_xy"]), dim=-1)
    exponent = torch.exp(-err / float(narrow["width_mps"]) ** 2)
    hard = _hard_ground(inputs, exponent)
    rate = float(narrow["amplitude"]) * exponent
    if bool(narrow.get("flat_walking", False)):
        # Flat rows earn the narrow term only while told to walk: any non-zero linear command, no turn-only
        # or standing commands (and short stops zero the linear command).
        walking = (inputs["command_xy"] != 0.0).any(dim=-1) & ~_standing(inputs)
        flat_rate = float(narrow.get("flat_walking_amplitude", narrow["amplitude"])) * exponent
        return torch.where(hard, rate, torch.where(walking, flat_rate, torch.zeros_like(rate)))
    return torch.where(hard, rate, torch.zeros_like(rate))


def _tilt_tolerance(
    tilt: torch.Tensor, cfg: Mapping[str, Any], standing: torch.Tensor
) -> torch.Tensor:
    tilt_cfg = cfg["rewards"]["base_tilt_tolerance"]
    tolerance = float(tilt_cfg["tolerance_rad"])
    width = float(tilt_cfg["width_rad"])
    excess = torch.clamp(tilt - tolerance, min=0.0)
    return torch.exp(-torch.square(excess / width)) * standing.to(tilt.dtype)


def reward_weights(cfg: Mapping[str, Any]) -> dict[str, float]:
    """Weights for the selected reward table, dropping hand terms when hand rewards are off."""
    table = cfg["switches"]["reward_table"]
    tables = cfg["rewards"]["tables"]
    if table not in tables:
        raise ValueError(f"reward table {table!r} not present in config")
    weights = {str(name): float(value) for name, value in tables[table].items()}
    unknown = sorted(set(weights) - set(TERM_HEAD))
    if unknown:
        raise ValueError(f"reward table {table!r} has terms without a head: {unknown}")
    if not bool(cfg["switches"]["hand_rewards"]):
        weights = {name: value for name, value in weights.items() if TERM_HEAD[name] != "hand"}
    return weights


def added_reward_rates(
    inputs: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    *,
    trunk_overlap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Rates of the terms added on top of JEPLO (hand pose, contact, arm effort, standing aids)."""
    standing = _standing(inputs)
    contact = _contact(inputs)
    dtype = inputs["base_tilt_rad"].dtype if "base_tilt_rad" in inputs else inputs["hand_pos_err"].dtype
    all_contact = contact.all(dim=-1)

    tilt_rate = _tilt_tolerance(inputs["base_tilt_rad"], cfg, standing)

    arm_contact_force = inputs["arm_contact_forces"]
    if arm_contact_force.ndim >= 3:
        arm_contact_force = torch.linalg.norm(arm_contact_force, dim=-1)
    elif arm_contact_force.ndim == 1:
        arm_contact_force = arm_contact_force.unsqueeze(-1)
    threshold = float(cfg["rewards"]["arm_contact"]["contact_force_threshold_n"])
    force_hit = (arm_contact_force > threshold).any(dim=-1)
    if "arm_in_trunk" in inputs:
        trunk_hit = inputs["arm_in_trunk"].bool()
    elif trunk_overlap_fn is not None:
        trunk_hit = trunk_overlap_fn(inputs["arm_joint_pos"]).bool()
    else:
        trunk_hit = torch.zeros_like(standing)
    arm_contact_rate = (force_hit | trunk_hit).to(dtype)

    rewards_cfg = cfg["rewards"]
    rates: dict[str, torch.Tensor] = {}
    if "hand_position_tracking" in rewards_cfg:
        hp = rewards_cfg["hand_position_tracking"]
        ha = rewards_cfg["hand_angle_tracking"]
        pos_err = inputs["hand_pos_err"]
        rot_err = inputs["hand_rot_err"]
        rates["hand_position_tracking"] = float(hp["wide_amplitude"]) * torch.exp(
            -pos_err / float(hp["wide_scale_m"])
        ) + float(hp["narrow_amplitude"]) * torch.exp(-pos_err / float(hp["narrow_scale_m"]))
        rates["hand_angle_tracking"] = float(ha["wide_amplitude"]) * torch.exp(
            -rot_err / float(ha["wide_scale_rad"])
        ) + float(ha["narrow_amplitude"]) * torch.exp(-rot_err / float(ha["narrow_scale_rad"]))
    else:
        rates["hand_pose_tracking"] = _hand_pose_tracking(inputs, cfg)
    if "level_body" in rewards_cfg:
        rates["level_body"] = _level_body(inputs, cfg, standing)
    if any("level_roll_hard" in table for table in rewards_cfg["tables"].values()):
        rates["level_roll_hard"] = _level_roll_hard(inputs)
    if all(key in inputs for key in ("command_roll", "command_pitch", "command_height")):
        std = float(rewards_cfg.get("body_commands", {}).get("roll_pitch_std_rad", 0.5))
        roll_err = inputs["base_roll"] - inputs["command_roll"]
        pitch_err = inputs["base_pitch"] - inputs["command_pitch"]
        # Body commands belong to flat robots; hard robots keep the joint body's penalties.
        flat = ~_hard_ground(inputs, standing)
        rp = torch.exp(-(torch.square(roll_err) + torch.square(pitch_err)) / (std * std))
        height_err = inputs["base_height"] - inputs["command_height"]
        # Optional cap on the height error so a deep crouch cannot outweigh a fall.
        cap = (rewards_cfg.get("body_height_tracking") or {}).get("cap_m")
        if cap is not None:
            height_err = height_err.clamp(-float(cap), float(cap))
        height = torch.square(height_err)
        rates["body_roll_pitch_tracking"] = torch.where(flat, rp, torch.zeros_like(rp))
        rates["body_height_tracking"] = torch.where(flat, height, torch.zeros_like(height))
    rates.update(
        {
            "feet_on_ground": (all_contact & standing).to(dtype),
            "base_tilt_tolerance": tilt_rate,
            "arm_action_rate": _arm_action_rate(inputs),
            "arm_torque": _arm_torque(inputs),
            "arm_acc": _arm_acc(inputs),
            "arm_joint_limits": _arm_joint_limits(inputs),
            "arm_contact": arm_contact_rate,
            "foot_sliding": _foot_sliding(inputs),
        }
    )
    return rates


def _trot_stance_mask(gait_phase: torch.Tensor, stance_fraction: float) -> torch.Tensor:
    n_feet = 4
    offsets = torch.tensor([0.0, 0.5, 0.5, 0.0], device=gait_phase.device, dtype=gait_phase.dtype)
    phase = (gait_phase.unsqueeze(-1) + offsets.unsqueeze(0)) % 1.0
    return phase < stance_fraction


def _leg_out_of_limits(inputs: Mapping[str, torch.Tensor], pos_key: str, low_key: str, high_key: str) -> torch.Tensor:
    q = inputs[pos_key]
    low = inputs[low_key]
    high = inputs[high_key]
    return torch.sum(torch.clamp(low - q, min=0.0) + torch.clamp(q - high, min=0.0), dim=-1)


def paper_reward_rates(inputs: Mapping[str, torch.Tensor], cfg: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Rates of the paper Table D.5 terms (debug table); unpublished shapes are INFERRED."""
    rewards_cfg = cfg["rewards"]
    params = rewards_cfg["paper_params"]
    standing = _standing(inputs)
    contact = _contact(inputs)
    moving = ~standing
    dtype = inputs["base_height"].dtype

    planar_std = float(params["planar_vel_std"])
    planar_err = inputs["command_xy"] - inputs["base_lin_vel_xy"]
    yaw_std = float(params["yaw_rate_std"])
    yaw_err = inputs["command_yaw_rate"] - inputs["base_yaw_rate"]

    stance_mask = _trot_stance_mask(inputs["gait_phase"], float(params["stance_fraction"]))
    # Standing episodes use a planted (all-stance) reference rather than a trot in place.
    desired = torch.where(standing.unsqueeze(-1), torch.ones_like(stance_mask), stance_mask)
    desired_f = desired.to(dtype)
    clearance = float(params["swing_clearance_m"])
    swing_mask = (~stance_mask) & moving.unsqueeze(-1)
    forced_sigma = float(params["gait_force_sigma_n"])
    speed_sigma = float(params["gait_velocity_sigma_mps"])
    foot_speed = inputs["foot_xy_speed"]
    foot_force = inputs["foot_contact_force"]

    leg_pos = inputs["leg_joint_pos"]
    leg_default = inputs["leg_default_pos"]
    leg_deviation = torch.sum(torch.square(leg_pos - leg_default), dim=-1)

    undesired = inputs["undesired_contact_forces"]
    if undesired.ndim >= 3:
        undesired = torch.linalg.norm(undesired, dim=-1)
    elif undesired.ndim == 1:
        undesired = undesired.unsqueeze(-1)
    undesired_threshold = float(params["undesired_contact_threshold"])

    last_air_time = inputs["last_air_time"]
    first_contact = inputs["first_contact"]
    if first_contact.dtype != torch.bool:
        first_contact = first_contact > 0.5
    air_threshold = float(params["feet_air_time_threshold"])

    rates = {
        "planar_velocity_tracking": torch.exp(-torch.sum(torch.square(planar_err), dim=-1) / planar_std**2),
        "yaw_rate_tracking": torch.exp(-torch.square(yaw_err) / yaw_std**2),
        "end_effector_pose_tracking": _hand_pose_tracking(inputs, cfg),
        "feet_air_time": torch.sum(
            (last_air_time - air_threshold) * first_contact.to(dtype), dim=-1
        )
        * moving.to(dtype),
        "gait_contact_force_shaping": -torch.mean(
            (1.0 - desired_f) * (1.0 - torch.exp(-torch.square(foot_force) / forced_sigma**2)),
            dim=-1,
        ),
        "gait_contact_velocity_shaping": -torch.mean(
            desired_f * (1.0 - torch.exp(-torch.square(foot_speed) / speed_sigma**2)), dim=-1
        ),
        "swing_foot_clearance_error": torch.sum(
            torch.square(inputs["foot_height"] - clearance) * swing_mask.to(dtype), dim=-1
        ),
        "flat_base_orientation": torch.square(inputs["base_roll"]) + torch.square(inputs["base_pitch"]),
        "leg_posture_deviation_during_locomotion": leg_deviation * moving.to(dtype),
        "foot_contact_during_manipulation": (contact.all(dim=-1) & standing).to(dtype),
        "standing_leg_posture_deviation": leg_deviation * standing.to(dtype),
        "base_tilt_tolerance_during_manipulation": _tilt_tolerance(
            inputs["base_tilt_rad"], cfg, standing
        ),
        "base_height_error": height_rate(inputs["base_height"], standing, cfg),
        "vertical_base_velocity": torch.square(inputs["base_lin_vel_z"]),
        "base_roll_pitch_rate": torch.square(inputs["base_roll_rate"])
        + torch.square(inputs["base_pitch_rate"]),
        "leg_action_rate": torch.sum(
            torch.square(inputs["leg_actions"] - inputs["leg_prev_actions"]), dim=-1
        ),
        "arm_action_rate": _arm_action_rate(inputs),
        "leg_torque": torch.sum(torch.square(inputs["leg_torque"]), dim=-1),
        "rear_hip_torque_extra": torch.sum(torch.square(inputs["rear_hip_torque"]), dim=-1),
        "arm_torque": _arm_torque(inputs),
        "leg_joint_acc": torch.sum(torch.square(inputs["leg_acc"]), dim=-1),
        "arm_acc": _arm_acc(inputs),
        "undesired_body_contacts": torch.sum((undesired > undesired_threshold).to(dtype), dim=-1),
        "foot_sliding": _foot_sliding(inputs),
        "leg_joint_limits": _leg_out_of_limits(
            inputs, "leg_joint_pos", "leg_soft_lower", "leg_soft_upper"
        ),
        "arm_joint_limits": _arm_joint_limits(inputs),
    }
    return rates


def compute_reward_rates(
    table: str,
    inputs: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    *,
    jeplo_rates: Mapping[str, torch.Tensor] | None = None,
    trunk_overlap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """All raw rates for ``table``: JEPLO rates plus added terms, height band and standing zeroing."""
    standing = _standing(inputs)
    if table == "jeplo_plus_hand":
        if jeplo_rates is None:
            raise ValueError("jeplo_plus_hand requires the JEPLO rates passed by the env")
        rates = dict(jeplo_rates)
        height = height_rate(inputs["base_height"], standing, cfg)
        if cfg.get("body_commands") is not None:
            # On flat robots the commanded-height term replaces it; hard robots keep JEPLO's penalty.
            hard = inputs["hard_ground"].bool() if "hard_ground" in inputs else torch.zeros_like(standing)
            height = torch.where(hard, height, torch.zeros_like(height))
        rates["base_height_l2"] = height
        band_lo, band_hi = (float(v) for v in cfg["rewards"]["height_band_standing_m"])
        in_band = standing & (inputs["base_height"] >= band_lo) & (inputs["base_height"] <= band_hi)
        for name in ("joint_pos_penalty_l1", "hip_pos_penalty_l1"):
            if name in rates:
                rates[name] = torch.where(in_band, torch.zeros_like(rates[name]), rates[name])
        rates.update(added_reward_rates(inputs, cfg, trunk_overlap_fn=trunk_overlap_fn))
    elif table == "paper":
        rates = paper_reward_rates(inputs, cfg)
    else:
        raise ValueError(f"unknown reward table {table!r}")

    narrow = _narrow_speed_rate(inputs, cfg)
    if narrow is not None:
        rates["track_lin_vel_xy_narrow"] = narrow
    lock = arm_lock_mask(inputs, cfg)
    if lock is not None:
        # A locked arm is held, not controlled by the policy: only safety contact remains.
        for name, value in list(rates.items()):
            if TERM_HEAD.get(name) == "hand" and name != "arm_contact":
                rates[name] = torch.where(lock, torch.zeros_like(value), value)
    if not bool(cfg["switches"]["hand_rewards"]):
        rates = {name: value for name, value in rates.items() if TERM_HEAD.get(name) != "hand"}
    return rates


def combine_rewards(
    rates: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    term_head: Mapping[str, str],
    step_dt: float,
    *,
    hard_lock_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Weighted per-step terms -> (total (N,), heads (N,2) (loco, hand), per-term dict)."""
    if not rates:
        raise ValueError("rates must not be empty")
    first = next(iter(rates.values()))
    if first.ndim != 1:
        raise ValueError(f"reward rates must be (N,), got shape {tuple(first.shape)}")
    n = first.shape[0]
    total = torch.zeros((n,), dtype=first.dtype, device=first.device)
    heads = torch.zeros((n, 2), dtype=first.dtype, device=first.device)
    per_term: dict[str, torch.Tensor] = {}
    head_index = {"loco": 0, "hand": 1}
    for name, rate in rates.items():
        if name not in term_head:
            raise KeyError(f"reward term {name!r} has no head")
        head = term_head[name]
        if head not in head_index:
            raise ValueError(f"reward term {name!r} has invalid head {head!r}")
        if rate.shape != (n,):
            raise ValueError(f"reward term {name!r} has shape {tuple(rate.shape)}, expected ({n},)")
        value = rate * float(weights.get(name, 0.0)) * float(step_dt)
        if hard_lock_mask is not None and head == "hand":
            if name == "arm_contact":
                # Safety contact stays a loco penalty on locked rows; every other hand term is masked.
                lock = hard_lock_mask.to(device=value.device, dtype=torch.bool).reshape(n)
                loco_value = torch.where(lock, value, torch.zeros_like(value))
                hand_value = torch.where(lock, torch.zeros_like(value), value)
                per_term[name] = loco_value + hand_value
                total = total + loco_value + hand_value
                heads[:, 0] = heads[:, 0] + loco_value
                heads[:, 1] = heads[:, 1] + hand_value
                continue
            lock = hard_lock_mask.to(device=value.device, dtype=torch.bool).reshape(n)
            value = torch.where(lock, torch.zeros_like(value), value)
        per_term[name] = value
        total = total + value
        heads[:, head_index[head]] = heads[:, head_index[head]] + value
    return total, heads, per_term


__all__ = [
    "TERM_HEAD",
    "added_reward_rates",
    "arm_lock_mask",
    "combine_rewards",
    "compute_reward_rates",
    "height_rate",
    "paper_reward_rates",
    "reward_weights",
]
