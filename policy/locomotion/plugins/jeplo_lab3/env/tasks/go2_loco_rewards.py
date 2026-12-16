# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md).
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""RobotLab Go2 reward formulas adapted to the direct parkour environment (Lab 3.0 port).

One implementation of each formula, dispatching numpy ops for numpy inputs (CPU tests) and torch
ops for torch inputs (env, GPU).  The formulas are JEPLO's verbatim semantics; only array-namespace
calls are abstracted (and the bool-mask multiplication in ``action_smoothness_l2`` is expressed with
``where`` because newer torch rejects in-place float *= bool).

UNTESTED IN SIMULATOR; numpy path CPU-tested.
"""

from __future__ import annotations

from ..array_ops import ops_for


def linear_schedule(
    iteration: int,
    initial: float,
    final: float,
    start_iteration: int,
    end_iteration: int,
) -> float:
    """Match RobotLab's linear reward-weight curriculum."""
    if iteration < start_iteration:
        return initial
    if iteration >= end_iteration:
        return final
    progress = (iteration - start_iteration) / (end_iteration - start_iteration)
    return initial + progress * (final - initial)


def track_lin_vel_xy_exp(command, root_lin_vel_b, std: float = 0.5, ops=None):
    """Reward exact tracking of the commanded XY velocity in the body frame."""
    ops = ops or ops_for(command, root_lin_vel_b)
    error = ops.sum(ops.square(command[:, :2] - root_lin_vel_b[:, :2]), dim=1)
    return ops.exp(-error / std**2)


def track_ang_vel_z_exp(command, root_ang_vel_b, std: float = 0.5, ops=None):
    ops = ops or ops_for(command, root_ang_vel_b)
    error = ops.square(command[:, 2] - root_ang_vel_b[:, 2])
    return ops.exp(-error / std**2)


def action_smoothness_l2(action, previous_action, previous_previous_action, ops=None):
    """Match RobotLab's element-wise masking of the first two action-history steps."""
    ops = ops or ops_for(action, previous_action, previous_previous_action)
    difference = ops.square(action - 2.0 * previous_action + previous_previous_action)
    mask = (previous_action != 0) & (previous_previous_action != 0)
    difference = ops.where(mask, difference, ops.zeros_like(difference))
    return ops.sum(difference, dim=1)


def base_height(root_pos_w, ray_hits_w, target_height: float, ops=None):
    """Estimate base height using RobotLab's invalid-scan fallback."""
    ops = ops or ops_for(root_pos_w, ray_hits_w)
    ray_hits_z = ray_hits_w[..., 2]
    invalid = (
        ops.any(ops.isnan(ray_hits_z), dim=1)
        | ops.any(ops.isinf(ray_hits_z), dim=1)
        | (ops.max(ops.abs(ray_hits_z), dim=1) > 1.0e6)
    )
    base_z = root_pos_w[:, 2]
    estimated_ground_z = ops.mean(ray_hits_z, dim=1)
    fallback_ground_z = base_z - target_height
    estimated_ground_z = ops.where(invalid, fallback_ground_z, estimated_ground_z)
    return base_z - estimated_ground_z


def undesired_contacts(net_contact_forces_w_history, threshold: float, ops=None):
    ops = ops or ops_for(net_contact_forces_w_history)
    contact = ops.max(ops.norm(net_contact_forces_w_history, dim=-1), dim=1) > threshold
    return ops.sum_bool(contact, dim=1)


def feet_regulation(
    feet_pos_w,
    base_pos_w,
    feet_lin_vel_w,
    measured_base_height,
    gravity: tuple[float, float, float],
    base_height_target: float,
    ops=None,
):
    """Penalize fast horizontal foot motion near the ground exactly as RobotLab does."""
    ops = ops or ops_for(feet_pos_w, base_pos_w, feet_lin_vel_w, measured_base_height)
    gravity_w = ops.as_tensor(gravity, feet_pos_w)
    down_w = gravity_w / ops.norm(gravity_w, dim=0)
    delta_feet_w = feet_pos_w - ops.unsqueeze(base_pos_w, 1)
    feet_to_base_height = ops.sum(delta_feet_w * ops.reshape(down_w, (1, 1, 3)), dim=-1)
    # JEPLO: feet_height = clamp(measured_base_height[:,None] - feet_to_base_height, min=0)
    feet_height = ops.clamp(
        ops.unsqueeze(measured_base_height, 1) - feet_to_base_height, min=0.0
    )
    horizontal_speed_sq = ops.sum(ops.square(feet_lin_vel_w[..., :2]), dim=-1)
    return ops.sum(
        horizontal_speed_sq * ops.exp(-feet_height / (0.025 * base_height_target)),
        dim=-1,
    )


def hip_pos_penalty_l1(
    joint_pos,
    default_joint_pos,
    command,
    stand_still_scale: float = 1.0,
    command_threshold: float = 0.1,
    ops=None,
):
    ops = ops or ops_for(joint_pos, default_joint_pos, command)
    command_large = ops.any(ops.abs(command[:, [1, 2]]) > command_threshold, dim=1)
    running = ops.norm(joint_pos - default_joint_pos, dim=1, ord=1)
    return ops.where(command_large, running, stand_still_scale * running)


def joint_pos_penalty_l1(
    joint_pos,
    default_joint_pos,
    command,
    root_lin_vel_b,
    stand_still_scale: float = 1.0,
    velocity_threshold: float = 0.1,
    command_threshold: float = 0.1,
    ops=None,
):
    ops = ops or ops_for(joint_pos, default_joint_pos, command, root_lin_vel_b)
    command_norm = ops.norm(command, dim=1)
    body_speed = ops.norm(root_lin_vel_b[:, :2], dim=1)
    running = ops.norm(joint_pos - default_joint_pos, dim=1, ord=1)
    moving = (command_norm > command_threshold) | (body_speed > velocity_threshold)
    return ops.where(moving, running, stand_still_scale * running)


__all__ = [
    "action_smoothness_l2",
    "base_height",
    "feet_regulation",
    "hip_pos_penalty_l1",
    "joint_pos_penalty_l1",
    "linear_schedule",
    "track_ang_vel_z_exp",
    "track_lin_vel_xy_exp",
    "undesired_contacts",
]
