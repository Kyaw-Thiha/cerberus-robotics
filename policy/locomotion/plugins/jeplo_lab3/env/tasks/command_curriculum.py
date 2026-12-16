# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md).
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""JEPLO direct-command terrain curriculum helpers (port, CPU-testable).

One implementation for torch tensors (env) and numpy arrays (CPU tests) via ``ops_for``.
UNTESTED IN SIMULATOR (env path); the numpy path is CPU-tested.
"""

from __future__ import annotations

from ..array_ops import ops_for


def update_direct_command_max_distance(
    max_move_distance,
    robot_positions_xy,
    spawn_positions_xy,
    direct_command_mask,
    ops=None,
) -> None:
    """Update each direct-command episode's maximum planar distance from its spawn point."""
    ops = ops or ops_for(max_move_distance, robot_positions_xy, spawn_positions_xy, direct_command_mask)
    current_distance = ops.norm(robot_positions_xy - spawn_positions_xy, dim=1)
    max_move_distance[direct_command_mask] = ops.maximum(
        max_move_distance[direct_command_mask],
        current_distance[direct_command_mask],
    )


def direct_command_curriculum_moves(
    max_move_distance,
    commands_xy_accumulation,
    terrain_length: float,
    resampling_time: float,
    command_not_zero_probability,
    ops=None,
):
    """Compute RobotLab-style terrain curriculum moves for direct commands."""
    ops = ops or ops_for(max_move_distance, commands_xy_accumulation)
    target_distance = ops.norm(commands_xy_accumulation, dim=1) * resampling_time * command_not_zero_probability
    move_up = max_move_distance > terrain_length / 2.0
    move_down = (max_move_distance < target_distance * 0.5) & ~move_up
    return move_up, move_down


__all__ = ["direct_command_curriculum_moves", "update_direct_command_max_distance"]
