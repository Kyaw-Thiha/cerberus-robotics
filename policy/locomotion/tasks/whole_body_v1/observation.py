"""Hand observation block for the whole-body policy (base-frame errors plus arm actions)."""

from __future__ import annotations

import torch

HAND_BLOCK_POS_DIM = 3
HAND_BLOCK_ROT_DIM = 6
HAND_BLOCK_BASE_DIM = HAND_BLOCK_POS_DIM + HAND_BLOCK_ROT_DIM


def _quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """xyzw quaternion(s) to rotation matrix(ces) of shape (..., 3, 3)."""
    q = quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def hand_rot_error_6d(hand_quat: torch.Tensor, target_quat: torch.Tensor) -> torch.Tensor:
    """First two columns of R_hand^T R_target concatenated to 6 numbers, xyzw quaternions."""
    relative = _quat_to_matrix(hand_quat).transpose(-1, -2) @ _quat_to_matrix(target_quat)
    return torch.cat([relative[..., :, 0], relative[..., :, 1]], dim=-1)


def hand_block(
    hand_pos: torch.Tensor,
    hand_quat: torch.Tensor,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
    arm_prev_actions: torch.Tensor,
    *,
    goal_seen: bool = True,
    action_scale: float = 0.1,
) -> torch.Tensor:
    """Concatenated hand block (..., 9 + n_arm): pos err 3, rot err 6, arm actions * scale.

    Positions and quaternions are in the base frame; errors are target minus current.
    With goal_seen false and body commands configured, the first three goal columns carry
    (roll command, pitch command, height command - nominal height) and the rest stay zero.
    """
    pos_err = target_pos - hand_pos
    rot_err = hand_rot_error_6d(hand_quat, target_quat)
    actions = arm_prev_actions * action_scale
    out = torch.cat([pos_err, rot_err, actions], dim=-1)
    if not goal_seen:
        out = torch.zeros_like(out)
    return out


def hand_frame_dim(n_arm: int) -> int:
    """Per-history-frame dimension with the hand block: 62 existing columns + 9 + n_arm."""
    return 62 + HAND_BLOCK_BASE_DIM + int(n_arm)


__all__ = ["HAND_BLOCK_BASE_DIM", "HAND_BLOCK_POS_DIM", "HAND_BLOCK_ROT_DIM", "hand_block", "hand_frame_dim", "hand_rot_error_6d"]
