"""DCPC arm-to-base message (5-D), pure numpy.

HIT (arXiv 2612.16279) / common/cerberus context: the 5-D message is
``[ee_goal_pos - ee_pos (3), ||ee_goal_pos - ee_pos|| (1), Yoshikawa manipulability(J) (1)]``.
All positions are in the same frame (Go2 base frame for this stack).

Batch support: leading dimensions are preserved, e.g. positions ``(N, 3)`` and Jacobian ``(N, 6, 6)``
give ``(N, 5)``; a single ``(3,)`` position and ``(6, 6)`` Jacobian give ``(5,)``.
"""

from __future__ import annotations

import numpy as np


def yoshikawa_manipulability(jacobian: np.ndarray) -> np.ndarray | float:
    """``sqrt(det(J @ J^T))`` with a non-negative clamp, for one Jacobian or a batch ``(..., m, n)``."""
    j = np.asarray(jacobian, dtype=float)
    if j.ndim < 2:
        raise ValueError(f"Jacobian must have shape (m, n) or (..., m, n), got {j.shape}")
    gram = j @ np.swapaxes(j, -1, -2)
    det = np.linalg.det(gram)
    val = np.sqrt(np.maximum(det, 0.0))
    if j.ndim == 2:
        return float(val)
    return val


def dcpc_message(ee_goal_pos, ee_pos, jacobian) -> np.ndarray:
    """Return the 5-D DCPC message ``[delta(3), ||delta||, manipulability]``.

    Args:
        ee_goal_pos: goal TCP position in the arm/base frame, shape ``(..., 3)``.
        ee_pos: current TCP position, shape ``(..., 3)`` (broadcast-compatible with the goal).
        jacobian: geometric Jacobian, shape ``(..., 6, 6)`` (or any ``(..., m, n)`` with
            ``m = 3`` or ``6``; the standard Yoshikawa ``J J^T`` determinant is used as specified
            in COMMON.md).  Batched leading dims must match the position batch.

    Returns:
        np.ndarray of shape ``(..., 5)`` (float64), dtype float for single input.
        Raises ValueError on mismatched shapes or non-finite inputs.
    """
    goal = np.asarray(ee_goal_pos, dtype=float)
    cur = np.asarray(ee_pos, dtype=float)
    if goal.shape[-1:] != (3,) or cur.shape[-1:] != (3,):
        raise ValueError(f"positions must end in 3 components, got {goal.shape} and {cur.shape}")
    if not (np.isfinite(goal).all() and np.isfinite(cur).all()):
        raise ValueError("positions must be finite")
    j = np.asarray(jacobian, dtype=float)
    if j.ndim < 2:
        raise ValueError(f"Jacobian must have shape (m, n) or (..., m, n), got {j.shape}")
    # Broadcast positions against each other and against the Jacobian batch (leading dims only).
    delta = np.broadcast_to(goal - cur, np.broadcast_shapes(goal.shape[:-1], cur.shape[:-1]) + (3,))
    j_lead = j.shape[:-2]
    try:
        lead = np.broadcast_shapes(delta.shape[:-1], j_lead)
        delta = np.broadcast_to(delta, lead + (3,))
        j_full = np.broadcast_to(j, lead + j.shape[-2:])
    except ValueError as exc:
        raise ValueError(
            f"position batch {delta.shape[:-1]} and Jacobian batch {j_lead} are not broadcast-compatible"
        ) from exc
    norm = np.linalg.norm(delta, axis=-1, keepdims=True)
    manip_arr = np.asarray(yoshikawa_manipulability(j_full), dtype=float)
    if manip_arr.ndim == 0:
        manip_arr = manip_arr.reshape((1,) * len(lead) + (1,))
    else:
        manip_arr = manip_arr.reshape(lead + (1,))
    out = np.concatenate([delta, norm, manip_arr], axis=-1)
    if not np.isfinite(out).all():
        raise ValueError("non-finite DCPC message")
    if out.ndim == 1:
        return out.astype(float)
    return out


__all__ = ["dcpc_message", "yoshikawa_manipulability"]
