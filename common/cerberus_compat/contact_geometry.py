"""Pad-versus-cube geometry from body poses — no simulator API beyond what already works.

The recorder traces `body_pos_w` / `body_quat_w` for the two pad bodies and the pick object's root pose; those have
worked on both stacks. Everything here is pure arithmetic on those numbers, so it is unit-tested on the laptop and
cannot fail on the box for API reasons.

Frames: the eef quaternion is the commanded grasp orientation (world). The finger axis is the eef frame's +X, which
points along the fingers toward the tips in a top-down grasp; the vertical is world -Z. The decomposition is stated
per axis so the caller can interpret it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

Vec3 = Sequence[float]
Quat = Sequence[float]  # w, x, y, z


def _quat_rotate(q: Quat, v: Vec3) -> tuple[float, float, float]:
    """Rotate v by the unit quaternion q (w, x, y, z)."""
    w, x, y, z = q
    # normalize defensively: a zero quaternion would silently zero the output
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w*t + cross(q.xyz, t)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def pad_cube_geometry(
    pad_pos_w: Sequence[Vec3],
    pad_quat_w: Sequence[Quat],
    eef_quat_w: Quat,
    cube_pos_w: Vec3,
    cube_edge_m: float,
) -> dict:
    """Gap between the pads, and where the cube centre sits relative to the pad midpoint.

    Returns metres: ``gap_m`` (pad body origin to pad body origin), ``pad_mid_w``, ``cube_minus_pad_mid_m``, its
    decomposition in the eef frame (``along_finger_axis_m`` = +X of the eef frame, ``across_m`` = Y, ``vertical_m`` =
    Z), the cube's half edge, and the boolean ``straddles`` — the cube centre is within one half-edge on all three
    axes, which is the geometric condition for the pads to be able to straddle its faces.
    """
    if len(pad_pos_w) != 2:
        raise ValueError(f"expected two pad bodies, got {len(pad_pos_w)}")
    p0, p1 = (tuple(float(v) for v in p) for p in pad_pos_w)
    mid = tuple((p0[i] + p1[i]) / 2.0 for i in range(3))
    gap = math.dist(p0, p1)
    c = tuple(float(v) for v in cube_pos_w)
    delta_w = tuple(c[i] - mid[i] for i in range(3))
    along, across, vert = _quat_rotate(eef_quat_w, delta_w)
    half = cube_edge_m / 2.0
    return {
        "gap_m": round(gap, 5),
        "pad_mid_w": [round(v, 5) for v in mid],
        "cube_minus_pad_mid_m": [round(v, 5) for v in delta_w],
        "along_finger_axis_m": round(along, 5),
        "across_m": round(across, 5),
        "vertical_m": round(vert, 5),
        "cube_half_edge_m": round(half, 5),
        "cube_edge_m": round(float(cube_edge_m), 5),
        "free_gap_m": round(gap - cube_edge_m, 5),
        "straddles": bool(abs(along) < half and abs(across) < half and abs(vert) < half),
        "pad_quat_w": [[round(float(v), 5) for v in q] for q in pad_quat_w],
    }
