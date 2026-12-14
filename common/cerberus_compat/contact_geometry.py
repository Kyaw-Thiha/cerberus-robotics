"""Pad-versus-cube geometry from body poses — no simulator API beyond what already works.

The recorder traces `body_pos_w` / `body_quat_w` for the two pad bodies and the pick object's root pose; those have
worked on both stacks. Everything here is pure arithmetic on those numbers, so it is unit-tested on the laptop and
cannot fail on the box for API reasons.

Quaternion order: **(x, y, z, w)**, the order Isaac Lab 3.0 stores (and the order the recorder writes, as
`*_xyzw`). This module used to unpack `(w, x, y, z)`; every decomposition it produced from a Lab 3.0 pose was
therefore the rotation of a different quaternion. A 90 degrees rotation about +z is `(0, 0, 0.7071, 0.7071)` here.

Frames: the eef quaternion is the grasp orientation (world). The decomposition expresses the world vector
`cube - pad_mid` in the **eef frame**: its components are `dot(delta, R x)`, `dot(delta, R y)`, `dot(delta, R z)`,
i.e. `R^T delta`. The finger/approach axis is the eef frame's +X (toward the tips in a top-down grasp), the closing
axis is +Y, and the vertical is +Z. The decomposition is stated per axis so the caller can interpret it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

Vec3 = Sequence[float]
Quat = Sequence[float]  # x, y, z, w (Isaac Lab 3.0 order)


def _quat_rotate_inverse(q: Quat, v: Vec3) -> tuple[float, float, float]:
    """Components of world vector ``v`` in the frame described by quaternion ``q`` (x, y, z, w).

    ``q`` is the frame orientation (world <- frame), so the frame components are ``R(q)^T v``.
    Every input component is coerced to a python float first: Lab 3.0 hands out tensors (which have
    ``__float__`` but no ``__round__``), and arithmetic/rounding on the raw tensor-like values fails.
    """
    q_values = tuple(float(c) for c in q)
    if len(q_values) != 4:
        raise ValueError(f"quaternion must have 4 components, got {len(q_values)}")
    x, y, z, w = q_values
    # normalize defensively: a zero quaternion would silently zero the output
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    vx, vy, vz = (float(c) for c in v)
    # t = 2 * cross(q.xyz, v); v' = v + w*t + cross(q.xyz, t) rotates v by q (frame -> world).
    # Conjugating q (negating the vector part) rotates by q^-1 (world -> frame).
    tx = 2.0 * (-y * vz + z * vy)
    ty = 2.0 * (-z * vx + x * vz)
    tz = 2.0 * (-x * vy + y * vx)
    return (
        vx + w * tx + (-y * tz + z * ty),
        vy + w * ty + (-z * tx + x * tz),
        vz + w * tz + (-x * ty + y * tx),
    )


def vector_in_frame(quat_xyzw: Quat, vector: Vec3) -> tuple[float, float, float]:
    """Express a world-frame vector in the frame described by an (x, y, z, w) quaternion.

    Public entry point for the recorder's ``cube_in_eef_m`` field. Inputs may be tensors; the
    returned tuple is always plain python floats.
    """
    return _quat_rotate_inverse(quat_xyzw, vector)


def pad_cube_geometry(
    pad_pos_w: Sequence[Vec3],
    pad_quat_w: Sequence[Quat],
    eef_quat_w: Quat,
    cube_pos_w: Vec3,
    cube_edge_m: float,
) -> dict:
    """Gap between the pads, and where the cube centre sits relative to the pad midpoint.

    Quaternions are ``(x, y, z, w)``. Returns metres: ``gap_m`` (pad body origin to pad body origin),
    ``pad_mid_w``, ``cube_minus_pad_mid_m``, its decomposition in the eef frame (``along_finger_axis_m`` = +X of the
    eef frame, ``across_m`` = Y, ``vertical_m`` = Z), the cube's half edge, and the boolean ``straddles`` — the cube
    centre is within one half-edge on all three axes, which is the geometric condition for the pads to be able to
    straddle its faces.
    """
    if len(pad_pos_w) != 2:
        raise ValueError(f"expected two pad bodies, got {len(pad_pos_w)}")
    p0, p1 = (tuple(float(v) for v in p) for p in pad_pos_w)
    mid = tuple((p0[i] + p1[i]) / 2.0 for i in range(3))
    gap = math.dist(p0, p1)
    c = tuple(float(v) for v in cube_pos_w)
    delta_w = tuple(c[i] - mid[i] for i in range(3))
    pad_quats = [tuple(float(v) for v in q) for q in pad_quat_w]
    eef_quat = tuple(float(v) for v in eef_quat_w)
    edge = float(cube_edge_m)
    along, across, vert = _quat_rotate_inverse(eef_quat, delta_w)
    half = edge / 2.0
    return {
        "gap_m": round(gap, 5),
        "pad_mid_w": [round(v, 5) for v in mid],
        "cube_minus_pad_mid_m": [round(v, 5) for v in delta_w],
        "along_finger_axis_m": round(along, 5),
        "across_m": round(across, 5),
        "vertical_m": round(vert, 5),
        "cube_half_edge_m": round(half, 5),
        "cube_edge_m": round(edge, 5),
        "free_gap_m": round(gap - edge, 5),
        "straddles": bool(abs(along) < half and abs(across) < half and abs(vert) < half),
        "pad_quat_w": [[round(v, 5) for v in q] for q in pad_quats],
        "quat_order": "xyzw",
    }
