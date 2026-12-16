"""Quaternion helpers for Isaac Lab 3.0's XYZW convention (pure numpy).

Isaac Lab 3.0 stores quaternions as ``(x, y, z, w)`` (e.g. ``ray_caster_cfg.py:34-35`` in the Lab 3.0 ref
describes ``OffsetCfg.rot`` as ``(x, y, z, w)``, and the ref ``isaaclab/utils/math.py`` documents all quaternion
functions in ``(x, y, z, w)``). JEPLO's training stack (Isaac Lab 2.3.2) and its deployment node use WXYZ, so a
silent mix-up is possible; :func:`projected_gravity_xyzw` is the cheapest observation-level detector (an upright
robot must read close to ``(0, 0, -1)``).

All functions accept sequence/numpy inputs with the last dimension 4 (or 3 for vectors) and return float64 numpy
arrays. They match Lab 3.0's formulas (``quat_apply_inverse`` = :func:`quat_rotate_inverse_xyzw`); Lab does not
normalise quaternions in these helpers and neither do we unless stated.
"""

from __future__ import annotations

import numpy as np


def _quat(q, name: str = "quaternion") -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.ndim == 0 or q.shape[-1] != 4:
        raise ValueError(f"{name} must have 4 components on the last axis, got shape {q.shape}")
    return q


def _vec(v, name: str = "vector") -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 0 or v.shape[-1] != 3:
        raise ValueError(f"{name} must have 3 components on the last axis, got shape {v.shape}")
    return v


def quat_rotate_inverse_xyzw(q_xyzw, v) -> np.ndarray:
    """Rotate vector(s) ``v`` by the INVERSE of XYZW quaternion(s) ``q_xyzw`` (``R(q)^T v``).

    Identical to Isaac Lab 3.0 ``math_utils.quat_apply_inverse``: ``t = 2 * cross(q.xyz, v)``,
    ``v' = v - q.w * t + cross(q.xyz, t)``. Supports broadcasting of leading dimensions.
    """
    q = _quat(q_xyzw)
    vec = _vec(v)
    xyz = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(xyz, vec)
    return vec - w * t + np.cross(xyz, t)


def projected_gravity_xyzw(q_xyzw) -> np.ndarray:
    """Body-frame gravity vector ``R(q)^T (0, 0, -1)`` for XYZW quaternion(s).

    On level ground this is ``(0, 0, -1)``; it is the ``projected_gravity`` observation JEPLO feeds at frame
    slice ``[3:6]``. Matches the deployment node's ``get_gravity_orientation_eigen`` formula
    (``deploy.cpp:528-533``) after converting from their WXYZ.
    """
    q = _quat(q_xyzw)
    gravity_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return quat_rotate_inverse_xyzw(q, gravity_w)


def xyzw_to_wxyz(q_xyzw) -> np.ndarray:
    """Reorder XYZW quaternion(s) to WXYZ."""
    q = _quat(q_xyzw)
    return q[..., [3, 0, 1, 2]].copy()


def wxyz_to_xyzw(q_wxyz) -> np.ndarray:
    """Reorder WXYZ quaternion(s) to XYZW."""
    q = _quat(q_wxyz)
    return q[..., [1, 2, 3, 0]].copy()


__all__ = [
    "projected_gravity_xyzw",
    "quat_rotate_inverse_xyzw",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
]
