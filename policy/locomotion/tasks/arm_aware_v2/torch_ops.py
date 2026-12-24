"""Torch versions of the arm FK, geometric Jacobian, DCPC message, manipulability and IK helper.

Torch is imported lazily inside each function so this module imports on CPU without torch.
The numpy reference implementations live in ``arm_kinematics.py``, ``dcpc.py`` and ``rewards.py``;
``tests/test_torch_ops.py`` compares every function here against them (it skips when torch is missing,
and runs on the GPU box via ``pytest -k torch_ops``).

Quaternions here are Isaac Lab 3.0's native XYZW order. Rotations are plain 3x3 matrices.
"""

from __future__ import annotations

import functools
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    from . import arm_kinematics as kin
except ImportError:  # loaded by file path from CPU tests
    _kin_path = Path(__file__).with_name("arm_kinematics.py")
    _kin_spec = importlib.util.spec_from_file_location("_arm_kinematics_for_torch_ops", _kin_path)
    kin = importlib.util.module_from_spec(_kin_spec)
    sys.modules[_kin_spec.name] = kin
    _kin_spec.loader.exec_module(kin)


def _torch():
    import torch

    return torch


def _const(values: Sequence[float], *, device: Any, dtype: Any):
    torch = _torch()
    return torch.tensor(list(values), device=device, dtype=dtype)


def _chain_origins(device: Any, dtype: Any):
    return [
        (_const(j.origin_xyz, device=device, dtype=dtype), _const(j.origin_rpy, device=device, dtype=dtype), j)
        for j in kin.CHAIN
    ]


def _rpy_matrix_t(roll, pitch, yaw, *, device, dtype):
    torch = _torch()
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    # R = Rz @ Ry @ Rx (URDF fixed-axis RPY), built elementwise with batch broadcasting.
    one = torch.ones_like(roll)
    zero = torch.zeros_like(roll)
    rx = torch.stack(
        [torch.stack([one, zero, zero], dim=-1), torch.stack([zero, cr, -sr], dim=-1), torch.stack([zero, sr, cr], dim=-1)],
        dim=-2,
    )
    ry = torch.stack(
        [torch.stack([cp, zero, sp], dim=-1), torch.stack([zero, one, zero], dim=-1), torch.stack([-sp, zero, cp], dim=-1)],
        dim=-2,
    )
    rz = torch.stack(
        [torch.stack([cy, -sy, zero], dim=-1), torch.stack([sy, cy, zero], dim=-1), torch.stack([zero, zero, one], dim=-1)],
        dim=-2,
    )
    return rz @ ry @ rx


def _axis_angle_matrix_t(axis, angle):
    torch = _torch()
    norm = torch.linalg.norm(axis, dim=-1, keepdim=True).clamp(min=1e-12)
    a = axis / norm
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    c, s = torch.cos(angle), torch.sin(angle)
    c1 = 1.0 - c
    zero = torch.zeros_like(c)
    one = torch.ones_like(c)
    return torch.stack(
        [
            torch.stack([x * x * c1 + c, x * y * c1 - z * s, x * z * c1 + y * s], dim=-1),
            torch.stack([y * x * c1 + z * s, y * y * c1 + c, y * z * c1 - x * s], dim=-1),
            torch.stack([z * x * c1 - y * s, z * y * c1 + x * s, z * z * c1 + c], dim=-1),
        ],
        dim=-2,
    )


def _as_q_tensor(q):
    torch = _torch()
    if isinstance(q, dict):
        q = torch.tensor([[float(q[name]) for name in kin.JOINT_NAMES]], dtype=torch.float32)
    elif isinstance(q, (list, tuple)):
        q = torch.tensor(q, dtype=torch.float32)
    elif not isinstance(q, torch.Tensor):
        q = torch.as_tensor(q)
    if q.shape[-1] != kin.N_DOF:
        raise ValueError(f"arm joint tensor must end in {kin.N_DOF}, got {q.shape}")
    return q


@functools.lru_cache(maxsize=256)
def _cached_const(values: tuple[float, ...], device: str, dtype: Any):
    """Constant vector per device, built once (rebuilding it every step costs real training time)."""
    torch = _torch()
    with torch.inference_mode(False):
        return torch.tensor(values, device=device, dtype=dtype)


@functools.lru_cache(maxsize=256)
def _cached_rpy_matrix(rpy: tuple[float, ...], device: str, dtype: Any):
    torch = _torch()
    with torch.inference_mode(False):
        r, p, y = (torch.full((), v, device=device, dtype=dtype) for v in rpy)
        return _rpy_matrix_t(r, p, y, device=device, dtype=dtype)


def _batch_expand(values, shape, *, device, dtype):
    return _cached_const(tuple(float(v) for v in values), str(device), dtype).expand(*shape, -1)


def _rpy_matrix_const(rpy, shape, *, device, dtype):
    """Read-only view of one constant rotation, expanded over the batch."""
    return _cached_rpy_matrix(tuple(float(v) for v in rpy), str(device), dtype).expand(*shape, 3, 3)


def forward_kinematics(q):
    """TCP pose in the Go2 base frame; returns ``(pos, rot)`` with shapes ``(...,3)`` and ``(...,3,3)``."""
    torch = _torch()
    q = _as_q_tensor(q)
    device, dtype = q.device, q.dtype
    batch_shape = tuple(q.shape[:-1])
    rot = torch.eye(3, device=device, dtype=dtype).expand(*batch_shape, 3, 3).clone()
    pos = torch.zeros(*batch_shape, 3, device=device, dtype=dtype)
    q_by_name = {name: q[..., idx] for idx, name in enumerate(kin.JOINT_NAMES)}
    for joint in kin.CHAIN:
        origin = _batch_expand(joint.origin_xyz, batch_shape, device=device, dtype=dtype)
        origin_rot = _rpy_matrix_const(joint.origin_rpy, batch_shape, device=device, dtype=dtype)
        pos = pos + (rot @ origin[..., None]).squeeze(-1)
        rot = rot @ origin_rot
        if joint.kind == "revolute":
            axis = _batch_expand(joint.axis, batch_shape, device=device, dtype=dtype)
            rot = rot @ _axis_angle_matrix_t(axis, q_by_name[joint.name])
    return pos, rot


def geometric_jacobian(q):
    """Geometric Jacobian of the TCP origin in the base frame; shape ``(..., 6, 6)`` (linear rows first)."""
    torch = _torch()
    q = _as_q_tensor(q)
    device, dtype = q.device, q.dtype
    batch_shape = tuple(q.shape[:-1])
    rot = torch.eye(3, device=device, dtype=dtype).expand(*batch_shape, 3, 3).clone()
    pos = torch.zeros(*batch_shape, 3, device=device, dtype=dtype)
    q_by_name = {name: q[..., idx] for idx, name in enumerate(kin.JOINT_NAMES)}
    movable = [j for j in kin.CHAIN if j.kind == "revolute"]
    frames = []
    for joint in kin.CHAIN:
        origin = _batch_expand(joint.origin_xyz, batch_shape, device=device, dtype=dtype)
        origin_rot = _rpy_matrix_const(joint.origin_rpy, batch_shape, device=device, dtype=dtype)
        pos = pos + (rot @ origin[..., None]).squeeze(-1)
        rot = rot @ origin_rot
        if joint.kind == "revolute":
            axis_local = torch.as_tensor(joint.axis, device=device, dtype=dtype)
            axis_local = axis_local / torch.linalg.norm(axis_local)
            axis_base = (rot @ axis_local).expand(*batch_shape, 3)
            origin_base = pos.clone()
            frames.append((joint.name, origin_base, axis_base))
            rot = rot @ _axis_angle_matrix_t(_batch_expand(joint.axis, batch_shape, device=device, dtype=dtype), q_by_name[joint.name])
    p_eef = pos
    cols = []
    for joint in movable:
        entry = next(f for f in frames if f[0] == joint.name)
        _, p_joint, z_axis = entry
        lin = torch.cross(z_axis, p_eef - p_joint, dim=-1)
        cols.append(lin)
    cols_ang = []
    for joint in movable:
        entry = next(f for f in frames if f[0] == joint.name)
        _, _, z_axis = entry
        cols_ang.append(z_axis)
    lin_block = torch.stack(cols, dim=-1)
    ang_block = torch.stack(cols_ang, dim=-1)
    return torch.cat([lin_block, ang_block], dim=-2)


def yoshikawa_manipulability(jacobian):
    """``sqrt(clamp(det(J @ J^T), min=0))`` for one Jacobian ``(m,n)`` or a batch ``(...,m,n)``."""
    torch = _torch()
    j = torch.as_tensor(jacobian)
    if j.ndim < 2:
        raise ValueError(f"Jacobian must have shape (m, n) or (..., m, n), got {tuple(j.shape)}")
    gram = j @ torch.swapaxes(j, -1, -2)
    det = torch.linalg.det(gram)
    return torch.sqrt(torch.clamp(det, min=0.0))


def dcpc_message(ee_goal_pos, ee_pos, jacobian):
    """5-D DCPC message ``[goal-cur(3), ||goal-cur||, manipulability]``; batch dims preserved."""
    torch = _torch()
    goal = torch.as_tensor(ee_goal_pos)
    cur = torch.as_tensor(ee_pos)
    if goal.shape[-1:] != (3,) or cur.shape[-1:] != (3,):
        raise ValueError(f"positions must end in 3, got {tuple(goal.shape)} and {tuple(cur.shape)}")
    j = torch.as_tensor(jacobian)
    delta = goal - cur
    lead = torch.broadcast_shapes(delta.shape[:-1], j.shape[:-2])
    delta = delta.expand(*lead, 3)
    j_full = j.expand(*lead, *j.shape[-2:])
    norm = torch.linalg.norm(delta, dim=-1, keepdim=True)
    manip = yoshikawa_manipulability(j_full)
    manip = manip.reshape(*lead, 1)
    return torch.cat([delta, norm, manip], dim=-1)


def graded_manipulability_penalty(rho, *, rho_critical: float, rho_soft: float, kappa: float, lam: float):
    """Torch mirror of ``rewards.graded_manipulability_penalty`` (same smoothstep, same plateaus)."""
    torch = _torch()
    if float(rho_soft) <= float(rho_critical):
        raise ValueError(f"rho_soft ({rho_soft}) must be > rho_critical ({rho_critical})")
    if float(kappa) < 0.0 or float(lam) < 0.0:
        raise ValueError("kappa and lam must be >= 0")
    r = torch.as_tensor(rho)
    r = torch.clamp(r, min=0.0)
    max_pen = float(kappa) * float(lam)
    span = float(rho_soft) - float(rho_critical)
    u = torch.clamp((float(rho_soft) - r) / span, 0.0, 1.0)
    smooth = 3.0 * u * u - 2.0 * u * u * u
    pen = max_pen * smooth
    pen = torch.where(r >= float(rho_soft), torch.zeros_like(pen), pen)
    pen = torch.where(r <= float(rho_critical), torch.full_like(pen, max_pen), pen)
    return pen


# --------------------------------------------------------------------------------------
# Quaternion / pose helpers (xyzw, Lab 3.0) used by the env runtime
# --------------------------------------------------------------------------------------


def quat_to_matrix(quat):
    """XYZ W quaternion(s) -> rotation matrix(ces) of shape ``(..., 3, 3)``."""
    torch = _torch()
    q = torch.as_tensor(quat)
    if q.shape[-1] != 4:
        raise ValueError(f"quaternion must end in 4 (xyzw), got {tuple(q.shape)}")
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1),
            torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1),
            torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1),
        ],
        dim=-2,
    )


def quat_rotate_inverse(quat, vec):
    """Rotate ``vec`` by the conjugate of ``quat`` (xyzw): base-frame transform of a world vector."""
    torch = _torch()
    q = torch.as_tensor(quat)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-12)
    v = torch.as_tensor(vec)
    # Rotate by inverse: q_inv = (-x,-y,-z,w); apply q_inv * v * q
    rot = quat_to_matrix(q)
    return (rot.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)


def rotation_matrix_to_axis_angle(rot):
    """Axis-angle vector of rotation matrix(ces) ``(...,3,3)`` (stable near 0 and pi)."""
    torch = _torch()
    r = torch.as_tensor(rot)
    trace = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    cos_angle = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
    angle = torch.acos(cos_angle)
    sin_angle = torch.sqrt(torch.clamp(1.0 - cos_angle * cos_angle, min=0.0))
    # skew part (R - R^T)/2 = sin(theta) * [w]_x
    vee = torch.stack(
        [r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]],
        dim=-1,
    ) * 0.5
    small = angle < 1e-5
    # Near zero: sin(theta) ~ theta, so the vee vector is already ~ theta*w.
    scale = torch.where(small, torch.ones_like(angle), angle / sin_angle.clamp(min=1e-8))
    axis_angle = vee * scale.unsqueeze(-1)
    return axis_angle


def euler_xyz_from_quat_xyzw(quat):
    """Roll, pitch, yaw from xyzw quaternion(s), matching isaaclab.utils.math.euler_xyz_from_quat."""
    torch = _torch()
    r = quat_to_matrix(quat)
    # R = Rz(yaw) Ry(pitch) Rx(roll)
    pitch = torch.asin(torch.clamp(-r[..., 2, 0], -1.0, 1.0))
    roll = torch.atan2(r[..., 2, 1], r[..., 2, 2])
    yaw = torch.atan2(r[..., 1, 0], r[..., 0, 0])
    return roll, pitch, yaw


def relative_pose_action(
    goal_pos,
    goal_rot,
    cur_pos,
    cur_rot,
    *,
    ik_scale: float,
    max_step_m: float,
    max_step_rad: float,
):
    """Relative-IK action (6) for a differential-IK action with ``use_relative_mode=True``.

    The action term moves the commanded pose by ``ik_scale * action`` per env step, so this
    returns ``clip(err, max_step) / ik_scale``: a full-error step clipped to the per-step limit.
    ``cur_rot``/``goal_rot`` are 3x3 rotation matrices; rotation error is goal @ cur^T as axis-angle.
    """
    torch = _torch()
    if float(ik_scale) <= 0.0:
        raise ValueError("ik_scale must be > 0")
    if float(max_step_m) < 0.0 or float(max_step_rad) < 0.0:
        raise ValueError("max step limits must be >= 0")
    delta_pos = torch.as_tensor(goal_pos) - torch.as_tensor(cur_pos)
    pos_norm = torch.linalg.norm(delta_pos, dim=-1, keepdim=True)
    pos_scale = torch.clamp(float(max_step_m) / pos_norm.clamp(min=1e-12), max=1.0)
    delta_pos = delta_pos * pos_scale

    delta_rot_mat = torch.as_tensor(goal_rot) @ torch.as_tensor(cur_rot).transpose(-1, -2)
    delta_rot = rotation_matrix_to_axis_angle(delta_rot_mat)
    rot_norm = torch.linalg.norm(delta_rot, dim=-1, keepdim=True)
    rot_scale = torch.clamp(float(max_step_rad) / rot_norm.clamp(min=1e-12), max=1.0)
    delta_rot = delta_rot * rot_scale
    action = torch.cat([delta_pos, delta_rot], dim=-1) / float(ik_scale)
    return action


__all__ = [
    "dcpc_message",
    "euler_xyz_from_quat_xyzw",
    "forward_kinematics",
    "geometric_jacobian",
    "graded_manipulability_penalty",
    "quat_rotate_inverse",
    "quat_to_matrix",
    "relative_pose_action",
    "yoshikawa_manipulability",
]
