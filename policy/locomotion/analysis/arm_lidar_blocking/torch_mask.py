"""Optional torch twin of :mod:`dynamic_mask` (imports torch lazily; NOT JEPLO-derived).

Same function contract and answer as ``dynamic_mask.arm_occlusion_pixel_mask``, but takes torch tensors
and runs the FK + ray-capsule distance maths in torch so it can be evaluated on the policy device. Torch
is imported inside the function only, so importing this module on the CPU laptop works without torch.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
try:
    from . import dynamic_mask as _dm
except Exception:  # noqa: BLE001 - file-path load when not imported as a package
    _spec = importlib.util.spec_from_file_location("_al_dynamic_mask_for_torch_mask", _HERE / "dynamic_mask.py")
    _dm = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _dm
    _spec.loader.exec_module(_dm)


def _torch_config(config_path, capsules_cfg, max_range_m):
    config = _dm.load_config(config_path)
    caps, max_range = _dm._capsule_list_and_range(capsules_cfg, max_range_m, config)
    return config, caps, max_range


def _torch_origin_quat(sensor_pose_in_base, torch, device=None):
    origin, quat = _dm._parse_sensor_pose(sensor_pose_in_base)
    return (
        torch.as_tensor(origin, dtype=torch.float64, device=device),
        torch.as_tensor(quat, dtype=torch.float64, device=device),
    )


def _quat_matrix_torch(quat, torch):
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    n = torch.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
        ],
        dim=0,
    )


def _rpy_matrix_torch(roll, pitch, yaw, torch, device=None):
    roll_t = torch.tensor(roll, dtype=torch.float64, device=device)
    pitch_t = torch.tensor(pitch, dtype=torch.float64, device=device)
    yaw_t = torch.tensor(yaw, dtype=torch.float64, device=device)
    cr, sr = torch.cos(roll_t), torch.sin(roll_t)
    cp, sp = torch.cos(pitch_t), torch.sin(pitch_t)
    cy, sy = torch.cos(yaw_t), torch.sin(yaw_t)
    one = torch.tensor(1.0, dtype=torch.float64, device=device)
    zero = torch.tensor(0.0, dtype=torch.float64, device=device)
    rx = torch.stack(
        [torch.stack([one, zero, zero]), torch.stack([zero, cr, -sr]), torch.stack([zero, sr, cr])], dim=0
    )
    ry = torch.stack(
        [torch.stack([cp, zero, sp]), torch.stack([zero, one, zero]), torch.stack([-sp, zero, cp])], dim=0
    )
    rz = torch.stack(
        [torch.stack([cy, -sy, zero]), torch.stack([sy, cy, zero]), torch.stack([zero, zero, one])], dim=0
    )
    return rz @ ry @ rx


def _axis_angle_torch(axis, angles, torch):
    """Rodrigues rotation matrices (E, 3, 3) for a unit axis (3,) and angles (E,)."""
    x, y, z = axis[0], axis[1], axis[2]
    c = torch.cos(angles)
    s = torch.sin(angles)
    c1 = 1.0 - c
    e = angles.shape[0]
    return torch.stack(
        [
            torch.stack([x * x * c1 + c, x * y * c1 - z * s, x * z * c1 + y * s], dim=-1),
            torch.stack([y * x * c1 + z * s, y * y * c1 + c, y * z * c1 - x * s], dim=-1),
            torch.stack([z * x * c1 - y * s, z * y * c1 + x * s, z * z * c1 + c], dim=-1),
        ],
        dim=-2,
    ).expand(e, 3, 3)


def _link_transforms_torch(q, kin, gripper_q, torch):
    """(E, 4, 4) transforms for every arm link in the Go2 base frame (torch.float64)."""
    e = q.shape[0]
    device = q.device
    t = torch.eye(4, dtype=torch.float64, device=device).unsqueeze(0).repeat(e, 1, 1)
    out = {"base": t.clone()}
    qmap = {name: q[:, k] for k, name in enumerate(kin.JOINT_NAMES)}
    for joint in kin.CHAIN:
        origin = torch.eye(4, dtype=torch.float64, device=device).unsqueeze(0).repeat(e, 1, 1)
        origin[:, :3, :3] = _rpy_matrix_torch(*joint.origin_rpy, torch, device=device)
        origin[:, :3, 3] = torch.tensor(joint.origin_xyz, dtype=torch.float64, device=device)
        t = t @ origin
        if joint.kind == "revolute":
            axis = torch.tensor(joint.axis, dtype=torch.float64, device=device)
            axis = axis / torch.linalg.norm(axis)
            r = torch.eye(4, dtype=torch.float64, device=device).unsqueeze(0).repeat(e, 1, 1)
            r[:, :3, :3] = _axis_angle_torch(axis, qmap[joint.name], torch)
            t = t @ r
        out[joint.child] = t.clone()
    t6 = out["link6"]
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_FINGER_JOINT_ORIGINS_LINK6,
        ARX5_FINGER_SPECS,
    )

    for jn in ("joint7", "joint8"):
        fspec = ARX5_FINGER_SPECS[jn]
        tf = torch.eye(4, dtype=torch.float64, device=device).unsqueeze(0).repeat(e, 1, 1)
        tf[:, :3, 3] = torch.tensor(ARX5_FINGER_JOINT_ORIGINS_LINK6[jn], dtype=torch.float64, device=device)
        slide = torch.eye(4, dtype=torch.float64, device=device).unsqueeze(0).repeat(e, 1, 1)
        axis = torch.tensor(fspec.axis, dtype=torch.float64, device=device)
        slide[:, :3, 3] = gripper_q[jn].unsqueeze(-1) * axis.unsqueeze(0)
        out[fspec.link] = t6 @ tf @ slide
    return out


def _segment_segment_distance_torch(origin, ray_ends, a, b, torch):
    """Distances (E, R) from ray segments [origin, ray_ends[r]] to capsule segments [a[e], b[e]]."""
    d1 = ray_ends - origin  # (R, 3)
    d2 = b - a  # (E, 3)
    r = origin.unsqueeze(0) - a  # (E, 3)
    a_dot = (d1 * d1).sum(-1)  # (R,)
    e_dot = (d2 * d2).sum(-1)  # (E,)
    f = (d2 * r).sum(-1)  # (E,)
    c = d1 @ r.T  # (R, E)
    b_dot = d1 @ d2.T  # (R, E)
    a_dot2 = a_dot.unsqueeze(-1)  # (R, 1)
    e_dot2 = e_dot.unsqueeze(0)  # (1, E)
    f2 = f.unsqueeze(0)  # (1, E)
    denom = a_dot2 * e_dot2 - b_dot * b_dot
    safe = torch.where(denom > 1e-12, denom, torch.ones_like(denom))
    s = torch.where(denom > 1e-12, (b_dot * f2 - c * e_dot2) / safe, torch.zeros_like(denom))
    s = s.clamp(0.0, 1.0)
    t = (b_dot * s + f2) / torch.where(e_dot2 > 1e-18, e_dot2, torch.ones_like(e_dot2))
    s = torch.where(
        t < 0.0,
        (-c / a_dot2.clamp_min(1e-18)).clamp(0.0, 1.0),
        torch.where(t > 1.0, ((b_dot - c) / a_dot2.clamp_min(1e-18)).clamp(0.0, 1.0), s),
    )
    t = t.clamp(0.0, 1.0)
    # c1 (R, E, 3) and c2 (R, E, 3)
    c1 = origin.unsqueeze(0).unsqueeze(1) + s.T.unsqueeze(-1) * d1.unsqueeze(0)
    c2 = a.unsqueeze(1) + t.T.unsqueeze(-1) * d2.unsqueeze(1)
    return torch.linalg.norm(c1 - c2, dim=-1)  # (E, R)


def arm_occlusion_pixel_mask(
    arm_joint_pos_by_name,
    ray_dirs_sensor,
    capsules_cfg,
    sensor_pose_in_base,
    *,
    max_range_m: float | None = None,
    gripper_joint_pos_by_name=None,
    config_path: str | Path | None = None,
    device=None,
):
    """Torch twin of ``dynamic_mask.arm_occlusion_pixel_mask`` (same boolean result, leading env dims)."""
    import torch

    config, caps, max_range = _torch_config(config_path, capsules_cfg, max_range_m)
    if not isinstance(arm_joint_pos_by_name, Mapping):
        raise TypeError("arm_joint_pos_by_name must be a mapping keyed by arm joint name")
    kin = _dm._load_kin()
    missing = [n for n in kin.JOINT_NAMES if n not in arm_joint_pos_by_name]
    unknown = [n for n in arm_joint_pos_by_name if n not in kin.JOINT_NAMES]
    if missing or unknown:
        raise ValueError(f"arm_joint_pos_by_name keys mismatch: missing={missing}, unknown={unknown}")
    arrays = [
        torch.as_tensor(arm_joint_pos_by_name[n], dtype=torch.float64, device=device) for n in kin.JOINT_NAMES
    ]
    batch_shape = tuple(arrays[0].shape)
    for name, arr in zip(kin.JOINT_NAMES, arrays, strict=True):
        if tuple(arr.shape) != batch_shape:
            raise ValueError(f"joint {name} shape {tuple(arr.shape)} != {batch_shape}")
    n_envs = int(np.prod(batch_shape)) if batch_shape else 1
    q = torch.stack(arrays, dim=-1).reshape(n_envs, kin.N_DOF)
    device = q.device

    defaults = {
        "joint7": float(config["gripper"]["joint7_m"]),
        "joint8": float(config["gripper"]["joint8_m"]),
    }
    gripper_q = {}
    for name, default in defaults.items():
        if gripper_joint_pos_by_name is not None and name in gripper_joint_pos_by_name:
            val = torch.as_tensor(gripper_joint_pos_by_name[name], dtype=torch.float64, device=device)
            val = val.expand(batch_shape).reshape(n_envs) if batch_shape else val.reshape(1)
        else:
            val = torch.full((n_envs,), default, dtype=torch.float64, device=device)
        gripper_q[name] = val

    origin, quat = _torch_origin_quat(sensor_pose_in_base, torch, device=device)
    rot = _quat_matrix_torch(quat, torch)
    dirs = torch.as_tensor(ray_dirs_sensor, dtype=torch.float64, device=q.device)
    n_v = int(config["pattern"]["vertical_rays"])
    n_h = int(config["pattern"]["horizontal_rays"])
    if dirs.ndim == 3 and tuple(dirs.shape) == (n_v, n_h, 3):
        dirs_flat = dirs.reshape(n_v * n_h, 3)
    elif dirs.ndim == 2 and tuple(dirs.shape) == (n_v * n_h, 3):
        dirs_flat = dirs
    else:
        raise ValueError(f"ray_dirs_sensor must have shape ({n_v}, {n_h}, 3) or ({n_v * n_h}, 3)")
    dirs_base = dirs_flat @ rot.T
    norms = torch.linalg.norm(dirs_base, dim=1)
    if not norms.is_meta and bool((norms < 1e-12).any()):
        raise ValueError("ray_dirs_sensor contains a zero-length direction")
    unit = dirs_base / norms.unsqueeze(-1)
    ray_ends = origin.unsqueeze(0) + float(max_range) * unit

    transforms = _link_transforms_torch(q, kin, gripper_q, torch)
    hits = torch.zeros((n_envs, n_v * n_h), dtype=torch.bool, device=q.device)
    for cap in caps:
        t = transforms[cap["link"]]
        rot_t, pos_t = t[:, :3, :3], t[:, :3, 3]
        p0 = torch.tensor(cap["p0"], dtype=torch.float64, device=q.device)
        p1 = torch.tensor(cap["p1"], dtype=torch.float64, device=q.device)
        starts = torch.einsum("eij,j->ei", rot_t, p0) + pos_t
        ends = torch.einsum("eij,j->ei", rot_t, p1) + pos_t
        dist = _segment_segment_distance_torch(origin, ray_ends, starts, ends, torch)
        hits |= dist <= float(cap["radius_m"])
    return hits.reshape(batch_shape + (n_v, n_h))
