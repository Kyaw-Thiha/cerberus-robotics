"""Build low/high hand-target pools that are reachable by construction.

Samples body/arm poses within task limits and keeps those inside family, collision, floor and planted-foot bounds.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
_DT = torch.float64
_FLOOR_CLEARANCE_M = 0.01
_ARM_AWARE_CONFIG = "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml"
_DEFAULT_ROBOT_FACTS = "policy/locomotion/tasks/whole_body_v1/configs/robot_facts_go2_arx5.yaml"
_TASK_CONFIG_DIR = Path(__file__).with_name("configs")


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_repo_modules():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    torch_ops = _load_module(
        "_wb_reachable_torch_ops", REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py"
    )
    torch_mask = _load_module(
        "_wb_reachable_torch_mask", REPO_ROOT / "policy/locomotion/analysis/arm_lidar_blocking/torch_mask.py"
    )
    return torch_ops, torch_mask


def _quat_from_matrix(rot: torch.Tensor) -> torch.Tensor:
    """xyzw quaternion from rotation matrices (..., 3, 3)."""
    m = rot
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    w = torch.sqrt(torch.clamp(1.0 + trace, min=1e-12)) * 0.5
    x = (m[..., 2, 1] - m[..., 1, 2]) / (4.0 * w)
    y = (m[..., 0, 2] - m[..., 2, 0]) / (4.0 * w)
    z = (m[..., 1, 0] - m[..., 0, 1]) / (4.0 * w)
    quat = torch.stack([x, y, z, w], dim=-1)
    # Use the trace branch unless the rotation is near 180 degrees.
    small = trace < -0.99
    if bool(small.any()):
        m_s = m[small]
        diag = torch.stack([m_s[..., 0, 0], m_s[..., 1, 1], m_s[..., 2, 2]], dim=-1)
        largest = diag.argmax(dim=-1)
        q_s = torch.zeros(m_s.shape[:-2] + (4,), dtype=m.dtype, device=m.device)
        for axis in range(3):
            sel = largest == axis
            if not bool(sel.any()):
                continue
            sub = m_s[sel]
            i, j, k = axis, (axis + 1) % 3, (axis + 2) % 3
            r = torch.sqrt(torch.clamp(1.0 + sub[..., i, i] - sub[..., j, j] - sub[..., k, k], min=1e-12)) * 0.5
            q_s[sel, i] = r
            q_s[sel, j] = (sub[..., j, i] + sub[..., i, j]) / (4.0 * r)
            q_s[sel, k] = (sub[..., k, i] + sub[..., i, k]) / (4.0 * r)
            q_s[sel, 3] = (sub[..., k, j] - sub[..., j, k]) / (4.0 * r)
        quat = quat.clone()
        quat[small] = q_s
    return quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)


def _rpy_matrix(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    one, zero = torch.ones_like(roll), torch.zeros_like(roll)
    rx = torch.stack(
        [torch.stack([one, zero, zero], -1), torch.stack([zero, cr, -sr], -1), torch.stack([zero, sr, cr], -1)], -2
    )
    ry = torch.stack(
        [torch.stack([cp, zero, sp], -1), torch.stack([zero, one, zero], -1), torch.stack([-sp, zero, cp], -1)], -2
    )
    rz = torch.stack(
        [torch.stack([cy, -sy, zero], -1), torch.stack([sy, cy, zero], -1), torch.stack([zero, zero, one], -1)], -2
    )
    return rz @ ry @ rx


def _leg_violation_one(foot: torch.Tensor, leg: Mapping) -> torch.Tensor:
    hip = torch.as_tensor(leg["hip_origin"], dtype=_DT)
    side = float(leg["side"])
    l1 = float(leg["l1"])
    l2 = float(leg["l2"])
    lower = torch.as_tensor(leg["lower"], dtype=_DT)
    upper = torch.as_tensor(leg["upper"], dtype=_DT)
    lateral = side * float(leg["thigh_offset_m"])
    hip_limit = float(leg["hip_limit_rad"])
    d = foot - hip
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    rad = torch.sqrt(dy * dy + dz * dz)
    r_min = 2.0 * l1 * math.cos(float(lower[2]) / 2.0)
    r_max = 2.0 * l1 * math.cos(float(upper[2]) / 2.0)
    best = torch.full_like(dx, 10.0)
    # Take the closer of the two knee-bend branches.
    for sign in (1.0, -1.0):
        z = sign * torch.sqrt(torch.clamp(rad * rad - lateral * lateral, min=0.0))
        qh = torch.atan2(dz, dy) - torch.atan2(z, torch.full_like(z, lateral))
        qh = (qh + math.pi) % (2.0 * math.pi) - math.pi
        r = torch.sqrt(dx * dx + z * z)
        r_c = torch.clamp(r, r_min, r_max)
        qc = -2.0 * torch.acos(torch.clamp(r_c / (2.0 * l1), -1.0, 1.0))
        qt = torch.atan2(-dx, -z) - 0.5 * qc
        qt = (qt + math.pi) % (2.0 * math.pi) - math.pi
        v_r = torch.abs(r - r_c)
        v_h = torch.clamp(-qh - hip_limit, min=0.0) + torch.clamp(qh - hip_limit, min=0.0)
        v_t = torch.clamp(lower[1] - qt, min=0.0) + torch.clamp(qt - upper[1], min=0.0)
        v_rad = torch.clamp(abs(lateral) - rad, min=0.0)
        best = torch.minimum(best, v_r + 0.5 * (v_h + v_t) + v_rad)
    return best


def legs_reachable(
    h: torch.Tensor,
    roll: torch.Tensor,
    pitch: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    feet: torch.Tensor,
    legs: list[Mapping],
    tol: float = 1e-4,
) -> torch.Tensor:
    """True when every planted foot (heading frame, ground z=0) is inside its leg's reach."""
    root = torch.stack([dx, dy, h], dim=-1)
    rot = _rpy_matrix(roll, pitch, torch.zeros_like(roll))
    ok = torch.ones(h.shape[0], dtype=torch.bool)
    for k, leg in enumerate(legs):
        foot_ground = feet[k].expand(h.shape[0], 3)
        foot_base = torch.einsum("nij,nj->ni", rot.transpose(-1, -2), foot_ground - root)
        ok &= _leg_violation_one(foot_base, leg) <= tol
    return ok


class _Collision:
    """Arm capsule points against the trunk box and the floor, in the base frame."""

    def __init__(self, task_cfg: Mapping, torch_mask, arm_aware_path: Path):
        self._torch_mask = torch_mask
        arm_aware = yaml.safe_load(arm_aware_path.read_text(encoding="utf-8"))
        sc = arm_aware["reachable_pose_set"]["self_collision_filter"]
        capsule_path = sc["capsule_config_path"]
        capsule_path = Path(capsule_path)
        if not capsule_path.is_absolute():
            capsule_path = REPO_ROOT / capsule_path
        capsule_cfg = yaml.safe_load(capsule_path.read_text(encoding="utf-8"))
        self._gripper = {
            "joint7": float(capsule_cfg["gripper"]["joint7_m"]),
            "joint8": float(capsule_cfg["gripper"]["joint8_m"]),
        }
        size = torch.tensor([float(v) for v in sc["trunk_box_size_m"]], dtype=_DT)
        center = torch.tensor([float(v) for v in sc.get("trunk_box_center_m", (0.0, 0.0, 0.0))], dtype=_DT)
        self._box_min = center - 0.5 * size
        self._box_max = center + 0.5 * size
        self._clearance = float(sc.get("clearance_m", 0.0))
        self._excluded = {str(v) for v in sc.get("excluded_links", ())}
        self._enabled = bool(sc.get("enabled", True))
        self._kin = torch_mask._dm._load_kin() if hasattr(torch_mask, "_dm") else None
        self._capsules = []
        alphas = torch.linspace(0.0, 1.0, 5, dtype=_DT)
        for cap in capsule_cfg["capsules"]:
            p0 = torch.tensor(cap["p0"], dtype=_DT)
            p1 = torch.tensor(cap["p1"], dtype=_DT)
            pts = p0.unsqueeze(0) * (1.0 - alphas.unsqueeze(-1)) + p1.unsqueeze(0) * alphas.unsqueeze(-1)
            self._capsules.append((str(cap["link"]), pts, float(cap["radius_m"])))
        self._nominal_h = float(task_cfg["observation"]["nominal_base_height_m"])

    def _transforms(self, q: torch.Tensor):
        kin = self._kin
        if kin is None:
            kin = self._torch_mask._dm._load_kin()
        n = q.shape[0]
        gripper = {name: torch.full((n,), value, dtype=_DT) for name, value in self._gripper.items()}
        return self._torch_mask._link_transforms_torch(q, kin, gripper, torch)

    def check(self, q: torch.Tensor, root_z: torch.Tensor, rot_body: torch.Tensor):
        """Return (trunk_overlap, floor_ok) booleans (N,), base-frame trunk, floor in heading frame."""
        transforms = self._transforms(q.to(_DT))
        n = q.shape[0]
        trunk_hit = torch.zeros(n, dtype=torch.bool)
        floor_ok = torch.ones(n, dtype=torch.bool)
        ground_z = -self._nominal_h
        for link, pts, radius in self._capsules:
            t = transforms.get(link)
            if t is None:
                continue
            pos = t[:, :3, 3]
            rot = t[:, :3, :3]
            world = pos.unsqueeze(1) + torch.einsum("nij,pj->npi", rot, pts)
            if self._enabled and link not in self._excluded:
                clamped = torch.minimum(torch.maximum(world, self._box_min), self._box_max)
                dist = torch.linalg.norm(world - clamped, dim=-1)
                trunk_hit |= (dist <= radius + self._clearance).any(dim=-1)
            z = torch.einsum("ni,npi->np", rot_body[:, 2, :], world) + root_z.unsqueeze(-1) - ground_z
            floor_ok &= (z - radius >= _FLOOR_CLEARANCE_M).all(dim=-1)
        return trunk_hit, floor_ok


def _family_bounds_ok(
    pos: torch.Tensor,
    quat: torch.Tensor,
    family: str,
    task_cfg: Mapping,
) -> torch.Tensor:
    targets = task_cfg["targets"]
    fam = targets[family]
    nominal = float(task_cfg["observation"]["nominal_base_height_m"])
    h_lo, h_hi = (float(v) for v in fam["height_m"])
    height = pos[:, 2] + nominal
    ok = (height >= h_lo) & (height <= h_hi)
    radius = torch.linalg.norm(pos[:, :2], dim=-1)
    r_lo, r_hi = (float(v) for v in fam.get("radius_m", targets["radius_m"]))
    ok &= (radius >= r_lo) & (radius <= r_hi)
    psi = torch.rad2deg(torch.atan2(pos[:, 1], pos[:, 0]))
    psi_lo, psi_hi = (float(v) for v in fam.get("psi_deg", targets["psi_deg"]))
    ok &= (psi >= psi_lo) & (psi <= psi_hi)
    rot = _quat_to_matrix(quat)
    pitch = torch.asin((-rot[..., 2, 0]).clamp(-1.0, 1.0))
    roll = torch.atan2(rot[..., 2, 1], rot[..., 2, 2])
    yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    orient = torch.rad2deg(torch.stack([roll, pitch, yaw], dim=-1))
    o_lo, o_hi = (float(v) for v in fam.get("orientation_deg", targets["orientation_deg"]))
    ok &= ((orient >= o_lo) & (orient <= o_hi)).all(dim=-1)
    ok &= pos[:, 0] >= float(targets["x_min_m"])
    return ok


def _quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    row1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    row2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _sample_candidates(count: int, task_cfg: Mapping, facts: Mapping, seed: int):
    gen = torch.Generator().manual_seed(seed)
    arm_names = list(facts["arm_joint_names"])
    soft = task_cfg["robot"]["arm_soft_limits"]
    low = torch.tensor([float(soft[name][0]) for name in arm_names], dtype=_DT)
    high = torch.tensor([float(soft[name][1]) for name in arm_names], dtype=_DT)
    arm = low + (high - low) * torch.rand((count, len(arm_names)), generator=gen, dtype=_DT)
    limits = facts["sampling"]
    h = limits["height_m"][0] + (limits["height_m"][1] - limits["height_m"][0]) * torch.rand(
        (count,), generator=gen, dtype=_DT
    )
    max_tilt = math.radians(float(limits["max_tilt_deg"]))
    roll = (2.0 * torch.rand((count,), generator=gen, dtype=_DT) - 1.0) * max_tilt
    pitch = (2.0 * torch.rand((count,), generator=gen, dtype=_DT) - 1.0) * max_tilt
    shift = float(limits["max_shift_m"])
    dx = (2.0 * torch.rand((count,), generator=gen, dtype=_DT) - 1.0) * shift
    dy = (2.0 * torch.rand((count,), generator=gen, dtype=_DT) - 1.0) * shift
    return arm, h, roll, pitch, dx, dy


def _filter_candidates(
    arm: torch.Tensor,
    h: torch.Tensor,
    roll: torch.Tensor,
    pitch: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    family: str,
    task_cfg: Mapping,
    facts: Mapping,
    torch_ops,
    collision: _Collision,
    legs: list[Mapping],
    feet: torch.Tensor,
    nominal_h: float,
) -> tuple[torch.Tensor, ...]:
    pos_arm, rot_arm = torch_ops.forward_kinematics(arm)
    rot_body = _rpy_matrix(roll, pitch, torch.zeros_like(roll))
    root = torch.stack([dx, dy, h - nominal_h], dim=-1)
    target_pos = root + torch.einsum("nij,nj->ni", rot_body, pos_arm)
    target_rot = rot_body @ rot_arm
    quat = _quat_from_matrix(target_rot)
    keep = _family_bounds_ok(target_pos, quat, family, task_cfg)
    if bool(keep.any()):
        keep_idx = keep.nonzero(as_tuple=False).squeeze(-1)
        trunk_hit, floor_ok = collision.check(arm[keep_idx], root[keep_idx, 2], rot_body[keep_idx])
        keep[keep_idx] &= ~trunk_hit & floor_ok
    if bool(keep.any()):
        keep_idx = keep.nonzero(as_tuple=False).squeeze(-1)
        leg_ok = legs_reachable(
            h[keep_idx], roll[keep_idx], pitch[keep_idx], dx[keep_idx], dy[keep_idx], feet, legs
        )
        keep[keep_idx] &= leg_ok
    idx = keep.nonzero(as_tuple=False).squeeze(-1)
    body = torch.stack([h, roll, pitch, dx, dy], dim=-1)
    return target_pos[idx], quat[idx], body[idx], arm[idx]


def _thin(pos, quat, body, arm, family, task_cfg, count, seed):
    """Keep at most a fair share per (height, radius, psi) cell, then top up randomly."""
    gen = torch.Generator().manual_seed(seed)
    n = pos.shape[0]
    if n <= count:
        order = torch.randperm(n, generator=gen)
        return pos[order], quat[order], body[order], arm[order]
    targets = task_cfg["targets"]
    fam = targets[family]
    nominal = float(task_cfg["observation"]["nominal_base_height_m"])
    height = pos[:, 2] + nominal
    h_lo, h_hi = (float(v) for v in fam["height_m"])
    r_lo, r_hi = (float(v) for v in fam.get("radius_m", targets["radius_m"]))
    psi_lo, psi_hi = (float(v) for v in fam.get("psi_deg", targets["psi_deg"]))
    n_h, n_r, n_a = 12, 12, 12
    ih = torch.clamp(((height - h_lo) / (h_hi - h_lo) * n_h).long(), 0, n_h - 1)
    radius = torch.linalg.norm(pos[:, :2], dim=-1)
    ir = torch.clamp(((radius - r_lo) / (r_hi - r_lo) * n_r).long(), 0, n_r - 1)
    psi = torch.rad2deg(torch.atan2(pos[:, 1], pos[:, 0]))
    ia = torch.clamp(((psi - psi_lo) / (psi_hi - psi_lo) * n_a).long(), 0, n_a - 1)
    cell = (ih * n_r + ir) * n_a + ia
    order = torch.randperm(n, generator=gen)
    cells_ordered = cell[order]
    sort_idx = torch.argsort(cells_ordered, stable=True)
    order = order[sort_idx]
    cells_sorted = cells_ordered[sort_idx]
    unique, counts = torch.unique_consecutive(cells_sorted, return_counts=True)
    # Keep at most one fair share per cell, then top up from leftover cells.
    quota = max(1, math.ceil(count / int(unique.numel())))
    thin: list[torch.Tensor] = []
    at_quota: list[torch.Tensor] = []
    leftover: list[torch.Tensor] = []
    start = 0
    for cnt in counts.tolist():
        group = order[start : start + cnt]
        start += cnt
        if cnt < quota:
            thin.append(group)
        else:
            at_quota.append(group[:quota])
            if cnt > quota:
                leftover.append(group[quota:])
    empty = order.new_empty((0,), dtype=torch.long)
    thin_selected = torch.cat(thin) if thin else empty
    quota_selected = torch.cat(at_quota) if at_quota else empty
    need = count - thin_selected.numel()
    if need <= quota_selected.numel():
        pick = torch.randperm(quota_selected.numel(), generator=gen)[:need]
        selected = torch.cat([thin_selected, quota_selected[pick]])
    else:
        selected = torch.cat([thin_selected, quota_selected]) if quota_selected.numel() else thin_selected
        need = count - selected.numel()
        shuffled = [group[torch.randperm(group.numel(), generator=gen)] for group in leftover]
        pointers = [0] * len(shuffled)
        extras: list[torch.Tensor] = []
        while need > 0:
            progressed = False
            for i, group in enumerate(shuffled):
                if need <= 0:
                    break
                if pointers[i] < group.numel():
                    extras.append(group[pointers[i] : pointers[i] + 1])
                    pointers[i] += 1
                    need -= 1
                    progressed = True
            if not progressed:
                break
        if extras:
            selected = torch.cat([selected, torch.cat(extras)])
    selected = selected[torch.randperm(selected.numel(), generator=gen)]
    return pos[selected], quat[selected], body[selected], arm[selected]


def _load_static_hold():
    return _load_module("_wb_reachable_static_hold", Path(__file__).with_name("static_hold.py"))


def _hold_mask(hold_model, hold_cfg, body, arm, base_xy=None):
    """Combined hold-rule mask over the configured payload masses."""
    hold = _load_static_hold()
    passed = None
    for mass in [float(v) for v in hold_cfg["payload_masses_kg"]]:
        res = hold_model.evaluate(body[:, 0], body[:, 1], body[:, 2], arm, mass, base_xy=base_xy)
        p = hold.hold_pass(res, hold_cfg)
        passed = p["pass"] if passed is None else passed & p["pass"]
    return passed


def _arm_soft_limits(task_cfg):
    names = list(task_cfg["robot"]["arm_joint_names"])
    soft = task_cfg["robot"]["arm_soft_limits"]
    low = torch.tensor([float(soft[n][0]) for n in names], dtype=_DT)
    high = torch.tensor([float(soft[n][1]) for n in names], dtype=_DT)
    return low, high


def _floor_target_rot(psi_deg, theta_deg):
    """Gripper rotation with +x approach axis pointing down/outward at the given angle."""
    psi = torch.deg2rad(torch.as_tensor(psi_deg, dtype=_DT))
    theta = torch.deg2rad(torch.as_tensor(theta_deg, dtype=_DT))
    c, s = torch.cos(psi), torch.sin(psi)
    ct, st = torch.cos(theta), torch.sin(theta)
    zero = torch.zeros_like(c)
    x = torch.stack([ct * c, ct * s, -st], dim=-1)
    y = torch.stack([-s, c, zero], dim=-1)
    z = torch.linalg.cross(x, y, dim=-1)
    return torch.stack([x, y, z], dim=-1)


def _floor_arm_ik(torch_ops, target_pos, target_rot, body_h, body_roll, body_pitch, q_init, iters, base_xy=None):
    """Batched damped-least-squares arm IK in the ground frame."""
    n = target_pos.shape[0]
    rot_body = _rpy_matrix(body_roll, body_pitch, torch.zeros_like(body_roll))
    base = torch.zeros((n, 3), dtype=_DT)
    if base_xy is not None:
        base[:, :2] = base_xy
    base[:, 2] = body_h
    tp = torch.einsum("nji,nj->ni", rot_body, target_pos - base)
    if target_rot.ndim == 2:
        tr = (rot_body.transpose(-1, -2) @ target_rot.unsqueeze(0))
    else:
        tr = rot_body.transpose(-1, -2) @ target_rot
    q = q_init.clone()
    lam = 0.05
    for _ in range(int(iters)):
        pos, rot = torch_ops.forward_kinematics(q)
        pos_err = tp - pos
        a = tr @ rot.transpose(-1, -2)
        e_rot = torch.stack(
            [a[..., 2, 1] - a[..., 1, 2], a[..., 0, 2] - a[..., 2, 0], a[..., 1, 0] - a[..., 0, 1]], dim=-1
        ) * 0.5
        err = torch.cat([pos_err, e_rot], dim=-1)
        if float(err.norm(dim=-1).max()) < 1e-6:
            break
        jac = torch_ops.geometric_jacobian(q)
        jjt = jac @ jac.transpose(-1, -2) + lam * lam * torch.eye(6, dtype=_DT)
        y = torch.linalg.solve(jjt, err.unsqueeze(-1)).squeeze(-1)
        dq = torch.einsum("nji,nj->ni", jac, y)
        norm = dq.norm(dim=-1, keepdim=True)
        q = q + dq * torch.clamp(0.3 / (norm + 1e-9), max=1.0)
    pos, rot = torch_ops.forward_kinematics(q)
    pos_err = (tp - pos).norm(dim=-1)
    a = tr @ rot.transpose(-1, -2)
    ang_err = torch.acos(torch.clamp((a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2] - 1.0) / 2.0, -1.0, 1.0))
    return q, pos_err, ang_err


def _floor_body_grid(task_cfg, facts, hold_facts, torch_ops):
    floor = hold_facts["floor"]
    limits = facts["sampling"]
    hs = torch.linspace(float(limits["height_m"][0]), float(limits["height_m"][1]), int(floor["body_grid"]["height"]), dtype=_DT)
    tilt = math.radians(float(limits["max_tilt_deg"]))
    rolls = torch.linspace(-tilt, tilt, int(floor["body_grid"]["tilt"]), dtype=_DT)
    pitches = torch.linspace(-tilt, tilt, int(floor["body_grid"]["tilt"]), dtype=_DT)
    grid = torch.cartesian_prod(hs, rolls, pitches)
    legs = list(facts["legs"])
    feet = torch.tensor([leg["planted_foot"] for leg in legs], dtype=_DT)
    ok = legs_reachable(
        grid[:, 0], grid[:, 1], grid[:, 2],
        torch.zeros(grid.shape[0], dtype=_DT), torch.zeros(grid.shape[0], dtype=_DT), feet, legs,
    )
    return grid[ok]


def _floor_path_offsets(hold_facts, key):
    floor = hold_facts["floor"]
    pts = int(floor[key])
    return torch.linspace(float(floor["approach_height_m"]), 0.0, pts, dtype=_DT)


def _floor_solve_combo(
    task_cfg, facts, hold_facts, hold_model, hold_cfg, torch_ops,
    distance, psi_deg, theta_deg, object_height,
    body_grid=None, seeds=None, offsets=None, max_paths=None, max_grasps=None,
):
    """Find valid constant-body paths for one floor object and gripper pitch."""
    floor = hold_facts["floor"]
    if body_grid is None:
        body_grid = _floor_body_grid(task_cfg, facts, hold_facts, torch_ops)
    if seeds is None:
        seeds = torch.tensor(floor["ik_seeds"], dtype=_DT)
    if offsets is None:
        offsets = _floor_path_offsets(hold_facts, "path_points")
    psi = math.radians(float(psi_deg))
    theta = math.radians(float(theta_deg))
    obj = torch.tensor(
        [float(distance) * math.cos(psi), float(distance) * math.sin(psi), float(object_height) / 2.0], dtype=_DT
    )
    rot = _floor_target_rot(psi_deg, theta_deg)
    c = body_grid.shape[0]
    pos = obj.unsqueeze(0).expand(c, 3)
    qs, pes, aes = [], [], []
    for seed in seeds:
        q, pe, ae = _floor_arm_ik(
            torch_ops, pos, rot, body_grid[:, 0], body_grid[:, 1], body_grid[:, 2],
            seed.unsqueeze(0).expand(c, 6), int(floor["ik_iterations"]),
        )
        qs.append(q)
        pes.append(pe)
        aes.append(ae)
    q = torch.cat(qs, dim=0)
    pe = torch.cat(pes, dim=0)
    ae = torch.cat(aes, dim=0)
    body = body_grid.repeat(len(seeds), 1)
    body = torch.cat([body, torch.zeros((body.shape[0], 2), dtype=_DT)], dim=1)
    low, high = _arm_soft_limits(task_cfg)
    ok = (pe < 1e-3) & (ae < 1e-2) & (q >= low - 1e-6).all(-1) & (q <= high + 1e-6).all(-1)
    if not bool(ok.any()):
        return None
    body = body[ok]
    qg = q[ok]
    if max_grasps is not None and body.shape[0] > max_grasps:
        order = torch.randperm(body.shape[0], generator=torch.Generator().manual_seed(7))[:max_grasps]
        body = body[order]
        qg = qg[order]
    k = body.shape[0]
    t = offsets.shape[0]
    targets = (obj.unsqueeze(0).unsqueeze(0) + offsets[None, :, None] * torch.tensor([0.0, 0.0, 1.0], dtype=_DT)[None, None, :])
    targets = targets.expand(k, t, 3).reshape(-1, 3)
    body_all = body.repeat_interleave(t, 0)
    q_init = qg.repeat_interleave(t, 0)
    rot_all = rot.unsqueeze(0).expand(k * t, 3, 3)
    qp, pep, aep = _floor_arm_ik(
        torch_ops, targets, rot_all, body_all[:, 0], body_all[:, 1], body_all[:, 2], q_init, 30,
    )
    okp = (pep < 1e-3) & (aep < 1e-2) & (qp >= low - 1e-6).all(-1) & (qp <= high + 1e-6).all(-1)
    okp = okp.reshape(k, t).all(dim=1)
    if not bool(okp.any()):
        return None
    body = body[okp]
    qpath = qp.reshape(k, t, 6)[okp]
    k = body.shape[0]
    body_rep = body.repeat_interleave(t, 0)
    arm_rep = qpath.reshape(-1, 6)
    passed = _hold_mask(hold_model, hold_cfg, body_rep, arm_rep, base_xy=body_rep[:, 3:5]).reshape(k, t).all(dim=1)
    if not bool(passed.any()):
        return None
    body = body[passed]
    qpath = qpath[passed]
    k = body.shape[0]
    if max_paths is not None and k > max_paths:
        order = torch.randperm(k)[:max_paths]
        body = body[order]
        qpath = qpath[order]
    k = body.shape[0]
    body_rep = body.repeat_interleave(t, 0)
    arm_rep = qpath.reshape(-1, 6)
    payload = float(hold_cfg["payload_masses_kg"][-1])
    res = hold_model.evaluate(body_rep[:, 0], body_rep[:, 1], body_rep[:, 2], arm_rep, payload, base_xy=body_rep[:, 3:5])
    margin = res["com_margin_m"].reshape(k, t).min(dim=1).values
    quat = _quat_from_matrix(rot)
    return {
        "body": body,
        "arm": qpath,
        "margin": margin,
        "pos_ground": obj.unsqueeze(0).unsqueeze(0) + offsets[None, :, None] * torch.tensor([0.0, 0.0, 1.0], dtype=_DT)[None, None, :],
        "quat": quat,
        "object_pos": obj,
        "object_size": torch.tensor([float(floor["object_width_m"]), float(floor["object_depth_m"]), float(object_height)], dtype=_DT),
        "gripper_pitch_deg": float(theta_deg),
        "offsets": offsets,
    }


def _floor_paths_from_grasps(task_cfg, facts, hold_facts, hold_model, hold_cfg, torch_ops, grasps):
    """Verify straight-down paths from 10 cm above each sampled floor grasp."""
    floor = hold_facts["floor"]
    offsets = _floor_path_offsets(hold_facts, "pool_path_points")
    t = offsets.shape[0]
    low, high = _arm_soft_limits(task_cfg)
    body = grasps["body"]
    arm_g = grasps["arm"]
    pos_g = grasps["pos_ground"]
    quat = grasps["quat"]
    k = body.shape[0]
    rot = _quat_to_matrix(quat)
    targets = pos_g.unsqueeze(1) + offsets[None, :, None] * torch.tensor([0.0, 0.0, 1.0], dtype=_DT)[None, None, :]
    targets = targets.reshape(-1, 3)
    body_rep = body.repeat_interleave(t, 0)
    arm_rep = arm_g.repeat_interleave(t, 0)
    rot_rep = rot.repeat_interleave(t, 0)
    q, pe, ae = _floor_arm_ik(
        torch_ops, targets, rot_rep, body_rep[:, 0], body_rep[:, 1], body_rep[:, 2], arm_rep, 30,
        base_xy=body_rep[:, 3:5],
    )
    ok = (pe < 1e-3) & (ae < 1e-2) & (q >= low - 1e-6).all(-1) & (q <= high + 1e-6).all(-1)
    ok = ok.reshape(k, t).all(dim=1)
    if not bool(ok.any()):
        return None
    body = body[ok]
    pos_g = pos_g[ok]
    quat = quat[ok]
    rot = rot[ok]
    qpath = q.reshape(k, t, 6)[ok]
    k = body.shape[0]
    body_rep = body.repeat_interleave(t, 0)
    arm_rep = qpath.reshape(-1, 6)
    passed = _hold_mask(hold_model, hold_cfg, body_rep, arm_rep, base_xy=body_rep[:, 3:5]).reshape(k, t).all(dim=1)
    if not bool(passed.any()):
        return None
    body = body[passed]
    pos_g = pos_g[passed]
    quat = quat[passed]
    qpath = qpath[passed]
    k = body.shape[0]
    targets = (pos_g.unsqueeze(1) + offsets[None, :, None] * torch.tensor([0.0, 0.0, 1.0], dtype=_DT)[None, None, :])
    nominal = float(task_cfg["observation"]["nominal_base_height_m"])
    pos_heading = targets - torch.tensor([0.0, 0.0, nominal], dtype=_DT)
    return {
        "pos": pos_heading.reshape(-1, 3),
        "quat": quat.unsqueeze(1).expand(k, t, 4).reshape(-1, 4),
        "body": body.unsqueeze(1).expand(k, t, 5).reshape(-1, 5),
        "arm": qpath.reshape(-1, 6),
        "log": {"grasp_candidates": int(grasps["body"].shape[0]), "paths": int(k), "points": int(k * t)},
    }


def _generate_floor_family(task_cfg, facts, hold_model, hold_cfg, torch_ops, count, seed, verbose=False):
    """Sample floor grasps, verify their vertical paths and thin to the requested count."""
    hold_facts = hold_model.facts
    floor = hold_facts["floor"]
    nominal = float(task_cfg["observation"]["nominal_base_height_m"])
    grasp_cfg = copy.deepcopy(task_cfg)
    fam = dict(task_cfg["targets"]["floor"])
    # Keep sampled poses strictly inside the pool bounds after float32 rounding.
    fam["height_m"] = [
        float(floor["object_height_m"][0]) / 2.0 + 1e-4,
        float(floor["object_height_m"][1]) / 2.0 - 1e-4,
    ]
    if "radius_m" in fam:
        fam["radius_m"] = [float(fam["radius_m"][0]) + 1e-4, float(fam["radius_m"][1]) - 1e-4]
    if "psi_deg" in fam:
        fam["psi_deg"] = [float(fam["psi_deg"][0]) + 0.01, float(fam["psi_deg"][1]) - 0.01]
    if "orientation_deg" in fam:
        fam["orientation_deg"] = [float(fam["orientation_deg"][0]) + 0.1, float(fam["orientation_deg"][1]) - 0.1]
    grasp_cfg["targets"]["floor"] = fam
    legs = list(facts["legs"])
    feet = torch.tensor([leg["planted_foot"] for leg in legs], dtype=_DT)
    arm_names = list(facts["arm_joint_names"])
    soft = task_cfg["robot"]["arm_soft_limits"]
    arm_low = torch.tensor([float(soft[n][0]) for n in arm_names], dtype=_DT) - 1e-6
    arm_high = torch.tensor([float(soft[n][1]) for n in arm_names], dtype=_DT) + 1e-6
    pitch_lo, pitch_hi = (float(v) for v in floor["gripper_pitch_deg"])
    collected = {key: [] for key in ("body", "arm", "pos", "quat")}
    total_points = 0
    valid_grasps = 0
    attempt = 0
    max_attempts = 400
    chunk = 50_000
    gen = torch.Generator().manual_seed(seed + 5000)
    while total_points < 2 * count and attempt < max_attempts:
        attempt += 1
        arm, h, roll, pitch, dx, dy = _sample_candidates(chunk, task_cfg, facts, seed + 2000 + attempt)
        pos_arm, rot_arm = torch_ops.forward_kinematics(arm)
        rot_body = _rpy_matrix(roll, pitch, torch.zeros_like(roll))
        root = torch.stack([dx, dy, h - nominal], dim=-1)
        pos = root + torch.einsum("nij,nj->ni", rot_body, pos_arm)
        rot = rot_body @ rot_arm
        quat = _quat_from_matrix(rot)
        keep = _family_bounds_ok(pos, quat, "floor", grasp_cfg)
        pitch_hand = torch.rad2deg(torch.asin((-rot[:, 2, 0]).clamp(-1.0, 1.0)))
        keep &= (pitch_hand >= pitch_lo) & (pitch_hand <= pitch_hi)
        if bool(keep.any()):
            idx = keep.nonzero(as_tuple=False).squeeze(-1)
            leg_ok = legs_reachable(h[idx], roll[idx], pitch[idx], dx[idx], dy[idx], feet, legs)
            idx = idx[leg_ok]
            keep = torch.zeros_like(keep)
            keep[idx] = True
        if bool(keep.any()):
            idx = keep.nonzero(as_tuple=False).squeeze(-1)
            body_idx = torch.stack([h[idx], roll[idx], pitch[idx], dx[idx], dy[idx]], dim=-1)
            arm_idx = arm[idx]
            hold_ok = _hold_mask(hold_model, hold_cfg, body_idx, arm_idx, base_xy=body_idx[:, 3:5])
            idx = idx[hold_ok]
            if bool(idx.any()):
                body_idx = torch.stack([h[idx], roll[idx], pitch[idx], dx[idx], dy[idx]], dim=-1)
                arm_idx = arm[idx]
                pos_g = pos[idx] + torch.tensor([0.0, 0.0, nominal], dtype=_DT)
                quat_idx = quat[idx]
                grasps = {"body": body_idx, "arm": arm_idx, "pos_ground": pos_g, "quat": quat_idx}
                paths = _floor_paths_from_grasps(task_cfg, facts, hold_facts, hold_model, hold_cfg, torch_ops, grasps)
                valid_grasps += int(paths["log"]["paths"]) if paths is not None else 0
                if paths is not None:
                    for key_src, key_dst in (("body", "body"), ("arm", "arm"), ("pos", "pos"), ("quat", "quat")):
                        collected[key_dst].append(paths[key_src])
                    total_points += int(paths["log"]["points"])
        if verbose and attempt % 20 == 0:
            print(f"[floor] chunk {attempt}: points {total_points}, paths {valid_grasps}", flush=True)
    if not collected["pos"]:
        raise RuntimeError("no valid floor targets found")
    cat = {key: torch.cat(values, dim=0) for key, values in collected.items()}
    pos, quat, body, arm = _thin(
        cat["pos"], cat["quat"], cat["body"], cat["arm"], "floor", task_cfg, count, seed + 9,
    )
    if pos.shape[0] < count:
        raise RuntimeError(f"only {pos.shape[0]} valid floor targets (< {count})")
    if verbose:
        print(f"[floor] kept {pos.shape[0]} from {cat['pos'].shape[0]} path points", flush=True)
    return {
        "floor_pos": pos.numpy().astype(np.float32),
        "floor_quat": quat.numpy().astype(np.float32),
        "floor_body": body.numpy().astype(np.float32),
        "floor_arm": arm.numpy().astype(np.float32),
    }


def generate_pool(
    task_cfg: Mapping,
    facts: Mapping,
    *,
    seed: int = 20261223,
    count: int = 16384,
    max_candidates: int = 80_000_000,
    chunk: int = 50_000,
    verbose: bool = False,
    robot_facts_sha256: str | None = None,
) -> dict[str, torch.Tensor]:
    """Generate low/high reachable targets; returns arrays keyed like the output npz."""
    facts = dict(facts)
    facts.setdefault("arm_joint_names", list(task_cfg["robot"]["arm_joint_names"]))
    torch_ops, torch_mask = _load_repo_modules()
    arm_aware_path = Path(facts.get("arm_aware_config", _ARM_AWARE_CONFIG))
    if not arm_aware_path.is_absolute():
        arm_aware_path = REPO_ROOT / arm_aware_path
    collision = _Collision(task_cfg, torch_mask, arm_aware_path)
    legs = list(facts["legs"])
    feet = torch.tensor([leg["planted_foot"] for leg in legs], dtype=_DT)
    nominal_h = float(task_cfg["observation"]["nominal_base_height_m"])
    config = _load_module("_wb_reachable_task_config_hash", Path(__file__).with_name("config.py"))
    result: dict[str, torch.Tensor] = {"seed": seed, "config_hash": config.config_hash(task_cfg)}
    if robot_facts_sha256 is not None:
        result["robot_facts_sha256"] = robot_facts_sha256
    enable_floor = "floor" in task_cfg["targets"]
    hold_model = None
    hold_cfg = None
    if enable_floor:
        hold = _load_static_hold()
        hold_model = hold.load_model()
        hold_cfg = hold_model.hold
    for family_index, family in enumerate(("low", "high")):
        kept = {key: [] for key in ("pos", "quat", "body", "arm")}
        total = 0
        attempt = 0
        while total < max_candidates:
            attempt += 1
            arm, h, roll, pitch, dx, dy = _sample_candidates(
                chunk, task_cfg, facts, seed + 1000 * family_index + attempt
            )
            pos, quat, body, arm_kept = _filter_candidates(
                arm, h, roll, pitch, dx, dy, family, task_cfg, facts,
                torch_ops, collision, legs, feet, nominal_h,
            )
            if enable_floor and family == "low" and pos.shape[0]:
                ok = _hold_mask(hold_model, hold_cfg, body, arm_kept, base_xy=body[:, 3:5])
                pos, quat, body, arm_kept = pos[ok], quat[ok], body[ok], arm_kept[ok]
            total += chunk
            if pos.shape[0]:
                kept["pos"].append(pos)
                kept["quat"].append(quat)
                kept["body"].append(body)
                kept["arm"].append(arm_kept)
            kept_n = sum(t.shape[0] for t in kept["pos"])
            if verbose:
                print(f"[pool] {family}: kept {kept_n}/{total}", flush=True)
            if kept_n >= count:
                break
        if not kept["pos"]:
            raise RuntimeError(f"no reachable {family} candidates found")
        cat = {key: torch.cat(values) for key, values in kept.items()}
        pos, quat, body, arm = _thin(
            cat["pos"], cat["quat"], cat["body"], cat["arm"], family, task_cfg, count,
            seed + 7 + family_index,
        )
        if pos.shape[0] < count:
            raise RuntimeError(f"only {pos.shape[0]} reachable {family} targets (< {count})")
        result[f"{family}_pos"] = pos.numpy().astype(np.float32)
        result[f"{family}_quat"] = quat.numpy().astype(np.float32)
        result[f"{family}_body"] = body.numpy().astype(np.float32)
        result[f"{family}_arm"] = arm.numpy().astype(np.float32)
    if enable_floor:
        floor_arrays = _generate_floor_family(
            task_cfg, facts, hold_model, hold_cfg, torch_ops, count, seed, verbose=verbose,
        )
        result.update(floor_arrays)
    return result


def rebuild_hand_pose(body: torch.Tensor, arm: torch.Tensor, nominal_h: float):
    """Rebuild target (pos, quat) from stored body [h, roll, pitch, dx, dy] and arm q."""
    torch_ops, _ = _load_repo_modules()
    pos_arm, rot_arm = torch_ops.forward_kinematics(arm.to(_DT))
    rot_body = _rpy_matrix(body[:, 1], body[:, 2], torch.zeros_like(body[:, 0]))
    root = torch.stack([body[:, 3], body[:, 4], body[:, 0] - nominal_h], dim=-1)
    pos = root + torch.einsum("nij,nj->ni", rot_body, pos_arm)
    return pos, _quat_from_matrix(rot_body @ rot_arm)


def validate_pool(pool: Mapping[str, np.ndarray], task_cfg: Mapping, sample: int = 500, seed: int = 0) -> dict:
    """Rebuild hand poses from stored body/arm poses; returns max position (m) and angle (rad) errors."""
    gen = torch.Generator().manual_seed(seed)
    nominal_h = float(task_cfg["observation"]["nominal_base_height_m"])
    report = {}
    families = ["low", "high"] + (["floor"] if "floor_pos" in pool else [])
    for family in families:
        pos = torch.as_tensor(pool[f"{family}_pos"], dtype=_DT)
        # Normalise stored quaternions before comparing angles.
        quat = torch.as_tensor(pool[f"{family}_quat"], dtype=_DT)
        quat = quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)
        body = torch.as_tensor(pool[f"{family}_body"], dtype=_DT)
        arm = torch.as_tensor(pool[f"{family}_arm"], dtype=_DT)
        idx = torch.randperm(pos.shape[0], generator=gen)[: min(sample, pos.shape[0])]
        rebuilt_pos, rebuilt_quat = rebuild_hand_pose(body[idx], arm[idx], nominal_h)
        pos_err = torch.linalg.norm(rebuilt_pos - pos[idx], dim=-1)
        dot = (rebuilt_quat * quat[idx]).sum(dim=-1).abs().clamp(max=1.0)
        ang_err = 2.0 * torch.acos(dot)
        report[family] = {
            "n": int(idx.numel()),
            "max_pos_error_m": float(pos_err.max()),
            "max_angle_error_rad": float(ang_err.max()),
        }
    return report


def coverage(pool: Mapping[str, np.ndarray], task_cfg: Mapping, family: str, bins: int = 12) -> dict:
    """Fraction of (height, radius, psi) cells occupied by the pool and by a uniform draw."""
    pos = torch.as_tensor(pool[f"{family}_pos"], dtype=_DT)
    targets = task_cfg["targets"]
    fam = targets[family]
    nominal = float(task_cfg["observation"]["nominal_base_height_m"])
    h_lo, h_hi = (float(v) for v in fam["height_m"])
    r_lo, r_hi = (float(v) for v in fam.get("radius_m", targets["radius_m"]))
    psi_lo, psi_hi = (float(v) for v in fam.get("psi_deg", targets["psi_deg"]))

    def cell_count(points):
        height = points[:, 2] + nominal
        radius = torch.linalg.norm(points[:, :2], dim=-1)
        psi = torch.rad2deg(torch.atan2(points[:, 1], points[:, 0]))
        ih = torch.clamp(((height - h_lo) / (h_hi - h_lo) * bins).long(), 0, bins - 1)
        ir = torch.clamp(((radius - r_lo) / (r_hi - r_lo) * bins).long(), 0, bins - 1)
        ia = torch.clamp(((psi - psi_lo) / (psi_hi - psi_lo) * bins).long(), 0, bins - 1)
        cell = (ih * bins + ir) * bins + ia
        return int(torch.unique(cell).numel())

    gen = torch.Generator().manual_seed(11)
    n = pos.shape[0]
    h = h_lo + (h_hi - h_lo) * torch.rand((n,), generator=gen, dtype=_DT)
    r = r_lo + (r_hi - r_lo) * torch.rand((n,), generator=gen, dtype=_DT)
    psi = psi_lo + (psi_hi - psi_lo) * torch.rand((n,), generator=gen, dtype=_DT)
    uniform_pos = torch.stack([r * torch.cos(torch.deg2rad(psi)), r * torch.sin(torch.deg2rad(psi)), h - nominal], dim=-1)
    total_cells = bins**3
    return {
        "pool_cells": cell_count(pos),
        "uniform_cells": cell_count(uniform_pos),
        "total_cells": total_cells,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="joint_body_v2")
    parser.add_argument("--out", default="outputs/whole_body_v2/target_pool.npz")
    parser.add_argument(
        "--robot-facts",
        default=_DEFAULT_ROBOT_FACTS,
        help="YAML/JSON robot geometry and sampling facts",
    )
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--count", type=int, default=16384)
    parser.add_argument("--max-candidates", type=int, default=80_000_000)
    args = parser.parse_args(argv)

    config_module = _load_module("_wb_reachable_task_config", Path(__file__).with_name("config.py"))
    if Path(args.config).suffix:
        task_cfg = config_module.load_config(args.config)
    else:
        task_cfg = config_module.load_config(_TASK_CONFIG_DIR / f"{args.config}.yaml")
    facts_path = Path(args.robot_facts)
    if not facts_path.is_absolute():
        facts_path = REPO_ROOT / facts_path
    facts_sha256 = hashlib.sha256(facts_path.read_bytes()).hexdigest()
    if facts_path.suffix in (".yaml", ".yml"):
        facts = yaml.safe_load(facts_path.read_text(encoding="utf-8"))
    else:
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
    facts.setdefault("arm_joint_names", list(task_cfg["robot"]["arm_joint_names"]))
    pool = generate_pool(
        task_cfg, facts, seed=args.seed, count=args.count, max_candidates=args.max_candidates,
        verbose=True, robot_facts_sha256=facts_sha256,
    )
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **pool)
    report = validate_pool(pool, task_cfg)
    print("[pool] validation:", json.dumps(report, indent=2))
    for family in ("low", "high") + (("floor",) if "floor_pos" in pool else ()):
        print(f"[pool] coverage {family}:", json.dumps(coverage(pool, task_cfg, family)))
    print(f"[pool] wrote {out} ({out.stat().st_size} bytes), config_hash={pool['config_hash']}, seed={pool['seed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
