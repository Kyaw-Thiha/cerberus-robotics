"""Build a pool of low/high hand targets that are reachable by construction.

Samples body pose and arm joints inside the task limits, computes the hand pose with the
existing arm FK, and keeps it when it is inside the family bounds, clear of the trunk and
floor, and the planted feet remain reachable. Robot-specific numbers come from the task
config, the arm collision config and the ``robot_facts`` argument.
"""

from __future__ import annotations

import argparse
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


def _load_task_config(name_or_path: str | Path) -> dict:
    config = _load_module("_wb_reachable_task_config", Path(__file__).with_name("config.py"))
    if Path(name_or_path).suffix:
        return config.load_config(name_or_path)
    return config.load_config(_TASK_CONFIG_DIR / f"{name_or_path}.yaml")


def _config_hash(task_cfg: Mapping) -> str:
    config = _load_module("_wb_reachable_task_config_hash", Path(__file__).with_name("config.py"))
    return config.config_hash(task_cfg)


def _normalize_quat(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def _quat_from_matrix(rot: torch.Tensor) -> torch.Tensor:
    """xyzw quaternion from rotation matrices (..., 3, 3)."""
    m = rot
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    w = torch.sqrt(torch.clamp(1.0 + trace, min=1e-12)) * 0.5
    x = (m[..., 2, 1] - m[..., 1, 2]) / (4.0 * w)
    y = (m[..., 0, 2] - m[..., 2, 0]) / (4.0 * w)
    z = (m[..., 1, 0] - m[..., 0, 1]) / (4.0 * w)
    quat = torch.stack([x, y, z, w], dim=-1)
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
    return _normalize_quat(quat)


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


def _euler_from_matrix(rot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pitch = torch.asin((-rot[..., 2, 0]).clamp(-1.0, 1.0))
    roll = torch.atan2(rot[..., 2, 1], rot[..., 2, 2])
    yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    return roll, pitch, yaw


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
    nominal = float(task_cfg["observation"]["nominal_base_height_m"])
    h_lo, h_hi = (float(v) for v in targets[family]["height_m"])
    height = pos[:, 2] + nominal
    ok = (height >= h_lo) & (height <= h_hi)
    radius = torch.linalg.norm(pos[:, :2], dim=-1)
    r_lo, r_hi = (float(v) for v in targets["radius_m"])
    ok &= (radius >= r_lo) & (radius <= r_hi)
    psi = torch.rad2deg(torch.atan2(pos[:, 1], pos[:, 0]))
    psi_lo, psi_hi = (float(v) for v in targets["psi_deg"])
    ok &= (psi >= psi_lo) & (psi <= psi_hi)
    orient = torch.rad2deg(torch.stack(_euler_from_matrix(_quat_to_matrix(quat)), dim=-1))
    o_lo, o_hi = (float(v) for v in targets["orientation_deg"])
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
    nominal = float(task_cfg["observation"]["nominal_base_height_m"])
    height = pos[:, 2] + nominal
    h_lo, h_hi = (float(v) for v in targets[family]["height_m"])
    r_lo, r_hi = (float(v) for v in targets["radius_m"])
    psi_lo, psi_hi = (float(v) for v in targets["psi_deg"])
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
    result: dict[str, torch.Tensor] = {"seed": seed, "config_hash": _config_hash(task_cfg)}
    if robot_facts_sha256 is not None:
        result["robot_facts_sha256"] = robot_facts_sha256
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
    for family in ("low", "high"):
        pos = torch.as_tensor(pool[f"{family}_pos"], dtype=_DT)
        quat = _normalize_quat(torch.as_tensor(pool[f"{family}_quat"], dtype=_DT))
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
    nominal = float(task_cfg["observation"]["nominal_base_height_m"])
    h_lo, h_hi = (float(v) for v in targets[family]["height_m"])
    r_lo, r_hi = (float(v) for v in targets["radius_m"])
    psi_lo, psi_hi = (float(v) for v in targets["psi_deg"])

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

    task_cfg = _load_task_config(args.config)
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
    for family in ("low", "high"):
        print(f"[pool] coverage {family}:", json.dumps(coverage(pool, task_cfg, family)))
    print(f"[pool] wrote {out} ({out.stat().st_size} bytes), config_hash={pool['config_hash']}, seed={pool['seed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
