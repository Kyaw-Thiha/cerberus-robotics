"""Whole-body IK: choose body roll, pitch and height for a hand path (separate body floor pick).

The hand path is given in the shared heading frame (same convention as whole-body hand targets:
x forward, y left, z up, relative to the base centre with z measured from the nominal 0.38 m base
height). The arm kinematics come from ``policy/interfaces/arx5_kinematics.py`` and the static hold
rule from ``policy/locomotion/tasks/whole_body_v1/static_hold.py``.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from policy.interfaces.arx5_kinematics import KinematicChain, load_arx5_chain

REPO_ROOT = Path(__file__).resolve().parents[4]
STATIC_HOLD_PATH = REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/static_hold.py"
IK_CONFIG = Path(__file__).with_name("whole_body_ik.yaml")
SEPARATE_BODY_CONFIG = (
    REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/configs/separate_body_v1.yaml"
)
ROBOT_CONFIG = REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v1.yaml"
NOMINAL_BASE_HEIGHT_M = 0.38

_DT = torch.float64
_POS_TOL_M = 0.01
_ROT_TOL_RAD = 0.05
_IK_LAMBDA = 0.01


@dataclass(frozen=True)
class IKSolution:
    solved: bool
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    height_m: float = 0.0
    arm_joints: np.ndarray | None = None  # (T, 6)
    pos_error_m: float = float("inf")
    rot_error_rad: float = float("inf")
    smoothness_rad: float = float("inf")
    reason: str = ""


def _load_static_hold():
    name = "_object_lift_static_hold"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, STATIC_HOLD_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _quat_to_matrix(quat: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        raise ValueError("hand_quat must be non-zero")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _rpy_matrix(roll: float, pitch: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return ry @ rx


def _chain_tensors(chain: KinematicChain):
    from policy.interfaces.arx5_kinematics import _rotation_rpy

    origins_r, origins_t, axes, revolute = [], [], [], []
    for jt in chain.joints:
        origins_r.append(torch.as_tensor(_rotation_rpy(*jt.origin_rpy), dtype=_DT))
        origins_t.append(torch.as_tensor(jt.origin_xyz, dtype=_DT))
        axes.append(torch.as_tensor(jt.axis if jt.axis is not None else (0.0, 0.0, 1.0), dtype=_DT))
        revolute.append(jt.kind in ("revolute", "continuous"))
    return origins_r, origins_t, axes, revolute


def _batched_fk_and_jacobian(
    q: torch.Tensor, tensors, joint_names: tuple[str, ...], chain: KinematicChain
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FK + geometric Jacobian for a batch q (N, 6), in the chain base frame."""
    n = q.shape[0]
    origins_r, origins_t, axes, revolute = tensors
    rot = torch.eye(3, dtype=_DT).expand(n, 3, 3).clone()
    pos = torch.zeros((n, 3), dtype=_DT)
    joint_origins: list[torch.Tensor] = []
    joint_axes: list[torch.Tensor] = []
    joint_index: list[int] = []
    param_index = {name: i for i, name in enumerate(joint_names)}
    eye = torch.eye(3, dtype=_DT).unsqueeze(0)
    for jt, o_r, o_t, axis, is_rev in zip(chain.joints, origins_r, origins_t, axes, revolute):
        pos = pos + rot @ o_t
        rot = rot @ o_r
        if is_rev:
            idx = param_index[jt.name]
            axis_n = axis / axis.norm().clamp_min(1e-12)
            joint_origins.append(pos.clone())
            joint_axes.append(rot @ axis_n)
            joint_index.append(idx)
            angle = q[:, idx]
            c, s = torch.cos(angle), torch.sin(angle)
            k = torch.zeros((3, 3), dtype=_DT)
            k[0, 1], k[0, 2] = -axis_n[2], axis_n[1]
            k[1, 0], k[1, 2] = axis_n[2], -axis_n[0]
            k[2, 0], k[2, 1] = -axis_n[1], axis_n[0]
            r_step = eye + s[:, None, None] * k + (1.0 - c)[:, None, None] * (k @ k)
            rot = rot @ r_step
    jac = torch.zeros((n, 6, 6), dtype=_DT)
    for origin, axis, idx in zip(joint_origins, joint_axes, joint_index):
        jac[:, :3, idx] = torch.cross(axis, pos - origin, dim=-1)
        jac[:, 3:, idx] = axis
    return pos, rot, jac


def load_config() -> dict[str, Any]:
    separate = yaml.safe_load(SEPARATE_BODY_CONFIG.read_text(encoding="utf-8")) or {}
    robot = yaml.safe_load(ROBOT_CONFIG.read_text(encoding="utf-8")) or {}
    hold = _load_static_hold().load_model()
    floor = dict(hold.facts.get("floor") or {})
    body = separate.get("body_commands") or {}
    ik = yaml.safe_load(IK_CONFIG.read_text(encoding="utf-8")) or {}
    return {
        "max_joint_step_rad": float(ik.get("max_joint_step_rad", 0.25)),
        "height_range": [float(v) for v in body.get("height_m", [0.20, 0.42])],
        "roll_range": [float(v) for v in body.get("roll_rad", [-0.436332, 0.436332])],
        "pitch_range": [float(v) for v in body.get("pitch_rad", [-0.436332, 0.436332])],
        "height_samples": int((floor.get("body_grid") or {}).get("height", 5)),
        "tilt_samples": int((floor.get("body_grid") or {}).get("tilt", 5)),
        "iterations": int(floor.get("ik_iterations", 80)),
        "seeds": [list(map(float, s)) for s in floor.get("ik_seeds", [])],
        "arm_soft_limits": {
            name: [float(v) for v in limits]
            for name, limits in (robot.get("robot", {}).get("arm_soft_limits") or {}).items()
        },
        "nominal_base_height_m": float(
            (robot.get("observation") or {}).get("nominal_base_height_m", NOMINAL_BASE_HEIGHT_M)
        ),
    }


def _candidates(cfg: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    hs = np.linspace(*cfg["height_range"], cfg["height_samples"])
    rolls = np.linspace(*cfg["roll_range"], cfg["tilt_samples"])
    pitches = np.linspace(*cfg["pitch_range"], cfg["tilt_samples"])
    out = [(float(roll), float(pitch), float(h)) for h in hs for roll in rolls for pitch in pitches]
    nominal = float(cfg["nominal_base_height_m"])
    out.sort(key=lambda v: abs(v[0]) + abs(v[1]) + 0.5 * abs(v[2] - nominal))
    return out


def _ik_batch(
    q: torch.Tensor,
    tp: torch.Tensor,
    tr: torch.Tensor,
    tensors,
    joint_names: tuple[str, ...],
    chain: KinematicChain,
    iterations: int,
    lower_t: torch.Tensor,
    upper_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorised DLS IK for a batch of targets; returns (q, pos_err, rot_err)."""
    for _ in range(int(iterations)):
        fpos, frot, jac = _batched_fk_and_jacobian(q, tensors, joint_names, chain)
        pos_err = tp - fpos
        rel = tr @ frot.transpose(-1, -2)
        rot_err = torch.stack(
            [rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]],
            dim=-1,
        ) * 0.5
        err = torch.cat([pos_err, rot_err], dim=-1)
        if float(err.abs().max()) < 1e-5:
            break
        jjt = jac @ jac.transpose(-1, -2) + _IK_LAMBDA * _IK_LAMBDA * torch.eye(6, dtype=_DT)
        y = torch.linalg.solve(jjt, err.unsqueeze(-1)).squeeze(-1)
        dq = torch.einsum("nji,nj->ni", jac, y)
        q = q + dq * torch.clamp(0.3 / (dq.norm(dim=-1, keepdim=True) + 1e-9), max=1.0)
        q = torch.maximum(torch.minimum(q, upper_t), lower_t)
    fpos, frot, _ = _batched_fk_and_jacobian(q, tensors, joint_names, chain)
    pe = (tp - fpos).norm(dim=-1)
    rel = tr @ frot.transpose(-1, -2)
    cos_a = ((rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1.0) / 2.0).clamp(-1.0, 1.0)
    ae = torch.acos(cos_a)
    return q, pe, ae


def solve_hand_path(
    hand_pos: Sequence[Sequence[float]],
    hand_quat: Sequence[Sequence[float]] | Sequence[float],
    *,
    payload_kg: float = 0.3,
    cfg: Mapping[str, Any] | None = None,
) -> IKSolution:
    """Pick one (roll, pitch, height) and a smooth arm joint path following ``hand_pos``.

    Each path point is seeded with the previous point's solution (same IK branch along the whole
    path), and a branch is rejected when a neighbouring joint step exceeds max_joint_step_rad.
    """
    cfg = dict(load_config() if cfg is None else cfg)
    pos = np.asarray(hand_pos, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"hand_pos must be (T, 3), got {pos.shape}")
    quats = np.asarray(hand_quat, dtype=float)
    if quats.ndim == 1 and quats.shape[0] == 4:
        quats = np.tile(quats, (pos.shape[0], 1))
    if quats.shape != (pos.shape[0], 4):
        raise ValueError(f"hand_quat must be (4,) or (T, 4), got {quats.shape}")

    chain = load_arx5_chain()
    joint_names = chain.joint_names
    tensors = _chain_tensors(chain)
    limits = cfg["arm_soft_limits"]
    lower = np.asarray([limits[n][0] for n in joint_names], dtype=float)
    upper = np.asarray([limits[n][1] for n in joint_names], dtype=float)
    nominal = float(cfg["nominal_base_height_m"])
    hold_module = _load_static_hold()
    model = hold_module.load_model()
    mount_xyz = np.asarray(model.arm_chain[0]["xyz"], dtype=float)

    n_points = pos.shape[0]
    target_ground = pos.copy()
    target_ground[:, 2] += nominal
    target_rot = np.stack([_quat_to_matrix(q) for q in quats])
    candidates = _candidates(cfg)
    cand_roll = np.asarray([c[0] for c in candidates])
    cand_pitch = np.asarray([c[1] for c in candidates])
    cand_height = np.asarray([c[2] for c in candidates])
    n_cand = len(candidates)
    tp_all = np.zeros((n_cand, n_points, 3))
    tr_all = np.zeros((n_cand, n_points, 3, 3))
    for i in range(n_cand):
        r_body = _rpy_matrix(cand_roll[i], cand_pitch[i])
        base_origin = np.array([0.0, 0.0, cand_height[i]])
        tp_all[i] = (target_ground - base_origin) @ r_body - mount_xyz
        tr_all[i] = np.einsum("ij,tjk->tik", r_body.T, target_rot)
    tp_flat = torch.as_tensor(tp_all.reshape(-1, 3), dtype=_DT)
    tr_flat = torch.as_tensor(tr_all.reshape(-1, 3, 3), dtype=_DT)
    lower_t = torch.as_tensor(lower, dtype=_DT)
    upper_t = torch.as_tensor(upper, dtype=_DT)
    seeds = cfg["seeds"] or [[0.0] * len(joint_names)]
    n_branches = len(seeds)
    rows = n_cand * n_branches
    per_point = n_cand * n_points  # not used directly; targets are indexed by candidate

    tp_c = tp_flat.reshape(n_cand, n_points, 3)
    tr_c = tr_flat.reshape(n_cand, n_points, 3, 3)
    q_paths = torch.zeros((rows, n_points, 6), dtype=_DT)
    pe_paths = torch.zeros((rows, n_points), dtype=_DT)
    ae_paths = torch.zeros((rows, n_points), dtype=_DT)
    for branch, seed in enumerate(seeds):
        q = torch.as_tensor(np.asarray(seed, dtype=float), dtype=_DT).expand(n_cand, 6).clone()
        q = torch.maximum(torch.minimum(q, upper_t), lower_t)
        for t in range(n_points):
            q, pe, ae = _ik_batch(
                q, tp_c[:, t], tr_c[:, t], tensors, joint_names, chain,
                int(cfg["iterations"]), lower_t, upper_t,
            )
            q_paths[branch * n_cand : (branch + 1) * n_cand, t] = q
            pe_paths[branch * n_cand : (branch + 1) * n_cand, t] = pe
            ae_paths[branch * n_cand : (branch + 1) * n_cand, t] = ae

    max_pe = pe_paths.max(dim=1).values
    max_ae = ae_paths.max(dim=1).values
    if n_points > 1:
        step_max = (q_paths[:, 1:] - q_paths[:, :-1]).norm(dim=-1).max(dim=1).values
    else:
        step_max = torch.zeros(rows, dtype=_DT)
    max_step_allowed = float(cfg["max_joint_step_rad"])
    tol_ok = (max_pe <= _POS_TOL_M) & (max_ae <= _ROT_TOL_RAD)
    branch_ok = tol_ok & (step_max <= max_step_allowed + 1e-9)
    # Pick the best branch per candidate: prefer feasible branches, then low error/smoothness.
    branch_ok_c = branch_ok.reshape(n_branches, n_cand)
    score = (max_pe + 0.2 * max_ae + 0.5 * step_max + torch.where(branch_ok, 0.0, 1e6)).reshape(
        n_branches, n_cand
    )
    best_branch = torch.argmin(score, dim=0)
    cand_idx = torch.arange(n_cand)
    best_row = best_branch * n_cand + cand_idx
    cand_feasible = branch_ok_c.any(dim=0)
    best_pe = max_pe[best_row]
    best_ae = max_ae[best_row]
    best_step = step_max[best_row]
    q_c = q_paths[best_row]  # (C, T, 6)
    body_cost = (
        torch.as_tensor(np.abs(cand_roll) + np.abs(cand_pitch), dtype=_DT)
        + 0.5 * torch.as_tensor(np.abs(cand_height - nominal), dtype=_DT)
    )
    cost = body_cost + 0.5 * best_step + 0.5 * best_pe
    order = torch.argsort(torch.where(cand_feasible, cost, cost + 1e6))

    hold_cfg = model.hold
    payloads = [float(payload_kg)] if payload_kg is not None else [
        float(v) for v in hold_cfg.get("payload_masses_kg", [0.0])
    ]
    fallback: IKSolution | None = None
    for rank in order.tolist():
        if not bool(cand_feasible[rank]):
            continue
        i = int(rank)
        arm_t = q_c[i]
        n = n_points
        h_t = torch.full((n,), float(cand_height[i]), dtype=_DT)
        r_t = torch.full((n,), float(cand_roll[i]), dtype=_DT)
        p_t = torch.full((n,), float(cand_pitch[i]), dtype=_DT)
        hold_ok = torch.ones(n, dtype=torch.bool)
        for mass in payloads:
            res = model.evaluate(h_t, r_t, p_t, arm_t, mass)
            hold_ok &= hold_module.hold_pass(res, hold_cfg)["pass"]
        if bool(hold_ok.all()):
            return IKSolution(
                solved=True,
                roll_rad=float(cand_roll[i]),
                pitch_rad=float(cand_pitch[i]),
                height_m=float(cand_height[i]),
                arm_joints=arm_t.detach().cpu().numpy(),
                pos_error_m=float(best_pe[i]),
                rot_error_rad=float(best_ae[i]),
                smoothness_rad=float(best_step[i]),
                reason="ok",
            )
        if fallback is None:
            fallback = IKSolution(
                solved=False,
                roll_rad=float(cand_roll[i]),
                pitch_rad=float(cand_pitch[i]),
                height_m=float(cand_height[i]),
                arm_joints=arm_t.detach().cpu().numpy(),
                pos_error_m=float(best_pe[i]),
                rot_error_rad=float(best_ae[i]),
                smoothness_rad=float(best_step[i]),
                reason="static hold rule failed",
            )
    if fallback is not None:
        return fallback
    # No candidate met the IK tolerance or smoothness limit: report the closest branch.
    best_score = best_pe + 0.2 * best_ae + 0.5 * best_step
    worst = int(torch.argmin(best_score).item())
    reasons = []
    if bool(best_pe[worst] > _POS_TOL_M):
        reasons.append(f"hand position error {float(best_pe[worst]):.3f} m")
    if bool(best_ae[worst] > _ROT_TOL_RAD):
        reasons.append(f"hand rotation error {float(best_ae[worst]):.3f} rad")
    if bool(best_step[worst] > max_step_allowed + 1e-9):
        reasons.append(
            f"neighbour joint step {float(best_step[worst]):.3f} rad > {max_step_allowed} rad"
        )
    return IKSolution(
        solved=False,
        roll_rad=float(cand_roll[worst]),
        pitch_rad=float(cand_pitch[worst]),
        height_m=float(cand_height[worst]),
        arm_joints=q_c[worst].detach().cpu().numpy(),
        pos_error_m=float(best_pe[worst]),
        rot_error_rad=float(best_ae[worst]),
        smoothness_rad=float(best_step[worst]),
        reason="; ".join(reasons) or "no body pose met the IK tolerance",
    )
