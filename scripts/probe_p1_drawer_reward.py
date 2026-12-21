#!/usr/bin/env python3
"""Probe P1 (GPU box): Lab reward terms on synthetic drawer poses. UNTESTED IN SIMULATOR.

Builds the Lab-recipe drawer teacher env (pinned base, 1 env), solves physically reachable arm poses
(position-first IK, multiple approach-orientation candidates, reachable-pose-set warm starts), and
teleports the arm to the solved poses (reset; front 5 cm; best reachable handle pose; that pose
rotated 90 deg about its approach axis; away 10 cm; and 2 cm / 1 cm / 0 cm along the best pose).
Joint velocities are zeroed before reward evaluation because teleporting joints otherwise creates
huge velocity penalties; velocity terms are reported separately and excluded from pass criteria.
Every pose reports its achieved EE-handle distance and is marked ``REACHED`` only when
<= 3 cm (else ``NOT_REACHED``). Writes a JSON report.

Run with ``$ISAACLAB_PATH/isaaclab.sh -p scripts/probe_p1_drawer_reward.py --out outputs/probe_p1.json``.
CPU-side helpers (pose geometry, orientation candidates, IK selection, criteria) are tested without
Isaac Lab; the simulator path is UNTESTED IN SIMULATOR."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STATUS_LABEL = "UNTESTED_IN_SIMULATOR"
from common.cerberus_description.go2_arx5_spec import GRIPPER_CLOSED_M, GRIPPER_OPEN_M

# Ideal/open pose uses the full open gripper travel (pad centres +-GRIPPER_OPEN_M along EE x).
GRIPPER_OPEN_PROBE_Q = float(GRIPPER_OPEN_M)
GRIPPER_CLOSED_PROBE_Q = float(GRIPPER_CLOSED_M)
GRIPPER_PROBE_Q = GRIPPER_OPEN_PROBE_Q  # backwards-compatible name used in reports
REACH_DISTANCE_LIMIT_M = 0.03
IK_POS_TOL_M = 5e-3
IK_ROT_TOL_RAD = 5e-2
SATURATED_LIMIT_EPS = 1e-3
DEFAULT_REACHABLE_PATH = "outputs/arm_aware_v2/reachable_pose_set"
POSES = (
    "reset",
    "front_5cm",
    "ideal_grasp",
    "ideal_grasp_closed",
    "rotated_90deg",
    "away_10cm",
    "grasp_offset_2cm",
    "grasp_offset_1cm",
    "grasp_offset_0cm",
)
GRASP_OFFSET_POSES = ("grasp_offset_2cm", "grasp_offset_1cm", "grasp_offset_0cm")
VELOCITY_TERMS = ("joint_vel", "joint_vel_limits")
DRAWER_STATE_TERMS = ("open_drawer_bonus", "multi_stage_open_drawer")
POSITIVE_OPEN_TERMS = (
    "approach_ee_handle",
    "align_ee_handle",
    "approach_gripper_handle",
    "align_grasp_around_handle",
)
# Kept name for criteria compatibility: all positive terms that can be non-zero with drawer closed;
# the drawer-state terms are reported separately (they require drawer_pos > 0).
POSITIVE_LAB_TERMS = POSITIVE_OPEN_TERMS
OPEN_GRASP_TERMS = ("align_grasp_around_handle", "approach_gripper_handle")
GRASP_TERMS = OPEN_GRASP_TERMS
PREFERRED_SOFT_MARGIN_RAD = 0.30
ROTATED_90_DEG = -90.0  # chosen so the 90-deg-rotated EE x points upward (no vertical straddle)


def _quat_mat(q_xyzw: Any) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw)
    n = float(np.linalg.norm([x, y, z, w]))
    if n == 0.0:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _normalize(v: Any) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        raise ValueError("cannot normalize zero vector")
    return arr / n


def _rmat_axis_angle(axis: Any, angle_rad: float) -> np.ndarray:
    k = _normalize(axis)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle_rad) * kx + (1.0 - np.cos(angle_rad)) * (kx @ kx)


def rotation_error_rad(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices (radians)."""
    rel = np.asarray(r_a, dtype=np.float64).T @ np.asarray(r_b, dtype=np.float64)
    c = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.arccos(c))


def probe_ee_pose(
    handle_pos: Any,
    handle_quat_xyzw: Any,
    *,
    offset_m: float = 0.0,
    rotate_about_approach_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Lab EE pose for the handle frame: EE z = -handle_x, EE x = -handle_y (then optional roll)."""
    h = _quat_mat(handle_quat_xyzw)
    hx, hy, hz = h[:, 0], h[:, 1], h[:, 2]
    r_ee = np.column_stack([-hy, hz, -hx])
    if abs(float(rotate_about_approach_deg)) > 1e-12:
        a = np.deg2rad(float(rotate_about_approach_deg))
        c, s = np.cos(a), np.sin(a)
        r_ee = r_ee @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pos = np.asarray(handle_pos, dtype=np.float64).reshape(3) + float(offset_m) * hx
    return pos, r_ee


def finger_world_positions(
    tcp_pos: Any, r_ee: np.ndarray, q_left: float, q_right: float
) -> tuple[np.ndarray, np.ndarray]:
    """Finger pad centres from ARX5 geometry: left = -q * EE x, right = +q * EE x at the TCP."""
    tcp = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
    ex = np.asarray(r_ee, dtype=np.float64)[:, 0]
    return tcp - float(q_left) * ex, tcp + float(q_right) * ex


def arm_base_world(root_pos: Any, root_quat_xyzw: Any) -> tuple[np.ndarray, np.ndarray]:
    """World pose of the kinematics chain origin.

    ``place_margin.load_chain`` starts at the Go2 ``base`` link and includes the fixed
    ``arm_mount_joint`` (z +0.07 m) inside the URDF chain. Adding GO2_ARX5_MOUNT_XYZ here would
    double-count that mount (the p1_v2 0.07 m miss); so the chain origin is the Go2 root pose.
    """
    return np.asarray(root_pos, dtype=np.float64).reshape(3), _quat_mat(root_quat_xyzw)


def alignment_score(r_ee_world: np.ndarray, handle_quat_xyzw: Any) -> float:
    """Lab ``align_ee_handle`` raw score for an EE orientation against the handle frame."""
    h = _quat_mat(handle_quat_xyzw)
    r = np.asarray(r_ee_world, dtype=np.float64)
    align_z = float(np.dot(r[:, 2], -h[:, 0]))
    align_x = float(np.dot(r[:, 0], -h[:, 1]))
    return 0.5 * (np.sign(align_z) * align_z**2 + np.sign(align_x) * align_x**2)


def _frame_from_approach(z_dir: Any, x_hint: Any) -> np.ndarray:
    z = _normalize(z_dir)
    xh = np.asarray(x_hint, dtype=np.float64)
    x = xh - np.dot(xh, z) * z
    if np.linalg.norm(x) < 1e-6:
        for fallback in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]):
            fb = np.asarray(fallback, dtype=np.float64)
            x = fb - np.dot(fb, z) * z
            if np.linalg.norm(x) >= 1e-6:
                break
    x = _normalize(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def orientation_candidates(
    handle_quat_xyzw: Any,
    *,
    drawer_axis_in_handle_frame: Any = (0.0, 0.0, -1.0),
    rolls_deg: tuple[float, ...] = (0.0, 90.0, -90.0, 180.0),
) -> list[dict[str, Any]]:
    """EE orientation candidates sorted by vertical finger straddle then Lab alignment.

    The drawer approach axis family (along +/- drawer axis, pitched -30/0/+30 deg about the lateral
    world axis, rolled 0..355 in 5 deg steps) is generated explicitly; other approach directions
    keep the coarse 90-deg roll set. ``straddles_vertically`` is true when EE x has a downward
    world-z component so left (link7) pad z > handle z > right (link8) pad z at TCP=handle.
    """
    h = _quat_mat(handle_quat_xyzw)
    hx, hy, hz = h[:, 0], h[:, 1], h[:, 2]
    desired = np.column_stack([-hy, hz, -hx])
    axis_world = h @ _normalize(drawer_axis_in_handle_frame)
    candidates: list[dict[str, Any]] = []
    seen: set[bytes] = set()

    def add_candidate(label: str, r: np.ndarray, *, pitch_deg: float, roll_deg: float) -> None:
        canonical = np.where(np.abs(r) < 5e-7, 0.0, r)
        key = np.round(canonical, 6).tobytes()
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "label": label,
                "pitch_deg": float(pitch_deg),
                "roll_deg": float(roll_deg),
                "name": f"{label}_pitch{pitch_deg:+g}_roll{roll_deg:+g}",
                "r_ee_world": r,
                "alignment_score": alignment_score(r, handle_quat_xyzw),
                "straddles_vertically": bool(r[2, 0] < -1e-9),
                "lab_exact": bool(label == "lab_required" and abs(roll_deg) < 1e-9 and abs(pitch_deg) < 1e-9),
            }
        )

    # Exact Lab-required orientation family (coarse rolls).
    add_candidate("lab_required", desired, pitch_deg=0.0, roll_deg=0.0)
    for roll in rolls_deg:
        if abs(float(roll)) < 1e-9:
            continue
        r = desired @ _rmat_axis_angle([0.0, 0.0, 1.0], np.deg2rad(float(roll)))
        add_candidate("lab_required", r, pitch_deg=0.0, roll_deg=float(roll))

    # Drawer approach axis family: +/- drawer axis, pitch -30/0/+30 about lateral, roll 5-deg grid.
    z_world = np.array([0.0, 0.0, 1.0])
    for sign, label in ((1.0, "drawer_axis"), (-1.0, "opposite_drawer_axis")):
        zdir = _normalize(sign * axis_world)
        base0 = _frame_from_approach(zdir, -hy)
        lateral = np.cross(zdir, z_world)
        lateral = hx if np.linalg.norm(lateral) < 1e-6 else _normalize(lateral)
        for pitch in (-30.0, 0.0, 30.0):
            rp = _rmat_axis_angle(lateral, np.deg2rad(pitch)) if abs(pitch) > 1e-12 else np.eye(3)
            base = rp @ base0
            for roll in np.arange(0.0, 360.0, 5.0):
                r = base @ _rmat_axis_angle([0.0, 0.0, 1.0], np.deg2rad(float(roll)))
                add_candidate(label, r, pitch_deg=pitch, roll_deg=float(roll))

    # Other approach directions (coarse rolls) for diagnostics/fallback.
    for label, z_dir in (
        ("side_plus_y", np.array([0.0, 1.0, 0.0])),
        ("side_minus_y", np.array([0.0, -1.0, 0.0])),
        ("side_plus_x", np.array([1.0, 0.0, 0.0])),
        ("side_minus_x", np.array([-1.0, 0.0, 0.0])),
        ("above", np.array([0.0, 0.0, -1.0])),
        ("below", np.array([0.0, 0.0, 1.0])),
        ("handle_plus_x", hx),
        ("handle_minus_z", -hz),
    ):
        base = _frame_from_approach(z_dir, -hy)
        for roll in rolls_deg:
            r = base @ _rmat_axis_angle([0.0, 0.0, 1.0], np.deg2rad(float(roll)))
            add_candidate(label, r, pitch_deg=0.0, roll_deg=float(roll))

    candidates.sort(
        key=lambda c: (
            1 if c["straddles_vertically"] else 0,
            float(c["alignment_score"]),
            1 if c["lab_exact"] else 0,
            -abs(float(c["roll_deg"])),
        ),
        reverse=True,
    )
    return candidates

def load_reachable_pose_set(path: str | Path | None) -> dict[str, Any]:
    """Load the reachable-pose-set npz if present; missing/unreadable is reported, not fatal."""
    if path is None:
        return {"available": False, "path": None, "poses": None, "ee_positions": None}
    raw = Path(path)
    candidates: list[Path] = []
    if raw.suffix == ".npz":
        candidates.append(raw)
    else:
        candidates.extend([raw / "reachable_pose_set.npz", raw])
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            with np.load(candidate, allow_pickle=False) as z:
                poses = np.asarray(z["poses"], dtype=np.float64)
                ee_positions = np.asarray(z["ee_positions"], dtype=np.float64)
            if poses.ndim != 2 or poses.shape[1] != 6:
                return {
                    "available": False,
                    "path": str(candidate),
                    "poses": None,
                    "ee_positions": None,
                    "error": f"poses must be (N,6), got {poses.shape}",
                }
            if ee_positions.shape != (poses.shape[0], 3):
                return {
                    "available": False,
                    "path": str(candidate),
                    "poses": None,
                    "ee_positions": None,
                    "error": f"ee_positions must be (N,3), got {ee_positions.shape}",
                }
            return {
                "available": True,
                "path": str(candidate),
                "poses": poses,
                "ee_positions": ee_positions,
            }
        except Exception as exc:  # noqa: BLE001 - report unreadable set
            return {
                "available": False,
                "path": str(candidate),
                "poses": None,
                "ee_positions": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return {
        "available": False,
        "path": str(raw),
        "poses": None,
        "ee_positions": None,
        "error": "not found (generate with reachable_pose_set.py on the box)",
    }


def nearest_reachable_seeds(
    pose_set: dict[str, Any] | None, target_pos_local: Any, *, count: int = 6
) -> list[dict[str, Any]]:
    """Nearest reachable-pose-set joint poses to a local target position (warm starts/fallback)."""
    if not pose_set or not pose_set.get("available"):
        return []
    positions = np.asarray(pose_set["ee_positions"], dtype=np.float64)
    poses = np.asarray(pose_set["poses"], dtype=np.float64)
    target = np.asarray(target_pos_local, dtype=np.float64).reshape(3)
    dists = np.linalg.norm(positions - target, axis=1)
    order = np.argsort(dists)[: max(1, int(count))]
    return [
        {
            "source": f"reachable_pose_set[{int(i)}]",
            "q": poses[int(i)].copy(),
            "position_fit_m": float(dists[int(i)]),
        }
        for i in order
    ]


def pose_to_local(target_pos_world: Any, base_pos_world: Any, base_rot_world: np.ndarray) -> np.ndarray:
    return np.asarray(base_rot_world, dtype=np.float64).T @ (
        np.asarray(target_pos_world, dtype=np.float64).reshape(3)
        - np.asarray(base_pos_world, dtype=np.float64).reshape(3)
    )


def _saturated_joints(kin: Any, q: Any) -> dict[str, Any]:
    q_arr = np.asarray(q, dtype=np.float64)
    lo = np.asarray(kin.hard_lower, dtype=np.float64)
    hi = np.asarray(kin.hard_upper, dtype=np.float64)
    names = list(kin.dof_names)
    at_lower = [
        {"joint": names[i], "q": float(q_arr[i]), "limit": float(lo[i])}
        for i in range(len(q_arr))
        if abs(q_arr[i] - lo[i]) <= SATURATED_LIMIT_EPS
    ]
    at_upper = [
        {"joint": names[i], "q": float(q_arr[i]), "limit": float(hi[i])}
        for i in range(len(q_arr))
        if abs(q_arr[i] - hi[i]) <= SATURATED_LIMIT_EPS
    ]
    return {"at_lower": at_lower, "at_upper": at_upper, "names": [j["joint"] for j in at_lower + at_upper]}


def solve_probe_arm_q(
    target_pos_world: Any,
    r_ee_world: np.ndarray,
    *,
    base_pos_world: Any,
    base_rot_world: np.ndarray,
    q0: Any,
    kin: Any | None = None,
    iterations: int = 400,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fixed-seed IK for the ARX5 arm joints placing the EE frame at one world pose."""
    from policy.manipulation.go2_arx5_stack.place_margin import (
        load_chain,
        quat_from_matrix,
        solve_ik,
    )
    from policy.manipulation.skills.articulated_open.env_cfg import EE_FRAME_ROT_XYZW

    r_map = _quat_mat(EE_FRAME_ROT_XYZW)
    r_arx_world = np.asarray(r_ee_world, dtype=np.float64) @ r_map.T
    pos_local = pose_to_local(target_pos_world, base_pos_world, base_rot_world)
    r_arx_local = np.asarray(base_rot_world, dtype=np.float64).T @ r_arx_world
    kin = load_chain() if kin is None else kin
    return solve_ik(kin, pos_local, quat_from_matrix(r_arx_local), q0, iterations=int(iterations))


def _world_to_arx_local(
    target_pos_world: Any,
    r_ee_world: np.ndarray,
    base_pos_world: Any,
    base_rot_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    from policy.manipulation.skills.articulated_open.env_cfg import EE_FRAME_ROT_XYZW

    r_map = _quat_mat(EE_FRAME_ROT_XYZW)
    r_arx_world = np.asarray(r_ee_world, dtype=np.float64) @ r_map.T
    pos_local = pose_to_local(target_pos_world, base_pos_world, base_rot_world)
    r_arx_local = np.asarray(base_rot_world, dtype=np.float64).T @ r_arx_world
    return pos_local, r_arx_local


def _joint_margins(kin: Any, q: Any, soft_factor: float = 0.9) -> dict[str, Any]:
    q_arr = np.asarray(q, dtype=np.float64)
    lo = np.asarray(kin.hard_lower, dtype=np.float64)
    hi = np.asarray(kin.hard_upper, dtype=np.float64)
    mid = 0.5 * (lo + hi)
    half = 0.5 * float(soft_factor) * (hi - lo)
    soft_lo, soft_hi = mid - half, mid + half
    hard = np.minimum(q_arr - lo, hi - q_arr)
    soft = np.minimum(q_arr - soft_lo, soft_hi - q_arr)
    names = list(kin.dof_names)
    hi_i = int(np.argmin(hard))
    si_i = int(np.argmin(soft))
    return {
        "hard_margin_rad": float(hard[hi_i]),
        "hard_min_joint": names[hi_i],
        "soft_margin_rad": float(soft[si_i]),
        "soft_min_joint": names[si_i],
        "hard_margins_rad": {names[i]: float(hard[i]) for i in range(len(q_arr))},
        "soft_margins_rad": {names[i]: float(soft[i]) for i in range(len(q_arr))},
    }


def _ik_attempt_summary(kin: Any, q: np.ndarray, info: dict[str, Any], *, warm_source: str) -> dict[str, Any]:
    pos_err = float(info.get("pos_err_m", np.inf))
    rot_err = float(info.get("rot_err_rad", np.inf))
    accepted = bool(
        np.isfinite(pos_err)
        and np.isfinite(rot_err)
        and pos_err <= IK_POS_TOL_M
        and rot_err <= IK_ROT_TOL_RAD
    )
    margins = _joint_margins(kin, q)
    return {
        "q": np.asarray(q, dtype=np.float64),
        "accepted": accepted,
        "converged": bool(info.get("converged", False)),
        "iterations": int(info.get("iterations", 0)),
        "pos_err_m": pos_err,
        "rot_err_rad": rot_err,
        "warm_source": warm_source,
        "saturated_joints": _saturated_joints(kin, q),
        **margins,
    }


def solve_fixed_pose(
    target_pos_world: Any,
    r_ee_world: np.ndarray,
    *,
    base_pos_world: Any,
    base_rot_world: np.ndarray,
    seeds: list[dict[str, Any]],
    kin: Any | None = None,
    iterations: int = 250,
    solve_func: Any | None = None,
) -> dict[str, Any]:
    """Solve one target pose from warm seeds; returns best accepted else best residual attempt."""
    from policy.manipulation.go2_arx5_stack.place_margin import (
        load_chain,
        quat_from_matrix,
        solve_ik,
    )
    from policy.manipulation.skills.articulated_open.env_cfg import EE_FRAME_ROT_XYZW

    kin = load_chain() if kin is None else kin
    solve = solve_ik if solve_func is None else solve_func
    r_map = _quat_mat(EE_FRAME_ROT_XYZW)
    pos_local = pose_to_local(target_pos_world, base_pos_world, base_rot_world)
    r_arx_local = np.asarray(base_rot_world, dtype=np.float64).T @ (
        np.asarray(r_ee_world, dtype=np.float64) @ r_map.T
    )
    quat_local = quat_from_matrix(r_arx_local)
    attempts: list[dict[str, Any]] = []
    for seed in seeds:
        q0 = np.asarray(seed["q"], dtype=np.float64)
        if q0.shape != (6,):
            raise ValueError(f"seed q must have shape (6,), got {q0.shape}")
        q, info = solve(kin, pos_local, quat_local, q0, iterations=int(iterations))
        attempts.append(_ik_attempt_summary(kin, q, info, warm_source=str(seed.get("source", "seed"))))
        if attempts[-1]["accepted"]:
            break
    if not attempts:
        raise ValueError("solve_fixed_pose requires at least one seed")
    accepted = [a for a in attempts if a["accepted"]]
    if accepted:
        best = min(accepted, key=lambda a: a["pos_err_m"] + 0.05 * a["rot_err_rad"])
        method = "accepted"
    else:
        best = min(
            attempts,
            key=lambda a: a["pos_err_m"] + 0.1 * a["rot_err_rad"] + 0.001 * len(a["saturated_joints"]["names"]),
        )
        method = "best_residual_unreachable"
    best = {**best, "method": method, "attempts_count": len(attempts), "target_pos_local": pos_local}
    return best


def solve_position_first_pose(
    target_pos_world: Any,
    orientations: list[dict[str, Any]],
    *,
    base_pos_world: Any,
    base_rot_world: np.ndarray,
    q_now: Any,
    pose_set: dict[str, Any] | None = None,
    kin: Any | None = None,
    position_iterations: int = 180,
    pose_iterations: int = 300,
    max_warm_seeds: int = 6,
    min_soft_margin_rad: float = PREFERRED_SOFT_MARGIN_RAD,
    max_extra_candidates_after_accept: int = 24,
    solve_func: Any | None = None,
) -> dict[str, Any]:
    """Position-first IK with approach-orientation candidates + reachable-set warm starts.

    Step 1: position-only IK from q_now, nearest reachable-pose-set poses, and deterministic
    pseudo-random starts; keep the best position solutions as warm starts and record the minimum
    achievable position distance.
    Step 2: for orientation candidates ordered vertical-straddle first, then descending Lab
    alignment score, run full pose IK from those warm starts. An accepted solution (<=5 mm,
    <=0.05 rad) with soft joint margin >= ``min_soft_margin_rad`` wins; otherwise the first accepted
    is kept as fallback while scanning a bounded number of further candidates. If none accepts,
    return the best residual attempt and report min achievable distance and saturated joints.
    """
    from policy.manipulation.go2_arx5_stack.place_margin import (
        load_chain,
        solve_ik,
    )

    kin = load_chain() if kin is None else kin
    solve = solve_ik if solve_func is None else solve_func
    pos_local = pose_to_local(target_pos_world, base_pos_world, base_rot_world)
    reachable = nearest_reachable_seeds(pose_set, pos_local, count=max_warm_seeds)
    lo = np.asarray(kin.hard_lower, dtype=np.float64)
    hi = np.asarray(kin.hard_upper, dtype=np.float64)
    rng = np.random.default_rng(7)
    seeds: list[dict[str, Any]] = [
        {"source": "q_now", "q": np.asarray(q_now, dtype=np.float64)},
        {"source": "joint_center", "q": 0.5 * (lo + hi)},
    ]
    seeds.extend(reachable)
    for i in range(6):
        seeds.append({"source": f"deterministic_random_{i}", "q": rng.uniform(lo, hi)})

    seen_sources: set[str] = set()
    unique_seeds: list[dict[str, Any]] = []
    for seed in seeds:
        if seed["source"] in seen_sources:
            continue
        seen_sources.add(seed["source"])
        unique_seeds.append(seed)

    position_attempts: list[dict[str, Any]] = []
    for seed in unique_seeds:
        q, info = solve(
            kin, pos_local, None, np.asarray(seed["q"], dtype=np.float64), iterations=int(position_iterations)
        )
        position_attempts.append(
            {
                "source": seed["source"],
                "q": np.asarray(q, dtype=np.float64),
                "pos_err_m": float(info.get("pos_err_m", np.inf)),
                "iterations": int(info.get("iterations", 0)),
                "saturated_joints": _saturated_joints(kin, q),
            }
        )
    position_attempts.sort(key=lambda a: a["pos_err_m"])
    best_position = position_attempts[0]
    position_only_min_distance = float(best_position["pos_err_m"])

    full_seeds: list[dict[str, Any]] = [
        {"source": f"position_first[{a['source']}]", "q": a["q"]} for a in position_attempts[:4]
    ]
    full_seeds.extend(
        {"source": f"reachable_warm({r['source']})", "q": r["q"]} for r in reachable[:4]
    )
    full_seeds.append({"source": "q_now", "q": np.asarray(q_now, dtype=np.float64)})

    orientation_attempts: list[dict[str, Any]] = []
    accepted_result: dict[str, Any] | None = None
    fallback_accepted: dict[str, Any] | None = None
    extra_after_accept = 0
    ordered = sorted(
        orientations,
        key=lambda c: (
            1 if c.get("straddles_vertically", False) else 0,
            float(c["alignment_score"]),
            1 if c.get("lab_exact", False) else 0,
            -abs(float(c.get("roll_deg", 0.0))),
        ),
        reverse=True,
    )
    for cand in ordered:
        result = solve_fixed_pose(
            target_pos_world,
            cand["r_ee_world"],
            base_pos_world=base_pos_world,
            base_rot_world=base_rot_world,
            seeds=full_seeds,
            kin=kin,
            iterations=pose_iterations,
            solve_func=solve,
        )
        rec = {
            **result,
            "orientation_name": cand["name"],
            "orientation_label": cand["label"],
            "pitch_deg": float(cand.get("pitch_deg", 0.0)),
            "roll_deg": cand["roll_deg"],
            "r_ee_world": np.asarray(cand["r_ee_world"], dtype=np.float64),
            "alignment_score": float(cand["alignment_score"]),
            "straddles_vertically": bool(cand.get("straddles_vertically", False)),
            "lab_exact": bool(cand.get("lab_exact", False)),
        }
        orientation_attempts.append(rec)
        if result["accepted"]:
            if fallback_accepted is None:
                fallback_accepted = rec
            if result["soft_margin_rad"] >= float(min_soft_margin_rad) or float(min_soft_margin_rad) <= 0.0:
                accepted_result = rec
                break
            extra_after_accept += 1
            if extra_after_accept >= int(max_extra_candidates_after_accept):
                break
    if accepted_result is None and fallback_accepted is not None:
        accepted_result = fallback_accepted

    if accepted_result is not None:
        selected = accepted_result
        reachable_any_orientation = True
        unreachable_reason = None
    else:
        selected = min(
            orientation_attempts,
            key=lambda a: a["pos_err_m"] + 0.1 * a["rot_err_rad"],
        )
        reachable_any_orientation = False
        unreachable_reason = (
            f"no orientation candidate converged within pos {IK_POS_TOL_M} m / rot {IK_ROT_TOL_RAD} rad; "
            f"position-only min distance {position_only_min_distance:.4f} m; "
            f"saturated joints {selected['saturated_joints']['names']}"
        )
    selected = {
        **selected,
        "target_pos_world": np.asarray(target_pos_world, dtype=np.float64).reshape(3),
        "target_pos_local": pos_local,
        "position_only_min_distance_m": position_only_min_distance,
        "position_only_best": {
            "source": best_position["source"],
            "pos_err_m": float(best_position["pos_err_m"]),
            "q": np.asarray(best_position["q"], dtype=np.float64),
            "saturated_joints": best_position["saturated_joints"],
        },
        "reachable_any_orientation": reachable_any_orientation,
        "unreachable_reason": unreachable_reason,
        "candidates_total": len(orientations),
        "candidates_tried": len(orientation_attempts),
        "preferred_soft_margin_rad": float(min_soft_margin_rad),
        "straddles_vertically": bool(selected.get("straddles_vertically", False)),
        "pitch_deg": float(selected.get("pitch_deg", 0.0)),
        "hard_margin_rad": float(selected.get("hard_margin_rad", float("nan"))),
        "soft_margin_rad": float(selected.get("soft_margin_rad", float("nan"))),
        "lab_exact_reachable": bool(reachable_any_orientation and selected.get("lab_exact", False)),
        "reachable_pose_set": {
            "available": bool(pose_set and pose_set.get("available")),
            "path": (pose_set or {}).get("path"),
            "error": (pose_set or {}).get("error"),
            "nearest_count": len(reachable),
            "nearest_position_fit_m": [r["position_fit_m"] for r in reachable],
        },
    }
    return selected


def _pose_reached(pose_meta: dict[str, Any] | None, name: str) -> bool:
    if not pose_meta or name not in pose_meta:
        return True
    meta = pose_meta[name]
    return bool(meta.get("reached", False))


def evaluate_probe_criteria(
    results: dict[str, dict[str, dict[str, float]]],
    pose_meta: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Pass criteria for the reachable ideal grasp pose; velocity terms excluded.

    The ideal pose must be REACHED (<=3 cm): open gripper straddles the handle vertically (align
    terms >0) and the closed-gripper variant must fire ``grasp_handle``. Drawer-state terms
    (``open_drawer_bonus``, ``multi_stage_open_drawer``) are zero while the drawer is closed and
    are reported separately, not required here. Velocity penalties are report-only.
    """
    ideal = results.get("ideal_grasp", {})
    closed = results.get("ideal_grasp_closed", {})
    front = results.get("front_5cm", {})
    away = results.get("away_10cm", {})
    rotated = results.get("rotated_90deg", {})

    def w(pose: dict[str, Any], term: str) -> float:
        return float(pose.get(term, {}).get("weighted", 0.0))

    ideal_reached = _pose_reached(pose_meta, "ideal_grasp")
    closed_reached = _pose_reached(pose_meta, "ideal_grasp_closed")
    front_reached = _pose_reached(pose_meta, "front_5cm")
    away_reached = _pose_reached(pose_meta, "away_10cm")
    rotated_reached = _pose_reached(pose_meta, "rotated_90deg")
    offsets_reached = all(_pose_reached(pose_meta, p) for p in GRASP_OFFSET_POSES)
    offsets_positive = all(
        all(w(results.get(p, {}), term) > 0.0 for term in OPEN_GRASP_TERMS)
        for p in GRASP_OFFSET_POSES
    )
    checks = {
        "ideal_pose_reached_within_3cm": bool(ideal_reached),
        "ideal_pose_straddles_vertically": bool(
            ideal_reached and w(ideal, "align_grasp_around_handle") > 0.0
        ),
        "all_grasp_and_approach_terms_gt0_at_ideal_open": bool(
            ideal_reached and all(w(ideal, t) > 0.0 for t in POSITIVE_OPEN_TERMS)
        ),
        "ideal_closed_variant_reached_within_3cm": bool(closed_reached),
        "grasp_handle_fires_at_ideal_closed": bool(
            closed_reached and w(closed, "grasp_handle") > 0.0
        ),
        "grasp_handle_zero_at_open_full_open_gripper": bool(
            ideal_reached and abs(w(ideal, "grasp_handle")) <= 1e-9
        ),
        "front_5cm_and_away_10cm_reached": bool(front_reached and away_reached),
        "approach_ee_falloff_ideal_gt_5cm_gt_10cm": bool(
            front_reached
            and away_reached
            and w(ideal, "approach_ee_handle") > w(front, "approach_ee_handle") > w(away, "approach_ee_handle")
        ),
        "align_ee_non_increasing_ideal_ge_5cm_ge_10cm": bool(
            front_reached
            and away_reached
            and w(ideal, "align_ee_handle") >= w(front, "align_ee_handle") >= w(away, "align_ee_handle")
        ),
        "align_grasp_non_increasing_ideal_ge_5cm_ge_10cm": bool(
            front_reached
            and away_reached
            and w(ideal, "align_grasp_around_handle")
            >= w(front, "align_grasp_around_handle")
            >= w(away, "align_grasp_around_handle")
        ),
        "rotated_90deg_reached": bool(rotated_reached),
        "grasp_terms_lower_at_rotated_90deg": bool(
            ideal_reached
            and rotated_reached
            and w(rotated, "align_grasp_around_handle") < w(ideal, "align_grasp_around_handle")
            and w(rotated, "approach_gripper_handle") < w(ideal, "approach_gripper_handle")
            and w(rotated, "align_ee_handle") < w(ideal, "align_ee_handle")
        ),
        "grasp_offsets_2cm_1cm_0cm_reached": bool(offsets_reached),
        "open_grasp_terms_positive_at_2cm_1cm_0cm": bool(offsets_reached and offsets_positive),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "velocity_terms_excluded_from_criteria": list(VELOCITY_TERMS),
        "drawer_state_terms_expected_zero_at_closed_drawer": list(DRAWER_STATE_TERMS),
        "criteria_note": (
            "open_drawer_bonus/multi_stage_open_drawer depend on drawer joint >0 and are reported "
            "separately; all checks above concern the closed-drawer grasp/approach probe"
        ),
    }

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Probe P1: Lab reward terms on synthetic drawer poses (GPU box).")
    p.add_argument("--task", choices=("drawer",), default="drawer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--leg_models", default=None, help="ignored on the pinned-base lab recipe")
    p.add_argument(
        "--reachable_pose_set",
        default=DEFAULT_REACHABLE_PATH,
        help="reachable_pose_set npz (or its directory) used for warm starts/fallback",
    )
    return p


def validate_args(args: argparse.Namespace) -> None:
    if not str(args.out).strip():
        raise ValueError("--out must be non-empty")
    if int(args.seed) < 0:
        raise ValueError("--seed must be >= 0")


def preflight_probe(args: argparse.Namespace) -> None:
    """Stdlib-only preflight before Kit startup."""
    out = Path(str(args.out))
    if not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)


def _evaluate_terms(env: Any, torch: Any) -> dict[str, dict[str, float]]:
    env.reward_manager.compute(dt=env.step_dt)
    names = list(env.reward_manager.active_terms)
    weighted_row = env.reward_manager._step_reward[0].detach().cpu().numpy()
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        weight = float(env.reward_manager._term_cfgs[i].weight)
        weighted = float(weighted_row[i])
        raw = weighted / weight if abs(weight) > 1e-12 else float("nan")
        out[str(name)] = {"raw": raw, "weighted": weighted, "weight": weight}
    return out


def _zero_robot_velocities(env: Any, env_ids: Any, torch: Any) -> dict[str, Any]:
    """Zero robot joint velocities in sim and refresh scene data (teleport creates huge velocities)."""
    joint_pos_like = env.robot.data.joint_pos
    zeros = torch.zeros_like(joint_pos_like)
    env.robot.write_joint_velocity_to_sim_index(velocity=zeros, env_ids=env_ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(dt=env.physics_dt)
    data_zeroed = False
    try:
        vel_data = env.robot.data.joint_vel
        if hasattr(vel_data, "torch"):
            vel_data.torch.zero_()
            data_zeroed = True
        elif hasattr(vel_data, "zero_"):
            vel_data.zero_()
            data_zeroed = True
    except Exception:  # noqa: BLE001 - diagnostic only
        data_zeroed = False
    return {"zeroed_in_sim": True, "zeroed_data_tensor": data_zeroed}


def _teleport_pose(
    env: Any,
    env_ids: Any,
    arm_ids_list: list[int],
    grip_ids_list: list[int],
    q_arm: np.ndarray | None,
    torch: Any,
    *,
    gripper_q: float = GRIPPER_OPEN_PROBE_Q,
) -> None:
    env._reset_idx(env_ids)
    if hasattr(env, "episode_length_buf"):
        env.episode_length_buf[0] = 0
    joint_pos = env.robot.data.joint_pos.clone()
    if q_arm is not None:
        joint_pos[0, arm_ids_list] = torch.as_tensor(
            np.asarray(q_arm, dtype=np.float32), device=env.device
        )
        joint_pos[0, grip_ids_list] = float(gripper_q)
    env.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
    env.robot.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(joint_pos), env_ids=env_ids
    )
    # Hold the teleported targets so actuators do not slam back toward zero targets.
    env.robot.set_joint_position_target(joint_pos, env_ids=env_ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(dt=env.physics_dt)


def _summarize_solver(selected: dict[str, Any]) -> dict[str, Any]:
    return {
        "orientation_name": selected["orientation_name"],
        "orientation_label": selected["orientation_label"],
        "pitch_deg": selected.get("pitch_deg", 0.0),
        "roll_deg": selected["roll_deg"],
        "alignment_score": selected["alignment_score"],
        "straddles_vertically": selected.get("straddles_vertically", False),
        "lab_exact": selected["lab_exact"],
        "hard_margin_rad": selected.get("hard_margin_rad", selected.get("hard_margin_rad", float("nan"))),
        "soft_margin_rad": selected.get("soft_margin_rad", selected.get("soft_margin_rad", float("nan"))),
        "hard_min_joint": selected.get("hard_min_joint"),
        "soft_min_joint": selected.get("soft_min_joint"),
        "preferred_soft_margin_rad": selected.get("preferred_soft_margin_rad", PREFERRED_SOFT_MARGIN_RAD),
        "lab_exact_reachable": selected["lab_exact_reachable"],
        "reachable_any_orientation": selected["reachable_any_orientation"],
        "unreachable_reason": selected["unreachable_reason"],
        "accepted": selected["accepted"],
        "converged": selected["converged"],
        "pos_err_m": selected["pos_err_m"],
        "rot_err_rad": selected["rot_err_rad"],
        "iterations": selected["iterations"],
        "warm_source": selected["warm_source"],
        "method": selected["method"],
        "saturated_joints": selected["saturated_joints"],
        "position_only_min_distance_m": selected["position_only_min_distance_m"],
        "position_only_best_source": selected["position_only_best"]["source"],
        "position_only_best_saturated_joints": selected["position_only_best"]["saturated_joints"],
        "candidates_total": selected["candidates_total"],
        "candidates_tried": selected["candidates_tried"],
        "target_pos_world": [float(v) for v in selected["target_pos_world"]],
        "target_pos_local": [float(v) for v in selected["target_pos_local"]],
        "r_ee_world": [[float(v) for v in row] for row in selected["r_ee_world"]],
        "reachable_pose_set": selected["reachable_pose_set"],
    }


def _rotated_about_approach(r_ee: np.ndarray, deg: float) -> np.ndarray:
    """Rotate an EE orientation about its own approach (z) axis by ``deg``."""
    return np.asarray(r_ee, dtype=np.float64) @ _rmat_axis_angle(
        [0.0, 0.0, 1.0], np.deg2rad(float(deg))
    )


def solve_probe_targets(
    *,
    handle_pos: np.ndarray,
    handle_quat: np.ndarray,
    base_pos: np.ndarray,
    base_rot: np.ndarray,
    q_now: np.ndarray,
    pose_set: dict[str, Any] | None,
    kin: Any | None = None,
    position_iterations: int = 180,
    pose_iterations: int = 300,
    solve_func: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Solve all probe pose targets; ideal uses orientation search, others use its best orientation."""
    orientations = orientation_candidates(handle_quat)
    ideal = solve_position_first_pose(
        handle_pos,
        orientations,
        base_pos_world=base_pos,
        base_rot_world=base_rot,
        q_now=q_now,
        pose_set=pose_set,
        kin=kin,
        position_iterations=position_iterations,
        pose_iterations=pose_iterations,
        solve_func=solve_func,
    )
    r_best = np.asarray(ideal["r_ee_world"], dtype=np.float64)
    back = -_normalize(r_best[:, 2])
    base_seeds = [
        {"source": "ideal_solution", "q": ideal["q"]},
        {"source": "q_now", "q": np.asarray(q_now, dtype=np.float64)},
    ]
    targets: dict[str, dict[str, Any]] = {
        "ideal_grasp": ideal,
        "ideal_grasp_closed": {
            **ideal,
            "orientation_name": f"{ideal['orientation_name']}_closed_variant",
            "orientation_label": f"{ideal['orientation_label']}_closed_variant",
        },
    }
    fixed_specs: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("front_5cm", handle_pos + 0.05 * back, r_best),
        ("away_10cm", handle_pos + 0.10 * back, r_best),
        ("rotated_90deg", handle_pos, _rotated_about_approach(r_best, ROTATED_90_DEG)),
        ("grasp_offset_2cm", handle_pos + 0.02 * back, r_best),
        ("grasp_offset_1cm", handle_pos + 0.01 * back, r_best),
        ("grasp_offset_0cm", handle_pos, r_best),
    ]
    for name, pos, r_ee in fixed_specs:
        res = solve_fixed_pose(
            pos,
            r_ee,
            base_pos_world=base_pos,
            base_rot_world=base_rot,
            seeds=base_seeds,
            kin=kin,
            iterations=pose_iterations,
            solve_func=solve_func,
        )
        targets[name] = {
            **res,
            "orientation_name": f"from_best({ideal['orientation_name']})"
            + ("_rotated_90deg" if name == "rotated_90deg" else ""),
            "orientation_label": "fixed_from_best_pose",
            "pitch_deg": 0.0,
            "roll_deg": ROTATED_90_DEG if name == "rotated_90deg" else 0.0,
            "r_ee_world": np.asarray(r_ee, dtype=np.float64),
            "alignment_score": alignment_score(r_ee, handle_quat),
            "straddles_vertically": bool(np.asarray(r_ee)[2, 0] < -1e-9),
            "lab_exact": False,
            "target_pos_world": np.asarray(pos, dtype=np.float64).reshape(3),
            "target_pos_local": pose_to_local(pos, base_pos, base_rot),
            "position_only_min_distance_m": res["pos_err_m"],
            "position_only_best": {
                "source": "fixed_pose_attempt",
                "pos_err_m": res["pos_err_m"],
                "q": res["q"],
                "saturated_joints": res["saturated_joints"],
            },
            "reachable_any_orientation": res["accepted"],
            "unreachable_reason": None if res["accepted"] else "fixed pose IK did not converge",
            "candidates_total": 1,
            "candidates_tried": 1,
            "lab_exact_reachable": False,
            "reachable_pose_set": ideal["reachable_pose_set"],
        }
    return targets


def run_probe(args: argparse.Namespace, app: Any) -> int:
    import torch

    from common.cerberus_compat.cfg_registry import load_env_cfg
    from common.cerberus_description.go2_arx5_spec import (
        ARX5_ARM_JOINTS,
        GRIPPER_JOINT_NAMES,
    )
    from policy.manipulation.go2_arx5_stack.place_margin import load_chain
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.env_cfg import EE_FRAME_ROT_XYZW
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    register.register_all()
    task_id = register.TASK_ID_DRAWER if args.task == "drawer" else register.TASK_ID_DOOR
    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = 1
    env_cfg.seed = int(args.seed)
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = str(args.device)
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=None,
        seed=int(args.seed),
        staged_reset=False,
        experiment_tag="probe_p1",
    )
    arm_ids, arm_names = env.robot.find_joints(list(ARX5_ARM_JOINTS), preserve_order=True)
    grip_ids, grip_names = env.robot.find_joints(list(GRIPPER_JOINT_NAMES), preserve_order=True)
    if list(arm_names) != list(ARX5_ARM_JOINTS) or list(grip_names) != list(GRIPPER_JOINT_NAMES):
        raise RuntimeError(f"joint order mismatch: arm={arm_names} grip={grip_names}")
    arm_ids_list = [int(i) for i in arm_ids]
    grip_ids_list = [int(i) for i in grip_ids]

    handle_pos = env.cabinet_frame.data.target_pos_w[0, 0].detach().cpu().numpy().astype(np.float64)
    handle_quat = env.cabinet_frame.data.target_quat_w[0, 0].detach().cpu().numpy().astype(np.float64)
    root_pos = env.robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
    root_quat = env.robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
    base_pos, base_rot = arm_base_world(root_pos, root_quat)
    q_now = env.robot.data.joint_pos[0, arm_ids].detach().cpu().numpy().astype(np.float64)

    reachable = load_reachable_pose_set(args.reachable_pose_set)
    kin = load_chain()
    pose_targets = solve_probe_targets(
        handle_pos=handle_pos,
        handle_quat=handle_quat,
        base_pos=base_pos,
        base_rot=base_rot,
        q_now=q_now,
        pose_set=reachable,
        kin=kin,
    )

    env_ids = torch.tensor([0], device=env.device, dtype=torch.long)
    results: dict[str, dict[str, dict[str, float]]] = {}
    pose_meta: dict[str, Any] = {}
    velocity_zeroing: dict[str, Any] = {}
    for pose_name in POSES:
        q_target = None if pose_name == "reset" else np.asarray(pose_targets[pose_name]["q"], dtype=np.float64)
        gripper_q = (
            GRIPPER_CLOSED_PROBE_Q
            if pose_name == "ideal_grasp_closed"
            else GRIPPER_OPEN_PROBE_Q
        )
        _teleport_pose(
            env, env_ids, arm_ids_list, grip_ids_list, q_target, torch, gripper_q=gripper_q
        )
        zero_info = _zero_robot_velocities(env, env_ids, torch)
        results[pose_name] = _evaluate_terms(env, torch)
        ee_pos = env.ee_frame.data.target_pos_w[0, 0].detach().cpu().numpy().astype(np.float64)
        ee_quat = env.ee_frame.data.target_quat_w[0, 0].detach().cpu().numpy().astype(np.float64)
        handle_now = env.cabinet_frame.data.target_pos_w[0, 0].detach().cpu().numpy().astype(np.float64)
        handle_quat_now = (
            env.cabinet_frame.data.target_quat_w[0, 0].detach().cpu().numpy().astype(np.float64)
        )
        distance = float(np.linalg.norm(handle_now - ee_pos))
        if pose_name == "reset":
            status = "REFERENCE"
            reached = False
        else:
            reached = distance <= REACH_DISTANCE_LIMIT_M
            status = "REACHED" if reached else "NOT_REACHED"
        meta: dict[str, Any] = {
            "status": status,
            "reached": reached,
            "achieved_ee_handle_distance_m": distance,
            "distance_m": distance,
            "ee_pos": [float(v) for v in ee_pos],
            "handle_pos": [float(v) for v in handle_now],
            "ee_quat_xyzw": [float(v) for v in ee_quat],
            "handle_quat_xyzw": [float(v) for v in handle_quat_now],
            "drawer_joint_pos": float(
                env.cabinet.data.joint_pos[0, env.target_joint_id].detach().cpu().item()
            ),
            "gripper_q_commanded": float(gripper_q) if pose_name != "reset" else None,
            "velocity_zeroing": zero_info,
        }
        if pose_name != "reset":
            target = pose_targets[pose_name]
            target_pos = np.asarray(target["target_pos_world"], dtype=np.float64)
            target_r = np.asarray(target["r_ee_world"], dtype=np.float64)
            r_achieved = _quat_mat(ee_quat)
            meta.update(
                {
                    "target_position_world": [float(v) for v in target_pos],
                    "target_distance_m": float(np.linalg.norm(ee_pos - target_pos)),
                    "target_orientation_error_rad": rotation_error_rad(r_achieved, target_r),
                    "orientation_name": target["orientation_name"],
                    "orientation_label": target["orientation_label"],
                    "lab_exact_reachable": bool(target["lab_exact_reachable"]),
                    "alignment_score_target": float(target["alignment_score"]),
                    "alignment_score_achieved": alignment_score(r_achieved, handle_quat_now),
                    "ik": _summarize_solver(target),
                    "joint_limits_saturated_after_teleport": _saturated_joints(
                        kin, env.robot.data.joint_pos[0, arm_ids].detach().cpu().numpy()
                    ),
                }
            )
        pose_meta[pose_name] = meta
        velocity_zeroing[pose_name] = {
            "joint_vel_raw": float(results[pose_name].get("joint_vel", {}).get("raw", 0.0)),
            "joint_vel_limits_raw": float(
                results[pose_name].get("joint_vel_limits", {}).get("raw", 0.0)
            ),
            "zeroing": zero_info,
        }

    criteria = evaluate_probe_criteria(results, pose_meta)
    best = pose_targets["ideal_grasp"]
    report = {
        "schema": "cerberus.probe_p1_drawer_reward/2",
        "status": STATUS_LABEL,
        "ee_frame_rot_xyzw": list(EE_FRAME_ROT_XYZW),
        "gripper_probe_q": GRIPPER_PROBE_Q,
        "gripper_open_q": GRIPPER_OPEN_PROBE_Q,
        "gripper_closed_q": GRIPPER_CLOSED_PROBE_Q,
        "reach_distance_limit_m": REACH_DISTANCE_LIMIT_M,
        "rotated_90_deg_about_approach": ROTATED_90_DEG,
        "drawer_state_terms_expected_zero": list(DRAWER_STATE_TERMS),
        "poses": list(POSES),
        "grasp_offset_poses": list(GRASP_OFFSET_POSES),
        "best_orientation": {
            "name": best["orientation_name"],
            "label": best["orientation_label"],
            "pitch_deg": best["pitch_deg"],
            "roll_deg": best["roll_deg"],
            "alignment_score": best["alignment_score"],
            "straddles_vertically": best["straddles_vertically"],
            "lab_exact": best["lab_exact"],
            "hard_margin_rad": best.get("hard_margin_rad"),
            "soft_margin_rad": best.get("soft_margin_rad"),
            "hard_min_joint": best.get("hard_min_joint"),
            "soft_min_joint": best.get("soft_min_joint"),
            "lab_exact_reachable": best["lab_exact_reachable"],
            "reachable_any_orientation": best["reachable_any_orientation"],
            "unreachable_reason": best["unreachable_reason"],
            "saturated_joints": best["saturated_joints"],
            "position_only_min_distance_m": best["position_only_min_distance_m"],
            "r_ee_world": [[float(v) for v in row] for row in best["r_ee_world"]],
        },
        "pose_meta": pose_meta,
        "results": results,
        "criteria": criteria,
        "velocity_terms": {
            "excluded_from_pass_criteria": True,
            "terms": list(VELOCITY_TERMS),
            "values_by_pose": velocity_zeroing,
            "note": "teleport zeroes joint velocities; velocity penalties are reported only",
        },
        "reachable_pose_set": {
            "available": bool(reachable.get("available")),
            "path": reachable.get("path"),
            "error": reachable.get("error"),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[probe_p1] status={STATUS_LABEL} passed={criteria['passed']} "
        f"ideal={pose_meta['ideal_grasp']['status']} "
        f"orientation={best['orientation_name']} "
        f"dist={pose_meta['ideal_grasp']['achieved_ee_handle_distance_m']:.4f} out={out}",
        flush=True,
    )
    for pose_name in POSES:
        print(
            f"[probe_p1] {pose_name}: {pose_meta[pose_name]['status']} "
            f"dist={pose_meta[pose_name]['achieved_ee_handle_distance_m']:.4f}",
            flush=True,
        )
        for term, vals in results[pose_name].items():
            print(
                f"  {term}: raw={vals['raw']:.6f} weighted={vals['weighted']:.6f} "
                f"weight={vals['weight']}",
                flush=True,
            )
    try:
        env.close()
    except Exception:  # noqa: BLE001
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    from common.cerberus_compat.launcher import add_launcher_args

    parser = build_parser()
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    validate_args(args)
    preflight_probe(args)
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return run_probe(args, app)
    except BaseException:  # noqa: BLE001 - preserve failure
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            app.close()


if __name__ == "__main__":
    raise SystemExit(main())
