"""Pure-numpy pre-registered success predicate for the pick_place skill.

Trajectory dict keys (all time series have length T):
  cube_pos[T,3], cube_vel[T,3], gripper_closed[T], gripper_contact[T], ee_pos[T,3],
  plate_center[3], plate_half_extents[2], dt

Conventions:
  * ``plate_center`` is [x, y, z_plate_top] where ``z_plate_top`` is the top surface of the plate;
    the rest cube centre is at ``z_plate_top + object_height_m / 2``.
  * ``plate_half_extents`` is [half_x, half_y] of the plate footprint in the same frame as cube_pos.
  * A sustained condition of ``n`` consecutive samples at ``dt`` spans ``(n - 1) * dt`` seconds of elapsed time.

The result dataclass exposes each sub-criterion plus ``strict_success`` (all required criteria).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REQUIRED_TRAJ_KEYS: tuple[str, ...] = (
    "cube_pos",
    "cube_vel",
    "gripper_closed",
    "gripper_contact",
    "ee_pos",
    "plate_center",
    "plate_half_extents",
    "dt",
)


@dataclass(frozen=True)
class PickPlaceResult:
    picked: bool
    lifted: bool
    transported: bool
    descended: bool
    released: bool
    rests_on_plate: bool
    strict_success: bool
    held_through: bool = False
    rest_held_s: float = 0.0
    reason: str = ""


def load_strict_success(skill_yaml: str | Path | None = None) -> dict[str, Any]:
    """Return the ``strict_success`` mapping from the sibling skill.yaml."""
    path = Path(skill_yaml) if skill_yaml is not None else Path(__file__).with_name("skill.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("strict_success"), Mapping):
        raise ValueError(f"{path}: missing strict_success mapping")
    return dict(data["strict_success"])


def _vector(value: Any, length: int, key: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (length,):
        raise ValueError(f"traj[{key!r}] must have shape ({length},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"traj[{key!r}] must be finite")
    return arr


def _series(value: Any, shape_tail: tuple[int, ...], key: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0 or arr.shape[1:] != shape_tail:
        raise ValueError(f"traj[{key!r}] must have shape (T, {', '.join(map(str, shape_tail))}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"traj[{key!r}] must be finite")
    return arr


def _bool_series(value: Any, n: int, key: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != (n,):
        raise ValueError(f"traj[{key!r}] must have shape ({n},), got {arr.shape}")
    if arr.dtype == bool:
        return arr
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError(f"traj[{key!r}] must be boolean (or 0/1), got values {np.unique(arr)}")
    return arr.astype(bool)


def _longest_true_run(mask: np.ndarray) -> int:
    best = 0
    run = 0
    for flag in mask:
        run = run + 1 if bool(flag) else 0
        best = max(best, run)
    return best


def _validate_traj(traj: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(traj, Mapping):
        raise ValueError(f"traj must be a mapping, got {type(traj).__name__}")
    missing = [k for k in REQUIRED_TRAJ_KEYS if k not in traj]
    if missing:
        raise ValueError(f"traj missing required keys {missing}")
    cube_pos = _series(traj["cube_pos"], (3,), "cube_pos")
    cube_vel = _series(traj["cube_vel"], (3,), "cube_vel")
    ee_pos = _series(traj["ee_pos"], (3,), "ee_pos")
    n = cube_pos.shape[0]
    if n < 2:
        raise ValueError(f"traj needs at least 2 samples, got {n}")
    if cube_vel.shape[0] != n or ee_pos.shape[0] != n:
        raise ValueError(
            f"traj series lengths differ: cube_pos={n}, cube_vel={cube_vel.shape[0]}, ee_pos={ee_pos.shape[0]}"
        )
    closed = _bool_series(traj["gripper_closed"], n, "gripper_closed")
    contact = _bool_series(traj["gripper_contact"], n, "gripper_contact")
    plate_center = _vector(traj["plate_center"], 3, "plate_center")
    plate_half = _vector(traj["plate_half_extents"], 2, "plate_half_extents")
    if np.any(plate_half <= 0.0):
        raise ValueError(f"traj['plate_half_extents'] must be positive, got {plate_half}")
    dt = float(traj["dt"])
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"traj['dt'] must be finite and > 0, got {traj['dt']!r}")
    return {
        "cube_pos": cube_pos,
        "cube_vel": cube_vel,
        "gripper_closed": closed,
        "gripper_contact": contact,
        "ee_pos": ee_pos,
        "plate_center": plate_center,
        "plate_half_extents": plate_half,
        "dt": dt,
    }


def _param(params: Mapping[str, Any], key: str) -> float:
    if key not in params:
        raise ValueError(f"strict_success params missing {key!r}")
    try:
        return float(params[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"strict_success param {key!r} must be numeric, got {params[key]!r}") from exc


def pick_place_success(
    traj: Mapping[str, Any], params: Mapping[str, Any] | None = None
) -> PickPlaceResult:
    """Evaluate the pre-registered strict pick + plate-rest predicate."""
    p = dict(load_strict_success() if params is None else params)
    d = _validate_traj(traj)
    cube_pos = d["cube_pos"]
    cube_vel = d["cube_vel"]
    ee_pos = d["ee_pos"]
    closed = d["gripper_closed"]
    contact = d["gripper_contact"]
    plate_center = d["plate_center"]
    plate_half = d["plate_half_extents"]
    dt = d["dt"]
    n = cube_pos.shape[0]

    held_dist_tol = _param(p, "held_dist_tol_m")
    lift_height = _param(p, "lift_height_m")
    transport_min = _param(p, "transport_min_m")
    descent_drop = _param(p, "descent_drop_m")
    place_z_tol = _param(p, "place_z_tol_m")
    object_height = _param(p, "object_height_m")
    rest_time = _param(p, "rest_time_s")
    max_rest_speed = _param(p, "max_rest_speed_m_s")
    require_no_contact = bool(p.get("require_no_gripper_contact", True))
    # Default footprint from params if the trajectory did not carry one; the trajectory value wins.
    if "plate_half_extents_m" in p and "plate_half_extents" not in traj:
        plate_half = np.asarray(p["plate_half_extents_m"], dtype=float)

    dist = np.linalg.norm(cube_pos - ee_pos, axis=1)
    holding = closed & contact & (dist <= held_dist_tol)
    grasp_candidates = np.flatnonzero(holding)
    if grasp_candidates.size == 0:
        return PickPlaceResult(
            picked=False,
            lifted=False,
            transported=False,
            descended=False,
            released=False,
            rests_on_plate=False,
            strict_success=False,
            held_through=False,
            reason="no sample with gripper closed, contact true and cube within held_dist_tol of ee",
        )

    grasp_idx = int(grasp_candidates[0])
    pick_pos = cube_pos[grasp_idx]

    # Release = first sample after grasp where the gripper is no longer closed.
    opened = np.flatnonzero(~closed[grasp_idx:])
    if opened.size:
        release_idx = grasp_idx + int(opened[0])
        released = True
    else:
        release_idx = n
        released = False

    held_end = release_idx
    held_through = False
    lifted = transported = descended = False
    peak_idx = grasp_idx
    if held_end > grasp_idx:
        segment = slice(grasp_idx, held_end)
        held_through = bool(np.all(holding[segment]))
        if held_through:
            z = cube_pos[segment, 2]
            peak_local = int(np.argmax(z))
            peak_idx = grasp_idx + peak_local
            lifted = bool(float(z[peak_local] - cube_pos[grasp_idx, 2]) >= lift_height - 1e-12)
            xy = cube_pos[segment, :2]
            max_disp = float(np.max(np.linalg.norm(xy - cube_pos[grasp_idx, :2], axis=1)))
            transported = bool(max_disp >= transport_min - 1e-12)
            last_held = held_end - 1
            drop = float(cube_pos[peak_idx, 2] - cube_pos[last_held, 2])
            descended = bool(drop >= descent_drop - 1e-12)

    rest_held_s = 0.0
    rests_on_plate = False
    if released:
        post = slice(release_idx, n)
        px = np.abs(cube_pos[:, 0] - plate_center[0]) <= plate_half[0] + 1e-12
        py = np.abs(cube_pos[:, 1] - plate_center[1]) <= plate_half[1] + 1e-12
        rest_z = plate_center[2] + object_height / 2.0
        pz = np.abs(cube_pos[:, 2] - rest_z) <= place_z_tol + 1e-12
        speed = np.linalg.norm(cube_vel, axis=1)
        slow = speed <= max_rest_speed + 1e-12
        no_contact = ~contact if require_no_contact else np.ones(n, dtype=bool)
        rest_mask = np.zeros(n, dtype=bool)
        rest_mask[post] = px[post] & py[post] & pz[post] & slow[post] & no_contact[post]
        run = _longest_true_run(rest_mask[release_idx:])
        # n consecutive samples span (n - 1) * dt of elapsed time (50 samples at dt 0.02 = 0.98 s, not 1.0 s).
        rest_held_s = float(max(run - 1, 0) * dt)
        rests_on_plate = bool(rest_held_s >= rest_time - 1e-9)

    strict = bool(
        bool(holding[grasp_idx])
        and held_through
        and lifted
        and transported
        and descended
        and released
        and rests_on_plate
    )
    reasons: list[str] = []
    if not held_through:
        reasons.append("not held through lift/transport/descent")
    if not lifted:
        reasons.append("not lifted")
    if not transported:
        reasons.append("not transported")
    if not descended:
        reasons.append("not descended")
    if not released:
        reasons.append("not released")
    if not rests_on_plate:
        reasons.append(f"not resting on plate for {rest_time} s (best {rest_held_s:.3f} s)")
    return PickPlaceResult(
        picked=bool(holding[grasp_idx]),
        lifted=lifted,
        transported=transported,
        descended=descended,
        released=released,
        rests_on_plate=rests_on_plate,
        strict_success=strict,
        held_through=held_through,
        rest_held_s=rest_held_s,
        reason="ok" if strict else "; ".join(reasons),
    )


def pick_place_strict(traj: Mapping[str, Any], params: Mapping[str, Any] | None = None) -> bool:
    """Convenience boolean wrapper for harnesses that expect predicate(traj) -> bool."""
    return pick_place_success(traj, params).strict_success
