"""Shared pure-numpy success predicate for lifting a grasped object and holding it up.

Trajectory dict keys (all time series have length T):
  object_pos[T,3], finger_contact[T,2], ee_pos[T,3], fallen[T], dt

Conventions:
  * The runner starts the recording after the object has settled, so the start height is the
    first sample's object height (object_pos[0, 2]).
  * ``finger_contact`` is [left, right]: object touches each finger at that sample.
  * ``ee_pos`` is the grasp centre; a grasp needs both fingers in contact and the object centre at
    most ``max_grasp_distance_m`` from it. A contact gap of at most ``contact_gap_s`` while the
    object stays within that distance is not a release.
  * ``fallen=True`` means the robot has fallen at that sample.
  * The object must be held at or above ``lift_height_m`` above its start height for
    ``hold_time_s`` without a break, at any time; from then on it must stay held to the end
    (it may sink below the lift height while still held).
  * A sustained condition of n consecutive samples at dt spans (n - 1) * dt seconds.

The result dataclass exposes each sub-criterion plus ``strict_success`` (all required criteria).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REQUIRED_TRAJ_KEYS: tuple[str, ...] = ("object_pos", "finger_contact", "ee_pos", "fallen", "dt")


@dataclass(frozen=True)
class ObjectLiftResult:
    lifted: bool
    held_for: bool
    not_dropped: bool
    not_fallen: bool
    strict_success: bool
    held_up_s: float = 0.0
    max_lift_m: float = 0.0
    reason: str = ""


def load_strict_success(skill_yaml: str | Path) -> dict[str, Any]:
    """Return the ``strict_success`` mapping from ``skill_yaml``."""
    path = Path(skill_yaml)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("strict_success"), Mapping):
        raise ValueError(f"{path}: missing strict_success mapping")
    return dict(data["strict_success"])


def _series_3d(value: Any, key: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"traj[{key!r}] must have shape (T, 3), got {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(f"traj needs at least 2 samples, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"traj[{key!r}] must be finite")
    return arr


def _bool_series(value: Any, shape_tail: tuple[int, ...], key: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == 0 or arr.shape[1:] != shape_tail:
        tail = ", ".join(map(str, shape_tail))
        raise ValueError(f"traj[{key!r}] must have shape (T, {tail}), got {arr.shape}")
    if arr.dtype == bool:
        return arr
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError(f"traj[{key!r}] must be boolean (or 0/1), got values {np.unique(arr)}")
    return arr.astype(bool)


def _validate_traj(traj: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(traj, Mapping):
        raise ValueError(f"traj must be a mapping, got {type(traj).__name__}")
    missing = [k for k in REQUIRED_TRAJ_KEYS if k not in traj]
    if missing:
        raise ValueError(f"traj missing required keys {missing}")
    object_pos = _series_3d(traj["object_pos"], "object_pos")
    ee_pos = _series_3d(traj["ee_pos"], "ee_pos")
    n = object_pos.shape[0]
    if ee_pos.shape[0] != n:
        raise ValueError(
            f"traj series lengths differ: object_pos={n}, ee_pos={ee_pos.shape[0]}"
        )
    finger_contact = _bool_series(traj["finger_contact"], (2,), "finger_contact")
    fallen = _bool_series(traj["fallen"], (), "fallen")
    dt = float(traj["dt"])
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"traj['dt'] must be finite and > 0, got {traj['dt']!r}")
    return {
        "object_pos": object_pos,
        "ee_pos": ee_pos,
        "finger_contact": finger_contact,
        "fallen": fallen,
        "dt": dt,
    }


def _param(params: Mapping[str, Any], key: str) -> float:
    if key not in params:
        raise ValueError(f"strict_success params missing {key!r}")
    try:
        return float(params[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"strict_success param {key!r} must be numeric, got {params[key]!r}") from exc


def _grasp_mask(
    object_pos: np.ndarray,
    ee_pos: np.ndarray,
    finger_contact: np.ndarray,
    max_distance: float,
    contact_gap_s: float,
    dt: float,
) -> np.ndarray:
    """Both fingers touching and object within reach of the grasp centre, bridging short flickers."""
    dist = np.linalg.norm(object_pos - ee_pos, axis=1)
    in_range = dist <= max_distance + 1e-12
    held = np.all(finger_contact, axis=1) & in_range
    i = 0
    n = held.shape[0]
    while i < n:
        if held[i]:
            i += 1
            continue
        j = i
        while j < n and not held[j]:
            j += 1
        # Bridge a short contact gap after a grasp while the object stays in range, also at the very end.
        if (
            i > 0
            and held[i - 1]
            and bool(np.all(in_range[i:j]))
            and (j - i) * dt <= contact_gap_s + 1e-9
        ):
            held[i:j] = True
        i = j
    return held


def object_lift_success(
    traj: Mapping[str, Any], params: Mapping[str, Any]
) -> ObjectLiftResult:
    """Evaluate the grasp, lift-height, hold-time, no-drop and no-fall predicate."""
    p = dict(params)
    d = _validate_traj(traj)
    object_pos = d["object_pos"]
    ee_pos = d["ee_pos"]
    fallen = d["fallen"]
    dt = d["dt"]

    lift_height = _param(p, "lift_height_m")
    hold_time = _param(p, "hold_time_s")
    max_grasp_distance = _param(p, "max_grasp_distance_m")
    contact_gap = _param(p, "contact_gap_s")
    require_not_fallen = bool(p.get("require_not_fallen", True))
    require_not_dropped = bool(p.get("require_not_dropped_before_end", True))

    held = _grasp_mask(
        object_pos, ee_pos, d["finger_contact"], max_grasp_distance, contact_gap, dt
    )
    lift = object_pos[:, 2] - object_pos[0, 2]
    above = lift >= lift_height - 1e-12
    held_up = held & above
    max_lift = float(np.max(lift[held])) if np.any(held) else 0.0
    lifted = bool(np.any(held_up))

    # The hold must happen while the object is never let go again: search the final held segment.
    held_idx = np.flatnonzero(~held)
    segment_start = int(held_idx[-1]) + 1 if held_idx.size else 0
    best_run = 0
    run = 0
    for flag in above[segment_start:]:
        run = run + 1 if bool(flag) else 0
        best_run = max(best_run, run)
    held_up_s = float(max(best_run - 1, 0) * dt)
    held_for = bool(best_run > 0 and held_up_s >= hold_time - 1e-9)
    not_dropped = bool(held[-1])
    not_fallen = not bool(np.any(fallen))

    strict = bool(
        lifted
        and held_for
        and (not_dropped or not require_not_dropped)
        and (not_fallen or not require_not_fallen)
    )
    reasons: list[str] = []
    if not lifted:
        reasons.append(
            f"not held at least {lift_height} m above start height (max {max_lift:.3f} m)"
        )
    if not held_for:
        reasons.append(
            f"not held at or above lift height for {hold_time} s before the end (best {held_up_s:.3f} s)"
        )
    if require_not_dropped and not not_dropped:
        reasons.append("object dropped before the end")
    if require_not_fallen and not not_fallen:
        reasons.append("robot fell")
    return ObjectLiftResult(
        lifted=lifted,
        held_for=held_for,
        not_dropped=not_dropped,
        not_fallen=not_fallen,
        strict_success=strict,
        held_up_s=held_up_s,
        max_lift_m=max_lift,
        reason="ok" if strict else "; ".join(reasons),
    )
