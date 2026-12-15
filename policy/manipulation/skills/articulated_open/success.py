"""Pure-numpy pre-registered success predicate for articulated_open / close tasks.

Trajectory keys:
  joint_pos[T] (scalar series, or [T,1]), joint_lower (scalar), joint_upper (scalar), dt (s),
  optional task/variant name (e.g. "drawer" or "close_drawer"; a name starting with "close_"
  selects the close predicate).

Sustained time convention: n consecutive samples at dt span (n - 1) * dt seconds of elapsed time.
The closed pose is assumed at joint_lower; a trajectory that already starts in the target state fails
(spawned pre-opened, or a joint that opens toward its lower limit: declare it with the limits swapped
in the env, do not rely on the predicate).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REQUIRED_TRAJ_KEYS: tuple[str, ...] = ("joint_pos", "joint_lower", "joint_upper", "dt")


@dataclass(frozen=True)
class ArticulatedOpenResult:
    task: str
    mode: str
    max_fraction: float
    min_fraction: float
    held_s: float
    reached_primary: bool
    reached_75: bool
    success: bool
    reason: str = ""


def load_strict_success(skill_yaml: str | Path | None = None) -> dict[str, Any]:
    path = Path(skill_yaml) if skill_yaml is not None else Path(__file__).with_name("skill.yaml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("strict_success"), Mapping):
        raise ValueError(f"{path}: missing strict_success mapping")
    return dict(data["strict_success"])


def _param(params: Mapping[str, Any], key: str) -> float:
    if key not in params:
        raise ValueError(f"strict_success params missing {key!r}")
    try:
        return float(params[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"strict_success param {key!r} must be numeric, got {params[key]!r}") from exc


def _longest_true_run(mask: np.ndarray) -> int:
    best = 0
    run = 0
    for flag in mask:
        run = run + 1 if bool(flag) else 0
        best = max(best, run)
    return best


def _validate_traj(traj: Mapping[str, Any]) -> tuple[np.ndarray, float, float, float]:
    if not isinstance(traj, Mapping):
        raise ValueError(f"traj must be a mapping, got {type(traj).__name__}")
    missing = [k for k in REQUIRED_TRAJ_KEYS if k not in traj]
    if missing:
        raise ValueError(f"traj missing required keys {missing}")
    q = np.asarray(traj["joint_pos"], dtype=float)
    if q.ndim == 2 and q.shape[1] == 1:
        q = q[:, 0]
    if q.ndim != 1 or q.shape[0] < 2:
        raise ValueError(f"traj['joint_pos'] must be a 1-D series with >= 2 samples, got shape {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("traj['joint_pos'] must be finite")
    try:
        lower = float(traj["joint_lower"])
        upper = float(traj["joint_upper"])
        dt = float(traj["dt"])
    except (TypeError, ValueError) as exc:
        raise ValueError("joint_lower, joint_upper and dt must be numeric") from exc
    if not (np.isfinite(lower) and np.isfinite(upper) and np.isfinite(dt)):
        raise ValueError("joint_lower, joint_upper and dt must be finite")
    if upper <= lower:
        raise ValueError(f"joint_upper ({upper}) must be > joint_lower ({lower})")
    if dt <= 0.0:
        raise ValueError(f"traj['dt'] must be > 0, got {dt}")
    return q, lower, upper, dt


def articulated_open_success(
    traj: Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
    task: str | None = None,
) -> ArticulatedOpenResult:
    """Evaluate the pre-registered open/close threshold-held predicate."""
    p = dict(load_strict_success() if params is None else params)
    q, lower, upper, dt = _validate_traj(traj)
    open_threshold = _param(p, "open_threshold")
    close_threshold = _param(p, "close_threshold")
    hold_time = _param(p, "hold_time_s")
    secondary = _param(p, "secondary_open_threshold")

    task_name = str(task or traj.get("task") or traj.get("variant") or "open")
    mode = "close" if (task_name == "close" or task_name.startswith("close_")) else "open"
    fraction = (q - lower) / (upper - lower)
    max_fraction = float(np.max(fraction))
    min_fraction = float(np.min(fraction))

    if mode == "open":
        condition = fraction >= open_threshold - 1e-12
        threshold = open_threshold
        reached_primary = bool(max_fraction >= threshold - 1e-12)
        reached_75 = bool(max_fraction >= secondary - 1e-12)
    else:
        condition = fraction <= close_threshold + 1e-12
        threshold = close_threshold
        reached_primary = bool(min_fraction <= threshold + 1e-12)
        reached_75 = False

    # n consecutive samples span (n - 1) * dt of elapsed time, so 50 samples at dt = 0.02 are 0.98 s, not 1.0 s.
    run = _longest_true_run(condition)
    held_s = float(max(run - 1, 0) * dt)
    # The closed pose is assumed at joint_lower (open) / the open pose away from it (close): a trajectory that
    # already starts in the target state is not a success (spawned pre-opened, or an inverted-direction joint).
    start_ok = bool(fraction[0] < open_threshold) if mode == "open" else bool(fraction[0] > close_threshold)
    success = bool(held_s >= hold_time - 1e-9 and start_ok)
    if success:
        reason = "ok"
    elif held_s >= hold_time - 1e-9 and not start_ok:
        reason = f"{mode} trajectory already started in the target state (fraction {fraction[0]:.4f})"
    elif not reached_primary:
        reason = f"{mode} threshold {threshold} not reached (max {max_fraction:.4f}, min {min_fraction:.4f})"
    else:
        reason = f"{mode} threshold held {held_s:.3f} s < {hold_time} s"
    return ArticulatedOpenResult(
        task=task_name,
        mode=mode,
        max_fraction=max_fraction,
        min_fraction=min_fraction,
        held_s=held_s,
        reached_primary=reached_primary,
        reached_75=reached_75,
        success=success,
        reason=reason,
    )


def articulated_open_strict(
    traj: Mapping[str, Any], params: Mapping[str, Any] | None = None, task: str | None = None
) -> bool:
    """Convenience boolean wrapper for harnesses that expect predicate(traj) -> bool."""
    return articulated_open_success(traj, params, task).success
