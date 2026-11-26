#!/usr/bin/env python3
"""Attribute a tour's standing share to its causes, from the tour log alone.

The gate measures a single number -- the share of steps whose pose is within 0.5 m of where it was 3 s earlier --
and session 9's tour failed it at 57 % with no explanation. This tool answers "why is it standing", per step:

* ``stop dwell``      the explicit pause at a reached stop (rows written with ``dwell``);
* ``stuck``           a forward command of >= 0.1 m/s with an actual base speed below 0.05 m/s;
* ``clearance cap``   the speed cap's clearance term is the binding constraint;
* ``curvature cap``   the curvature term is the binding constraint;
* ``safety limiter``  the LiDAR limiter pulled the command down;
* ``goal approach``   inside the controller's slowdown radius of the active goal;
* ``slow command``    a commanded speed between 0.1 and 0.3 m/s with nothing binding.

Standing windows (>= 3 s) are listed with their cause mix so a fix can be aimed at the dominant one instead of
guessing. Pure numpy; runs offline on the tour npz.

Usage::

    python3 scripts/host/standing_audit.py --tour tour.npz --out standing.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

WINDOW_S = 3.0
RADIUS_M = 0.5
GOAL_SLOW_RADIUS_M = 1.2
STUCK_COMMAND_M_S = 0.1
STUCK_SPEED_M_S = 0.05
SLOW_COMMAND_M_S = 0.3
EPS = 1e-6


def _standing_flags(xy: np.ndarray, times: np.ndarray, *, window_s: float, radius_m: float) -> np.ndarray:
    earlier = np.searchsorted(times, times - window_s, side="right") - 1
    flags = np.zeros(len(times), dtype=bool)
    for i, j in enumerate(earlier):
        if j >= 0:
            flags[i] = float(np.linalg.norm(xy[i] - xy[j])) < radius_m
    return flags


def classify_step(row: dict, *, speed: float, dist_goal: float) -> str:
    """One standing step's most specific cause, in priority order (a stop is a stop, not a slow command)."""
    if bool(row.get("dwell")):
        return "stop dwell"
    command = float(row.get("vx", 0.0))
    if command >= STUCK_COMMAND_M_S and speed < STUCK_SPEED_M_S:
        return "stuck"
    cap = row.get("cap_m_s")
    clearance_cap = row.get("cap_clearance_cap")
    curvature_cap = row.get("cap_curvature_cap")
    if (cap is not None and clearance_cap is not None
            and abs(float(cap) - float(clearance_cap)) < EPS
            and (curvature_cap is None or float(clearance_cap) < float(curvature_cap) - EPS)):
        return "clearance cap"
    if (cap is not None and curvature_cap is not None
            and abs(float(cap) - float(curvature_cap)) < EPS
            and (clearance_cap is None or float(curvature_cap) < float(clearance_cap) - EPS)):
        return "curvature cap"
    if bool(row.get("limiter_active")):
        return "safety limiter"
    if dist_goal <= GOAL_SLOW_RADIUS_M:
        return "goal approach"
    if command < SLOW_COMMAND_M_S:
        return "slow command"
    return "other"


def attribute(log: dict, *, window_s: float = WINDOW_S, radius_m: float = RADIUS_M) -> dict:
    times = np.asarray(log["t"], dtype=float)
    poses = np.asarray(log["pose_xyzw"], dtype=float)
    xy = poses[:, :2]
    speeds = np.zeros(len(times), dtype=float)
    if len(times) > 1:
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        dt = np.maximum(np.diff(times), 1e-6)
        speeds[:-1] = step / dt
    flags = _standing_flags(xy, times, window_s=window_s, radius_m=radius_m)
    goal_xy = np.asarray(log.get("goal_xy", np.zeros((len(times), 2))), dtype=float).reshape(-1, 2)

    counts: dict[str, int] = {}
    windows: list[dict] = []
    current: dict | None = None
    for i in range(len(times)):
        row = {
            "vx": float(np.asarray(log["cmd"], dtype=float)[i, 0]) if "cmd" in log else 0.0,
            "dwell": bool(np.asarray(log["dwell"])[i]) if "dwell" in log else False,
            "limiter_active": bool(np.asarray(log["limiter_active"])[i]) if "limiter_active" in log else False,
            "cap_m_s": float(np.asarray(log["cap_m_s"])[i]) if "cap_m_s" in log else None,
            "cap_clearance_cap": (float(np.asarray(log["cap_clearance_cap"])[i])
                                  if "cap_clearance_cap" in log else None),
            "cap_curvature_cap": (float(np.asarray(log["cap_curvature_cap"])[i])
                                  if "cap_curvature_cap" in log else None),
        }
        if not flags[i]:
            if current is not None:
                windows.append(current)
                current = None
            continue
        dist_goal = float(np.linalg.norm(goal_xy[i] - xy[i])) if len(goal_xy) > i else 0.0
        cause = classify_step(row, speed=float(speeds[i]), dist_goal=dist_goal)
        counts[cause] = counts.get(cause, 0) + 1
        if current is None:
            current = {"start_s": round(float(times[i]), 2), "end_s": round(float(times[i]), 2),
                       "steps": 0, "causes": {}, "commanded_vx_mean": 0.0, "actual_speed_mean": 0.0}
        current["end_s"] = round(float(times[i]), 2)
        current["steps"] += 1
        current["causes"][cause] = current["causes"].get(cause, 0) + 1
        current["commanded_vx_mean"] += row["vx"]
        current["actual_speed_mean"] += float(speeds[i])
    if current is not None:
        windows.append(current)
    for window in windows:
        steps = max(window["steps"], 1)
        window["duration_s"] = round(window["end_s"] - window["start_s"], 2)
        window["commanded_vx_mean"] = round(window["commanded_vx_mean"] / steps, 3)
        window["actual_speed_mean"] = round(window["actual_speed_mean"] / steps, 3)
        window["dominant_cause"] = max(window["causes"], key=window["causes"].get)

    total = len(times) or 1
    standing_steps = int(flags.sum())
    shares = {cause: round(count / standing_steps, 3) for cause, count in
              sorted(counts.items(), key=lambda item: -item[1])} if standing_steps else {}
    return {
        "steps": len(times),
        "duration_s": round(float(times[-1] - times[0]), 2) if len(times) else 0.0,
        "stationary_fraction": round(standing_steps / total, 3),
        "standing_steps": standing_steps,
        "causes_by_steps": dict(sorted(counts.items(), key=lambda item: -item[1])),
        "causes_share_of_standing": shares,
        "windows": windows,
        "params": {"window_s": window_s, "radius_m": radius_m, "goal_slow_radius_m": GOAL_SLOW_RADIUS_M},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tour", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--window", type=float, default=WINDOW_S)
    parser.add_argument("--radius", type=float, default=RADIUS_M)
    args = parser.parse_args(argv)
    with np.load(args.tour, allow_pickle=False) as data:
        log = {key: data[key] for key in data.files}
    report = attribute(log, window_s=args.window, radius_m=args.radius)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(f"standing {report['stationary_fraction']:.0%} of {report['steps']} steps")
    for cause, share in report["causes_share_of_standing"].items():
        print(f"  {cause:<22} {share:.0%}")
    for window in report["windows"]:
        print(f"  {window['start_s']:6.1f}-{window['end_s']:6.1f}s "
              f"cmd {window['commanded_vx_mean']:.2f} actual {window['actual_speed_mean']:.2f} m/s "
              f"-> {window['dominant_cause']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
