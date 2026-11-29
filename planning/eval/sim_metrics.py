"""Metrics for a physics tour run, measured from what the simulator recorded (not from the harness).

Plain Python so pytest covers it. Every number is defined here rather than in a notebook:

* ``heading_rate_jitter``  mean |angular acceleration| while driving (rad/s^2): the same quantity the harness calls
  "jitter", computed from the recorded yaw, so the two tables are comparable;
* ``stops_per_route``      commanded-zero runs of at least ``min_stop_s`` in the recorded commands;
* ``min_clearance_m``      smallest clearance-field value under the robot's centre over the run, minus the footprint
  radius. That is a CENTRE-BASED bound: it can only over-estimate free space near a wall corner, so a negative value
  is evidence of intrusion but a positive value is not proof of clearance. The per-link mesh audit is the gate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from planning.global_planner.core.footprints import clearance_map
from planning.interfaces.types import GridMap

DRIVE_SPEED_M_S = 0.15
ZERO_EPS = 1e-3


def heading_rate_jitter(rows: Sequence[dict[str, Any]], dt: float) -> float:
    """Mean |d(wz)/dt| over consecutive driving ticks; 0.0 when fewer than three driving ticks exist."""
    if len(rows) < 3:
        return 0.0
    yaw = np.unwrap(np.asarray([float(r["yaw"]) for r in rows]))
    speed = np.asarray([math.hypot(float(r["vx"]), float(r["vy"])) for r in rows])
    wz = np.diff(yaw) / dt
    accel = np.abs(np.diff(wz)) / dt
    driving = (speed[1:-1] > DRIVE_SPEED_M_S) & (speed[:-2] > DRIVE_SPEED_M_S)
    return float(accel[driving].mean()) if driving.any() else 0.0


def stops_per_route(rows: Sequence[dict[str, Any]], dt: float, min_stop_s: float = 0.3) -> int:
    """Count commanded-zero runs of at least ``min_stop_s`` (a dwell is a stop the viewer can see)."""
    count, run = 0, 0
    need = max(1, round(min_stop_s / dt))
    for row in rows:
        zero = (abs(float(row["vx"])) < ZERO_EPS and abs(float(row["vy"])) < ZERO_EPS
                and abs(float(row["wz"])) < ZERO_EPS)
        if zero:
            run += 1
            continue
        if run >= need:
            count += 1
        run = 0
    if run >= need:
        count += 1
    return count


def min_clearance_m(trace: Sequence[Sequence[float]], grid: GridMap, footprint_radius_m: float) -> float:
    """Smallest (clearance field - footprint radius) over the frames; inf when the trace is empty."""
    if not len(trace):
        return math.inf
    clr = clearance_map(grid.occupied, grid.resolution_m)
    best = math.inf
    for x, y, _ in trace:
        iy, ix = grid.cell_of(float(x), float(y))
        if grid.inside(iy, ix):
            best = min(best, float(clr[iy, ix]) - footprint_radius_m)
    return best


def tour_summary(result, grid: GridMap, footprint_radius_m: float, dt: float) -> dict[str, Any]:
    """The item-1 row for one simulator run."""
    rows = list(result.rows)
    yaw_travel = 0.0
    if len(rows) > 1:
        yaw = np.asarray([float(r["yaw"]) for r in rows])
        yaw_travel = float(np.abs(np.diff(np.unwrap(yaw))).sum())
    return {
        "goals": len(result.goals),
        "reached": int(sum(1 for r in result.reached if r)),
        "completed": bool(result.goals) and all(result.reached),
        "fallen": bool(result.fallen),
        "time_s": round(float(result.duration_s), 2),
        "path_length_m": round(float(result.path_length_m), 3),
        "net_displacement_m": round(float(result.net_displacement_m), 3),
        "heading_rate_jitter_rad_s2": round(heading_rate_jitter(rows, dt), 4),
        "stops": stops_per_route(rows, dt),
        "min_clearance_m": round(min_clearance_m(result.trace, grid, footprint_radius_m), 3),
        "yaw_travel_rad": round(yaw_travel, 3),
        "notes": list(result.notes),
    }
