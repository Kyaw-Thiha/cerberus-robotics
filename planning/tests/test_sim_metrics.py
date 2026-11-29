"""The item-1 metrics are plain functions; each has a hand-checkable case so the table's numbers have a definition."""

import math

import numpy as np

from planning.eval.sim_metrics import (
    heading_rate_jitter,
    min_clearance_m,
    stops_per_route,
)
from planning.interfaces.types import GridMap


def _rows(yaws, speeds, dt=0.02):
    rows = []
    x = y = 0.0
    for i, (yaw, v) in enumerate(zip(yaws, speeds)):
        rows.append({"x": x, "y": y, "yaw": yaw, "vx": v, "vy": 0.0, "wz": 0.0})
        x += v * dt
    return rows


def test_jitter_is_zero_for_constant_yaw_rate_and_positive_when_it_alternates():
    dt = 0.02
    steady = [0.2 * i * dt for i in range(40)]
    assert heading_rate_jitter(_rows(steady, [0.6] * 40, dt), dt) < 1e-9
    # a yaw rate that flips sign every tick: |d(wz)/dt| = 2*wz/dt
    wz = 0.5
    alternating = [0.0]
    for i in range(1, 40):
        alternating.append(alternating[-1] + (wz if i % 2 else -wz) * dt)
    jitter = heading_rate_jitter(_rows(alternating, [0.6] * 40, dt), dt)
    assert abs(jitter - 2 * wz / dt) < 1e-6


def test_stops_count_zero_runs_of_at_least_the_minimum():
    dt = 0.02
    rows = ([{"vx": 0.0, "vy": 0.0, "wz": 0.0, "yaw": 0.0}] * 20          # 0.4 s: a stop
            + [{"vx": 0.6, "vy": 0.0, "wz": 0.0, "yaw": 0.0}] * 10
            + [{"vx": 0.0, "vy": 0.0, "wz": 0.0, "yaw": 0.0}] * 3           # 0.06 s: not a stop
            + [{"vx": 0.0, "vy": 0.0, "wz": 0.0, "yaw": 0.0}] * 40)         # 0.8 s: a stop
    assert stops_per_route(rows, dt) == 2


def test_min_clearance_is_measured_from_the_cell_under_the_centre():
    occupied = np.zeros((41, 41), dtype=bool)
    occupied[:, 20] = True  # a wall at x = 2.0 m on a 0.1 m grid
    grid = GridMap(occupied, (0.0, 0.0), 0.1)
    far = min_clearance_m([(0.5, 1.0, 0.0)], grid, 0.3)
    near = min_clearance_m([(1.8, 1.0, 0.0)], grid, 0.3)
    assert far > near
    # inside the wall cell the field is 0, so the footprint radius shows as -radius
    assert math.isclose(min_clearance_m([(2.0, 1.0, 0.0)], grid, 0.3), -0.3, abs_tol=1e-9)
