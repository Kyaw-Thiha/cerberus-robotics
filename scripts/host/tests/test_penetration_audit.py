"""Tests for the footprint penetration audit (synthetic tour record, no Isaac)."""

from __future__ import annotations

import numpy as np

from planning.footprint import Footprint
from scripts.host.penetration_audit import audit, render_markdown, yaw_from_quat_xyzw


def _tour(poses, times, grid, origin=(0.0, 0.0), res=0.1, goals=None):
    n = len(poses)
    return {
        "grid": np.asarray(grid, dtype=np.int8),
        "grid_origin_xy": np.asarray(origin, dtype=np.float64),
        "grid_resolution_m": np.asarray([res], dtype=np.float64),
        "t": np.asarray(times, dtype=np.float64),
        "pose_xyzw": np.asarray(poses, dtype=np.float64),
        "goal_index": np.asarray(goals if goals is not None else [0] * n, dtype=np.int64),
    }


def _grid(ny=40, nx=40, wall_row=20):
    grid = np.zeros((ny, nx), dtype=np.int8)
    grid[wall_row, :] = 1
    return grid


FOOT = Footprint.from_points(np.array([[-0.35, -0.16], [0.35, -0.16], [0.35, 0.16], [-0.35, 0.16]]))


def test_yaw_from_identity_and_quarter_turn():
    assert yaw_from_quat_xyzw([0, 0, 0, 1]) == 0.0
    s = np.sqrt(0.5)
    assert abs(yaw_from_quat_xyzw([0, 0, s, s]) - np.pi / 2) < 1e-9


def test_clear_tour_reports_nothing():
    poses = [[0.05 * i, 0.55, 0.4, 0, 0, 0, 1] for i in range(10)]
    report = audit(_tour(poses, [0.02 * i for i in range(10)], _grid()), FOOT)
    assert report["penetrating_steps"] == 0
    assert "No control step" in render_markdown(report, "t.npz")


def test_wall_crossing_is_one_segment_with_depth():
    # y goes 0.55 -> 2.6: the 0.35 m half-length crosses the wall band at y in [2.0, 2.1]
    ys = np.linspace(0.55, 2.6, 60)
    poses = [[0.55, float(y), 0.4, 0, 0, 0, 1] for y in ys]
    report = audit(_tour(poses, [0.02 * i for i in range(len(ys))], _grid()), FOOT)
    assert report["penetrating_steps"] > 0
    assert len(report["segments"]) == 1
    seg = report["segments"][0]
    assert seg["max_depth_m"] > 0.0
    assert 1.7 <= seg["at_xy"][1] <= 2.2


def test_goal_index_is_reported():
    ys = np.linspace(0.55, 2.6, 60)
    poses = [[0.55, float(y), 0.4, 0, 0, 0, 1] for y in ys]
    report = audit(_tour(poses, [0.02 * i for i in range(len(ys))], _grid(), goals=[3] * len(ys)), FOOT)
    assert report["segments"][0]["goal_index"] == 3
