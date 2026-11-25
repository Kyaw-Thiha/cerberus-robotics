"""Tests for the oriented footprint and the grid distance fields (no Isaac, no pxr)."""

from __future__ import annotations

import numpy as np
import pytest

from planning.footprint import (
    Footprint,
    blocked_distance_transform,
    clearance_field,
    convex_hull,
)


def make_grid(*, res=0.1, nx=40, ny=40, walls=((10, 10, 999, 10),)):
    """Free grid with horizontal wall segments given as (ix0, iy0, ix1, iy1) inclusive cell runs."""
    grid = np.zeros((ny, nx), dtype=np.int8)
    for ix0, iy0, ix1, iy1 in walls:
        if iy0 == iy1:
            grid[iy0, ix0:min(ix1, nx - 1) + 1] = 1
        else:
            grid[iy0:min(iy1, ny - 1) + 1, ix0] = 1
    return grid


def test_hull_of_a_rectangle_is_four_corners():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5], [0.2, 0.2]])
    hull = convex_hull(pts)
    assert len(hull) == 4
    assert hull[:, 0].min() == 0 and hull[:, 0].max() == 1


def test_hull_rejects_degenerate_input():
    with pytest.raises(ValueError):
        convex_hull(np.array([[0, 0], [1, 1], [2, 2]]))


def test_radius_is_max_vertex_norm_plus_margin():
    fp = Footprint.from_points(np.array([[-0.35, -0.155], [0.35, -0.155], [0.35, 0.155], [-0.35, 0.155]]),
                               margin_m=0.10)
    expected = float(np.hypot(0.35, 0.155)) + 0.10
    assert fp.radius_m == pytest.approx(expected)


def test_overlap_is_zero_when_the_pose_is_clear_of_the_wall():
    grid = make_grid()
    fp = Footprint.from_points(np.array([[-0.35, -0.16], [0.35, -0.16], [0.35, 0.16], [-0.35, 0.16]]))
    # cell (5,5) centre is (0.55, 0.55); the wall is at iy=10 (y in [1.0,1.1])
    overlap = fp.overlap(grid, (0.0, 0.0), 0.1, 0.55, 0.55, 0.0)
    assert overlap.covered_cells > 0
    assert overlap.blocked_cells == 0
    assert not overlap.penetrates


def test_overlap_detects_a_body_pushed_into_the_wall():
    grid = make_grid()
    fp = Footprint.from_points(np.array([[-0.35, -0.16], [0.35, -0.16], [0.35, 0.16], [-0.35, 0.16]]))
    # centre at (1.05, 1.02): the 0.16 m half-width reaches across the wall band at y >= 1.0
    overlap = fp.overlap(grid, (0.0, 0.0), 0.1, 1.05, 1.02, 0.0)
    assert overlap.blocked_cells > 0
    assert overlap.penetrates


def test_overlap_respects_yaw():
    long = np.array([[-0.35, -0.16], [0.35, -0.16], [0.35, 0.16], [-0.35, 0.16]])
    fp = Footprint.from_points(long)
    # vertical wall at ix=20 (x in [2.0, 2.1]); at x=1.78 the long axis reaches it only when facing along x
    vertical = make_grid(walls=((20, 0, 20, 39),))
    along = fp.overlap(vertical, (0.0, 0.0), 0.1, 1.78, 0.55, 0.0)
    across = fp.overlap(vertical, (0.0, 0.0), 0.1, 1.78, 0.55, np.pi / 2)
    assert along.blocked_cells > 0
    assert across.blocked_cells == 0


def test_blocked_distance_is_depth_into_the_obstacle():
    grid = make_grid()
    depth = blocked_distance_transform(grid, 0.1)
    assert depth[10, 12] == pytest.approx(0.1, abs=1e-6)   # one cell thick: its own centre is 0.1 from free
    assert depth[9, 12] == 0.0                             # free cell
    assert depth[5, 12] == 0.0


def test_clearance_field_is_distance_to_the_nearest_obstacle():
    grid = make_grid()
    clear = clearance_field(grid, 0.1)
    assert clear[10, 12] == 0.0
    assert clear[9, 12] == pytest.approx(0.1, abs=1e-6)
