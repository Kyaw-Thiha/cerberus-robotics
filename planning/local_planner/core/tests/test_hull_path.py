"""Tests for the footprint-aware path repair (session 12 track A).

The hull used here is the measured one from the scene (0.60 m long, 0.32 m wide, long axis forward), so a path
that runs parallel to a wall is 0.16 m from it at the closest and a 0.25 m planning circle says it is free.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from planning.local_planner.core.hull_path import (HullPathConfig, check_path, headings, repair_path)
from planning.footprint import Footprint
from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid, UNKNOWN

RES = 0.05
HULL_POINTS = np.array([[-0.30, -0.16], [0.30, -0.16], [0.30, 0.16], [-0.30, 0.16]])


def make_grid(ny: int = 120, nx: int = 120, origin=(0.0, 0.0)) -> OccupancyGrid:
    return OccupancyGrid(grid=np.full((ny, nx), FREE, dtype=np.int8), origin_xy=origin,
                         resolution_m=RES, floor_z=0.0, config=OccupancyConfig())


def wall(grid: OccupancyGrid, ix0: int, ix1: int, iy0: int = 0, iy1: int | None = None) -> None:
    iy1 = grid.grid.shape[0] - 1 if iy1 is None else iy1
    grid.grid[iy0:iy1 + 1, ix0:ix1 + 1] = BLOCKED


def footprint(margin_m: float = 0.0) -> Footprint:
    return Footprint.from_points(HULL_POINTS, margin_m=margin_m)


def straight(x: float, y0: float = 0.6, y1: float = 4.8, n: int = 12) -> list[tuple[float, float]]:
    return [(x, y0 + (y1 - y0) * k / (n - 1)) for k in range(n)]


def along_wall(x: float = 2.95) -> list[tuple[float, float]]:
    """Up alongside the wall, then away from it.

    The first vertex stands 0.20 m clear (the robot is standing there and cannot be pushed further than its start
    anchor); the middle hugs the wall; the last stands in the open, because the goal is a room stop.
    """
    return [(x - 0.20, 0.6), (x, 2.0), (x, 3.6), (x - 0.5, 4.2), (x - 1.0, 4.6)]


def test_clear_path_reports_ok() -> None:
    grid = make_grid()
    wall(grid, 60, 62)  # wall face at x = 3.00
    path = straight(2.0)
    report = check_path(grid, footprint(), path)
    assert report.ok
    assert report.blocked_before == 0
    assert report.worst_margin_before_m > 0.4


def test_path_along_wall_is_detected() -> None:
    """The session-11 failure in miniature: 0.05 m from a wall, hull half-width 0.16 m."""
    grid = make_grid()
    wall(grid, 60, 62)
    report = check_path(grid, footprint(), straight(2.95))
    assert not report.ok
    assert report.blocked_before > 0
    assert report.worst_margin_before_m == 0.0


def test_repair_pushes_path_off_the_wall() -> None:
    grid = make_grid()
    wall(grid, 60, 62)
    repaired, report = repair_path(grid, footprint(), along_wall())
    assert report.ok, report.to_dict()
    assert report.blocked_after == 0
    # every repaired vertex alongside the wall stands clear of it by at least the hull half-width
    for x, y in repaired:
        if y <= 3.8:
            assert x <= 3.00 - 0.16 + 1e-6, (x, y, report.to_dict())


def test_repair_keeps_endpoints_and_geometry() -> None:
    grid = make_grid()
    wall(grid, 60, 62)
    path = [(2.75, 0.6), (2.95, 2.5), (2.95, 4.0), (2.2, 4.6)]
    repaired, report = repair_path(grid, footprint(), path)
    assert report.ok
    # the first vertex may be nudged (the controller projects the robot onto the path) but not far ...
    assert math.dist(repaired[0], path[0]) <= 0.21
    # ... and the goal vertex stays inside the stop tolerance (0.30 m)
    assert math.dist(repaired[-1], path[-1]) <= 0.30 + 1e-9
    ys = [p[1] for p in repaired]
    assert ys == sorted(ys), "the repair must not reorder the path"


def test_margin_is_enforced_by_dilation() -> None:
    """A path 0.10 m from the wall is free for the hull but violates the 0.15 m margin."""
    grid = make_grid()
    wall(grid, 60, 62)  # face at 3.00
    cfg = HullPathConfig(margin_m=0.15)
    path = along_wall(3.00 - 0.16 - 0.10)
    assert check_path(grid, footprint(), path).ok, "hull alone clears at 0.16 m"
    report = check_path(grid, footprint(), path, cfg)
    assert not report.ok, "with a 0.15 m margin the same path must be refused"
    repaired, report = repair_path(grid, footprint(), path, cfg)
    assert report.ok, report.to_dict()
    for x, y in repaired:
        if y <= 3.8:
            assert x <= 3.00 - 0.16 - 0.15 + RES + 1e-6, (x, y)


def test_unrepairable_corridor_reports_failure() -> None:
    """Walls 0.30 m apart: no heading fits a 0.32 m-wide hull, so the repair must give up honestly."""
    grid = make_grid()
    wall(grid, 40, 42)   # left wall face at x = 2.10
    wall(grid, 47, 49)   # right wall face at x = 2.35 -> 0.25 m apart, narrower than the hull
    narrow = HullPathConfig(max_iter=25, margin_m=0.0)
    _repaired, report = repair_path(grid, footprint(), straight(2.22), narrow)
    assert not report.ok
    assert report.blocked_after > 0
    assert report.blocked_indices


def test_doorway_is_passed_with_the_hull_inside_the_gap() -> None:
    """Through a 0.80 m gap the whole hull, not just the base point, must stay between the jambs."""
    grid = make_grid(ny=120, nx=140)
    wall(grid, 66, 70, 0, 40)     # left jamb, gap between iy 41..56
    wall(grid, 66, 70, 57, 119)   # right jamb
    assert grid.grid[48, 68] == FREE
    # through the gap, which is 0.80 m wide (cells iy 41..56); a hull 0.32 m wide fits with 0.24 m each side
    path = [(2.60, 2.30), (3.20, 2.30), (3.90, 2.30), (4.30, 2.30)]
    repaired, report = repair_path(grid, footprint(), path, HullPathConfig(margin_m=0.04))
    assert report.ok, report.to_dict()
    gap_y0, gap_y1 = 41 * RES, 57 * RES           # 2.05 .. 2.85
    through = [p for p in repaired if 3.30 <= p[0] <= 3.55]
    assert through
    half_width = 0.16 + HullPathConfig().margin_m + RES  # hull half-width + margin + one cell of dilation
    for _x, y in through:
        assert gap_y0 + half_width - 1e-6 <= y <= gap_y1 - half_width + 1e-6, (y, gap_y0, gap_y1)


def test_headings_follow_the_tangent() -> None:
    pts = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
    yaw = headings(pts)
    assert yaw[1] == pytest.approx(math.pi / 2, abs=1e-6)


def test_unknown_cells_are_not_obstacles() -> None:
    """Only BLOCKED (1) is geometry; UNKNOWN (-1) must not be pushed against."""
    grid = make_grid()
    grid.grid[0:20, 0:20] = UNKNOWN
    path = straight(1.2, 1.0, 1.2, n=3)
    assert check_path(grid, footprint(), path).ok
