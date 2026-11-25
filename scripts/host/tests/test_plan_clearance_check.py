"""Route-clearance checker on a synthetic corridor with one doorway."""

from __future__ import annotations

import numpy as np

from planning.footprint import Footprint
from planning.occupancy import OccupancyConfig, OccupancyGrid
from scripts.host.plan_clearance_check import check_route, doorway_throats


def corridor(door_width_m: float, res: float = 0.05, length_m: float = 8.0, room_m: float = 4.0):
    nx = round(length_m / res)
    ny = round(room_m / res)
    grid = np.zeros((ny, nx), dtype=np.int8)
    # horizontal walls at x = 4 m with a gap (the doorway) centred in y
    wall_x = round(4.0 / res)
    gap = max(1, round(door_width_m / res))
    cy = ny // 2
    lo, hi = cy - gap // 2, cy - gap // 2 + gap
    grid[:, wall_x] = 1
    grid[lo:hi, wall_x] = 0
    return OccupancyGrid(grid=grid, origin_xy=(0.0, 0.0), resolution_m=res, floor_z=0.0,
                         config=OccupancyConfig(robot_radius_m=0.25))


def body_fp() -> Footprint:
    return Footprint.from_points(np.array([[-0.35, -0.155], [0.35, -0.155], [0.35, 0.155], [-0.35, 0.155]]),
                                margin_m=0.10)


def test_a_wide_doorway_passes_with_the_real_footprint():
    grid = corridor(door_width_m=1.4)
    report = check_route(grid, body_fp(), [(6.0, 2.0)], (1.0, 2.0))
    assert report["all_legs_plan"]
    assert report["all_paths_keep_radius"]
    assert report["footprint_radius_m"] > 0.45


def test_a_narrow_doorway_is_reported_and_not_hidden():
    grid = corridor(door_width_m=0.7)
    report = check_route(grid, body_fp(), [(6.0, 2.0)], (1.0, 2.0))
    assert report["doorway_throats_below_radius"] > 0
    assert not report["all_legs_plan"]
    assert report["legs"][0]["reason"] in {"unreachable", "start_blocked", "goal_blocked"}


def test_throat_widths_are_two_clearances():
    clear = np.zeros((10, 10))
    clear[5, 5] = 0.2
    throats = doorway_throats(clear, 0.45, (0.0, 0.0), 0.1)
    assert len(throats) == 1
    assert throats[0]["width_m"] == 0.4
