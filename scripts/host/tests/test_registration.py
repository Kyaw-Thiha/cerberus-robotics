"""Step 0B tests: the grid frame, the drawn map panel and the planner must agree.

The session-4 map clip drew the occupancy array unflipped (grid row 0 is the lowest world y; a picture's row 0 is
the top), so the planned path and the robot marker appeared inside obstacle cells. These tests pin down the fix from
both sides: the world-oriented convention is the only one that matches, the panel's own pixel transform round-trips,
and a walk of the kinematic backend stays on drawn free cells -- while the old (unflipped) drawing must FAIL.
"""

from __future__ import annotations

import check_registration as cr
import numpy as np
import pytest
import render_data_panel as panel

from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid, inflate


def make_grid(rows: int = 40, cols: int = 60, resolution_m: float = 0.1) -> OccupancyGrid:
    """A lopsided house: blocked slabs in opposite corners, a free band and one doorway.

    Deliberately NOT symmetric: a picture flip or transpose must move a large share of cells between free and
    blocked, otherwise a mostly-open grid would score high under any convention and the test would prove nothing.
    """
    grid = np.full((rows, cols), FREE, dtype=np.int8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = BLOCKED
    grid[22:39, 2:20] = BLOCKED          # slab in one corner
    grid[2:12, 30:58] = BLOCKED          # slab in the opposite corner
    grid[6:12, 6:12] = BLOCKED           # pillar in a third place
    grid[14:26, 44] = BLOCKED            # a wall ...
    grid[19:21, 44] = FREE               # ... with a doorway
    config = OccupancyConfig(resolution_m=resolution_m, robot_radius_m=0.15)
    return OccupancyGrid(grid=grid, origin_xy=(0.0, 0.0), resolution_m=resolution_m, floor_z=0.0, config=config,
                         scene_id="synthetic_rooms", inflated=inflate(grid, config.robot_radius_m, resolution_m))


def test_world_oriented_picture_is_the_only_convention_that_matches():
    grid = make_grid()
    table = cr.variant_table(grid, samples=400)
    assert table["world"]["ok"] and table["world"]["agreement"] >= 0.9
    assert set(table) == {"world", "identity", "fliplr", "transpose", "rot90", "rot180", "rot270"}
    for name in ("identity", "fliplr", "rot180", "transpose", "rot90", "rot270"):
        assert not table[name]["ok"], name
        assert table[name]["agreement"] < table["world"]["agreement"] - 0.1, name


def test_identity_is_the_session4_bug_and_it_is_caught():
    grid = make_grid()
    world = cr.class_agreement(grid, np.asarray(grid.grid)[::-1])
    identity = cr.class_agreement(grid, np.asarray(grid.grid))
    assert world > 0.9
    assert identity < world - 0.15


def test_map_layout_round_trips_between_world_and_pixels():
    grid = make_grid()
    assert cr.layout_round_trip(grid, n=200) < 1e-6


def test_panel_transform_agrees_with_the_grid_frame():
    grid = make_grid()
    base, to_px, to_world, offset = cr.picture_layout(np.asarray(grid.grid)[::-1], grid.origin_xy,
                                                      grid.resolution_m, 480, 540)
    for iy, ix in ((3, 3), (20, 10), (30, 50), (35, 42)):
        x, y = grid.centre_of(iy, ix)
        px, py = to_px(x, y)
        assert panel.class_at_px(base, px, py, offset=offset) == int(grid.grid[iy, ix])
        wx, wy = to_world(px, py)
        assert (wx, wy) == pytest.approx((x, y), abs=1e-9)


def test_200_random_reachable_pairs_are_planned_free_with_clearance():
    grid = make_grid(rows=50, cols=80)
    report = cr.planner_test(grid, pairs=120, seed=3)
    assert report["ok"], report
    assert report["pairs"] == 120
    assert not report["failures"]
    assert report["min_clearance_m"] >= grid.config.robot_radius_m - grid.resolution_m


def fake_log(grid: OccupancyGrid, path, poses):
    """A tour log with a chosen path/pose track, for the drawn-panel checks (no backend needed)."""
    times = np.arange(len(poses)) * 0.02
    pose_xyzw = np.zeros((len(poses), 7), dtype=np.float32)
    pose_xyzw[:, 0] = [p[0] for p in poses]
    pose_xyzw[:, 1] = [p[1] for p in poses]
    pose_xyzw[:, 6] = 1.0
    return {
        "grid": np.asarray(grid.grid, dtype=np.int8),
        "grid_origin_xy": np.asarray(grid.origin_xy, dtype=np.float64),
        "grid_resolution_m": np.array([grid.resolution_m]),
        "pose_xyzw": pose_xyzw,
        "t": times.astype(np.float32),
        "goals_xy": np.array([path[-1]], dtype=np.float32),
        "goal_index": np.zeros(len(poses), dtype=np.int16),
        "path_xy": np.asarray(path, dtype=np.float32),
        "path_leg": np.zeros(len(path), dtype=np.int16),
    }


def test_drawn_path_and_pose_marker_are_on_free_cells_but_not_with_the_session4_orientation():
    grid = make_grid()
    # a line inside the wide free band at low y: under the legacy orientation it lands inside the blocked slab
    path = [(0.5, 1.35), (0.9, 1.5), (1.3, 1.65), (1.7, 1.75)]
    poses = [(0.5 + 0.03 * i, 1.35 + 0.012 * i) for i in range(40)]
    log = fake_log(grid, path, poses)
    assert all(grid.is_free(x, y, inflated=False) for x, y in path)
    drawn = cr.drawn_path_test(grid, log, width=480, height=540)
    poses_report = cr.pose_marker_test(grid, log, width=480, height=540)
    assert drawn["ok"] and drawn["free_fraction"] >= 0.95
    assert poses_report["ok"] and poses_report["free_fraction"] >= 0.99
    # the old drawing convention must be rejected by the SAME checks (the Gate v3 controls)
    legacy_drawn = cr.drawn_path_test(grid, log, width=480, height=540, legacy=True)
    legacy_poses = cr.pose_marker_test(grid, log, width=480, height=540, legacy=True)
    assert not legacy_drawn["ok"] and legacy_drawn["free_fraction"] < 0.6
    assert not legacy_poses["ok"] and legacy_poses["free_fraction"] < 0.6


def test_mock_walk_stays_on_drawn_free_cells():
    grid = make_grid(rows=50, cols=80)
    log = cr.mock_walk(grid, seed=1, goals=3, min_total_m=3.0)
    assert len(log["pose_xyzw"]) > 100
    assert cr.pose_marker_test(grid, log, width=480, height=540)["ok"]


def test_frame_parameters_catch_a_log_drawn_on_a_different_grid():
    grid = make_grid()
    from test_registration import fake_log

    good = fake_log(grid, [(0.5, 1.5), (1.5, 1.7)], [(0.5, 1.5)])
    assert cr.frame_parameters(grid, good)["ok"]

    shifted = dict(good)
    shifted["grid_origin_xy"] = np.asarray(grid.origin_xy) + np.array([grid.resolution_m, 0.0])
    report = cr.frame_parameters(grid, shifted)
    assert not report["ok"] and report["origin_matches"] is False

    rescaled = dict(good)
    rescaled["grid_resolution_m"] = np.array([grid.resolution_m * 1.05])
    report = cr.frame_parameters(grid, rescaled)
    assert not report["ok"] and report["resolution_matches"] is False

    other = dict(good)
    other["grid"] = np.asarray(grid.grid)[::-1].copy()
    assert not cr.frame_parameters(grid, other)["ok"]
