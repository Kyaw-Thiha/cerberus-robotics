"""collision_stop_test: approach selection and the penetration/stop verdict, on a synthetic grid."""

from __future__ import annotations

import numpy as np
import pytest

import collision_stop_test as cst


class FakeGrid:
    resolution_m = 0.05
    floor_z = 0.0
    origin_xy = (0.0, 0.0)

    def __init__(self):
        self.grid = np.zeros((60, 60), dtype=np.int8)
        self.grid[:, 40] = cst.BLOCKED          # a thin wall, 1 cell thick
        self.grid[10:14, 10:14] = cst.BLOCKED   # a 4x4 furniture blob
        self.inflated = np.zeros_like(self.grid)

    def is_free(self, ix, iy):
        return self.grid[iy, ix] == cst.FREE and not self.inflated[iy, ix]

    def centre_of(self, ix, iy):
        return (self.origin_xy[0] + (ix + 0.5) * self.resolution_m,
                self.origin_xy[1] + (iy + 0.5) * self.resolution_m)


def test_finds_a_thin_wall_approach_with_a_clear_ray():
    grid = FakeGrid()
    approach = cst.find_approach(grid, np.random.default_rng(0), kind="wall", min_gap=1.0, max_gap=2.2)
    assert approach is not None
    assert approach["thickness_cells"] <= 2
    assert 1.0 <= approach["gap_m"] <= 2.4


def test_finds_a_furniture_approach_labelled_by_thickness():
    grid = FakeGrid()
    approach = cst.find_approach(grid, np.random.default_rng(1), kind="furniture", min_gap=0.5, max_gap=2.2)
    assert approach is not None
    assert approach["thickness_cells"] >= 4


def test_straight_approach_that_halts_at_the_surface_is_blocked():
    grid = FakeGrid()
    rect = (2.0, 0.0, 2.05, 3.0)  # wall face at x=2.0
    paths = [[x, 1.0] for x in np.linspace(0.5, 1.85, 20)]
    out = cst.classify(paths, rect, grid, start_xy=(0.5, 1.0), yaw=0.0, gap_m=1.5)
    assert out["verdict"] == "blocked"
    assert out["min_distance_m"] >= 0.0


def test_crossing_the_target_plane_is_through():
    grid = FakeGrid()
    rect = (2.0, 0.0, 2.05, 3.0)
    paths = [[x, 1.0] for x in np.linspace(1.0, 2.5, 30)]  # crosses x=2.0
    out = cst.classify(paths, rect, grid, start_xy=(1.0, 1.0), yaw=0.0, gap_m=1.0)
    assert out["verdict"] == "through"
    assert out["crossed_target_plane"] is True


def test_walking_under_a_blocked_table_cell_is_not_a_penetration():
    grid = FakeGrid()
    rect = (2.0, 1.0, 2.05, 2.0)
    # path stops 0.3 m in front of the target but passes over a blocked cell elsewhere (e.g. under a table)
    paths = [[1.0, 1.0], [1.2, 1.0], [1.5, 1.0], [1.7, 1.5]]
    out = cst.classify(paths, rect, grid, start_xy=(1.0, 1.0), yaw=0.0, gap_m=1.0)
    assert out["verdict"] == "blocked"


def test_stopping_far_from_the_obstacle_proves_nothing():
    grid = FakeGrid()
    rect = (2.0, 0.0, 2.05, 3.0)
    paths = [[x, 1.0] for x in np.linspace(0.1, 0.5, 10)]
    out = cst.classify(paths, rect, grid, start_xy=(0.1, 1.0), yaw=0.0, gap_m=1.9)
    assert out["verdict"] == "stopped_short"


def test_distance_to_rect_is_zero_inside_and_positive_outside():
    rect = (1.0, 2.0, 1.5, 2.5)
    assert cst.distance_to_rect(1.2, 2.2, rect) == 0.0
    assert cst.distance_to_rect(0.0, 2.0, rect) == pytest.approx(1.0)
    assert cst.distance_to_rect(1.2, 3.0, rect) == pytest.approx(0.5)
