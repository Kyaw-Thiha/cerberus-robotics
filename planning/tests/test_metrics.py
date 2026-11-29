"""Shared grid metrics: aisles, areas, footprint feasibility, and the tolerance-aware grid comparison."""

from __future__ import annotations

import numpy as np

from planning.metrics import (
    connected_areas,
    footprint_feasible,
    grid_agreement,
    grid_metrics,
    pick_spawns,
    sightline,
)
from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid


def _grid(arr: np.ndarray, resolution: float = 0.1, origin=(0.0, 0.0)) -> OccupancyGrid:
    return OccupancyGrid(grid=arr.astype(np.int8), origin_xy=origin, resolution_m=resolution, floor_z=0.0,
                         config=OccupancyConfig(resolution_m=resolution))


def test_connected_areas_are_sorted_and_in_square_metres():
    a = np.full((20, 20), BLOCKED, dtype=np.int8)
    a[1:6, 1:6] = FREE
    a[10:18, 10:18] = FREE
    assert connected_areas(a == FREE, 0.5) == [64 * 0.25, 25 * 0.25]


def test_metrics_report_both_extents_in_x_y_order():
    a = np.full((40, 100), BLOCKED, dtype=np.int8)  # 100 columns -> x is the long one
    a[5:35, 5:95] = FREE
    m = grid_metrics(_grid(a), 0.1)
    assert m["shape"] == [40, 100]
    assert m["extent_xy_m"] == [10.0, 4.0]
    assert m["free_area_m2"] > 25.0
    assert m["n_components"] >= 1
    assert m["largest_area_m2"] >= m["free_area_m2"] - 1e-6


def test_sightline_finds_the_long_axis():
    a = np.full((40, 120), BLOCKED, dtype=np.int8)
    a[10:30, 2:118] = FREE
    length, deg = sightline(a == FREE, 0.1, directions=8)
    assert length > 11.0
    assert deg == 0


def test_pick_spawns_respects_separation_and_origin():
    a = np.full((60, 60), BLOCKED, dtype=np.int8)
    a[5:55, 5:55] = FREE
    spawns = pick_spawns(_grid(a, origin=(1.0, 2.0)), 0.1, count=3, separation_m=2.0)
    assert len(spawns) == 3
    for i, first in enumerate(spawns):
        assert first["x"] > 1.0 and first["y"] > 2.0
        for second in spawns[i + 1:]:
            assert np.hypot(first["x"] - second["x"], first["y"] - second["y"]) >= 2.0


def test_footprint_feasible_area_shrinks_with_radius():
    a = np.full((60, 60), FREE, dtype=np.int8)
    a[0, :] = BLOCKED
    a[:, 0] = BLOCKED
    small = footprint_feasible(_grid(a), 0.1, 0.2)
    large = footprint_feasible(_grid(a), 0.1, 0.8)
    assert large["feasible_area_m2"] < small["feasible_area_m2"]
    assert 0.0 < large["feasible_share"] <= 1.0


def test_grid_agreement_reports_a_lost_wall_as_low_recall():
    reference = np.full((30, 30), FREE, dtype=np.int8)
    reference[:, 10] = BLOCKED  # a wall
    filtered = np.full((30, 30), FREE, dtype=np.int8)  # the wall was dropped
    agree = grid_agreement(_grid(reference), _grid(filtered), tolerance_cells=1)
    assert agree["blocked_recall"] == 0.0
    assert agree["blocked_recall_tol"] == 0.0
    assert agree["missed_blocked_cells"] == 30


def test_grid_agreement_tolerates_a_one_cell_phase_shift():
    """A surface exactly on a cell boundary can land either side; that is not a lost surface."""
    reference = np.full((30, 30), FREE, dtype=np.int8)
    reference[:, 10] = BLOCKED
    shifted = np.full((30, 30), FREE, dtype=np.int8)
    shifted[:, 11] = BLOCKED  # same wall, one cell over
    agree = grid_agreement(_grid(reference), _grid(shifted), tolerance_cells=1)
    assert agree["blocked_recall"] == 0.0      # exact comparison says "lost"
    assert agree["blocked_recall_tol"] == 1.0  # the tolerance says "there is still a wall"
    assert agree["missed_blocked_cells_tol"] == 0


def test_grid_agreement_detects_a_dropped_ceiling_region_only_where_it_blocked():
    reference = np.full((30, 30), FREE, dtype=np.int8)
    reference[5:25, 5:25] = BLOCKED
    filtered = np.full((30, 30), FREE, dtype=np.int8)
    filtered[5:25, 5:25] = BLOCKED
    filtered[15, 15] = FREE  # one cell lost, inside a large region
    agree = grid_agreement(_grid(reference), _grid(filtered), tolerance_cells=0)
    assert agree["missed_blocked_cells"] == 1
    assert agree["blocked_recall"] < 1.0


def test_grid_agreement_refuses_different_frames():
    a = np.zeros((10, 10), dtype=np.int8)
    b = np.zeros((10, 11), dtype=np.int8)
    try:
        grid_agreement(_grid(a), _grid(b))
    except ValueError as exc:
        assert "different frames" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("a shape mismatch must not be compared silently")
