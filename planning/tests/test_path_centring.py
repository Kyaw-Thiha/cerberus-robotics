"""Doorway centring: a path that skims a jamb must move to the middle of the door, and an open path must not move.

Session 9 hypothesis (vii): JEPLO's learned obstacle avoidance reacts in narrow openings where both jambs are close
in the 25x60 depth image. Centring the passage vertices is the planner-side answer; this test pins the behaviour on
a synthetic corridor so it cannot silently become a no-op or a path-mangler.
"""

from __future__ import annotations

import numpy as np

from planning.local_planner.core.path_centring import centre_on_passages, path_clearance
from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid, inflate

RES = 0.1


def make_grid(mask: np.ndarray, *, radius_m: float = 0.15) -> OccupancyGrid:
    grid = np.where(mask, FREE, BLOCKED).astype(np.int8)
    return OccupancyGrid(grid=grid, origin_xy=(0.0, 0.0), resolution_m=RES, floor_z=0.0,
                         config=OccupancyConfig(resolution_m=RES), scene_id="corridor",
                         inflated=inflate(grid, radius_m, RES))


def corridor_with_a_door() -> OccupancyGrid:
    """100 x 60 cells (10 x 6 m): a wall at x = 5.0 m with a 0.6 m door centred on y = 3.0 m."""
    mask = np.ones((60, 100), dtype=bool)
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = False
    mask[:, 50] = False
    mask[27:33, 50] = True          # rows 27..32 -> y 2.7..3.2 m; centre 2.95 m
    return make_grid(mask)


def cell_centre(iy: int, ix: int) -> tuple[float, float]:
    return ((ix + 0.5) * RES, (iy + 0.5) * RES)


def test_a_jamb_hugging_path_moves_to_the_middle_of_the_door():
    grid = corridor_with_a_door()
    # a straight path through the door, 0.2 m south of its centre line (y = 2.95 m)
    hugging = [(4.5, 2.75), (5.0, 2.75), (5.5, 2.75)]
    before = path_clearance(hugging, grid)
    centred, report = centre_on_passages(hugging, grid)
    assert report["moved"] >= 1, report
    assert centred[0] == hugging[0] and centred[-1] == hugging[-1]
    after = path_clearance(centred, grid)
    assert after > before, (before, after, report)
    door_centre = 2.95
    assert abs(centred[1][1] - door_centre) < abs(hugging[1][1] - door_centre) - 0.05, (centred, report)
    assert all(grid.is_free(x, y, inflated=True) for x, y in centred)


def test_an_open_floor_path_is_left_alone():
    grid = make_grid(np.ones((60, 100), dtype=bool))
    path = [cell_centre(30, 20), cell_centre(30, 30), cell_centre(30, 40)]
    centred, report = centre_on_passages(path, grid)
    assert report["moved"] == 0, report
    assert centred == path
    assert report["narrow_vertices"] == 0


def test_a_short_path_is_returned_unchanged():
    grid = corridor_with_a_door()
    path = [cell_centre(28, 50), cell_centre(28, 51)]
    centred, report = centre_on_passages(path, grid)
    assert centred == path
    assert report["moved"] == 0
