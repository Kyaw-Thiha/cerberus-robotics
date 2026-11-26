"""Wall colliders as static cuboids: the merge must cover every blocked cell, bridge no doorway, and produce prims
PhysX cannot eject a body through (one cell of 5 cm would be too thin; 0.10 m minimum, 3 cm off the floor).

Session 9 measured the failure this replaces: a grid-derived triangle fence made PhysX throw the robot at 315 m/s at
one open-floor point. The scene's own 33 furniture prims are static cuboids and never do that.
"""

from __future__ import annotations

import numpy as np
import pytest

import build_wall_cuboids as bwc
from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid, inflate

RES = 0.05


def room_with_a_door(rows: int = 60, cols: int = 60) -> np.ndarray:
    """Four walls one cell thick, with a two-cell door in the east wall and one in the south wall."""
    mask = np.ones((rows, cols), dtype=bool)
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = False
    mask[cols // 2, cols // 2:cols // 2 + 2] = True      # door in the east wall
    mask[rows // 2:rows // 2 + 2, 0] = True              # door in the south wall
    return np.where(mask, FREE, BLOCKED).astype(np.int8)


def grid_of(mask: np.ndarray) -> OccupancyGrid:
    return OccupancyGrid(grid=mask, origin_xy=(0.0, 0.0), resolution_m=RES, floor_z=0.0,
                         config=OccupancyConfig(resolution_m=RES), scene_id="room",
                         inflated=inflate(mask, 0.15, RES))


def test_rectangles_cover_every_blocked_cell_exactly_once():
    grid = grid_of(room_with_a_door())
    rects = bwc.rectangles_from_grid(grid.grid, grid.origin_xy, RES, min_thickness_m=0.0)
    blocked = np.argwhere(grid.grid == BLOCKED)
    covered = np.zeros(grid.grid.shape, dtype=int)
    for x0, y0, x1, y1 in rects:
        ix0, ix1 = round(x0 / RES), round(x1 / RES)
        iy0, iy1 = round(y0 / RES), round(y1 / RES)
        covered[iy0:iy1, ix0:ix1] += 1
    assert np.all(covered[grid.grid == BLOCKED] == 1), "every blocked cell must be covered exactly once"
    assert np.all(covered[grid.grid == FREE] == 0), "no rectangle may cover a free cell"
    assert len(rects) < len(blocked), "merging must reduce the prim count below one per cell"


def test_no_rectangle_bridges_a_doorway():
    grid = grid_of(room_with_a_door())
    rects = bwc.rectangles_from_grid(grid.grid, grid.origin_xy, RES, min_thickness_m=0.0)
    door_cells = {(grid.grid.shape[0] // 2, grid.grid.shape[1] // 2),
                  (grid.grid.shape[0] // 2 + 1, grid.grid.shape[1] // 2)}
    for x0, y0, x1, y1 in rects:
        for iy, ix in door_cells:
            in_x = x0 <= (ix + 0.5) * RES <= x1
            in_y = y0 <= (iy + 0.5) * RES <= y1
            assert not (in_x and in_y), ("rectangle covers a door cell", (x0, y0, x1, y1), (iy, ix))


def test_minimum_thickness_widens_a_one_cell_wall():
    grid = grid_of(room_with_a_door())
    rects = bwc.rectangles_from_grid(grid.grid, grid.origin_xy, RES, min_thickness_m=bwc.MIN_THICKNESS_M)
    assert rects
    for x0, y0, x1, y1 in rects:
        assert min(x1 - x0, y1 - y0) >= bwc.MIN_THICKNESS_M - 1e-6, (x0, y0, x1, y1)


def test_the_usd_layer_is_static_invisible_and_off_the_floor(tmp_path):
    pytest.importorskip("pxr")
    grid = grid_of(room_with_a_door())
    rects = bwc.rectangles_from_grid(grid.grid, grid.origin_xy, RES, min_thickness_m=bwc.MIN_THICKNESS_M)
    path = tmp_path / "wall_cuboids.usd"
    count = bwc.write_usd(path, rects)
    assert count == len(rects)
    report = bwc.check_usd(path)
    assert report["passed"], report["problems"]
    assert report["cubes"] == count

    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(path))
    prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.Cube)]
    assert len(prims) == count
    for prim in prims:
        assert UsdGeom.Imageable(prim).GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible


def test_check_rejects_a_cube_with_a_rigid_body(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics

    path = tmp_path / "wall_cuboids.usd"
    bwc.write_usd(path, [(0.0, 0.0, 0.2, 2.0)])
    stage = Usd.Stage.Open(str(path))
    prim = stage.GetPrimAtPath("/World/WallCuboids/wall_0000")
    UsdPhysics.RigidBodyAPI.Apply(prim)
    stage.GetRootLayer().Save()
    report = bwc.check_usd(path)
    assert not report["passed"]
    assert any("rigid body" in problem for problem in report["problems"])
