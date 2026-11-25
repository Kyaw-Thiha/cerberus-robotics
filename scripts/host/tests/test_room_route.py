"""Room inventory -> named tour stops, on planner-free cells only."""

from __future__ import annotations

import numpy as np

import room_route

from planning.occupancy import FREE, BLOCKED, OccupancyConfig, OccupancyGrid


def grid_with_block(block_xy=None) -> OccupancyGrid:
    grid = np.full((120, 120), FREE, dtype=np.int8)
    config = OccupancyConfig(resolution_m=0.1, robot_radius_m=0.15)
    origin = (0.0, 0.0)
    if block_xy is not None:
        for x, y in block_xy:
            iy, ix = int(y / 0.1), int(x / 0.1)
            grid[iy - 3:iy + 3, ix - 3:ix + 3] = BLOCKED
    return OccupancyGrid(grid=grid, origin_xy=origin, resolution_m=0.1, floor_z=0.0, config=config,
                         scene_id="synthetic")


def room(name, centre, size=(4.0, 4.0, 2.5)):
    return {"name": name, "path": f"/World/{name}", "type": "Xform",
            "bbox": {"centre": list(centre), "size": list(size)}}


def test_duplicate_prims_of_one_room_collapse_to_one_stop():
    route = room_route.choose_stops([room("Kitchen", (5.0, 5.0)), room("Kitchen_1", (5.5, 5.5), (2.0, 2.0, 2.5))],
                                    grid_with_block(), (0.0, 0.0))
    assert [s["name"] for s in route] == ["Kitchen"]


def test_structure_names_and_tiny_rooms_are_skipped():
    route = room_route.choose_stops(
        [room("LivingRoom", (5.0, 5.0)), room("Wall_12", (2.0, 2.0)), room("Closet", (6.0, 6.0), (0.4, 0.4, 2.0))],
        grid_with_block(), (0.0, 0.0))
    assert [s["name"] for s in route] == ["Living Room"]


def test_stop_moves_to_the_nearest_free_cell():
    # the room centre sits inside a blocked island
    grid = grid_with_block([(5.0, 5.0)])
    route = room_route.choose_stops([room("Bedroom", (5.0, 5.0))], grid, (0.0, 0.0))
    assert len(route) == 1
    x, y = route[0]["stop_xy"]
    assert grid.is_free(x, y)
    assert (x - 5.0) ** 2 + (y - 5.0) ** 2 <= 0.6 ** 2


def test_order_follows_the_spawn_and_respects_the_cap():
    rooms = [room("Far", (10.0, 10.0)), room("Near", (2.0, 1.0)), room("Middle", (5.0, 1.0)),
             room("Other", (8.0, 3.0))]
    route = room_route.choose_stops(rooms, grid_with_block(), (0.0, 0.0), max_stops=3)
    names = [s["name"] for s in route]
    assert len(names) == 3
    assert names[0] == "Near"
    assert names[1] == "Middle"
