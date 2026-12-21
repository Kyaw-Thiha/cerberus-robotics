"""Maps for the harness, contract suite and eval: synthetic layouts, including house-like grids.

Every map carries ``label``: the house grids keep "ground_truth" (caller/test contract); the rest are "synthetic".
"""

from __future__ import annotations

import numpy as np

from planning.interfaces.types import Door, GridMap

RES = 0.05


def _blank(w_m: float, h_m: float) -> np.ndarray:
    occ = np.zeros((round(h_m / RES), round(w_m / RES)), dtype=bool)
    occ[:2, :] = occ[-2:, :] = True
    occ[:, :2] = occ[:, -2:] = True
    return occ


def _wall_x(occ: np.ndarray, x_m: float, thick_m: float = 0.15, gaps: tuple[tuple[float, float], ...] = (),
            y_range_m: tuple[float, float] | None = None) -> None:
    i0, i1 = round((x_m - thick_m / 2) / RES), round((x_m + thick_m / 2) / RES)
    if y_range_m is None:
        occ[:, i0:i1] = True
        for lo, hi in gaps:
            occ[round(lo / RES):round(hi / RES), i0:i1] = False
        return
    j0, j1 = round(y_range_m[0] / RES), round(y_range_m[1] / RES)
    occ[j0:j1, i0:i1] = True
    for lo, hi in gaps:
        occ[round((y_range_m[0] + lo) / RES):round((y_range_m[0] + hi) / RES), i0:i1] = False


def _wall_y(occ: np.ndarray, y_m: float, thick_m: float = 0.15, gaps: tuple[tuple[float, float], ...] = ()) -> None:
    j0, j1 = round((y_m - thick_m / 2) / RES), round((y_m + thick_m / 2) / RES)
    occ[j0:j1, :] = True
    for lo, hi in gaps:
        occ[j0:j1, round(lo / RES):round(hi / RES)] = False


def two_rooms(door_w_m: float = 0.8) -> tuple[GridMap, list[Door]]:
    occ = _blank(8.0, 5.0)
    lo = 2.5 - door_w_m / 2
    _wall_x(occ, 4.0, gaps=((lo, lo + door_w_m),))
    return GridMap(occ, (0.0, 0.0), RES, "synthetic"), [Door("d0", (4.0, 2.5), (1.0, 0.0), door_w_m)]


def corridor_house(door_w_m: float = 0.55) -> tuple[GridMap, list[Door]]:
    """Corridor y in [2.2, 3.4] (1.2 m wide: rotation-safe along its centre line) with three rooms to the south and two to the north, 0.55 m doors (house-like)."""
    occ = _blank(12.0, 6.0)
    _wall_y(occ, 2.2, gaps=tuple((cx - door_w_m / 2, cx + door_w_m / 2) for cx in (2.0, 6.0, 10.0)))
    _wall_y(occ, 3.4, gaps=tuple((cx - door_w_m / 2, cx + door_w_m / 2) for cx in (3.0, 9.0)))
    for x in (4.0, 8.0):
        occ[:round(2.2 / RES), round((x - 0.075) / RES):round((x + 0.075) / RES)] = True
    occ[round(3.4 / RES):, round((6.0 - 0.075) / RES):round((6.0 + 0.075) / RES)] = True
    doors = [Door(f"s{i}", (cx, 2.2), (0.0, 1.0), door_w_m) for i, cx in enumerate((2.0, 6.0, 10.0))]
    doors += [Door(f"n{i}", (cx, 3.4), (0.0, 1.0), door_w_m) for i, cx in enumerate((3.0, 9.0))]
    return GridMap(occ, (0.0, 0.0), RES, "synthetic"), doors


def open_room() -> tuple[GridMap, list[Door]]:
    occ = _blank(8.0, 6.0)
    for cx, cy in ((3.0, 2.0), (5.0, 4.0), (4.0, 3.0)):
        occ[int((cy - 0.3) / RES):int((cy + 0.3) / RES), int((cx - 0.3) / RES):int((cx + 0.3) / RES)] = True
    return GridMap(occ, (0.0, 0.0), RES, "synthetic"), []


def house_grid(variant: str = "") -> GridMap:
    """Synthetic house-like floor plan (corridor, rooms, 0.8 m doors) standing in for the old GRScenes fixture."""
    w_m = 16.8
    h_m = 6.9 if not variant else 6.85
    occ = _blank(w_m, h_m)
    if not variant:
        y_lo, y_hi = 2.6, 4.1
        south_x, north_x = (4.2, 8.4, 12.6), (5.4, 9.6, 13.2)
        south_doors, north_doors = (2.0, 6.3, 10.5, 14.7), (3.0, 7.5, 11.4, 14.8)
        furniture = ((2.0, 1.4), (10.5, 1.3), (6.8, 5.4), (15.0, 5.2))
    else:
        y_lo, y_hi = 2.7, 4.0
        south_x, north_x = (3.6, 8.0, 12.0), (4.8, 9.0, 13.6)
        south_doors, north_doors = (1.7, 5.8, 10.0, 14.2), (2.5, 6.9, 11.1, 14.6)
        furniture = ((2.0, 1.5), (10.0, 1.4), (6.5, 5.4), (14.8, 5.3))
    door_w = 0.8
    _wall_y(occ, y_lo, gaps=tuple((x - door_w / 2, x + door_w / 2) for x in south_doors))
    _wall_y(occ, y_hi, gaps=tuple((x - door_w / 2, x + door_w / 2) for x in north_doors))
    for x in south_x:
        _wall_x(occ, x, y_range_m=(0.0, y_lo - 0.075))
    for x in north_x:
        _wall_x(occ, x, y_range_m=(y_hi + 0.075, h_m))
    for cx, cy in furniture:
        occ[round((cy - 0.3) / RES):round((cy + 0.3) / RES), round((cx - 0.3) / RES):round((cx + 0.3) / RES)] = True
    return GridMap(occ, (0.0, 0.0), RES, "ground_truth")


MAPS = {
    "two_rooms": lambda: two_rooms(0.8),
    "corridor_house": lambda: corridor_house(0.55),
    "open_room": open_room,
}
HOUSE_MAPS = ("house", "house_b")


def get_map(name: str) -> tuple[GridMap, list[Door] | None]:
    """Returns (grid, doors); doors is None for the house grids (use the grid-gap provider)."""
    if name in MAPS:
        return MAPS[name]()
    if name == "house":
        return house_grid(), None
    if name == "house_b":
        return house_grid("b"), None
    raise KeyError(name)
