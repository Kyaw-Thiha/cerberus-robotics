"""Maps for the harness, contract suite and eval: synthetic layouts plus the real house grids (ground truth).

Every map carries ``label`` (ground_truth for the house grids; "synthetic" for the generated ones).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from planning.interfaces.map_sources import GroundTruthMapSource
from planning.interfaces.types import Door, GridMap

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RES = 0.05


def _blank(w_m: float, h_m: float) -> np.ndarray:
    occ = np.zeros((int(round(h_m / RES)), int(round(w_m / RES))), dtype=bool)
    occ[:2, :] = occ[-2:, :] = True
    occ[:, :2] = occ[:, -2:] = True
    return occ


def _wall_x(occ: np.ndarray, x_m: float, thick_m: float = 0.15, gaps: tuple[tuple[float, float], ...] = ()) -> None:
    i0, i1 = int(round((x_m - thick_m / 2) / RES)), int(round((x_m + thick_m / 2) / RES))
    occ[:, i0:i1] = True
    for lo, hi in gaps:
        occ[int(round(lo / RES)):int(round(hi / RES)), i0:i1] = False


def _wall_y(occ: np.ndarray, y_m: float, thick_m: float = 0.15, gaps: tuple[tuple[float, float], ...] = ()) -> None:
    j0, j1 = int(round((y_m - thick_m / 2) / RES)), int(round((y_m + thick_m / 2) / RES))
    occ[j0:j1, :] = True
    for lo, hi in gaps:
        occ[j0:j1, int(round(lo / RES)):int(round(hi / RES))] = False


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
        occ[:int(round(2.2 / RES)), int(round((x - 0.075) / RES)):int(round((x + 0.075) / RES))] = True
    occ[int(round(3.4 / RES)):, int(round((6.0 - 0.075) / RES)):int(round((6.0 + 0.075) / RES))] = True
    doors = [Door(f"s{i}", (cx, 2.2), (0.0, 1.0), door_w_m) for i, cx in enumerate((2.0, 6.0, 10.0))]
    doors += [Door(f"n{i}", (cx, 3.4), (0.0, 1.0), door_w_m) for i, cx in enumerate((3.0, 9.0))]
    return GridMap(occ, (0.0, 0.0), RES, "synthetic"), doors


def open_room() -> tuple[GridMap, list[Door]]:
    occ = _blank(8.0, 6.0)
    for cx, cy in ((3.0, 2.0), (5.0, 4.0), (4.0, 3.0)):
        occ[int((cy - 0.3) / RES):int((cy + 0.3) / RES), int((cx - 0.3) / RES):int((cx + 0.3) / RES)] = True
    return GridMap(occ, (0.0, 0.0), RES, "synthetic"), []


def house_grid(variant: str = "") -> GridMap:
    name = "house_grscenes_MV7J6" + (f"_{variant}" if variant else "")
    return GroundTruthMapSource(DATA_DIR / f"{name}.npz").get_map()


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
