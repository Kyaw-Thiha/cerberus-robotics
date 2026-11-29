"""Split a ground-truth occupancy grid into ZONES (rooms / halls) at its narrow necks.

Why not connected components: an occupied area's free space is usually one connected region -- a flat is one region
once its doors are open, and an open-plan shop is one region even with its shelves. "Three distinct areas to route
through" therefore cannot be measured by components; it is measured by where the space is *pinched*.

The rule: a cell belongs to a zone core when a disc of diameter ``neck_m`` fits there (clearance >= ``neck_m`` / 2).
Cores are labelled, then every other free cell joins the nearest core (breadth-first, 4-connected). Zones smaller
than ``min_area_m2`` are merged into their largest neighbour so a single aisle stub does not become a "room".

This is a heuristic and says so: it finds *structural* zones, not semantic rooms, and it will split one big hall into
two where a row of shelves narrows it below ``neck_m``. That is the intended reading for routing ("different areas"),
and the caller should label the result with what it actually is rather than inventing room names.

Pure python + numpy + OpenCV (no USD, no simulator), so it is testable on a synthetic grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_NECK_M = 1.0
DEFAULT_MIN_AREA_M2 = 5.0
MAX_FRAGMENTED_ZONES = 8   # cap when nothing reaches min_area (callers flag the result as fragmented)


@dataclass(frozen=True)
class Zone:
    """One zone of free space: its label, area, centroid and axis-aligned bounding box (world metres)."""

    label: int
    area_m2: float
    centroid_xy: tuple[float, float]
    bbox: tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max)

    def to_dict(self, index: int) -> dict[str, Any]:
        return {
            "id": f"zone_{index}",
            "label": self.label,
            "area_m2": round(float(self.area_m2), 2),
            "centroid_xy": [round(float(self.centroid_xy[0]), 3), round(float(self.centroid_xy[1]), 3)],
            "bbox": [round(float(v), 3) for v in self.bbox],
        }


def _label_components(mask: np.ndarray, *, connectivity: int = 4) -> tuple[np.ndarray, int]:
    import cv2

    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    return labels.astype(np.int32), count


def _grow_labels(seeds: np.ndarray, free: np.ndarray, *, connectivity: int = 4) -> np.ndarray:
    """Breadth-first assignment of every free cell to the nearest seed label (4- or 8-connected)."""
    if connectivity == 8:
        shifts = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    labels = seeds.copy()
    while True:
        before = int((labels[free] == 0).sum())
        if before == 0:
            return labels
        changed = False
        for dy, dx in shifts:
            src = np.roll(labels, (dy, dx), axis=(0, 1))
            take = (labels == 0) & free & (src > 0)
            if take.any():
                labels[take] = src[take]
                changed = True
        if not changed:
            return labels


def zone_labels(
    grid: np.ndarray,
    resolution_m: float,
    *,
    neck_m: float = DEFAULT_NECK_M,
    min_area_m2: float = DEFAULT_MIN_AREA_M2,
) -> tuple[np.ndarray, list[Zone]]:
    """Zone labels for a grid (0 = not a zone) plus the zones' geometry, largest first."""
    from planning.footprint import clearance_field

    arr = np.asarray(grid)
    free = arr == 0
    clearance = clearance_field(arr, resolution_m)
    cores = free & (clearance * 2.0 >= neck_m)
    if not cores.any():  # nothing wide enough: fall back to the whole free space as one zone
        cores = free.copy()
    seeds, count = _label_components(cores)
    labels = _grow_labels(seeds, free)

    zones: list[Zone] = []
    for label in range(1, count):
        mask = labels == label
        cells = int(mask.sum())
        if cells == 0:
            continue
        ys, xs = np.nonzero(mask)
        centre = (float(xs.mean()), float(ys.mean()))
        zones.append(
            Zone(
                label=label,
                area_m2=cells * resolution_m * resolution_m,
                centroid_xy=((centre[0] + 0.5) * resolution_m, (centre[1] + 0.5) * resolution_m),
                bbox=(xs.min() * resolution_m, ys.min() * resolution_m,
                      (xs.max() + 1) * resolution_m, (ys.max() + 1) * resolution_m),
            )
        )
    zones.sort(key=lambda z: z.area_m2, reverse=True)
    kept = [z for z in zones if z.area_m2 >= min_area_m2]
    if kept:
        return labels, kept
    # Nothing reached min_area: the space is fragmented (a cluttered shop splits into slivers). Return the largest
    # few and let the caller say so, rather than pretending 900 slivers are 900 rooms.
    return labels, zones[:MAX_FRAGMENTED_ZONES]


def zones_from_grid(grid: Any, resolution_m: float, *, neck_m: float = DEFAULT_NECK_M,
                    min_area_m2: float = DEFAULT_MIN_AREA_M2) -> list[dict[str, Any]]:
    """``Zone.to_dict`` records offset into the grid's world frame (uses ``grid.origin_xy`` when present)."""
    _labels, zones = zone_labels(np.asarray(grid.grid), resolution_m, neck_m=neck_m, min_area_m2=min_area_m2)
    origin = tuple(getattr(grid, "origin_xy", (0.0, 0.0)))
    out = []
    for index, zone in enumerate(zones):
        rec = zone.to_dict(index)
        rec["centroid_xy"] = [round(float(rec["centroid_xy"][0] + origin[0]), 3),
                              round(float(rec["centroid_xy"][1] + origin[1]), 3)]
        bbox = rec["bbox"]
        rec["bbox"] = [round(float(bbox[0] + origin[0]), 3), round(float(bbox[1] + origin[1]), 3),
                       round(float(bbox[2] + origin[0]), 3), round(float(bbox[3] + origin[1]), 3)]
        rec["polygon"] = [[rec["bbox"][0], rec["bbox"][1]], [rec["bbox"][2], rec["bbox"][1]],
                          [rec["bbox"][2], rec["bbox"][3]], [rec["bbox"][0], rec["bbox"][3]]]
        out.append(rec)
    return out
