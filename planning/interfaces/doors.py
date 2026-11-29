"""DoorProvider backends.

``YamlDoorProvider`` reads ``doors.yaml`` (per scene: id, center xy, normal, width), the preferred source.
``GridGapDoorProvider`` is the fallback: a doorway is a short run of free cells bounded by walls on both sides that
opens into wider free space at both ends (width 0.45-1.2 m by default) and both flanks are long wall runs (>= 0.5 m).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from planning.interfaces.types import Door, GridMap


class YamlDoorProvider:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def doors(self, grid: GridMap) -> list[Door]:
        data = yaml.safe_load(self.path.read_text())
        out = []
        for d in data["doors"]:
            out.append(Door(str(d["id"]), (float(d["center"][0]), float(d["center"][1])),
                            (float(d["normal"][0]), float(d["normal"][1])), float(d["width"])))
        return out


def _runs(row: np.ndarray):
    """Maximal runs of False (free) as (start, end_inclusive), bounded by True on both sides inside the row."""
    n, i = len(row), 0
    while i < n:
        if row[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and not row[j + 1]:
            j += 1
        yield i, j, (i > 0 and j < n - 1)  # bounded by occupied cells on both sides
        i = j + 1


class GridGapDoorProvider:
    def __init__(self, min_width_m: float = 0.45, max_width_m: float = 1.2, max_depth_m: float = 0.6,
                 open_extra_m: float = 0.2, min_wall_m: float = 0.5):
        self.min_w, self.max_w, self.max_depth, self.open_extra = min_width_m, max_width_m, max_depth_m, open_extra_m
        self.min_wall = min_wall_m  # both flanks must be wall-like (a long occupied run), not a furniture blob

    def doors(self, grid: GridMap) -> list[Door]:
        found: list[Door] = []
        for transposed in (False, True):
            occ = grid.occupied.T if transposed else grid.occupied  # rows scan across the gap, passage runs along axis 0
            found.extend(self._scan(grid, occ, transposed))
        # de-duplicate (a gap can be seen from both scan directions)
        out: list[Door] = []
        for d in found:
            if all(math.dist(d.center, o.center) > 0.4 for o in out):
                out.append(d)
        return [Door(f"door_{i}", d.center, d.normal, d.width_m) for i, d in enumerate(out)]

    def _scan(self, grid: GridMap, occ: np.ndarray, transposed: bool) -> list[Door]:
        res = grid.resolution_m
        min_c, max_c = int(round(self.min_w / res)), int(round(self.max_w / res))
        extra_c = int(round(self.open_extra / res))
        ny, nx = occ.shape
        active: dict[tuple[int, int], list] = {}
        chains: list[list] = []
        for iy in range(ny):
            nxt: dict[tuple[int, int], list] = {}
            for a, b, bounded in _runs(occ[iy]):
                if not (bounded and min_c <= b - a + 1 <= max_c):
                    continue
                prev = next((v for (pa, pb), v in active.items() if abs(pa - a) <= 1 and abs(pb - b) <= 1), None)
                if prev is None:
                    prev = [(iy, a, b)]
                    chains.append(prev)
                else:
                    prev.append((iy, a, b))
                nxt[(a, b)] = prev
            active = nxt
        doors = []
        for ch in chains:
            y0, y1 = ch[0][0], ch[-1][0]
            depth = (y1 - y0 + 1) * res
            if depth > self.max_depth:
                continue
            a = int(np.median([c[1] for c in ch]))
            b = int(np.median([c[2] for c in ch]))
            if not (self._opens(occ, y0 - 1, a, b, extra_c) and self._opens(occ, y1 + 1, a, b, extra_c)):
                continue
            mid = (y0 + y1) // 2
            wall_c = int(round(self.min_wall / res))
            if not (self._flank(occ[mid], a - 1, -1) >= wall_c and self._flank(occ[mid], b + 1, +1) >= wall_c):
                continue
            iy_c = 0.5 * (y0 + y1)
            ix_c = 0.5 * (a + b)
            cx, cy = (grid.origin_xy[0] + (ix_c + 0.5) * res, grid.origin_xy[1] + (iy_c + 0.5) * res)
            if transposed:  # scan axes were swapped: (ix over rows) is y, so swap back
                cx, cy = (grid.origin_xy[0] + (iy_c + 0.5) * res, grid.origin_xy[1] + (ix_c + 0.5) * res)
                normal = (1.0, 0.0)
            else:
                normal = (0.0, 1.0)
            doors.append(Door("tmp", (cx, cy), normal, (b - a + 1) * res))
        return doors

    @staticmethod
    def _flank(row: np.ndarray, i: int, step: int) -> int:
        n = 0
        while 0 <= i < len(row) and row[i]:
            n += 1
            i += step
        return n

    @staticmethod
    def _opens(occ: np.ndarray, iy: int, a: int, b: int, extra: int) -> bool:
        """Row ``iy`` is free across [a, b] and that free stretch is wider than the gap by ``extra`` cells."""
        if not (0 <= iy < occ.shape[0]) or occ[iy, a:b + 1].any():
            return False
        lo, hi = a, b
        while lo > 0 and not occ[iy, lo - 1]:
            lo -= 1
        while hi < occ.shape[1] - 1 and not occ[iy, hi + 1]:
            hi += 1
        return (hi - lo) - (b - a) >= extra
