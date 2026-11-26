"""Centre a planned path inside narrow passages (doorways).

Why: JEPLO's policy sees a 25x60 depth image. In a doorway both jambs sit close in that image, which is exactly the
input its learned obstacle avoidance reacts to; a path that skims one jamb leaves the body half a metre from the
other side and, in the tour logs, the front legs react in windows at doorway speed (session 9 item 2, hypothesis
vii). The planner's clearance disk (0.25 m, the largest that keeps every doorway) cannot express "middle of the
door", so the path is nudged toward the local clearance maximum after A* instead.

Pure python + numpy on the same occupancy grid the planner uses. Endpoints are never moved; a shifted vertex only
wins when it measurably increases clearance and stays free.
"""

from __future__ import annotations

import math

import numpy as np

from planning.footprint import clearance_field
from planning.occupancy import OccupancyGrid


def centre_on_passages(path: list[tuple[float, float]], grid: OccupancyGrid, *, narrow_m: float = 0.75,
                       max_shift_m: float = 0.35, min_gain_m: float = 0.03,
                       directions: int = 16) -> tuple[list[tuple[float, float]], dict]:
    """Shift the vertices that sit in a narrow passage toward the local clearance maximum.

    ``narrow_m`` is the clearance below which a vertex counts as "in a passage"; ``max_shift_m`` bounds the move so
    the path cannot wander off its corridor. Only a vertex already inside a passage is considered, and only a move
    that gains ``min_gain_m`` of clearance is taken. Returns the new path and a small report.
    """
    if len(path) < 3:
        return list(path), {"moved": 0, "reason": "fewer than 3 vertices"}
    clearance = clearance_field(grid.grid, grid.resolution_m)

    def at(x: float, y: float) -> float:
        """Clearance at a world point; the field's far sentinel (FLT_MAX) is reported as ``inf``."""
        iy, ix = grid.cell_of(x, y)
        if not grid.inside(iy, ix):
            return 0.0
        value = float(clearance[iy, ix])
        return math.inf if value > 1e30 else value

    angles = np.linspace(0.0, 2.0 * math.pi, int(directions), endpoint=False)
    radii = np.linspace(0.05, max_shift_m, 7)
    out: list[tuple[float, float]] = [tuple(path[0])]
    moved = 0
    before: list[float] = []
    after: list[float] = []
    for index in range(1, len(path) - 1):
        x, y = path[index]
        d_here = at(x, y)
        before.append(d_here)
        chosen: tuple[float, float, float] | None = None
        if d_here < narrow_m:
            best_value, best_x, best_y = d_here, x, y
            for radius in radii:
                for angle in angles:
                    nx = x + radius * math.cos(angle)
                    ny = y + radius * math.sin(angle)
                    if not grid.is_free(nx, ny, inflated=True):
                        continue
                    d = at(nx, ny)
                    if d > best_value + 1e-9:
                        best_value, best_x, best_y = d, nx, ny
            if best_value >= d_here + min_gain_m:
                chosen = (best_value, float(best_x), float(best_y))
        if chosen is not None:
            value, cx, cy = chosen
            out.append((cx, cy))
            moved += 1
            after.append(value)
        else:
            out.append((float(x), float(y)))
            after.append(d_here)
    out.append(tuple(path[-1]))

    def _min(values: list[float]) -> float | None:
        finite = [v for v in values if math.isfinite(v)]
        return round(min(finite), 3) if finite else None

    report = {
        "vertices": len(path),
        "moved": moved,
        "narrow_vertices": int(sum(1 for d in before if d < narrow_m)),
        "clearance_before_min_m": _min(before),
        "clearance_after_min_m": _min(after),
    }
    return out, report


def path_clearance(path: list[tuple[float, float]], grid: OccupancyGrid) -> float:
    """Worst clearance along a path (metres); 0.0 when it leaves the grid."""
    if not path:
        return 0.0
    clearance = clearance_field(grid.grid, grid.resolution_m)
    worst = math.inf
    for x, y in path:
        iy, ix = grid.cell_of(x, y)
        worst = min(worst, float(clearance[iy, ix]) if grid.inside(iy, ix) else 0.0)
    return 0.0 if worst is math.inf else worst
