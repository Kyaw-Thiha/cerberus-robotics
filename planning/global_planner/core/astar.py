"""A* on the inflated occupancy grid: the real global planner behind the H4 navigation eval.

Pure Python (stdlib + numpy). 8-connected, octile heuristic, no corner cutting, optional greedy shortcutting by
line of sight. The cost is Euclidean distance in CELLS; :class:`PlanResult.length_m` is the world-frame length of
the returned (possibly shortcut) path, which is what SPL uses as the shortest-path reference.

Blocked cells are ``BLOCKED`` plus, by default, everything inside the robot-radius inflation. ``UNKNOWN`` counts as
blocked unless ``allow_unknown=True`` -- planning through unmapped space is a choice, never a default.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field

from planning.occupancy import BLOCKED, FREE, OccupancyGrid

SQRT2 = math.sqrt(2.0)
_NEIGHBOURS = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, SQRT2), (-1, 1, SQRT2), (1, -1, SQRT2), (1, 1, SQRT2),
)


@dataclass
class PlanResult:
    success: bool
    path: list[tuple[float, float]] = field(default_factory=list)
    cells: list[tuple[int, int]] = field(default_factory=list)
    length_m: float = 0.0
    expanded: int = 0
    reason: str = ""

    def __bool__(self) -> bool:
        return self.success


def traversable_mask(grid: OccupancyGrid, *, inflated: bool = True, allow_unknown: bool = False):
    """Boolean (ny, nx): cells the planner may enter."""

    ok = grid.grid == FREE
    if inflated and grid.inflated is not None:
        ok &= ~grid.inflated
    if allow_unknown:
        ok |= grid.grid != BLOCKED
    return ok


def astar(
    grid: OccupancyGrid,
    start: tuple[float, float],
    goal: tuple[float, float],
    *,
    inflated: bool = True,
    allow_unknown: bool = False,
    shortcut: bool = True,
    cell_cost: object | None = None,
    cost_weight: float = 0.0,
) -> PlanResult:
    """Shortest 8-connected path from ``start`` to ``goal`` (world metres) on ``grid``.

    ``cell_cost`` (optional, same shape as the grid, values in [0, 1] by convention) multiplies each cell's entry
    cost by ``1 + cost_weight * cell_cost[iy, ix]``. Because the multiplier is >= 1 the octile heuristic stays
    admissible, so the result is still optimal *for that cost* and paths are pushed away from obstacles when the
    cost field is a distance-transform (high near walls). Off by default: the H4 eval's lengths must not change.
    """
    import numpy as np

    if cost_weight < 0:
        raise ValueError("cost_weight must be >= 0")
    if cell_cost is not None:
        cell_cost = np.asarray(cell_cost, dtype=np.float64)
        if cell_cost.shape != grid.grid.shape:
            raise ValueError(f"cell_cost shape {cell_cost.shape} != grid shape {grid.grid.shape}")

    free = traversable_mask(grid, inflated=inflated, allow_unknown=allow_unknown)
    ny, nx = grid.shape
    start_cell = grid.cell_of(*start)
    goal_cell = grid.cell_of(*goal)
    for name, (iy, ix) in (("start", start_cell), ("goal", goal_cell)):
        if not (0 <= iy < ny and 0 <= ix < nx):
            return PlanResult(False, reason=f"{name}_outside_grid")
        if not free[iy, ix]:
            return PlanResult(False, reason=f"{name}_blocked")

    def index(iy: int, ix: int) -> int:
        return iy * nx + ix

    def heur(iy: int, ix: int) -> float:
        dy, dx = abs(iy - goal_cell[0]), abs(ix - goal_cell[1])
        return max(dy, dx) + (SQRT2 - 1.0) * min(dy, dx)

    start_i, goal_i = index(*start_cell), index(*goal_cell)
    g = {start_i: 0.0}
    came: dict[int, int] = {}
    open_heap = [(heur(*start_cell), 0.0, start_i)]
    closed = np.zeros(ny * nx, dtype=bool)
    expanded = 0

    while open_heap:
        _, cost, current = heapq.heappop(open_heap)
        if closed[current]:
            continue
        closed[current] = True
        expanded += 1
        if current == goal_i:
            break
        cy, cx = divmod(current, nx)
        for dy, dx, step in _NEIGHBOURS:
            y, x = cy + dy, cx + dx
            if not (0 <= y < ny and 0 <= x < nx) or not free[y, x]:
                continue
            if dy and dx and not (free[cy + dy, cx] and free[cy, cx + dx]):
                continue  # no corner cutting through a blocked diagonal
            n = index(y, x)
            if closed[n]:
                continue
            multiplier = 1.0 + cost_weight * float(cell_cost[y, x]) if cell_cost is not None else 1.0
            tentative = cost + step * multiplier
            if tentative < g.get(n, math.inf):
                g[n] = tentative
                came[n] = current
                heapq.heappush(open_heap, (tentative + heur(y, x), tentative, n))

    if goal_i not in g or not closed[goal_i]:
        return PlanResult(False, expanded=expanded, reason="unreachable")

    cells = [divmod(goal_i, nx)]
    while cells[-1] != divmod(start_i, nx):
        cells.append(divmod(came[index(*cells[-1])], nx))
    cells.reverse()

    if shortcut:
        cells = shortcut_cells(free, cells)

    path = [grid.centre_of(iy, ix) for iy, ix in cells]
    path[0] = (float(start[0]), float(start[1]))
    path[-1] = (float(goal[0]), float(goal[1]))
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in itertools.pairwise(path))
    return PlanResult(True, path=path, cells=cells, length_m=length, expanded=expanded)


def crossed_cells(p0: tuple[float, float], p1: tuple[float, float], *, eps: float = 1e-9):
    """Cells whose INTERIOR the segment ``p0``-``p1`` crosses, in order (cell-space coordinates, x then y).

    Exact grid traversal: the segment is cut at every integer x/y crossing and each piece's midpoint names the one
    cell it runs through. A piece of zero length (the segment touching a cell corner and leaving again) crosses no
    interior, so it is not reported -- that is what lets a legal path graze a wall corner. Callers that must forbid
    corner cutting do so explicitly (see :func:`line_of_sight`).
    """
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    cuts = {0.0, 1.0}
    for a, b, delta in ((x0, x1, dx), (y0, y1, dy)):
        if abs(delta) <= eps:
            continue
        lo, hi = (a, b) if a <= b else (b, a)
        for k in range(math.floor(lo) + 1, math.ceil(hi)):
            t = (k - a) / delta
            if 0.0 < t < 1.0:
                cuts.add(t)
    cuts = sorted(cuts)
    out: list[tuple[int, int]] = []
    for t0, t1 in itertools.pairwise(cuts):
        if t1 - t0 <= eps:  # a corner touch, no interior
            continue
        tm = 0.5 * (t0 + t1)
        cell = (math.floor(y0 + dy * tm), math.floor(x0 + dx * tm))
        if not out or out[-1] != cell:
            out.append(cell)
    if not out:  # a zero-length segment still occupies the cell it sits in
        out.append((math.floor(y0), math.floor(x0)))
    return out


def _clear_segment(free, p0: tuple[float, float], p1: tuple[float, float], *, corner_cut: bool = False) -> bool:
    """True when every cell the segment crosses for a positive length is free.

    ``corner_cut=True`` additionally rejects an exact-diagonal hop whose two orthogonal cells are not both free.
    The planner's shortcutting asks for that; the polyline check on a walked trace does not (a centre-point
    trajectory touching a cell corner, which the radius inflation already accounts for, is not a collision).
    """
    ny, nx = free.shape
    cells = crossed_cells(p0, p1)
    for iy, ix in cells:
        if not (0 <= iy < ny and 0 <= ix < nx) or not free[iy, ix]:
            return False
    if corner_cut:
        for (ay, ax), (by, bx) in itertools.pairwise(cells):
            if abs(by - ay) == 1 and abs(bx - ax) == 1 and not (free[ay, bx] and free[by, ax]):
                return False
    return True


def line_of_sight(free, a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True when the straight line between cell centres ``a`` and ``b`` stays in traversable cells.

    Exact traversal instead of sampling: the old 0.25-cell sampling let a shortcut skip a blocked cell it merely
    clipped, so A* could return a path that the strict validator then rejected (session 4's corner-clipping plans).
    """
    # ``a``/``b`` are (iy, ix) cell indices; crossed_cells works in (x, y) cell space
    return _clear_segment(free, (a[1] + 0.5, a[0] + 0.5), (b[1] + 0.5, b[0] + 0.5), corner_cut=True)


def shortcut_cells(free, cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Greedy string pulling: from each kept cell, jump to the farthest cell still in line of sight."""
    if len(cells) <= 2:
        return list(cells)
    out = [cells[0]]
    i = 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not line_of_sight(free, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def path_is_collision_free(
    grid: OccupancyGrid,
    path: list[tuple[float, float]],
    *,
    inflated: bool = True,
    allow_unknown: bool = False,
) -> bool:
    """True when every cell the polyline ``path`` crosses is traversable.

    The check the eval uses on a planned path AND on the pose trace the robot actually walked: a controller that
    "succeeds" through a wall must be caught here, not inferred from the success flag. Uses the same exact
    traversal as the planner's shortcutting, so the planner and its validator cannot disagree by discretisation.
    """
    if len(path) < 2:
        return False
    free = traversable_mask(grid, inflated=inflated, allow_unknown=allow_unknown)
    res = grid.resolution_m
    ox, oy = grid.origin_xy

    def to_cell(point):
        return (float(point[0]) - ox) / res, (float(point[1]) - oy) / res

    for a, b in itertools.pairwise(path):
        if not _clear_segment(free, to_cell(a), to_cell(b)):
            return False
    return True
