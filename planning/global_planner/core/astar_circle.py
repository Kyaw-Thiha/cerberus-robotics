"""BASELINE (labelled): the old circle-inflated planner, as used by the Session 8-15 tours.

The robot is modelled as a disc of ``radius_m`` (0.25 / 0.32 / 0.40 compared in eval). 8-connected A* on the
inflated grid, then greedy line-of-sight shortcutting. It knows nothing about the real 0.604 x 0.324 m hull, so it
carries no footprint, rotation-safety or door guarantees; it exists to be compared against.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Sequence

import numpy as np

from planning.global_planner.core.footprints import clearance_map
from planning.interfaces.capabilities import Capabilities
from planning.interfaces.types import (
    Door,
    Footprint,
    GridMap,
    PlanResult,
    Pose2D,
    Route,
    RoutePose,
)

_SQ2 = math.sqrt(2.0)
_NEI = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
CORNER_MIN_RAD = math.radians(20.0)  # heading changes above this are flagged as rotate/stop corners


def _line_free(free: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> bool:
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
    for i in range(n + 1):
        t = i / n
        y, x = round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t)
        if not free[y, x]:
            return False
    return True


class AStarCirclePlanner:
    name = "astar_circle"
    guarantees: frozenset[str] = frozenset()  # baseline: no footprint / rotation / door guarantees

    def __init__(self, footprint: Footprint, capabilities: Capabilities, params: dict):
        self.p = dict(params)
        self.radius_m = float(params["radius_m"])
        self._key = None
        self._free = None

    def _free_map(self, grid: GridMap) -> np.ndarray:
        key = (hash(grid.occupied.tobytes()), grid.shape, self.radius_m)
        if key != self._key:
            self._free, self._key = clearance_map(grid.occupied, grid.resolution_m) >= self.radius_m, key
        return self._free

    def plan(self, grid: GridMap, start: Pose2D, goal: Pose2D, doors: Sequence[Door] = ()) -> PlanResult:
        t0 = time.perf_counter()
        free = self._free_map(grid)
        snaps: list[str] = []
        cells = []
        for label, p in (("start", start), ("goal", goal)):
            c = grid.cell_of(p.x, p.y)
            if not (grid.inside(*c) and free[c]):
                ys, xs = np.nonzero(free)
                if len(ys) == 0:
                    return PlanResult(False, None, "no free cell at this radius", snaps, time.perf_counter() - t0)
                d2 = (ys - c[0]) ** 2 + (xs - c[1]) ** 2
                j = int(np.argmin(d2))
                if math.sqrt(d2[j]) * grid.resolution_m > float(self.p["snap_radius_m"]):
                    return PlanResult(False, None, f"{label} has no free cell within the snap radius", snaps,
                                      time.perf_counter() - t0)
                new = (int(ys[j]), int(xs[j]))
                snaps.append(f"{label} snapped from {c} to {new}: inside the inflated obstacle region")
                c = new
            cells.append(c)
        s, g = cells
        ny, nx = free.shape
        gc = {s: 0.0}
        par = {}
        heap = [(0.0, 0.0, s)]
        done = set()
        exp = 0
        while heap:
            _, d, c = heapq.heappop(heap)
            if c in done:
                continue
            done.add(c)
            if c == g:
                break
            exp += 1
            for dy, dx in _NEI:
                n = (c[0] + dy, c[1] + dx)
                if not (0 <= n[0] < ny and 0 <= n[1] < nx) or not free[n]:
                    continue
                if dy and dx and not (free[c[0] + dy, c[1]] and free[c[0], c[1] + dx]):
                    continue  # no corner cutting
                nd = d + (_SQ2 if dy and dx else 1.0)
                if nd < gc.get(n, math.inf):
                    gc[n], par[n] = nd, c
                    dyy, dxx = abs(n[0] - g[0]), abs(n[1] - g[1])
                    heapq.heappush(heap, (nd + (max(dyy, dxx) + (_SQ2 - 1) * min(dyy, dxx)), nd, n))
        if g not in done:
            return PlanResult(False, None, "no path at this inflation radius", snaps, time.perf_counter() - t0, exp)
        path = [g]
        while path[-1] in par:
            path.append(par[path[-1]])
        path.reverse()
        way = [path[0]]  # greedy line-of-sight shortcut
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not _line_free(free, path[i], path[j]):
                j -= 1
            way.append(path[j])
            i = j
        poses = []
        prev_yaw = None
        for idx, c in enumerate(way):
            x, y = grid.centre_of(*c)
            if idx < len(way) - 1:
                nx_, ny_ = grid.centre_of(*way[idx + 1])
                yaw = math.atan2(ny_ - y, nx_ - x)
            else:
                yaw = prev_yaw if prev_yaw is not None else start.yaw
            corner = prev_yaw is not None and abs(math.atan2(math.sin(yaw - prev_yaw), math.cos(yaw - prev_yaw))) > CORNER_MIN_RAD
            poses.append(RoutePose(Pose2D(x, y, yaw), rotate_here=corner, stop_here=corner or idx == len(way) - 1))
            prev_yaw = yaw
        route = Route(tuple(poses), {"planner": f"{self.name}_r{self.radius_m:.2f}", "map_label": grid.label})
        return PlanResult(True, route, "ok", snaps, time.perf_counter() - t0, exp)
