"""astar_se2_simple: a deliberately plain second global backend (swappability proof).

8 heading bins, one forward step length, in-place rotation allowed wherever the footprint fits at both headings,
no clearance cost, no rotation-safe cells, no door templates. Own search code (no shared engine with lattice_hull);
shares only footprint masks.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Sequence

import numpy as np

from planning.global_planner.core.footprints import (
    bin_of_heading,
    heading_of_bin,
    valid_maps,
)
from planning.global_planner.core.primitives import lattice_offset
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


class AStarSE2SimplePlanner:
    name = "astar_se2_simple"
    guarantees: frozenset[str] = frozenset({"footprint"})

    def __init__(self, footprint: Footprint, capabilities: Capabilities, params: dict):
        if not capabilities.inplace_rotation_allowed:
            raise ValueError("astar_se2_simple needs in-place rotation")
        self.fp, self.p = footprint, dict(params)
        self.nb = int(params["heading_bins"])
        self._key = None
        self._valid = None
        self._speed_ok = capabilities.tight_speed >= capabilities.min_nonzero_speed

    def _valid_maps(self, grid: GridMap) -> np.ndarray:
        key = (hash(grid.occupied.tobytes()), grid.shape, grid.resolution_m)
        if key != self._key:
            self._valid = valid_maps(grid.occupied, self.fp, grid.resolution_m, self.nb,
                                     float(self.p["clearance_margin_m"]))
            self._key = key
        return self._valid

    def plan(self, grid: GridMap, start: Pose2D, goal: Pose2D, doors: Sequence[Door] = ()) -> PlanResult:
        t0 = time.perf_counter()
        valid = self._valid_maps(grid)
        any_valid = valid.any(axis=0)
        ny, nx = any_valid.shape
        res = grid.resolution_m
        snaps: list[str] = []
        cells = []
        for label, p in (("start", start), ("goal", goal)):
            c = grid.cell_of(p.x, p.y)
            if not (grid.inside(*c) and any_valid[c]):
                ys, xs = np.nonzero(any_valid)
                if len(ys) == 0:
                    return PlanResult(False, None, "no feasible cell", snaps, time.perf_counter() - t0)
                d2 = (ys - c[0]) ** 2 + (xs - c[1]) ** 2
                j = int(np.argmin(d2))
                if math.sqrt(d2[j]) * res > float(self.p["snap_radius_m"]):
                    return PlanResult(False, None, f"{label} has no feasible cell within the snap radius", snaps,
                                      time.perf_counter() - t0)
                new = (int(ys[j]), int(xs[j]))
                snaps.append(f"{label} snapped from {c} to {new}: footprint infeasible at requested pose")
                c = new
            cells.append(c)
        s, g = cells
        k0 = bin_of_heading(start.yaw, self.nb) if math.isfinite(start.yaw) else 0
        if not valid[k0][s]:
            k0 = int(np.argmax(valid[:, s[0], s[1]]))
            snaps.append(f"start heading snapped to bin {k0}")
        offs = [lattice_offset(heading_of_bin(k, self.nb), float(self.p["step_m"]), res) or (0, 0) for k in range(self.nb)]
        start_s = (s[0], s[1], k0)
        gc = {start_s: 0.0}
        par = {}
        heap = [(math.hypot(g[0] - s[0], g[1] - s[1]) * res, 0.0, start_s)]
        done = set()
        exp, goal_s = 0, None
        while heap:
            _, d, st = heapq.heappop(heap)
            if st in done:
                continue
            done.add(st)
            iy, ix, k = st
            if (iy, ix) == g:
                goal_s = st
                break
            exp += 1
            if exp > int(self.p["max_expansions"]):
                break
            dx, dy = offs[k]
            nbrs = []
            ty, tx = iy + dy, ix + dx
            if (dx or dy) and 0 <= ty < ny and 0 <= tx < nx and all(
                    valid[k][iy + round(dy * i / max(abs(dx), abs(dy))), ix + round(dx * i / max(abs(dx), abs(dy)))]
                    for i in range(1, max(abs(dx), abs(dy)) + 1)):
                nbrs.append(((ty, tx, k), math.hypot(dx, dy) * res))
            for db in (1, -1):
                k2 = (k + db) % self.nb
                if valid[k2][iy, ix]:
                    nbrs.append(((iy, ix, k2), 0.2))
            for n, c in nbrs:
                if n in done:
                    continue
                nd = d + c
                if nd < gc.get(n, math.inf):
                    gc[n], par[n] = nd, st
                    heapq.heappush(heap, (nd + math.hypot(g[0] - n[0], g[1] - n[1]) * res, nd, n))
        if goal_s is None:
            return PlanResult(False, None, "search exhausted or expansion limit reached", snaps,
                              time.perf_counter() - t0, exp)
        seq = [goal_s]
        while seq[-1] in par:
            seq.append(par[seq[-1]])
        seq.reverse()
        pts: list[list] = []
        for i, (iy, ix, k) in enumerate(seq):
            if i > 0 and seq[i - 1][:2] == (iy, ix):
                pts[-1] = [iy, ix, k, True]
            else:
                pts.append([iy, ix, k, False])
        keep = [p for i, p in enumerate(pts) if not (0 < i < len(pts) - 1 and p[2] == pts[i - 1][2] == pts[i + 1][2]
                                                    and not p[3])]
        poses = []
        for i, (iy, ix, k, rot) in enumerate(keep):
            x, y = grid.centre_of(iy, ix)
            poses.append(RoutePose(Pose2D(x, y, heading_of_bin(k, self.nb)), rotate_here=rot,
                                   stop_here=rot or i == len(keep) - 1))
        return PlanResult(True, Route(tuple(poses), {"planner": self.name, "map_label": grid.label}), "ok", snaps,
                          time.perf_counter() - t0, exp)
