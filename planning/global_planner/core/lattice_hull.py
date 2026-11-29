"""lattice_hull: footprint-aware state-lattice (Hybrid A*-style) global planner.

Adapted from: Hybrid A* / state lattices (x, y, heading-bin search with motion primitives, 2D-Dijkstra heuristic) and
SCAN-Planner's yaw-aware whole-body collision checking (oriented footprint, checked per heading).
New in this repo: rotation-safe cells (in-place turns only where the circumscribed disc is free), door templates
(straight, fixed-heading motion in a zone around each door), capability-derived primitives, explicit corner routes.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Sequence

import numpy as np

from planning.global_planner.core.door_templates import DoorZones, build_door_zones
from planning.global_planner.core.footprints import (
    bin_of_heading,
    clearance_map,
    heading_of_bin,
    rotation_safe,
    valid_maps,
)
from planning.global_planner.core.primitives import build_primitives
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

_NEI8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def distance_to_goal(traversable: np.ndarray, goal_cell: tuple[int, int], resolution_m: float) -> np.ndarray:
    """8-connected Dijkstra from the goal cell (metres), ignoring heading. inf = unreachable."""
    ny, nx = traversable.shape
    dist = np.full((ny, nx), np.inf)
    gy, gx = goal_cell
    if not traversable[gy, gx]:
        return dist
    dist[gy, gx] = 0.0
    heap = [(0.0, gy, gx)]
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        for dy, dx in _NEI8:
            yy, xx = y + dy, x + dx
            if 0 <= yy < ny and 0 <= xx < nx and traversable[yy, xx]:
                nd = d + resolution_m * (1.4142135623730951 if dy and dx else 1.0)
                if nd < dist[yy, xx]:
                    dist[yy, xx] = nd
                    heapq.heappush(heap, (nd, yy, xx))
    return dist


def _zone_allows(ctx, iy: int, ix: int, k: int) -> bool:
    z = ctx.zones.zone_id[iy, ix]
    if z < 0 or k in ctx.zones.allowed_bins[z]:
        return True
    return (not ctx.zones.core[iy, ix]) and k in ctx.zones.pass_bins[z]


class _Context:
    """Everything derived from one (map, doors) pair; cached across plan() calls on the same map."""

    def __init__(self, grid: GridMap, doors: Sequence[Door], fp: Footprint, caps: Capabilities, p: dict):
        self.n_bins = int(p["heading_bins"])
        res = grid.resolution_m
        self.valid = valid_maps(grid.occupied, fp, res, self.n_bins)
        self.clearance = clearance_map(grid.occupied, res)
        self.rot_safe = rotation_safe(self.clearance, fp, float(p["rotation_safe_margin_m"]))
        self.zones: DoorZones = build_door_zones(grid, doors, fp, self.n_bins, float(p["door_zone_half_length_m"]),
                                                 float(p["rotation_safe_margin_m"]))
        self.prims = build_primitives(caps, res, self.n_bins, list(p["step_lengths_m"]))
        self.any_valid = self.valid.any(axis=0)
        # heuristic traversability: a pose needs at least the inscribed half-width free
        self.traversable = self.clearance >= 0.5 * fp.width_m - res


class LatticeHullPlanner:
    name = "lattice_hull"
    guarantees: frozenset[str] = frozenset({"footprint", "doors", "rotation_safe"})

    def __init__(self, footprint: Footprint, capabilities: Capabilities, params: dict):
        self.fp, self.caps, self.p = footprint, capabilities, dict(params)
        self._ctx_key = None
        self._ctx: _Context | None = None

    # -- context cache ------------------------------------------------------------------------
    def _context(self, grid: GridMap, doors: Sequence[Door]) -> _Context:
        key = (hash(grid.occupied.tobytes()), grid.shape, grid.resolution_m, tuple(grid.origin_xy),
               tuple((d.id, d.center, d.normal, d.width_m) for d in doors))
        if key != self._ctx_key:
            self._ctx, self._ctx_key = _Context(grid, doors, self.fp, self.caps, self.p), key
        return self._ctx

    # -- snapping -----------------------------------------------------------------------------
    def _snap_cell(self, grid: GridMap, ctx: _Context, cell: tuple[int, int], ok: np.ndarray, label: str,
                   log: list[str]) -> tuple[int, int] | None:
        iy, ix = cell
        if grid.inside(iy, ix) and ok[iy, ix]:
            return cell
        r_max = math.ceil(float(self.p["snap_radius_m"]) / grid.resolution_m)
        ys, xs = np.nonzero(ok)
        if len(ys) == 0:
            return None
        d2 = (ys - iy) ** 2 + (xs - ix) ** 2
        j = int(np.argmin(d2))
        if d2[j] > r_max * r_max:
            return None
        new = (int(ys[j]), int(xs[j]))
        log.append(f"{label} snapped from cell {cell} to {new} ({math.sqrt(d2[j]) * grid.resolution_m:.2f} m): "
                   f"footprint infeasible or outside map at the requested pose")
        return new

    # -- search -------------------------------------------------------------------------------
    def plan(self, grid: GridMap, start: Pose2D, goal: Pose2D, doors: Sequence[Door] = ()) -> PlanResult:
        res = self._plan(grid, start, goal, doors)
        if not res.success and doors and self.p.get("retry_without_doors", False):
            retry = self._plan(grid, start, goal, ())
            if retry.success:
                retry.snapped.append("door templates dropped: no route exists with them (door data may contain false doors)")
                retry.planning_time_s += res.planning_time_s
                return retry
        return res

    def _plan(self, grid: GridMap, start: Pose2D, goal: Pose2D, doors: Sequence[Door]) -> PlanResult:
        t0 = time.perf_counter()
        ctx = self._context(grid, doors)
        res, nb = grid.resolution_m, ctx.n_bins
        snaps: list[str] = []
        # prefer a start cell where the robot can also turn; fall back to any footprint-feasible cell
        start_ok = ctx.any_valid & ctx.rot_safe if (ctx.any_valid & ctx.rot_safe).any() else ctx.any_valid
        start_cell = grid.cell_of(start.x, start.y)
        scell = start_cell if (grid.inside(*start_cell) and ctx.any_valid[start_cell]) else self._snap_cell(
            grid, ctx, start_cell, start_ok, "start", snaps)
        gcell = self._snap_cell(grid, ctx, grid.cell_of(goal.x, goal.y), ctx.any_valid & ctx.traversable, "goal", snaps)
        if scell is None or gcell is None:
            return PlanResult(False, None, "start or goal has no feasible pose within the snap radius", snaps,
                              time.perf_counter() - t0)
        h_map = distance_to_goal(ctx.traversable, gcell, res)
        if not math.isfinite(h_map[scell]):
            return PlanResult(False, None, "goal unreachable (no obstacle-free 2D path)", snaps, time.perf_counter() - t0)

        k0 = bin_of_heading(start.yaw, nb) if math.isfinite(start.yaw) else 0
        if not ctx.valid[k0][scell] or not self._zone_ok(ctx, scell, k0):
            options = [k for k in range(nb) if ctx.valid[k][scell] and self._zone_ok(ctx, scell, k)]
            if not options:
                return PlanResult(False, None, "no heading is feasible at the start cell", snaps, time.perf_counter() - t0)
            k0 = min(options, key=lambda k: min((k - k0) % nb, (k0 - k) % nb))
            snaps.append(f"start heading snapped to bin {k0}: requested heading infeasible at the start cell")
        goal_bin = bin_of_heading(goal.yaw, nb) if math.isfinite(goal.yaw) else None
        rot_pen = float(self.p["rotation_penalty"])
        prox_r, prox_w = float(self.p["proximity_radius_m"]), float(self.p["proximity_weight"])
        gh_w = float(self.p["goal_heading_weight"])
        max_exp = int(self.p["max_expansions"])

        def h(cell: tuple[int, int], k: int) -> float:
            v = h_map[cell]
            if goal_bin is not None and cell == gcell and ctx.rot_safe[cell]:
                v += gh_w * rot_pen * min((k - goal_bin) % nb, (goal_bin - k) % nb)
            return v

        start_s = (scell[0], scell[1], k0)
        g_cost = {start_s: 0.0}
        parent: dict = {}
        heap = [(h(scell, k0), 0.0, start_s)]
        closed: set = set()
        expansions = 0
        goal_state = None
        while heap:
            _, g, s = heapq.heappop(heap)
            if s in closed:
                continue
            closed.add(s)
            iy, ix, k = s
            if (iy, ix) == gcell and (goal_bin is None or k == goal_bin or not ctx.rot_safe[iy, ix]):
                goal_state = s
                break
            expansions += 1
            if expansions > max_exp:
                break
            in_zone = ctx.zones.zone_id[iy, ix] >= 0
            for prim in ctx.prims[k]:
                if prim.kind == "forward":
                    t = self._forward(ctx, grid, s, prim)
                    if t is None:
                        continue
                    step_cost = prim.length_m + prox_w * prim.length_m * max(
                        0.0, (prox_r - ctx.clearance[t[0], t[1]]) / prox_r)
                else:
                    if in_zone or not ctx.rot_safe[iy, ix]:
                        continue
                    k2 = (k + prim.d_bin) % nb
                    if not ctx.valid[k2][iy, ix]:
                        continue
                    t = (iy, ix, k2)
                    step_cost = rot_pen
                if t in closed:
                    continue
                ng = g + step_cost
                if ng < g_cost.get(t, math.inf):
                    g_cost[t] = ng
                    parent[t] = s
                    heapq.heappush(heap, (ng + h((t[0], t[1]), t[2]), ng, t))
        elapsed = time.perf_counter() - t0
        if goal_state is None:
            return PlanResult(False, None, "search exhausted or expansion limit reached", snaps, elapsed, expansions)
        states = [goal_state]
        while states[-1] in parent:
            states.append(parent[states[-1]])
        states.reverse()
        route = self._to_route(grid, ctx, states, start, goal)
        return PlanResult(True, route, "ok", snaps, elapsed, expansions)

    @staticmethod
    def _zone_ok(ctx: _Context, cell: tuple[int, int], k: int) -> bool:
        return _zone_allows(ctx, cell[0], cell[1], k)

    def _forward(self, ctx: _Context, grid: GridMap, s, prim):
        iy, ix, k = s
        ny, nx = grid.shape
        n = max(abs(prim.dx), abs(prim.dy))
        valid_k, zid = ctx.valid[k], ctx.zones.zone_id
        for i in range(1, n + 1):  # swept check at every cell step along the primitive
            yy = iy + round(prim.dy * i / n)
            xx = ix + round(prim.dx * i / n)
            if not (0 <= yy < ny and 0 <= xx < nx) or not valid_k[yy, xx]:
                return None
            if zid[yy, xx] >= 0 and not _zone_allows(ctx, yy, xx, k):
                return None
        return (iy + prim.dy, ix + prim.dx, k)

    # -- route ---------------------------------------------------------------------------------
    def _to_route(self, grid: GridMap, ctx: _Context, states: list, start: Pose2D, goal: Pose2D) -> Route:
        nb = ctx.n_bins
        names = ctx.zones.door_ids
        pts = []  # (iy, ix, k_depart, rotated_here, door)
        for i, (iy, ix, k) in enumerate(states):
            z = ctx.zones.zone_id[iy, ix]
            on_door = z >= 0 and k in ctx.zones.allowed_bins[z]  # pass-by poses in the outer band are not door segments
            pts.append([iy, ix, k, False, names[z] if on_door else ""])
            if i > 0 and states[i - 1][:2] == (iy, ix) and states[i - 1][2] != k:
                pts[-1][3] = True
        # collapse: keep a pose where heading changes (rotation), where door membership changes, first and last
        keep = []
        for i, p in enumerate(pts):
            prev_same_cell = i > 0 and pts[i - 1][:2] == p[:2]
            if prev_same_cell:
                keep[-1] = p  # rotation chain at one cell: keep the final heading
                keep[-1][3] = True
                continue
            keep.append(p)
        # drop interior points on straight same-heading, same-door runs (long straights stay long)
        out = []
        for i, p in enumerate(keep):
            if 0 < i < len(keep) - 1:
                a, b = keep[i - 1], keep[i + 1]
                if (p[2] == a[2] == b[2] and not p[3] and p[4] == a[4] == b[4]):
                    continue
            out.append(p)
        poses = []
        for i, (iy, ix, k, rot, door) in enumerate(out):
            x, y = grid.centre_of(iy, ix)
            last = i == len(out) - 1
            poses.append(RoutePose(Pose2D(x, y, heading_of_bin(k, nb)), rotate_here=rot, stop_here=rot or last,
                                   door_segment=door))
        # a pose's yaw is its DEPARTURE heading; a first pose that needs turning to leave is flagged
        return Route(tuple(poses), {"planner": self.name, "heading_bins": nb, "map_label": grid.label})
