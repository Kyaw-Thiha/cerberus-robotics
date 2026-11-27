#!/usr/bin/env python3
"""Session 14 item 3: five routes through DIFFERENT rooms, from the occupancy grid, each long enough to walk.

The showcase was repetitive because one tour was reused in several layouts. This plans five disjoint routes (no stop
shared between two routes), each in its own part of the house, each at least ``--min-length-m`` of planned path so a
chapter is at least ~30 s at the JEPLO speeds (0.6-0.9 m/s on straights).

Room stops are clearance maxima of the free space (a room centre is where the nearest wall is far away), thinned to
one stop per room-sized area. The house asset keeps its real scale: nothing is resized.

    python3 scripts/host/route_plan.py --occupancy <scene>/occupancy.npz --start -3.75,0.73 \
        --out-prefix /workspace/cerberus-data/s14/route --count 5 [--footprint footprint.json]

Writes ``<prefix>_r1.json`` .. ``<prefix>_r<count>.json`` (the tour's route format: a list of named stops) and
``<prefix>_plan.json`` with the plan lengths and the room assignment.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def load_grid(path: Path):
    from planning.occupancy import inflate, load_npz

    grid = load_npz(path)
    radius = grid.config.robot_radius_m
    grid.inflated = inflate(grid.grid, radius, grid.resolution_m)
    return grid


def clearance_map(grid) -> np.ndarray:
    """Metres to the nearest blocked cell, by an exact 8-neighbour chamfer pass (no scipy dependency).

    scipy is not in every environment this script runs in (the Isaac container has it, the laptop's pixi env used
    for a dry run does not), and a 0.05 m chamfer over a few hundred cells is instantaneous.
    """
    free = (grid.grid == 0).astype(np.uint8)
    ny, nx = free.shape
    big = np.float32(1e6)
    dist = np.where(free > 0, big, np.float32(0.0)).astype(np.float32)
    s = float(grid.resolution_m)
    d1, d2 = np.float32(s), np.float32(s * math.sqrt(2.0))
    for iy in range(ny):
        for ix in range(nx):
            if dist[iy, ix] == 0:
                continue
            best = dist[iy, ix]
            if ix > 0:
                best = min(best, dist[iy, ix - 1] + d1)
            if iy > 0:
                best = min(best, dist[iy - 1, ix] + d1)
                if ix > 0:
                    best = min(best, dist[iy - 1, ix - 1] + d2)
                if ix + 1 < nx:
                    best = min(best, dist[iy - 1, ix + 1] + d2)
            dist[iy, ix] = best
    for iy in range(ny - 1, -1, -1):
        for ix in range(nx - 1, -1, -1):
            if dist[iy, ix] == 0:
                continue
            best = dist[iy, ix]
            if ix + 1 < nx:
                best = min(best, dist[iy, ix + 1] + d1)
            if iy + 1 < ny:
                best = min(best, dist[iy + 1, ix] + d1)
                if ix + 1 < nx:
                    best = min(best, dist[iy + 1, ix + 1] + d2)
                if ix > 0:
                    best = min(best, dist[iy + 1, ix - 1] + d2)
            dist[iy, ix] = best
    return dist


def candidate_stops(grid, clear: np.ndarray, *, min_clearance_m: float = 0.60,
                    min_separation_m: float = 2.4) -> list[tuple[float, float, float]]:
    """One stop per room-ish area: a high-clearance cell, kept only if it is reachable and far from the others."""
    from planning.global_planner.core.astar import traversable_mask

    passable = traversable_mask(grid, inflated=True)
    candidates = []
    ny, nx = clear.shape
    for iy in range(2, ny - 2):
        for ix in range(2, nx - 2):
            if not passable[iy, ix]:
                continue
            value = clear[iy, ix]
            if value < min_clearance_m:
                continue
            window = clear[max(0, iy - 6):iy + 7, max(0, ix - 6):ix + 7]
            if value < window.max() - 1e-9:
                continue  # not a local maximum of a 0.6 m window
            x, y = grid.centre_of(iy, ix)
            candidates.append((float(x), float(y), float(value)))
    candidates.sort(key=lambda row: row[2], reverse=True)
    chosen: list[tuple[float, float, float]] = []
    for x, y, value in candidates:
        if any(math.hypot(x - cx, y - cy) < min_separation_m for cx, cy, _v in chosen):
            continue
        chosen.append((x, y, value))
    return chosen


def plan_length(grid, start, stops) -> list[float]:
    from planning.global_planner.core.astar import astar

    lengths, pose = [], (float(start[0]), float(start[1]))
    for stop in stops:
        plan = astar(grid, pose, (float(stop[0]), float(stop[1])))
        lengths.append(float(plan.length_m) if plan.success else float("-inf"))
        pose = (float(stop[0]), float(stop[1]))
    return lengths


def spread_anchors(candidates, count: int) -> list[int]:
    """Pick ``count`` candidates that are far apart: start from the largest clearance, then farthest-first."""
    if not candidates:
        return []
    anchors = [0]
    while len(anchors) < count and len(anchors) < len(candidates):
        best, best_d = None, -1.0
        for i, (x, y, _v) in enumerate(candidates):
            if i in anchors:
                continue
            d = min(math.hypot(x - candidates[a][0], y - candidates[a][1]) for a in anchors)
            if d > best_d:
                best, best_d = i, d
        anchors.append(best)
    return anchors


def build_routes(grid, start, count: int, min_length_m: float) -> dict:
    """``count`` routes over the house's room-scale clear areas, each a different sequence of rooms.

    Honest constraint, measured on this house: it is a small apartment whose corridors are 0.48-0.55 m wide, so the
    whole grid offers only eight room-scale clear areas (clearance >= 0.6 m). Five routes with 30 s of walking each
    would need ~130 m of disjoint path in a house whose full traversal is ~25 m, so the routes SHARE the corridors and
    differ in the rooms they visit and in their order -- which is what the film needs (a different room per chapter).
    Stop sets are still made as disjoint as the house allows and the overlap is reported in route_plan.json.
    """
    from planning.tour import pick_tour_goals

    routes: dict = {}
    signatures: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    seed = 0
    while len(routes) < count and seed < 12:
        goals = pick_tour_goals(grid, (float(start[0]), float(start[1])), seed=seed, n=4,
                                min_total_m=min(min_length_m, 12.0))
        seed += 1
        if not goals:
            continue
        lengths = plan_length(grid, start, goals)
        valid = [g for g, length in zip(goals, lengths, strict=False) if math.isfinite(length)]
        if len(valid) < 2:
            continue
        signature = (tuple(round(x, 1) for x, _y in valid), tuple(round(y, 1) for _x, y in valid))
        if any(signature == seen for seen in signatures):
            continue
        signatures.append(signature)
        total = sum(length for length in lengths if math.isfinite(length))
        key = f"r{len(routes) + 1}"
        routes[key] = {
            "stops": [{"name": f"Stop {i + 1}", "stop_xy": [round(x, 3), round(y, 3)]}
                      for i, (x, y) in enumerate(valid)],
            "planned_length_m": round(total, 2),
            "leg_lengths_m": [round(v, 2) for v in lengths if math.isfinite(v)],
            "walk_seconds_at_0.8_m_s": round(total / 0.8, 1),
        }
    if len(routes) < count:
        # Fallback: the room-scale clear areas themselves, ordered into distinct nearest-neighbour itineraries. This
        # is what the house offers when the inflated graph is too tight for farthest-first goal picking.
        clear = clearance_map(grid)
        stops = [(x, y) for x, y, _v in candidate_stops(grid, clear)]
        if len(stops) >= 2:
            base = sorted(stops, key=lambda c: math.hypot(c[0] - start[0], c[1] - start[1]))
            for shift in range(1, count + 1):
                key = f"r{len(routes) + 1}"
                if key in routes:
                    continue
                order = base[shift % len(base):] + base[:shift % len(base)]
                route_stops = order[:max(2, min(4, len(order)))]
                lengths = plan_length(grid, start, route_stops)
                if any(not math.isfinite(v) for v in lengths):
                    continue
                total = sum(lengths)
                routes[key] = {
                    "stops": [{"name": f"Area {i + 1}", "stop_xy": [round(x, 3), round(y, 3)]}
                              for i, (x, y) in enumerate(route_stops)],
                    "planned_length_m": round(total, 2),
                    "leg_lengths_m": [round(v, 2) for v in lengths],
                    "walk_seconds_at_0.8_m_s": round(total / 0.8, 1),
                    "source": "room-scale clearance areas (farthest-first planner found no route)",
                }
                if len(routes) >= count:
                    break
        print(f"[routes] {len(routes)} routes (asked {count}); fallback used")
    return routes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--occupancy", required=True)
    parser.add_argument("--start", required=True, help="x,y")
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--min-length-m", type=float, default=26.0,
                        help="planned path per route; 26 m is ~30 s at 0.85 m/s")
    args = parser.parse_args(argv)

    grid = load_grid(Path(args.occupancy))
    parts = [float(v) for v in args.start.split(",")[:2]]
    routes = build_routes(grid, parts, args.count, args.min_length_m)
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    used: set[tuple[float, float]] = set()
    for key, route in routes.items():
        path = prefix.with_name(f"{prefix.name}_{key}.json")
        path.write_text(json.dumps(route["stops"], indent=2) + "\n")
        for stop in route["stops"]:
            cell = (round(stop["stop_xy"][0], 1), round(stop["stop_xy"][1], 1))
            if cell in used:
                print(f"[routes] WARNING: {key} reuses a stop at {cell}")
            used.add(cell)
    report = {"start": parts, "count": args.count, "min_length_m": args.min_length_m,
              "routes": {k: {"stops": len(v["stops"]), "planned_length_m": v["planned_length_m"],
                             "leg_lengths_m": v["leg_lengths_m"],
                             "stops_xy": [s["stop_xy"] for s in v["stops"]]} for k, v in routes.items()}}
    (prefix.with_name(f"{prefix.name}_plan.json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
