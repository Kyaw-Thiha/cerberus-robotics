#!/usr/bin/env python3
"""Item 1c: does the trip route still fit the REAL footprint, and do the planned paths keep clearance?

Reads the same occupancy ``npz`` the planner uses plus the footprint JSON, then:

1. inflates the grid with ``footprint.radius_m`` (instead of the 0.25 m default) and reports how many free cells
   the robot loses;
2. classifies every doorway throat (a free cell whose clearance is below the radius) -- these are the passages the
   bigger footprint closes, reported by position and width, never silently dropped;
3. plans every leg of a route (or a start/goal pair) with the distance-transform cost and checks that every drawn
   path cell keeps clearance >= the footprint radius.

Exit 0 when every leg plans and every path cell is clear at that radius; exit 1 otherwise (the caller decides).

Usage:
  python3 scripts/host/plan_clearance_check.py --grid <scene>/occupancy.npz --footprint footprint.json \
      --route <scene>/route_s9.json --out plan_check.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from planning.footprint import Footprint, clearance_field
from planning.global_planner.core.astar import astar, traversable_mask
from planning.occupancy import load_npz


def doorway_throats(clearance: np.ndarray, radius_m: float, origin_xy, resolution_m: float) -> list[dict]:
    """Free cells whose clearance is below ``radius_m``: passages a disc of that radius cannot use."""
    below = (clearance > 0.0) & (clearance < radius_m)
    ys, xs = np.nonzero(below)
    out = []
    for iy, ix in zip(ys, xs):
        x = origin_xy[0] + (ix + 0.5) * resolution_m
        y = origin_xy[1] + (iy + 0.5) * resolution_m
        out.append({"xy": [round(float(x), 2), round(float(y), 2)],
                    "clearance_m": round(float(clearance[iy, ix]), 3),
                    "width_m": round(float(2.0 * clearance[iy, ix]), 3)})
    return out


def snap_to_clearance(grid, xy, clearance, radius_m: float, *, search_m: float = 1.2):
    """Nearest cell to ``xy`` that is FREE and outside the inflated mask (within ``search_m``)."""
    iy0, ix0 = grid.cell_of(*xy)
    r = int(round(search_m / grid.resolution_m))
    best = None
    for iy in range(max(0, iy0 - r), min(grid.shape[0], iy0 + r + 1)):
        for ix in range(max(0, ix0 - r), min(grid.shape[1], ix0 + r + 1)):
            inflated = grid.inflated[iy, ix] if grid.inflated is not None else clearance[iy, ix] < radius_m
            if grid.grid[iy, ix] != 0 or inflated:
                continue
            cx, cy = grid.centre_of(iy, ix)
            d = (cx - xy[0]) ** 2 + (cy - xy[1]) ** 2
            if best is None or d < best[0]:
                best = (d, cx, cy)
    if best is None:
        return None
    return (best[1], best[2])


def check_route(grid, footprint: Footprint, goals, start, *, radius_override: float | None = None,
                snap: bool = False) -> dict:
    from planning.occupancy import inflate

    radius = float(radius_override) if radius_override is not None else footprint.radius_m
    clearance = clearance_field(grid.grid, grid.resolution_m)
    free_before = int((grid.grid == 0).sum())
    grid.inflated = inflate(grid.grid, radius, grid.resolution_m)
    free_after = int(traversable_mask(grid).sum())
    throats = doorway_throats(clearance, radius, grid.origin_xy, grid.resolution_m)

    snapped = []
    if snap:
        new_goals = []
        for goal in goals:
            moved = snap_to_clearance(grid, goal, clearance, radius)
            if moved is None:
                snapped.append({"from": list(goal), "to": None})
                new_goals.append(goal)
            else:
                snapped.append({"from": [round(float(goal[0]), 2), round(float(goal[1]), 2)],
                                "to": [round(float(moved[0]), 2), round(float(moved[1]), 2)],
                                "shift_m": round(math.hypot(moved[0] - goal[0], moved[1] - goal[1]), 2)})
                new_goals.append(moved)
        goals = new_goals
        start_moved = snap_to_clearance(grid, start, clearance, radius)
        if start_moved is not None:
            start = start_moved

    cost = np.exp(-clearance / 0.5)
    legs = []
    pose = start
    ok = True
    for index, goal in enumerate(goals):
        plan = astar(grid, pose, goal, cell_cost=cost, cost_weight=2.0)
        leg = {"leg": index, "goal": [round(float(goal[0]), 2), round(float(goal[1]), 2)],
               "planned": bool(plan.success), "length_m": round(float(plan.length_m), 2),
               "reason": plan.reason}
        if plan.success:
            mins = []
            for x, y in plan.path:
                iy, ix = grid.cell_of(x, y)
                if grid.inside(iy, ix):
                    mins.append(float(clearance[iy, ix]))
            leg["min_clearance_on_path_m"] = round(min(mins), 3) if mins else None
            leg["path_cells_below_radius"] = int(sum(1 for m in mins if m < radius - 1e-9))
            ok = ok and leg["path_cells_below_radius"] == 0
            pose = goal
        else:
            ok = False
        legs.append(leg)

    return {
        "footprint_radius_m": round(radius, 3),
        "free_cells_before": free_before,
        "free_cells_after_inflation": free_after,
        "free_cell_loss": free_before - free_after,
        "doorway_throats_below_radius": len(throats),
        "throat_examples": throats[:12],
        "cost_weight": 2.0,
        "snapped_stops": snapped,
        "legs": legs,
        "all_legs_plan": all(leg["planned"] for leg in legs),
        "all_paths_keep_radius": ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", required=True)
    parser.add_argument("--footprint", required=True)
    parser.add_argument("--route", default=None, help="rooms.json: [{name, stop_xy}, ...]")
    parser.add_argument("--start", default=None, help="x,y when --route is omitted")
    parser.add_argument("--goal", default=None, help="x,y when --route is omitted")
    parser.add_argument("--radius", type=float, default=None, help="override the inflation radius (m)")
    parser.add_argument("--snap", action="store_true", help="move each stop to the nearest cell that keeps the radius")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    grid = load_npz(Path(args.grid))
    fp = Footprint.from_json(json.loads(Path(args.footprint).read_text(encoding="utf-8")))
    if args.route:
        rooms = json.loads(Path(args.route).read_text(encoding="utf-8"))
        goals = [tuple(float(v) for v in room["stop_xy"]) for room in rooms]
        start = tuple(float(v) for v in (rooms[0].get("start_xy") or goals[0]))
    else:
        if not (args.start and args.goal):
            parser.error("pass --route or --start x,y --goal x,y")
        start = tuple(float(v) for v in args.start.split(","))
        goals = [tuple(float(v) for v in args.goal.split(","))]

    report = check_route(grid, fp, goals, start, radius_override=args.radius, snap=args.snap)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["all_legs_plan"] and report["all_paths_keep_radius"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
