#!/usr/bin/env python3
"""Drive one route on the kinematic harness with the Session 16 stack and report where and why it stops.

HARNESS, NOT SIMULATOR: no physics, no legs, no policy. It exists so a follower/planner tuning question can be
answered in seconds instead of on a rented GPU box, and so the simulator run afterwards has a prediction to check.
Stops are counted exactly the way ``planning/eval/sim_metrics.stops_per_route`` counts them on the simulator record
(commanded all-zero runs of at least 0.3 s), so the two tables are comparable; each stop is also attributed to the
follower state and note that produced it (``stop pose reached``, ``heading error above threshold``, a recovery, ...).

    pixi run python scripts/harness_tour.py --grid data/scene/occupancy.npz --start 0,0,0 \\
        --waypoints "1.0,2.0;-3.0,1.5" --capabilities jeplo_adapted --out outputs/scratch/harness/r1

Outputs: ``plan.json`` (routes, legs, notes, events), ``stops.json`` (per-leg stops with their causes), and a one-line
per-leg summary on stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from planning.eval.sim_metrics import stops_per_route
from planning.global_planner.core.footprints import clearance_map
from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.config import footprint_from_config, load_planning_config
from planning.interfaces.factory import build_doors
from planning.interfaces.map_sources import GroundTruthMapSource
from planning.interfaces.types import Cmd, Footprint, GridMap, Pose2D
from planning.sim_tour import PlannedTourConfig, run_planned_tour
from planning.tests.harness.kinematic_sim import (
    HarnessConfig,
    KinematicRobot,
    rect_collides,
)

MIN_STOP_S = 0.3


class HarnessBackend:
    """The ``TourBackend`` protocol around ``KinematicRobot``, plus the harness's own wall test.

    The protocol has no collision channel, so the backend counts hits itself with ``rect_collides`` (the exact
    oriented-footprint vs occupied-cell test) and records the smallest clearance under the footprint centre. A tour
    that reaches its goals while touching the walls is not a pass, and the report says so instead of hiding it.
    """

    def __init__(self, caps, pose: Pose2D, grid: GridMap, footprint: Footprint, clearance: np.ndarray, seed: int = 0,
                 every_n_ticks: int = 2):
        self.robot = KinematicRobot(caps, pose, HarnessConfig(seed=seed), np.random.default_rng(seed))
        self.dt = 1.0 / caps.command_rate_hz
        self.grid, self.footprint, self.clearance = grid, footprint, clearance
        self.every_n_ticks = max(1, int(every_n_ticks))
        self.ticks = self.collisions = 0
        self.first_collision: dict | None = None
        self.min_clearance_m = math.inf

    def step(self, commands) -> None:
        c = commands[0]
        self.robot.step(c if isinstance(c, Cmd) else Cmd(c["vx"], c["vy"], c["wz"]), self.dt)
        self.ticks += 1
        p = self.robot.pose
        iy, ix = self.grid.cell_of(p.x, p.y)
        if self.grid.inside(iy, ix):
            self.min_clearance_m = min(self.min_clearance_m, float(self.clearance[iy, ix]))
        if self.ticks % self.every_n_ticks == 0 and rect_collides(self.grid, self.footprint, p):
            self.collisions += 1
            if self.first_collision is None:
                self.first_collision = {"tick": self.ticks, "x": round(p.x, 3), "y": round(p.y, 3),
                                        "yaw_deg": round(float(np.degrees(p.yaw)), 1)}

    def poses(self):
        p = self.robot.pose
        return [(p.x, p.y, p.yaw)]

    def falls(self):
        return [False]


def stop_events(rows: list[dict], dt: float, min_stop_s: float = MIN_STOP_S) -> list[dict]:
    """Every commanded-zero run of ``min_stop_s`` or more, with the state and note that produced it."""
    need = max(1, round(min_stop_s / dt))
    events, run = [], []
    for row in rows:
        zero = all(abs(float(row[k])) < 1e-3 for k in ("vx", "vy", "wz"))
        if zero:
            run.append(row)
            continue
        if len(run) >= need:
            events.append(_event(run, min_stop_s))
        run = []
    if len(run) >= need:
        events.append(_event(run, min_stop_s))
    return events


def _event(run: list[dict], min_stop_s: float) -> dict:
    first, last = run[0], run[-1]
    return {"t_start_s": round(float(first["t"]), 2), "duration_s": round(float(last["t"]) - float(first["t"]), 2),
            "status": first.get("status", ""), "note": first.get("note", ""), "goal_index": first.get("goal_index"),
            "x": round(float(first["x"]), 2), "y": round(float(first["y"]), 2),
            "yaw_deg": round(float(np.degrees(first["yaw"])), 1), "min_stop_s": min_stop_s}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", required=True, help="occupancy npz (grid, origin_xy, resolution_m)")
    parser.add_argument("--waypoints", required=True, help="x,y;x,y;... in the scene frame")
    parser.add_argument("--start", required=True, help="x,y[,yaw]")
    parser.add_argument("--capabilities", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--doors", default="grid_gap", choices=("grid_gap", "yaml", "none"))
    parser.add_argument("--planner", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-leg-time-s", type=float, default=90.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    cfg = load_planning_config(args.config)
    caps = load_capabilities(args.capabilities or cfg["capabilities"])
    fp = footprint_from_config(cfg)
    grid = GroundTruthMapSource(args.grid).get_map()
    doors = build_doors(cfg, grid, args.doors)
    goals = [tuple(float(v) for v in w.split(",")) for w in args.waypoints.split(";") if w.strip()]
    sx, sy, *syaw = (float(v) for v in args.start.split(","))
    pose = Pose2D(sx, sy, syaw[0] if syaw else 0.0)
    clearance = clearance_map(grid.occupied, grid.resolution_m)
    backend = HarnessBackend(caps, pose, grid, fp, clearance, args.seed)
    plan_cfg = PlannedTourConfig(max_leg_time_s=args.max_leg_time_s)

    result, plan_log = run_planned_tour(backend, grid, doors, goals, cfg, caps, planner_name=args.planner,
                                        config=plan_cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dt = plan_cfg.dt
    events = stop_events(list(result.rows), dt)
    per_leg = []
    for leg in plan_log["legs"]:
        idx = plan_log["legs"].index(leg)
        leg_events = [e for e in events if e["goal_index"] == idx]
        per_leg.append({**leg, "stop_events": len(leg_events),
                        "causes": sorted({f"{e['status']}: {e['note']}" for e in leg_events})})
    causes: dict[str, int] = {}
    for event in events:
        key = f"{event['status']}: {event['note']}"
        causes[key] = causes.get(key, 0) + 1
    summary = {
        "label": "harness, not simulator",
        "grid": args.grid, "planner": plan_log["planner"], "capabilities": caps.name,
        "start": [pose.x, pose.y, pose.yaw], "goals": [list(g) for g in goals],
        "reached": [bool(v) for v in result.reached],
        "time_s": round(float(result.duration_s), 2),
        "path_length_m": round(float(result.path_length_m), 3),
        "collisions": backend.collisions,
        "first_collision": backend.first_collision,
        "min_clearance_m": round(backend.min_clearance_m, 3) if math.isfinite(backend.min_clearance_m) else None,
        "footprint_radius_m": round(fp.circumscribed_radius_m, 3),
        "stops": stops_per_route(list(result.rows), dt),
        "stop_events": len(events),
        "stop_causes": causes,
        "legs": per_leg,
        "events": events,
        "notes": list(result.notes),
    }
    (out / "stops.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    (out / "plan.json").write_text(json.dumps({**plan_log, "label": "harness, not simulator",
                                               "capabilities": caps.name}, indent=1, default=float) + "\n",
                                   encoding="utf-8")
    reached = sum(1 for v in result.reached if v)
    print(f"[harness] {plan_log['planner']} / {caps.name}: {reached}/{len(goals)} goals, "
          f"{result.duration_s:.1f} s, {summary['stops']} stops, path {result.path_length_m:.1f} m, "
          f"collisions {backend.collisions}, min clearance {summary['min_clearance_m']} m "
          f"(harness, not simulator)", flush=True)
    for leg in per_leg:
        goal = leg.get("goal", "?")
        print(f"[harness]   leg {leg.get('goal_index', '?')} goal {goal}: reached={leg.get('reached')} "
              f"{leg.get('time_s', 0):.1f} s stops={leg.get('stop_events')} {leg.get('causes')}", flush=True)
    print(f"[harness] stop causes: {causes}", flush=True)
    return 0 if all(result.reached) else 1


if __name__ == "__main__":
    raise SystemExit(main())
