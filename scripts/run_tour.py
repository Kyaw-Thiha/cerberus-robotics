#!/usr/bin/env python3
"""Plan and drive a tour with the Session 16 planning stack and write the commands/trajectory for the simulator pipeline.

    pixi run python scripts/run_tour.py --planner lattice_hull --capabilities jeplo --scene house_b \
        --goals 5 --seed 0 --out outputs/scratch/tours/s16_house_b

``--planner`` is any registered global backend (planning/interfaces/registry.py), ``--capabilities`` a name in
configs/capabilities, ``--scene`` a harness map (house, house_b, corridor_house, two_rooms, open_room) or a path to an
occupancy npz. The tour is run through the task state machine (retries, replans) and the kinematic harness. HARNESS,
NOT SIMULATOR: the written ``commands.npz`` is what the simulator pipeline replays (Track C verifies that on the
physics robot); nothing here is a simulator result.

Outputs: ``plan.json`` (labels, routes with flags, doors, events), ``commands.npz`` (t, x, y, yaw, cmd), ``report.json``.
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

from planning.eval.planner_comparison import make_pairs  # noqa: E402
from planning.global_planner.core.footprints import clearance_map  # noqa: E402
from planning.interfaces.capabilities import load_capabilities  # noqa: E402
from planning.interfaces.config import footprint_from_config, load_planning_config  # noqa: E402
from planning.interfaces.factory import build_doors, build_global_planner, build_local_planner  # noqa: E402
from planning.interfaces.map_sources import GroundTruthMapSource  # noqa: E402
from planning.interfaces.registry import GLOBAL_PLANNERS  # noqa: E402
from planning.interfaces.types import Pose2D  # noqa: E402
from planning.task_orchestrator.core.state_machine import TaskStateMachine  # noqa: E402
from planning.tests.harness.kinematic_sim import HarnessConfig, run_episode  # noqa: E402
from planning.tests.harness.maps import get_map  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planner", default=None, help=f"global backend ({', '.join(GLOBAL_PLANNERS.available())}); default from config")
    ap.add_argument("--capabilities", default=None, help="capability config name; default from config")
    ap.add_argument("--scene", default="house_b")
    ap.add_argument("--config", default=None, help="planning config yaml (default configs/planning/default.yaml)")
    ap.add_argument("--goals", type=int, default=4, help="seeded goals when --waypoints is not given")
    ap.add_argument("--waypoints", default=None, help="x,y;x,y;... (overrides --goals)")
    ap.add_argument("--start", default=None, help="x,y,yaw (default: a seeded roomy cell)")
    ap.add_argument("--doors", default=None, choices=["yaml", "grid_gap", "none"], help="door provider override")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/scratch/tours/s16_tour")
    return ap


def load_scene(name: str):
    if name.endswith(".npz"):
        return GroundTruthMapSource(name).get_map(), None
    grid, doors = get_map(name)
    return grid, doors


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_planning_config(args.config)
    caps = load_capabilities(args.capabilities or cfg["capabilities"])
    fp = footprint_from_config(cfg)
    grid, doors = load_scene(args.scene)
    if doors is None or args.doors:
        doors = build_doors(cfg, grid, args.doors)
    planner = build_global_planner(cfg, caps, args.planner)
    clr = clearance_map(grid.occupied, grid.resolution_m)

    if args.waypoints:
        goals = [tuple(float(v) for v in w.split(",")) for w in args.waypoints.split(";")]
        pairs = make_pairs(grid, 1, args.seed)
        start = Pose2D(*[float(v) for v in args.start.split(",")]) if args.start else pairs[0][0]
    else:
        pairs = make_pairs(grid, args.goals, args.seed)
        start = Pose2D(*[float(v) for v in args.start.split(",")]) if args.start else pairs[0][0]
        goals = [(g.x, g.y) for _, g in pairs]
    steps = [{"type": "navigate", "goal": list(g)} for g in goals]

    state = {"pose": start, "t": 0.0}
    log: dict = {"routes": [], "events": [], "legs": []}
    traces: dict[str, list] = {k: [] for k in ("t", "x", "y", "yaw", "vx", "vy", "wz")}
    hcfg = HarnessConfig(seed=args.seed)

    def navigate(step: dict) -> bool:
        goal = Pose2D(step["goal"][0], step["goal"][1], float("nan"))
        res = planner.plan(grid, state["pose"], goal, doors)
        log["events"] += [f"plan: {n}" for n in res.snapped]
        if not res.success:
            log["events"].append(f"plan failed to {step['goal']}: {res.reason}")
            return False
        route = res.route
        log["routes"].append([{"x": p.pose.x, "y": p.pose.y, "yaw": p.pose.yaw, "rotate_here": p.rotate_here,
                               "stop_here": p.stop_here, "door_segment": p.door_segment} for p in route.poses])
        first = route.poses[0].pose
        route_start = Pose2D(state["pose"].x, state["pose"].y, state["pose"].yaw)
        local = build_local_planner(cfg, caps)
        ep = run_episode(grid, fp, caps, _with_start(route, route_start), local,
                         HarnessConfig(max_time_s=40.0 + 4.0 * route.length_m, seed=hcfg.seed + len(log["legs"])),
                         replan=lambda pose, g=goal: (lambda r: r.route if r.success else None)(planner.plan(grid, pose, g, doors)),
                         clearance=clr, keep_trace=True)
        del first
        n = len(ep.trace["t"])
        if n:
            for k in ("x", "y", "yaw", "vx", "vy", "wz"):
                traces[k] += ep.trace[k]
            traces["t"] += [state["t"] + t for t in ep.trace["t"]]
            state["t"] += ep.trace["t"][-1]
            state["pose"] = Pose2D(ep.trace["x"][-1], ep.trace["y"][-1], ep.trace["yaw"][-1])
        log["legs"].append({"goal": step["goal"], "success": ep.success, "reason": ep.reason, "time_s": ep.time_s,
                            "stops": ep.n_stops, "gap_ticks": ep.gap_ticks, "replans": ep.replans})
        log["events"] += getattr(local, "stuck_events", [])
        return ep.success

    machine = TaskStateMachine(int(cfg["task"]["max_retries"]), cfg["task"]["on_failure"])
    report = machine.run(steps, navigate)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"label": "harness, not simulator", "planner": args.planner or cfg["global_planner"],
            "capabilities": caps.name, "capabilities_response_source": caps.response.source, "scene": args.scene,
            "map_source": grid.label, "doors": [d.__dict__ for d in doors],
            "footprint": {"length_m": fp.length_m, "width_m": fp.width_m}, "seed": args.seed,
            "start": [start.x, start.y, start.yaw]}
    (out / "plan.json").write_text(json.dumps({**meta, **log}, indent=1, default=float))
    (out / "report.json").write_text(json.dumps({**meta, **report}, indent=1, default=float))
    np.savez_compressed(out / "commands.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in traces.items()},
                        cmd=np.stack([traces["vx"], traces["vy"], traces["wz"]], 1).astype(np.float32),
                        label=np.array("harness, not simulator"))
    ok = sum(s["status"] == "succeeded" for s in report["steps"])
    print(f"{meta['planner']} / {caps.name} / {args.scene} ({grid.label} map): {ok}/{len(steps)} goals reached; "
          f"{state['t']:.0f} s simulated (harness, not simulator); wrote {out}")
    return 0 if report["success"] else 1


def _with_start(route, start: Pose2D):
    """Route whose first pose is the robot's actual pose (the previous leg ended there)."""
    from planning.interfaces.types import Route, RoutePose
    first = route.poses[0]
    return Route((RoutePose(Pose2D(start.x, start.y, math.atan2(
        route.poses[1].pose.y - start.y, route.poses[1].pose.x - start.x) if len(route) > 1 else start.yaw),
        first.rotate_here, first.stop_here, first.door_segment), *route.poses[1:]), route.meta)


if __name__ == "__main__":
    raise SystemExit(main())
