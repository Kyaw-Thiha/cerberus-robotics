"""Stage ``tour_candidates``: which routes across this scene are known reachable, by the real planner stack.

"Why is this scene ready" is a route question, not a triangle question. This stage runs the Session-16 planning stack
(module ``lattice_hull`` by default -> the configured local follower -> the task state machine -> the kinematic harness)
on the compiled grid, between areas the room segmentation found, and records what happened per leg.

It deliberately reuses ``scripts/run_tour.py`` as a subprocess rather than re-implementing the tour: that script is the
repo's single entry point for the stack, its output is the artefact other sessions replay (``commands.npz`` for the
simulator pipeline), and anything this stage wrote itself would immediately be a second, differently-behaved tour.

HONEST LABELLING: the harness is a kinematic model of the robot, not the simulator and not the policy. A successful leg
means the *plan* is collision-free for the footprint and the follower can track it; it does not mean the robot walks it.
``tour_candidates.yaml`` says so, per route.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

NAME = "tour_candidates"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("occupancy", "doors_rooms")
MAX_LEGS = 4
#: Fallback minimum leg length when the profile does not set ``rooms.min_leg_m``.
DEFAULT_MIN_LEG_M = 2.0


def _nearest_free(grid, x: float, y: float, *, max_radius_m: float = 2.0) -> tuple[float, float] | None:
    """The free cell nearest to ``(x, y)``, searched outward on the cell lattice.

    A zone's centroid is a mean of its cells, so on an L-shaped or crescent area it routinely falls on a blocked cell
    (or outside the room). Snapping outward keeps the goal inside the area the segmentation actually found, and the
    search is bounded so a "centroid" in a wall cannot silently become a goal 10 m away in another room.
    """
    import math

    if grid.is_free(x, y):
        return (x, y)
    res = grid.resolution_m
    steps = int(max_radius_m / res)
    best: tuple[float, tuple[float, float]] | None = None
    for dy in range(-steps, steps + 1):
        for dx in range(-steps, steps + 1):
            px, py = x + dx * res, y + dy * res
            if not grid.is_free(px, py):
                continue
            dist = math.hypot(dx * res, dy * res)
            if best is None or dist < best[0]:
                best = (dist, (px, py))
    return best[1] if best else None


def _leg_goals(grid, rooms: list[dict[str, Any]],
               min_leg_m: float = DEFAULT_MIN_LEG_M) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Start cell (the roomiest free cell) and up to ``MAX_LEGS`` goals in distinct areas, far enough apart."""
    import math

    from planning.metrics import pick_spawns

    spawns = pick_spawns(grid, grid.resolution_m, count=1)
    start = (spawns[0]["x"], spawns[0]["y"]) if spawns else tuple(grid.centre_of(*grid.shape))
    goals: list[tuple[float, float]] = []
    for room in sorted(rooms, key=lambda r: -float(r.get("area_m2", 0.0))):
        centroid = room.get("centroid_xy") or [0.0, 0.0]
        point = _nearest_free(grid, float(centroid[0]), float(centroid[1]))
        if point is None:
            continue
        if math.hypot(point[0] - start[0], point[1] - start[1]) < min_leg_m:
            continue
        if any(math.hypot(point[0] - g[0], point[1] - g[1]) < min_leg_m for g in goals):
            continue
        goals.append(point)
        if len(goals) >= MAX_LEGS:
            break
    return start, goals


def run(ctx) -> dict[str, Any]:
    import yaml

    from planning.occupancy import load_npz

    npz = ctx.path("occupancy.npz")
    if not npz.is_file():
        raise RuntimeError("occupancy.npz is missing: tour_candidates needs the grid")
    grid = load_npz(npz)
    rooms_doc = yaml.safe_load(ctx.path("rooms.yaml").read_text(encoding="utf-8")) if \
        ctx.path("rooms.yaml").is_file() else {}
    rooms = rooms_doc.get("rooms") or []
    min_leg_m = float(rooms_doc.get("min_leg_m") or DEFAULT_MIN_LEG_M)
    start, goals = _leg_goals(grid, rooms, min_leg_m)
    if not goals:
        return {"routes": [], "reachable": 0, "attempted": 0,
                "reason": f"no area centroid at least {min_leg_m} m from the start cell (rooms.yaml count "
                          f"{len(rooms)})"}

    out = ctx.path("tour")
    out.mkdir(parents=True, exist_ok=True)
    waypoints = ";".join(f"{g[0]:.3f},{g[1]:.3f}" for g in goals)
    def _run(goal_args: list[str], label: str) -> dict[str, Any]:
        """One tour through the real entry point; returns its parsed report ({} when it wrote none)."""
        target = out / label
        cmd = [sys.executable, str(Path(__file__).resolve().parents[4] / "scripts" / "run_tour.py"),
               "--scene", str(npz), "--out", str(target), *goal_args]
        ctx.guard.set_where(f"run_tour {label}")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (target / "tour.log").write_text(proc.stdout[-20000:] + "\n--- stderr ---\n" + proc.stderr[-20000:],
                                         encoding="utf-8")
        report_path = target / "report.json"
        data = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        data["_exit"] = proc.returncode
        return data

    cmd = [sys.executable, str(Path(__file__).resolve().parents[4] / "scripts" / "run_tour.py"),
           "--scene", str(npz), "--out", str(out), "--start", f"{start[0]:.3f},{start[1]:.3f},0.0",
           "--waypoints", waypoints]
    ctx.guard.set_where("run_tour")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    (out / "tour.log").write_text(proc.stdout[-20000:] + "\n--- stderr ---\n" + proc.stderr[-20000:], encoding="utf-8")
    report = {}
    if (out / "report.json").is_file():
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    # A SECOND strategy, because area centroids are a weak goal source: a zone's centroid can snap into a shelf run or
    # across an impassable gap, and then "0 of N legs reachable" says nothing about the scene. `run_tour --goals N` asks
    # the harness for SEEDED REACHABLE PAIRS instead (planning/sampling), which is the question "can this scene be
    # routed at all". Both are reported; the answer to "is it routable" is the seeded one.
    seeded = _run(["--goals", str(max(1, len(goals))), "--seed", "0"], "seeded_pairs")
    seeded_steps = seeded.get("steps") or []
    seeded_reached = sum(1 for step in seeded_steps if step.get("status") == "succeeded")
    steps = report.get("steps") or []
    routes = []
    for index, goal in enumerate(goals):
        step = steps[index] if index < len(steps) else {}
        routes.append({
            "id": f"leg_{index}",
            "goal_xy": [round(goal[0], 3), round(goal[1], 3)],
            "status": step.get("status", "unknown"),
            "success": bool(step.get("status") == "succeeded"),
            "reason": step.get("reason") or "",
        })
    reached = sum(1 for r in routes if r["success"])
    doc = {
        "schema_version": 1,
        "scene_id": ctx.scene.label,
        "label": "HARNESS, NOT SIMULATOR: kinematic follower on the compiled ground-truth grid, not the policy",
        "planner": report.get("planner"),
        "capabilities": report.get("capabilities"),
        "grid": {"source": str(npz.name), "map_label": report.get("map_source", "ground_truth"),
                 "resolution_m": grid.resolution_m, "shape": [int(v) for v in grid.shape]},
        "start_xy": [round(start[0], 3), round(start[1], 3)],
        "attempted": len(routes),
        "reachable": reached,
        "all_reachable": bool(routes) and reached == len(routes),
        "routes": routes,
        "goal_source": "area centroids (rooms.yaml zones), snapped to the nearest free cell",
        "seeded_pairs": {"attempted": len(seeded_steps), "reachable": seeded_reached,
                         "planner": seeded.get("planner"), "note": "seeded reachable pairs: the answer to 'is this scene "
                                                                   "routable at all', independent of where the zone "
                                                                   "centroids happen to fall"},
        "artifacts": {"plan.json": (out / "plan.json").is_file(),
                      "commands.npz": (out / "commands.npz").is_file(),
                      "report.json": bool(report)},
        "exit_code": proc.returncode,
    }
    ctx.path("tour_candidates.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    ctx.log(f"tour_candidates: centroids {reached}/{len(routes)}, seeded pairs {seeded_reached}/{len(seeded_steps)} "
            f"reachable (harness, not simulator)")
    return {"routes": routes, "reachable": reached, "attempted": len(routes),
            "seeded_reachable": seeded_reached, "seeded_attempted": len(seeded_steps),
            "all_reachable": doc["all_reachable"], "planner": doc["planner"],
            "capabilities": doc["capabilities"], "exit_code": proc.returncode}
