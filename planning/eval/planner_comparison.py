"""Planner comparison on the kinematic harness. HARNESS, NOT SIMULATOR: no physics, no policy, no rendering.

Runs N seeded start-goal pairs per map for each global backend (circle baseline at several radii, lattice_hull with
and without door templates, astar_se2_simple) through the full chain (global planner -> follower -> command shaper ->
harness), plus the "s15-style" chain (old circle planner + slewed follower, no shaper) for the smoothness comparison.

    pixi run python -m planning.eval.planner_comparison --n 200 --out outputs/s16_eval
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from planning.global_planner.core.footprints import clearance_map, valid_maps
from planning.interfaces.capabilities import load_capabilities
from planning.interfaces.config import footprint_from_config, load_planning_config
from planning.interfaces.factory import (
    build_doors,
    build_global_planner,
    build_local_planner,
)
from planning.interfaces.types import Door, GridMap, Pose2D
from planning.tests.harness.kinematic_sim import HarnessConfig, run_episode
from planning.tests.harness.maps import get_map
from planning.tests.harness.s15_baseline import SlewedFollower

MAPS = ["house", "house_b", "corridor_house", "open_room"]
LABEL = "harness, not simulator"
# (variant name, backend, params override, door provider override, chain)
VARIANTS = [
    ("astar_circle_0.25", "astar_circle", {"radius_m": 0.25}, None, "new"),
    ("astar_circle_0.32", "astar_circle", {"radius_m": 0.32}, None, "new"),
    ("astar_circle_0.40", "astar_circle", {"radius_m": 0.40}, None, "new"),
    ("lattice_hull", "lattice_hull", {}, None, "new"),
    ("lattice_hull_no_doors", "lattice_hull", {}, "none", "new"),
    ("astar_se2_simple", "astar_se2_simple", {}, None, "new"),
    ("s15_chain(circle0.25+slewed)", "astar_circle", {"radius_m": 0.25}, None, "s15"),
]
FIELDS = ["map", "variant", "n", "plan_success_rate", "success_rate", "collision_rate", "path_length_m_mean",
          "min_clearance_m_mean", "rotations_mean", "stops_mean", "door_crossings_attempted",
          "door_crossings_succeeded", "plan_time_s_mean", "heading_jitter_rad_s2_mean", "time_to_complete_s_mean",
          "forbidden_gap_tick_fraction"]


def pair_pool(grid: GridMap, min_clearance: float):
    """Cells of the largest connected region where the real hull fits at some heading (a necessary condition for any
    hull-aware planner, independent of the planners under test), restricted to roomy cells."""
    cfg = load_planning_config()
    fits = valid_maps(grid.occupied, footprint_from_config(cfg), grid.resolution_m, 16).any(axis=0)
    _, lab = cv2.connectedComponents(fits.astype(np.uint8), connectivity=8)
    big = int(np.argmax(np.bincount(lab[lab > 0])))
    cl = clearance_map(grid.occupied, grid.resolution_m)
    return np.nonzero((lab == big) & (cl >= min_clearance))


def make_pairs(grid: GridMap, n: int, seed: int, min_clearance: float = 0.45, min_sep_m: float = 2.0):
    """Seeded pairs in the largest free component, at rotation-capable cells (clearance >= circumscribed radius + margin),
    random start heading. The separation shrinks if the pool is too small to supply N pairs (small cluttered grids)."""
    ys, xs = pair_pool(grid, min_clearance)
    rng = np.random.default_rng(seed)
    out, tries = [], 0
    while len(out) < n:
        tries += 1
        if tries % (50 * n) == 0:
            min_sep_m = max(0.0, min_sep_m - 0.5)
        a, b = rng.integers(len(ys)), rng.integers(len(ys))
        s, g = grid.centre_of(ys[a], xs[a]), grid.centre_of(ys[b], xs[b])
        if math.dist(s, g) >= min_sep_m:
            out.append((Pose2D(s[0], s[1], float(rng.uniform(-math.pi, math.pi))), Pose2D(g[0], g[1], float("nan"))))
    return out


def crossings(xy: np.ndarray, doors: list[Door]) -> set[str]:
    """Doors whose opening segment the polyline crosses."""
    hit = set()
    for d in doors:
        nx, ny = d.normal
        tx, ty = -ny, nx
        a = (xy[:, 0] - d.center[0]) * nx + (xy[:, 1] - d.center[1]) * ny
        lat = (xy[:, 0] - d.center[0]) * tx + (xy[:, 1] - d.center[1]) * ty
        sign = np.sign(a[a != 0])
        change = np.nonzero(a[:-1] * a[1:] < 0)[0]
        if any(abs(lat[i]) <= 0.5 * d.width_m for i in change):
            hit.add(d.id)
        del sign
    return hit


def replanner(planner, grid: GridMap, goal: Pose2D, doors: list[Door]):
    """Replan callback for the harness: a fresh route from the current pose, or None if planning fails."""
    def replan(pose: Pose2D):
        res = planner.plan(grid, pose, goal, doors)
        return res.route if res.success else None
    return replan


def run_combo(task: tuple) -> dict:
    mapname, vname, backend, params, door_override, chain_kind, n, seed, cap_name = task
    cfg = load_planning_config()
    caps = load_capabilities(cap_name)
    fp = footprint_from_config(cfg)
    grid, doors = get_map(mapname)
    if doors is None:
        doors = build_doors(cfg, grid, door_override)
    elif door_override == "none":
        doors = []
    truth_doors = doors if door_override != "none" else get_map(mapname)[1] or build_doors(cfg, grid, "grid_gap")
    planner = build_global_planner(cfg, caps, backend, params)
    clr = clearance_map(grid.occupied, grid.resolution_m)
    rows = defaultdict(list)
    gap_ticks = ticks = 0
    for k, (s, g) in enumerate(make_pairs(grid, n, seed)):
        t0 = time.perf_counter()
        r = planner.plan(grid, s, g, doors)
        rows["plan_time"].append(time.perf_counter() - t0)
        rows["plan_ok"].append(r.success)
        attempted = set()
        if r.success:
            xy = np.array([p.pose.xy for p in r.route.poses])
            attempted = crossings(xy, truth_doors)
            rows["rot_route"].append(sum(p.rotate_here for p in r.route.poses))
        if not r.success:
            rows["ok"].append(False)
            rows["collided"].append(False)
            continue
        ctrl = SlewedFollower(1.0 / caps.command_rate_hz) if chain_kind == "s15" else build_local_planner(cfg, caps)
        budget = 40.0 + 4.0 * r.route.length_m
        res = run_episode(grid, fp, caps, r.route, ctrl, HarnessConfig(max_time_s=budget, seed=seed * 1000 + k),
                          replan=replanner(planner, grid, g, doors),
                          clearance=clr, keep_trace=True)
        xy = np.stack([res.trace["x"], res.trace["y"]], 1)
        done = crossings(xy, truth_doors) if not res.collided or len(xy) > 2 else set()
        rows["ok"].append(res.success)
        rows["collided"].append(res.collided)
        rows["len"].append(res.path_length_m)
        rows["clr"].append(res.min_clearance_m)
        rows["stops"].append(res.n_stops)
        rows["jit"].append(res.heading_rate_jitter)
        rows["time"].append(res.time_s)
        rows["att"].append(len(attempted))
        rows["succ"].append(len(done & attempted) if res.success else 0)
        gap_ticks += res.gap_ticks
        ticks += res.ticks

    def mean(key):
        return statistics.fmean(rows[key]) if rows[key] else float("nan")
    return {"map": mapname, "variant": vname, "n": n, "plan_success_rate": mean("plan_ok"),
            "success_rate": mean("ok"), "collision_rate": mean("collided"), "path_length_m_mean": mean("len"),
            "min_clearance_m_mean": mean("clr"), "rotations_mean": mean("rot_route"), "stops_mean": mean("stops"),
            "door_crossings_attempted": sum(rows["att"]), "door_crossings_succeeded": sum(rows["succ"]),
            "plan_time_s_mean": mean("plan_time"), "heading_jitter_rad_s2_mean": mean("jit"),
            "time_to_complete_s_mean": mean("time"),
            "forbidden_gap_tick_fraction": gap_ticks / ticks if ticks else float("nan")}


def to_markdown(rows: list[dict], cap_name: str, n: int) -> str:
    lines = [f"# Planner comparison ({LABEL})", "",
             f"Capabilities: `{cap_name}` (response source: see configs/capabilities). N = {n} seeded start-goal pairs per map.",
             ("Map source: ground_truth for house / house_b (real GRScenes house grid, two crops; doors from the grid-gap "
             "fallback detector, which has false positives) and synthetic maps for corridor_house / open_room."),
             ("success = plan found AND the chain reaches the goal (within 0.35 m) without the real 0.604 x 0.324 m "
             "rectangle touching an occupied cell. Rotations = rotate-in-place corners in the plan. "
             "Stops, heading jitter and time are measured on the executed run. Door crossings count planned crossings "
             "(attempted) and executed ones; doors on house maps come from the fallback detector."), ""]
    head = "| map | variant | success | collision | plan ok | length m | min clr m | rot | stops | doors ok/att | plan s | jitter rad/s² | time s | gap tick frac |"
    lines += [head, "|" + "---|" * 14]
    for r in rows:
        lines.append("| {map} | {variant} | {s:.0%} | {c:.0%} | {p:.0%} | {l:.1f} | {m:.2f} | {rot:.1f} | {st:.1f} | {ds}/{da} | {pt:.2f} | {j:.2f} | {t:.0f} | {g:.3f} |".format(
            map=r["map"], variant=r["variant"], s=r["success_rate"], c=r["collision_rate"], p=r["plan_success_rate"],
            l=r["path_length_m_mean"], m=r["min_clearance_m_mean"], rot=r["rotations_mean"], st=r["stops_mean"],
            ds=r["door_crossings_succeeded"], da=r["door_crossings_attempted"], pt=r["plan_time_s_mean"],
            j=r["heading_jitter_rad_s2_mean"], t=r["time_to_complete_s_mean"], g=r["forbidden_gap_tick_fraction"]))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--maps", nargs="*", default=MAPS)
    ap.add_argument("--capabilities", default="jeplo")
    ap.add_argument("--out", type=Path, default=Path("outputs/s16_eval"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tasks = [(m, v, b, p, d, c, args.n, args.seed, args.capabilities) for m in args.maps for v, b, p, d, c in VARIANTS]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(run_combo, tasks))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "planner_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    (args.out / "planner_comparison.md").write_text(to_markdown(rows, args.capabilities, args.n))
    print(f"done in {time.time() - t0:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
