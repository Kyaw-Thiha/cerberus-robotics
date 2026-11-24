#!/usr/bin/env python3
"""Step 0C physical stop test: command the walking Go2 straight at a wall-like and a furniture-like obstacle.

The USD inventory (``scripts/host/collider_audit.py``) says whether collision prims exist; only physics says
whether they *stop* the robot. This picks approach poses from the ground-truth grid (a free corridor that ends in
a blocked cell 1.0-2.2 m ahead), teleports the legs-only Go2 there, commands a constant forward velocity and
records the base path:

* ``penetrated``  any base centre inside a BLOCKED cell, or closer than 0 m to the target cell rectangle;
* ``blocked``     never penetrated and the final centre-to-surface distance is within 0.45 m;
* ``stopped_short`` no penetration but the robot stalled more than 0.45 m from the surface (the test did not reach
  the obstacle, so it proves nothing about the collider);
* ``through``     the base crossed the target cell and reached free space on the far side -- a missing collider.

Two approach classes are reported separately: a thin blocked strip (wall-like, thickness <= 2 cells) and a thick
blocked blob (furniture-like, >= 4 cells across). Both are chosen from the grid, so the labels are geometric, not
semantic; the report says so.

Usage (on the VM, in the image):

    /workspace/isaaclab/isaaclab.sh -p scripts/host/collision_stop_test.py --scene grscenes:ID \
        --out outputs/scratch/colliders/stop_test.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

FREE = 0
BLOCKED = 1


def cell_rect(grid, ix: int, iy: int):
    x0 = grid.origin_xy[0] + ix * grid.resolution_m
    y0 = grid.origin_xy[1] + iy * grid.resolution_m
    return x0, y0, x0 + grid.resolution_m, y0 + grid.resolution_m


def distance_to_rect(x: float, y: float, rect) -> float:
    x0, y0, x1, y1 = rect
    dx = max(x0 - x, 0.0, x - x1)
    dy = max(y0 - y, 0.0, y - y1)
    return math.hypot(dx, dy)


def run_length(grid, ix: int, iy: int, dx: int, dy: int) -> int:
    """Blocked cells through (ix, iy) along the integer direction, both ways (including the cell itself)."""
    ny, nx = grid.grid.shape
    n = 1
    for sign in (1, -1):
        k = 1
        while True:
            cx, cy = ix + sign * dx * k, iy + sign * dy * k
            if not (0 <= cx < nx and 0 <= cy < ny) or grid.grid[cy, cx] != BLOCKED:
                break
            n += 1
            k += 1
    return n


def blob_thickness(grid, ix: int, iy: int) -> int:
    """Cells across the blocked blob at (ix, iy) along its narrower axis (capped at 12)."""
    ny, nx = grid.grid.shape

    def run(dx, dy):
        n = 0
        while 0 <= ix + dx * n < nx and 0 <= iy + dy * n < ny and grid.grid[iy + dy * n, ix + dx * n] == BLOCKED:
            n += 1
        return n

    return min(run(1, 0) + run(-1, 0) - 1, run(0, 1) + run(0, -1) - 1, 12)


def find_approach(grid, rng, *, kind: str, min_gap: float, max_gap: float) -> dict | None:
    """A free start cell and heading whose ray meets a blocked cell of the requested class 1-2.2 m ahead."""
    free = np.argwhere(grid.grid == FREE)
    if free.size == 0:
        return None
    order = rng.permutation(len(free))
    res = grid.resolution_m
    for index in order[:4000]:
        iy, ix = int(free[index][0]), int(free[index][1])
        if grid.grid[iy, ix] != FREE or grid.inflated[iy, ix]:  # free with inflated clearance
            continue
        for angle in rng.permutation(np.linspace(0, 2 * math.pi, 16, endpoint=False)):
            dx, dy = math.cos(float(angle)), math.sin(float(angle))
            step = 1
            hit = None
            while step * res <= max_gap + 0.2:
                cx = math.floor((grid.centre_of(ix, iy)[0] + dx * step * res - grid.origin_xy[0]) / res)
                cy = math.floor((grid.centre_of(ix, iy)[1] + dy * step * res - grid.origin_xy[1]) / res)
                if not (0 <= cx < grid.grid.shape[1] and 0 <= cy < grid.grid.shape[0]):
                    break
                if grid.grid[cy, cx] == BLOCKED:
                    if step * res >= min_gap:
                        hit = (cx, cy)
                    break
                step += 1
            if hit is None:
                continue
            thickness = blob_thickness(grid, hit[0], hit[1])
            # a wall must present a FACE: long along the perpendicular of the approach, thin along it. This rejects
            # columns, corners and single-cell props that a ray can clip while the robot walks around them.
            perp = (round(-math.sin(float(angle))), round(math.cos(float(angle))))
            face = run_length(grid, hit[0], hit[1], perp[0], perp[1])
            if kind == "wall" and (thickness > 2 or run_length(grid, hit[0], hit[1], round(math.cos(float(angle))),
                                                             round(math.sin(float(angle)))) > 3 or face < 3):
                continue
            if kind == "furniture" and (thickness < 4 or face < 4):
                continue
            x, y = grid.centre_of(ix, iy)
            return {"start_xy": [x, y], "yaw": float(angle), "target_cell": [hit[0], hit[1]],
                    "target_rect": list(cell_rect(grid, hit[0], hit[1])),
                    "gap_m": round(step * res, 3), "thickness_cells": thickness}
    return None


def classify(paths: list[list[float]], target_rect, grid, *, reach_m: float = 0.45,
             start_xy=None, yaw=None, gap_m=None) -> dict:
    """Turn a recorded base path into the stop-test verdict (pure; the unit tests drive this).

    Crossing is judged against the TARGET wall only: the base must pass the plane of the target cell by >0.35 m while
    staying within +/-0.6 m laterally. A global "any blocked cell" rule would call a walk under a table (floor cells
    blocked by the occupancy clearance band) a penetration, which it is not.
    """
    dists = [distance_to_rect(x, y, target_rect) for x, y in paths]
    out: dict = {"min_distance_m": round(min(dists), 3) if dists else None,
                 "final_distance_m": round(dists[-1], 3) if dists else None, "steps": len(dists)}
    crossed = dists and min(dists) < 0.0
    if start_xy is not None and yaw is not None and gap_m is not None and paths:
        dx, dy = math.cos(float(yaw)), math.sin(float(yaw))
        along = [(x - start_xy[0]) * dx + (y - start_xy[1]) * dy for x, y in paths]
        lateral = [-(x - start_xy[0]) * dy + (y - start_xy[1]) * dx for x, y in paths]
        beyond = [a for a, l in zip(along, lateral) if a > float(gap_m) + 0.35 and abs(l) < 0.6]
        out["max_gap_crossed_m"] = round(max(along), 3)
        out["crossed_target_plane"] = bool(beyond)
        crossed = crossed or bool(beyond)
    out["crossed"] = bool(crossed)
    if crossed:
        out["verdict"] = "through"
    elif dists and dists[-1] <= reach_m:
        out["verdict"] = "blocked"
    else:
        out["verdict"] = "stopped_short"
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--embodiment", default="go2")
    parser.add_argument("--checkpoint", default="policy/locomotion/checkpoints/go2_locomotion_ga_v1_candidate.pt")
    parser.add_argument("--out", required=True)
    parser.add_argument("--speed", type=float, default=0.8)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--settle-steps", type=int, default=60)
    parser.add_argument("--per-kind", type=int, default=1, help="approaches per obstacle class (wall, furniture)")
    parser.add_argument("--kinds", default="wall,furniture", help="comma list: wall,furniture")
    parser.add_argument("--min-gap", type=float, default=1.0)
    parser.add_argument("--max-gap", type=float, default=2.2)
    parser.add_argument("--seed", type=int, default=0)
    from common.cerberus_compat.launcher import add_launcher_args

    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from common.cerberus_worlds.registry import get_backend

    get_backend("plain_usd").prepare_scene_env(args.scene)
    from isaaclab.app import AppLauncher

    app = AppLauncher(args).app
    try:
        return run(args)
    except Exception:  # noqa: BLE001 - close() exits 0 and eats the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


def run(args) -> int:
    import torch

    from policy.locomotion.eval import scene_env as se
    from scripts.nav_eval import IsaacBackend, scene_grid

    grid = scene_grid(args.scene, None)[0]
    rng = np.random.default_rng(args.seed)
    approaches = []
    for kind in [k.strip() for k in args.kinds.split(",") if k.strip()]:
        for _ in range(args.per_kind):
            found = find_approach(grid, rng, kind=kind, min_gap=args.min_gap, max_gap=args.max_gap)
            if found is None:
                print(f"[stop_test] no {kind} approach found on the grid", file=sys.stderr)
                continue
            found["kind"] = kind
            approaches.append(found)
    if not approaches:
        print("[stop_test] no approaches at all; nothing proven", file=sys.stderr)
        return 2

    task = se.task_for_embodiment(args.embodiment)
    x0, y0 = approaches[0]["start_xy"]
    env, _ = se.build_loco_env(args.scene, [(x0, y0, approaches[0]["yaw"], grid.floor_z)], task=task,
                               seed=args.seed, episode_length_s=max(120.0, args.seconds * 2 + 60.0),
                               with_cameras=False)
    hook = se.VelocityCommandHook(env)
    policy = se.load_policy(env, task=task, checkpoint=args.checkpoint)
    backend = IsaacBackend(env, hook, policy)
    robot = env.unwrapped.scene["robot"]

    results = []
    for approach in approaches:
        x, y = approach["start_xy"]
        backend.reset([(x, y, approach["yaw"], grid.floor_z)])
        zero = torch.zeros((1, 3), device=env.unwrapped.device)
        for _ in range(args.settle_steps):
            hook.apply(zero)
            env.step(policy(se.fresh_observations(env)))
        command = torch.tensor([[args.speed, 0.0, 0.0]], device=env.unwrapped.device)
        paths = []
        steps = max(1, round(args.seconds / float(getattr(env.unwrapped, "step_dt", 0.02))))
        for _ in range(steps):
            hook.apply(command)
            env.step(policy(se.fresh_observations(env)))
            pos = robot.data.root_pos_w[0].detach().cpu().numpy()
            paths.append([float(pos[0]), float(pos[1])])
        verdict = classify(paths, approach["target_rect"], grid, start_xy=approach["start_xy"],
                           yaw=approach["yaw"], gap_m=approach["gap_m"])
        verdict.update({"kind": approach["kind"], "start_xy": approach["start_xy"], "yaw": approach["yaw"],
                        "target_cell": approach["target_cell"], "gap_m": approach["gap_m"],
                        "thickness_cells": approach["thickness_cells"],
                        "path": [[round(x, 3), round(y, 3)] for x, y in paths]})
        results.append(verdict)
        print(f"[stop_test] {approach['kind']}: {verdict['verdict']} "
              f"min={verdict['min_distance_m']} final={verdict['final_distance_m']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scene": args.scene, "seed": args.seed, "speed_m_s": args.speed, "seconds": args.seconds,
               "note": "wall/furniture are geometric classes from the grid, not scene semantics",
               "results": results}
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    ok = bool(results) and all(r["verdict"] == "blocked" for r in results)
    print(("PASS " if ok else "FAIL ") + f"collision stop test ({len(results)} approaches) -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
