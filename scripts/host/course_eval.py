#!/usr/bin/env python3
"""Evaluate the obstacle course: N attempts per element per policy, success = reach the far side, no fall.

Each element is a lane with an ``entry_xy`` and an ``exit_xy`` (see ``common/cerberus_worlds/obstacle_course.py``).
An attempt teleports the robot to the entry, drives it forward with a constant JEPLO-legal command (a nonzero planar
speed is never below 0.5 m/s), and counts it as a SUCCESS when the base's projection along the lane passes the exit
line before the time limit, with no fall flag on any step. Anything else is a FAILURE and is recorded with what
actually happened (distance travelled, whether it stayed on the box, whether it dropped).

One process drives one policy, because the JEPLO backend reads its ONNX directory from ``JEPLO_MODELS`` at
construction. Run it twice (adapted, released) and merge the two JSONs.

Usage (in the Isaac container, after the course scene has scan/floor proxies)::

    /workspace/isaaclab/isaaclab.sh -p scripts/host/course_eval.py \
        --scene grscenes:retail_course --models $DATA/s12b/jeplo/adapted_onnx --label adapted \
        --attempts 10 --max-seconds 20 --out $OUT/course_eval_adapted.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

MIN_COMMAND_SPEED = 0.5     # JEPLO was never trained on planar speeds in (0, 0.5)
DRIVE_SPEED = 0.6
CONTROL_DT_S = 0.02
FALL_Z_DROP_M = 0.25        # a base this far below its start height has fallen


def lane_geometry(element: dict) -> tuple[tuple[float, float], tuple[float, float], float]:
    """(entry, unit direction, lane length) for one element record."""
    entry = (float(element["entry_xy"][0]), float(element["entry_xy"][1]))
    exit_ = (float(element["exit_xy"][0]), float(element["exit_xy"][1]))
    dx, dy = exit_[0] - entry[0], exit_[1] - entry[1]
    length = math.hypot(dx, dy)
    if length <= 0.0:
        raise ValueError(f"{element['name']}: entry and exit are the same point")
    return entry, (dx / length, dy / length), length


def progress(pose: tuple[float, float], entry: tuple[float, float], direction: tuple[float, float]) -> float:
    """Metres travelled along the lane from the entry."""
    return (pose[0] - entry[0]) * direction[0] + (pose[1] - entry[1]) * direction[1]


def run(args: argparse.Namespace) -> int:
    from isaaclab.sensors import RayCasterCfg

    from plugins.jeplo.pattern import RaySphericalSlicePatternCfg
    from policy.locomotion.eval import scene_env as se
    from scripts.jeplo_nav import OFFSET_POS, OFFSET_QUAT_ISAAC, JeploIsaacBackend

    course_json = Path(args.course_json) if args.course_json else None
    if course_json is None:
        from common.cerberus_worlds.arena_assets import find_scene

        course_json = find_scene(args.scene).folder / "course.json"
    course = json.loads(course_json.read_text())
    elements = course["course"]["elements"]

    lidar_cfg = RayCasterCfg(
        prim_path="/World/envs/env_0/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=OFFSET_POS, rot=OFFSET_QUAT_ISAAC),
        ray_alignment="base",
        pattern_cfg=RaySphericalSlicePatternCfg(),
        max_distance=2.0, mesh_prim_paths=["/World/scan_proxy"], update_period=0.1, debug_vis=False)
    first_entry, first_dir, _ = lane_geometry(elements[0])
    env, _scene = se.build_loco_env(
        args.scene, [(first_entry[0], first_entry[1], math.atan2(first_dir[1], first_dir[0]), 0.0)],
        task=se.task_for_embodiment(args.embodiment), seed=args.seed,
        episode_length_s=max(120.0, args.max_seconds * 4.0), with_cameras=False,
        extra_sensors={"jeplo_lidar": lidar_cfg})
    os.environ["JEPLO_MODELS"] = str(Path(args.models))
    backend = JeploIsaacBackend(env, se)

    results: dict[str, list[dict]] = {}
    for element in elements:
        name = element["name"]
        entry, direction, length = lane_geometry(element)
        yaw = math.atan2(direction[1], direction[0])
        rows = []
        for attempt in range(args.attempts):
            # a small deterministic spread so ten attempts are not ten identical rolls
            lateral = ((attempt % 5) - 2) * 0.02
            jitter_yaw = (((attempt * 7) % 5) - 2) * 0.02
            x = entry[0] - direction[1] * lateral
            y = entry[1] + direction[0] * lateral
            backend.reset([(x, y, yaw + jitter_yaw, 0.0)])
            start_z = backend.poses()[0][2]
            command = (DRIVE_SPEED, 0.0, 0.0)
            assert command[0] == 0.0 or abs(command[0]) >= MIN_COMMAND_SPEED
            best = -1e9
            fell = False
            times = 0
            for step in range(int(args.max_seconds / CONTROL_DT_S)):
                backend.step([command])
                pose = backend.poses()[0]
                best = max(best, progress(pose, entry, direction))
                if pose[2] < start_z - FALL_Z_DROP_M:
                    fell = True
                    times = step
                    break
                if backend.falls()[0]:
                    fell = True
                    times = step
                    break
                if best >= length:
                    times = step
                    break
            reached = best >= length and not fell
            rows.append({
                "attempt": attempt,
                "reached": bool(reached),
                "fell": bool(fell),
                "progress_m": round(float(best), 3),
                "lane_length_m": round(length, 3),
                "start_z": round(float(start_z), 3),
                "end_pose": [round(float(v), 3) for v in backend.poses()[0]],
                "steps": int(times),
                "seconds": round(times * CONTROL_DT_S, 2),
                "stuck": bool(not reached and not fell),
            })
            print(f"[course] {name:<10s} attempt {attempt + 1:2d}/{args.attempts}: "
                  f"{'REACHED' if reached else ('FELL' if fell else 'STUCK')} "
                  f"progress {best:.2f}/{length:.2f} m in {times * CONTROL_DT_S:.1f} s", flush=True)
        successes = sum(1 for r in rows if r["reached"])
        results[name] = rows
        print(f"[course] {name}: {successes}/{args.attempts} success", flush=True)

    summary = {
        "scene": args.scene,
        "policy": args.label,
        "models": str(args.models),
        "attempts_per_element": args.attempts,
        "max_seconds": args.max_seconds,
        "drive_speed_mps": DRIVE_SPEED,
        "success_rule": "base projection past the exit line within the time limit, no fall on any step",
        "elements": {
            name: {
                "successes": sum(1 for r in rows if r["reached"]),
                "attempts": len(rows),
                "success_rate": round(sum(1 for r in rows if r["reached"]) / len(rows), 3),
                "falls": sum(1 for r in rows if r["fell"]),
                "stuck": sum(1 for r in rows if r["stuck"]),
                "attempts_detail": rows,
            }
            for name, rows in results.items()
        },
    }
    Path(args.out).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[course] wrote {args.out}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True)
    p.add_argument("--course-json", default=None)
    p.add_argument("--models", required=True, help="JEPLO ONNX directory for this policy")
    p.add_argument("--label", required=True, help="policy label written into the results (adapted / released)")
    p.add_argument("--attempts", type=int, default=10)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--embodiment", default="go2_arx5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    from common.cerberus_compat.launcher import add_launcher_args

    add_launcher_args(p)
    args = p.parse_args(argv)

    from common.cerberus_worlds.registry import get_backend

    get_backend("plain_usd").prepare_scene_env(args.scene)
    from isaaclab.app import AppLauncher

    app = AppLauncher(args).app
    try:
        return run(args)
    except Exception:  # noqa: BLE001 - SimulationApp.close() exits 0 and eats the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
