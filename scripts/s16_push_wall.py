#!/usr/bin/env python3
"""Item 3b: the push-into-wall test - drive the robot straight at a wall and prove it is neither ejected nor tunnels.

The wall is found in the occupancy grid (a free cell with a blocked cell 1.2-1.8 m ahead along +x, +y, -x or -y), the
robot is placed 1.2 m before it facing it, and a steady 0.6 m/s command is held for ``--seconds``. The record is
written in the tour format, so ``scripts/host/link_penetration_audit.py`` measures the per-link depth against the
real wall triangles, and the two push questions are answered from the trajectory alone:

* ejection: the largest single control-step displacement. PhysX resolving a penetration with a depenetration
  impulse shows up as a jump of tens of centimetres in one 0.02 s step; a robot that is simply held by the wall
  never moves more than ``v*dt`` (~1.2 cm) per step.
* tunnelling: the final position relative to the wall cell along the driving direction. A robot that passed through
  ends on the far side; a robot held by the collider ends 0.2-0.5 m before the wall centre.

    /workspace/isaaclab/isaaclab.sh -p scripts/s16_push_wall.py --scene grscenes:ID --start -3.75,0.73 \
        --models $DATA/s12b/jeplo/adapted_onnx --out-dir $OUT/push
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "scripts", REPO / "scripts" / "host"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", required=True, help="x,y (the search area for a wall approach)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--models", required=True, help="JEPLO models dir (adapted)")
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--lead-m", type=float, default=1.2, help="start distance before the wall")
    parser.add_argument("--embodiment", default="go2_arx5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-steps", type=int, default=60)
    return parser


def find_wall_approach(grid, near_xy, lead_m: float):
    """A free cell with a long clear run and a wall at the end, facing +x/+y/-x/-y: (pose xy, heading, wall cell)."""
    res = grid.resolution_m
    need = round((lead_m + 0.4) / res)
    free = np.argwhere(grid.grid == 0)
    centre = np.array([(near_xy[1] - grid.origin_xy[1]) / res, (near_xy[0] - grid.origin_xy[0]) / res])
    order = np.argsort(((free - centre) ** 2).sum(axis=1))
    for idx in order[:4000]:
        iy, ix = int(free[idx][0]), int(free[idx][1])
        for heading, (dy, dx) in (((0.0), (0, 1)), (math.pi / 2, (1, 0)), (math.pi, (0, -1)),
                                  (-math.pi / 2, (-1, 0))):
            run = 0
            while run < need:
                y, x = iy + dy * (run + 1), ix + dx * (run + 1)
                if not (0 <= y < grid.grid.shape[0] and 0 <= x < grid.grid.shape[1]):
                    break
                if grid.grid[y, x] != 0:
                    wall = (int(y), int(x))
                    if run >= round(lead_m / res) - 2:
                        return grid.centre_of(iy, ix), heading, wall
                    break
                run += 1
    raise SystemExit("no wall approach found in the grid near the start")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    from isaaclab.app import AppLauncher

    app = AppLauncher(argparse.Namespace(headless=True, device="cuda:0", enable_cameras=True,
                                         livestream=0, kit_args="")).app
    try:
        from policy.locomotion.eval import scene_env as se
        from scripts.explore_tour import load_grid
        from scripts.jeplo_nav import JeploIsaacBackend, jeplo_lidar_sensors

        grid = load_grid(args.scene, None)
        start_xy, heading, wall = find_wall_approach(grid, (float(v) for v in args.start.split(",")), args.lead_m)
        wall_xy = grid.centre_of(*wall)
        print(f"[push] wall cell {wall} at ({wall_xy[0]:.2f},{wall_xy[1]:.2f}); start "
              f"({start_xy[0]:.2f},{start_xy[1]:.2f}) heading {heading:.2f} rad", flush=True)

        task = se.task_for_embodiment(args.embodiment)
        env, _scene = se.build_loco_env(args.scene, [(start_xy[0], start_xy[1], heading, grid.floor_z)], task=task,
                                        seed=args.seed, episode_length_s=120.0, with_cameras=False,
                                        extra_sensors=jeplo_lidar_sensors(args.embodiment))
        robot = env.unwrapped.scene["robot"]
        os.environ["JEPLO_MODELS"] = str(Path(args.models))
        backend = JeploIsaacBackend(env, se)
        zero = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        for _ in range(args.settle_steps):
            backend.step([zero])

        rows = {k: [] for k in ("t", "root_pos", "root_quat_xyzw", "joint_pos", "vx")}
        steps = round(args.seconds / 0.02)
        fell = False
        for k in range(steps):
            backend.step([{"vx": float(args.speed), "vy": 0.0, "wz": 0.0}])
            data = robot.data
            rows["t"].append(k * 0.02)
            rows["root_pos"].append(data.root_pos_w[0].detach().cpu().numpy().copy())
            rows["root_quat_xyzw"].append(data.root_quat_w[0].detach().cpu().numpy().copy())
            rows["joint_pos"].append(data.joint_pos[0].detach().cpu().numpy().copy())
            rows["vx"].append(float(args.speed))
            if float(data.root_pos_w[0, 2].detach().cpu()) < 0.18:
                fell = True
                break
        pos = np.asarray(rows["root_pos"], dtype=np.float64)
        steps_dxy = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1) if len(pos) > 1 else np.zeros(1)
        direction = np.asarray([math.cos(heading), math.sin(heading)])
        along = (pos[:, :2] - np.asarray(start_xy)) @ direction
        gap_wall = (np.asarray(wall_xy) - np.asarray(start_xy)) @ direction
        summary = {
            "start_xy": list(start_xy), "heading_rad": heading, "wall_cell": list(wall),
            "wall_xy": list(wall_xy), "wall_distance_along_heading_m": round(float(gap_wall), 3),
            "commanded_speed_m_s": args.speed, "seconds": round(float(rows["t"][-1]), 2) if rows["t"] else 0.0,
            "advanced_along_heading_m": round(float(along[-1]) if len(along) else 0.0, 3),
            "max_single_step_displacement_m": round(float(steps_dxy.max()), 4),
            "ejection_suspected": bool(steps_dxy.max() > 0.05),
            "tunnelled": bool(len(along) and along[-1] > gap_wall + 0.05),
            "fell": bool(fell),
        }
        np.savez_compressed(out / "push.npz",
                            t=np.asarray(rows["t"], dtype=np.float32),
                            root_pos=np.asarray(rows["root_pos"], dtype=np.float32),
                            root_quat_xyzw=np.asarray(rows["root_quat_xyzw"], dtype=np.float32),
                            joint_pos=np.asarray(rows["joint_pos"], dtype=np.float32),
                            joint_names=np.asarray(list(robot.data.joint_names), dtype=object),
                            cmd=np.asarray([[r, 0.0, 0.0] for r in rows["vx"]], dtype=np.float32))
        summary["note"] = ("the wall distance is the grid cell along the driving line; the per-link depth comes from "
                           "scripts/host/link_penetration_audit.py on push.npz")
        (out / "push.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        env.close()
        bad = summary["ejection_suspected"] or summary["tunnelled"] or summary["fell"]
        return 0 if not bad else 1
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
