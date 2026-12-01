#!/usr/bin/env python3
"""Session 16 item 4a: in-place rotation drift, per policy, at 0.5 / 1.0 / 2.0 rad/s.

Commands follow the trained mode: v = 0 and yaw up to +-2 rad/s (JEPLO's in-place rotation mode). Each cell turns
``--revs`` full revolutions; the x/y drift per revolution is the displacement between the pose at the start of a
revolution and the pose one revolution (2*pi of travelled yaw) later. That definition is independent of how the
policy splits the turn, and it is the quantity the handoff's 0.15 m/rev threshold refers to.

    # inside the Isaac container
    /workspace/isaaclab/isaaclab.sh -p scripts/s16_rotation_drift.py --scene grscenes:ID --start -3.75,0.73,0 \
        --policy adapted --models /workspace/cerberus-data/s12b/jeplo/adapted_onnx --out-dir OUT/rot_adapted

One cell per process is the caller's job (a policy/rate pair per invocation when a crash would cost the others).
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

POLICIES = ("adapted", "released", "slow", "ppo")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--env", default="scene", choices=("scene", "flat"),
                        help="flat = the generated terrain with no GRScenes geometry: the scene control for drift")
    parser.add_argument("--start", required=True, help="x,y[,yaw] on open floor")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--policy", default="adapted", choices=POLICIES)
    parser.add_argument("--rates", default="0.5,1.0,2.0")
    parser.add_argument("--revs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--settle-steps", type=int, default=60)
    parser.add_argument("--embodiment", default="go2_arx5")
    parser.add_argument("--models", default=None)
    parser.add_argument("--policy-onnx", default=None)
    parser.add_argument("--checkpoint", default="policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt")
    return parser


def euler_roll_pitch(quat_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roll and pitch from XYZW quaternions (the simulator's order; the LiDAR-mount bug was this one)."""
    x, y, z, w = (quat_xyzw[:, i] for i in range(4))
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def drift_per_revolution(t: np.ndarray, pos: np.ndarray, yaw: np.ndarray) -> dict:
    """Displacement between each revolution boundary and the next, plus the final drift from the start."""
    yaw_unwrapped = np.unwrap(yaw)
    travelled = np.abs(yaw_unwrapped - yaw_unwrapped[0])
    drifts = []
    for k in range(1, int(np.floor(travelled[-1] / (2 * math.pi))) + 1):
        i0 = np.searchsorted(travelled, 2 * math.pi * (k - 1)).item()
        i1 = np.searchsorted(travelled, 2 * math.pi * k).item()
        i1 = min(i1, len(pos) - 1)
        drifts.append(float(np.linalg.norm(pos[i1, :2] - pos[i0, :2])))
    final = float(np.linalg.norm(pos[-1, :2] - pos[0, :2]))
    return {"revolutions_measured": len(drifts), "drift_per_rev_m": drifts,
            "mean_drift_m": float(np.mean(drifts)) if drifts else None,
            "max_drift_m": float(np.max(drifts)) if drifts else None,
            "final_drift_m": final}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rates = [float(v) for v in args.rates.split(",") if v.strip()]

    from isaaclab.app import AppLauncher

    # cameras OFF: a physics-only cell renders nothing, and enable_cameras makes the build load the scene's MDL
    # materials (measured session 17: ~80 s without, 450+ s with; 26 GB RSS instead of 7 GB)
    app = AppLauncher(argparse.Namespace(headless=True, device="cuda:0", enable_cameras=False,
                                         livestream=0, kit_args="")).app
    try:
        import torch

        from policy.locomotion.eval import scene_env as se

        parts = [float(v) for v in args.start.split(",")]
        yaw0 = parts[2] if len(parts) > 2 else 0.0
        task = se.task_for_embodiment(args.embodiment)
        extra = {}
        if args.policy in ("adapted", "released", "slow"):
            from scripts.jeplo_nav import jeplo_lidar_sensors

            extra = jeplo_lidar_sensors(args.embodiment)
        if args.env == "flat":
            # the same Play task on generated terrain: isolates the house scene (proxies, height scan, contacts) from the
            # policy. The flat builder takes no spawn pose, so the robot starts at the origin.
            # The JEPLO backend looks `jeplo_lidar` up by name, so the sensor must exist; on flat terrain there is no
            # /World/scan_proxy, so the ray caster is retargeted at the generated terrain instead of dropped (dropping it
            # raises KeyError: Scene entity with key 'jeplo_lidar' not found, measured 2026-11-30).
            flat_extra = {}
            if args.policy in ("adapted", "released", "slow"):
                from scripts.jeplo_nav import jeplo_lidar_sensors

                # The Play task's generated terrain lives at /World/terrain/terrain in Isaac Lab; /World/ground... does
                # not exist in this build (measured 2026-11-30). The ray caster must target a real mesh prim.
                flat_extra = jeplo_lidar_sensors(args.embodiment, mesh_prim_path="/World/ground")  # the flat env height scanner targets /World/ground (probed)
            env, _scene = se.build_flat_env(task=task, num_envs=1, episode_length_s=1200.0, seed=args.seed,
                                            extra_sensors=flat_extra)
        else:
            env, _scene = se.build_loco_env(args.scene, [(parts[0], parts[1], yaw0, 0.0)], task=task,
                                            seed=args.seed, episode_length_s=1200.0, with_cameras=False,
                                            extra_sensors=extra)
        robot = env.unwrapped.scene["robot"]
        if args.policy in ("adapted", "released", "slow"):
            from scripts.jeplo_nav import JeploIsaacBackend

            models = args.models or ("third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported"
                                     if args.policy == "released" else None)
            if not models:
                raise SystemExit("--models is required for the adapted policy")
            os.environ["JEPLO_MODELS"] = str(Path(models))
            backend = JeploIsaacBackend(env, se)

            def step(cmd):
                backend.step([cmd])
        else:
            from scripts.host.onnx_policy import OnnxVecPolicy

            hook = se.VelocityCommandHook(env)
            policy = OnnxVecPolicy(args.policy_onnx)

            def step(cmd):
                hook.apply(torch.tensor([[float(cmd["vx"]), float(cmd["vy"]), float(cmd["wz"])]],
                                        device=env.unwrapped.device))
                env.step(policy(se.fresh_observations(env)))

        zero = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        for _ in range(args.settle_steps):
            step(zero)

        summary = {"policy": args.policy, "models": str(args.models) if args.models else None,
                   "rates": rates, "revs": args.revs, "seed": args.seed, "cells": {}}
        dt = 0.02
        for rate in rates:
            steps = round(args.revs * 2 * math.pi / rate / dt)
            t, pos, quat, cmd_rows = [], [], [], []
            fallen = False
            for i in range(steps):
                cmd = {"vx": 0.0, "vy": 0.0, "wz": float(rate)}
                step(cmd)
                data = robot.data
                t.append(i * dt)
                pos.append(data.root_pos_w[0].detach().cpu().numpy().copy())
                quat.append(data.root_quat_w[0].detach().cpu().numpy().copy())
                cmd_rows.append([0.0, 0.0, float(rate)])
                if float(data.root_pos_w[0, 2].detach().cpu()) < 0.18:
                    fallen = True
                    break
            t_a = np.asarray(t, dtype=np.float64)
            pos_a = np.asarray(pos, dtype=np.float64)
            quat_a = np.asarray(quat, dtype=np.float64)
            cmd_a = np.asarray(cmd_rows, dtype=np.float64)
            yaw = np.unwrap(2.0 * np.arctan2(quat_a[:, 2], quat_a[:, 3]))
            roll, pitch = euler_roll_pitch(quat_a)
            drift = drift_per_revolution(t_a, pos_a, yaw)
            cell = {"rate_target_rad_s": rate, "steps": len(t_a), "seconds": round(float(t_a[-1]), 2),
                    "yaw_travel_rad": round(float(abs(yaw[-1] - yaw[0])), 3),
                    "achieved_rate_rad_s": round(float(abs(yaw[-1] - yaw[0]) / max(t_a[-1], 1e-6)), 3),
                    "peak_roll_deg": round(float(math.degrees(np.abs(roll).max())), 2),
                    "peak_pitch_deg": round(float(math.degrees(np.abs(pitch).max())), 2),
                    "height_min_m": round(float(pos_a[:, 2].min()), 3),
                    "fell": bool(fallen), **{k: v for k, v in drift.items() if k != "drift_per_rev_m"},
                    "drift_per_rev_m": [round(v, 4) for v in drift["drift_per_rev_m"]]}
            summary["cells"][f"{rate:.2f}"] = cell
            np.savez_compressed(out / f"{args.policy}_{rate:.2f}.npz", t=t_a, root_pos=pos_a,
                                root_quat_xyzw=quat_a, cmd=cmd_a,
                                joint_names=np.asarray(list(robot.data.joint_names), dtype=object))
            print(f"[rotation] {args.policy} {rate:.2f} rad/s: mean drift {cell['mean_drift_m']} m/rev "
                  f"(max {cell['max_drift_m']}), final {cell['final_drift_m']} m, "
                  f"roll {cell['peak_roll_deg']} pitch {cell['peak_pitch_deg']} deg, fell {cell['fell']}",
                  flush=True)
        (out / f"rotation_{args.policy}.json").write_text(json.dumps(summary, indent=2) + "\n")
        env.close()
        return 0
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
