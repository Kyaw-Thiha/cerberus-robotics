#!/usr/bin/env python3
"""Session 14 item 4: the command-speed sweep that tests the paper's command distribution on our robot.

Hypothesis under test (from JEPLO's Tables III-IV): the policy was trained on STEP commands whose nonzero planar
speeds are 0.5-1.0 m/s and never on 0.2-0.4 m/s, so slow commands should be calm-but-inaccurate (or shaky), fast
ones calm and accurate, and a slew that ramps through the 0-0.5 m/s gap should be worse than a hard step.

For every combination it records the control-rate signals and reports the gate's own shaking metrics:
name-matched front/rear >8 Hz band, roll/pitch rate p99, velocity-tracking error and falls.

    # inside the Isaac container
    /workspace/isaaclab/isaaclab.sh -p scripts/s14_speed_sweep.py --scene grscenes:ID --start -3.75,0.73,0 \\
        --policy adapted --speeds 0.2,0.35,0.5,0.7,0.9,1.0 --seeds 0,1,2 --out-dir /workspace/cerberus-data/s14/sweep

The policy is loaded through the tour's own adapters (``JeploIsaacBackend`` or the PPO ONNX actor), so the numbers
describe the deployment path, not a replay.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from common.cerberus_eval.observations import fresh_policy_observation

REPO = Path(__file__).resolve().parents[1]
THRASH_F_LO_HZ = 8.0  # session 16 reported 8 Hz band power; keep the number comparable
for path in (REPO, REPO / "scripts", REPO / "scripts" / "host"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", required=True, help="x,y[,yaw] an open-floor start")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--policy", default="adapted", choices=("adapted", "released", "slow", "ppo"))
    parser.add_argument("--speeds", default="0.2,0.35,0.5,0.7,0.9,1.0")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--modes", default="step,slew", help="step = hard command, slew = 1.0 m/s^2 ramp")
    parser.add_argument("--yaw-rates", default="0",
                        help="wz held while driving, rad/s (session 16 item 4b: straight and with yaw); "
                             "0 = straight. JEPLO's driving yaw is clipped at +-1 rad/s")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--settle-steps", type=int, default=60)
    parser.add_argument("--slew-accel", type=float, default=1.0)
    parser.add_argument("--embodiment", default="go2_arx5")
    parser.add_argument("--models", default=None, help="JEPLO models dir (adapted or released)")
    parser.add_argument("--policy-onnx", default=None, help="PPO ONNX actor for --policy ppo")
    parser.add_argument("--checkpoint", default="policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt")
    return parser


def _metrics(arrays: dict, *, fs: float, speed: float, yaw_rate: float = 0.0) -> dict:
    from host.thrash_analysis import (
        band_power,
        euler_from_quat_xyzw,
        front_rear_columns,
        rate_p99,
    )

    names = [str(n) for n in arrays["joint_names"]]
    front, rear = front_rear_columns(names)
    vel = np.asarray(arrays["joint_vel"], dtype=np.float64)
    # band power above 4 Hz: the "thrash" band the session-16 report compared (below that is gait, not shake)
    power = np.array([band_power(vel[:, j], fs, THRASH_F_LO_HZ) for j in range(vel.shape[1])])
    front_p = float(power[list(front)].mean())
    rear_p = float(power[list(rear)].mean())
    roll, pitch = euler_from_quat_xyzw(np.asarray(arrays["root_quat_xyzw"], dtype=np.float64))
    pos = np.asarray(arrays["root_pos"], dtype=np.float64)
    t = np.asarray(arrays["t"], dtype=np.float64)
    span = max(float(t[-1] - t[0]), 1e-6) if len(t) else 1e-6
    travelled = float(np.linalg.norm(pos[-1, :2] - pos[0, :2])) if len(pos) else 0.0
    achieved = travelled / span
    quat = np.asarray(arrays["root_quat_xyzw"], dtype=np.float64)
    if len(quat):
        yaw_travel = float(np.abs(np.unwrap(2.0 * np.arctan2(quat[:, 2], quat[:, 3])))[-1])
    else:
        yaw_travel = 0.0
    achieved_yaw = yaw_travel / span
    return {
        "steps": len(t),
        "seconds": round(span, 2),
        "travelled_m": round(travelled, 3),
        "achieved_m_s": round(achieved, 3),
        "tracking_error_m_s": round(abs(speed - achieved), 3),
        "yaw_rate_target_rad_s": yaw_rate,
        "achieved_yaw_rate_rad_s": round(achieved_yaw, 3),
        "yaw_tracking_error_rad_s": round(abs(yaw_rate - achieved_yaw), 3),
        "lateral_drift_m": round(float(np.linalg.norm(pos[-1, :2] - pos[0, :2])), 3) if len(pos) else 0.0,
        "front_power": round(front_p, 4),
        "rear_power": round(rear_p, 4),
        "front_rear_ratio": round(front_p / rear_p, 3) if rear_p > 1e-12 else None,
        "roll_rate_p99_deg_s": round(math.degrees(rate_p99(roll, fs)), 2),
        "pitch_rate_p99_deg_s": round(math.degrees(rate_p99(pitch, fs)), 2),
        "fell": bool(arrays.get("fallen", np.zeros(1, bool)).any()),
        "min_height_m": round(float(pos[:, 2].min()), 3) if len(pos) else None,
    }


def _record(env, backend, *, speed: float, seconds: float, settle_steps: int, mode: str,
            slew_accel: float, robot, yaw_rate: float = 0.0) -> dict:
    zero = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
    for _ in range(settle_steps):
        backend.step([zero])

    steps = round(seconds / 0.02)
    rows = {k: [] for k in ("t", "joint_vel", "root_quat_xyzw", "cmd", "root_pos", "root_lin_vel_b")}
    current = 0.0
    fallen = False
    for step in range(steps):
        target = float(speed)
        if mode == "slew":
            # a 1.0 m/s^2 ramp towards the target: this is the path that walks through the 0-0.5 m/s gap
            delta = target - current
            max_delta = float(slew_accel) * 0.02
            current += max(-max_delta, min(max_delta, delta))
        else:
            current = target
        command = {"vx": current, "vy": 0.0, "wz": float(yaw_rate)}
        backend.step([command])
        data = robot.data
        rows["t"].append(step * 0.02)
        rows["joint_vel"].append(data.joint_vel[0].detach().cpu().numpy().copy())
        rows["root_quat_xyzw"].append(data.root_quat_w[0].detach().cpu().numpy().copy())
        rows["root_pos"].append(data.root_pos_w[0].detach().cpu().numpy().copy())
        rows["root_lin_vel_b"].append(data.root_lin_vel_b[0].detach().cpu().numpy().copy())
        rows["cmd"].append([current, 0.0, float(yaw_rate)])
        if hasattr(backend, "falls") and bool(backend.falls()[0]):
            fallen = True
            break
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in rows.items() if k != "t"}
    arrays["t"] = np.asarray(rows["t"], dtype=np.float32)
    arrays["joint_names"] = np.asarray(list(robot.data.joint_names), dtype=object)
    arrays["fallen"] = np.asarray([fallen])
    return arrays


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    speeds = [float(v) for v in args.speeds.split(",") if v.strip()]
    seeds = [int(v) for v in args.seeds.split(",") if v.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    yaw_rates = [float(v) for v in args.yaw_rates.split(",") if v.strip()]

    from isaaclab.app import AppLauncher

    # cameras OFF: a physics-only cell renders nothing, and enable_cameras makes the build load the scene's MDL
    # materials (measured session 17: ~80 s without, 450+ s with; 26 GB RSS instead of 7 GB)
    app = AppLauncher(argparse.Namespace(headless=True, device="cuda:0", enable_cameras=False,
                                         livestream=0, kit_args="")).app
    try:
        from policy.locomotion.eval import scene_env as se

        parts = [float(v) for v in args.start.split(",")]
        yaw = parts[2] if len(parts) > 2 else 0.0
        task = se.task_for_embodiment(args.embodiment)
        summary: dict = {"policy": args.policy, "speeds": speeds, "modes": modes, "seeds": seeds,
                         "yaw_rates": yaw_rates, "cells": {}}
        for seed in seeds:
            extra = {}
            if args.policy in ("adapted", "released", "slow"):
                from scripts.jeplo_nav import jeplo_lidar_sensors

                extra = jeplo_lidar_sensors(args.embodiment)
            env, _scene = se.build_loco_env(args.scene, [(parts[0], parts[1], yaw, 0.0)], task=task, seed=seed,
                                            episode_length_s=900.0, with_cameras=False, extra_sensors=extra)
            robot = env.unwrapped.scene["robot"]
            if args.policy in ("adapted", "released", "slow"):
                from scripts.jeplo_nav import JeploIsaacBackend

                models = args.models or (
                    "third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported"
                    if args.policy == "released" else None)
                if not models:
                    raise SystemExit("--models is required for the adapted policy")
                os.environ["JEPLO_MODELS"] = str(Path(models))
                backend = JeploIsaacBackend(env, se)
            else:
                import torch

                from scripts.host.onnx_policy import OnnxVecPolicy
                from scripts.nav_eval import IsaacBackend

                hook = se.VelocityCommandHook(env)
                policy = OnnxVecPolicy(args.policy_onnx)
                backend = IsaacBackend(env, hook, policy)

                class _Proxy:
                    """backend.step takes a list of command dicts for the planner path; the sweep uses the hook."""

                    def __init__(self, env, hook, policy):
                        self.env, self.hook, self.policy = env, hook, policy

                    def step(self, commands):
                        cmd = commands[0]
                        self.hook.apply(torch.tensor([[float(cmd["vx"]), float(cmd["vy"]), float(cmd["wz"])]],
                                                     device=self.env.unwrapped.device))
                        self.env.step(self.policy(fresh_policy_observation(self.env)))

                    def falls(self):
                        data = self.env.unwrapped.scene["robot"].data
                        return (data.root_pos_w[0, 2] < 0.18).reshape(1)

                backend = _Proxy(env, hook, policy)

            for mode in modes:
                for yaw_rate in yaw_rates:
                    for speed in speeds:
                        key = f"{mode}_{speed:.2f}_y{yaw_rate:.2f}_s{seed}"
                        arrays = _record(env, backend, speed=speed, seconds=args.seconds,
                                         settle_steps=args.settle_steps, mode=mode,
                                         slew_accel=args.slew_accel, robot=robot, yaw_rate=yaw_rate)
                        np.savez_compressed(out / f"{key}.npz", **{k: v for k, v in arrays.items()})
                        cell = _metrics(arrays, fs=50.0, speed=speed, yaw_rate=yaw_rate)
                        cell.update({"mode": mode, "speed": speed, "seed": seed})
                        summary["cells"][key] = cell
                        print(f"[sweep] {key}: achieved {cell['achieved_m_s']:.2f} m/s "
                              f"(err {cell['tracking_error_m_s']:.2f}), yaw {cell['achieved_yaw_rate_rad_s']:.2f} "
                              f"(err {cell['yaw_tracking_error_rad_s']:.2f}), front/rear {cell['front_rear_ratio']}, "
                              f"roll p99 {cell['roll_rate_p99_deg_s']}, fell {cell['fell']}", flush=True)
            env.close()
        (out / "sweep.json").write_text(json.dumps(summary, indent=2) + "\n")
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
