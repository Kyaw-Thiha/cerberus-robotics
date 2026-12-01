#!/usr/bin/env python3
"""Item 2 separating test: four straight runs of the SAME JEPLO policy on open floor.

{low speed, high speed} x {arm mass as in the runtime asset, arm mass scaled to ~0}. Constant forward command, fixed
seed, ~8 m per run, no walls nearby. For each run it writes an ``npz`` with the control-rate signals the thrash
analysis reads (joint_vel, root_quat_xyzw, cmd, t) plus the masses actually applied, so the 2x2 table is computed
from recorded data, not from what the script meant to do.

Why open floor: on the tour, walls and commands change together, so a thrash that appears only at speed with the
arm mass is a policy/embodiment mismatch; one that never appears away from walls is contact (item 1). This test
separates those before any log reading.

Usage (in the Isaac container):
  /workspace/isaaclab/isaaclab.sh -p scripts/open_floor_mass_test.py --scene grscenes:ID \
      --start -3.75,0.73,0 --out outputs/scratch/s9/floor --distance-m 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", required=True, help="x,y,yaw (open-floor start)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--models", default="third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed-low", type=float, default=0.35)
    parser.add_argument("--speed-high", type=float, default=0.8)
    parser.add_argument("--distance-m", type=float, default=8.0)
    parser.add_argument("--settle-steps", type=int, default=90)
    parser.add_argument("--arm-mass-scale", type=float, default=0.01)
    parser.add_argument("--embodiment", default="go2_arx5")
    return parser


def run_one(env, backend, *, speed: float, distance_m: float, arm_scale: float, settle_steps: int,
            keep_masses: np.ndarray, arm_idx: list[int]) -> dict:
    import torch

    robot = env.unwrapped.scene["robot"]
    masses = keep_masses.copy()
    masses[arm_idx] = keep_masses[arm_idx] * float(arm_scale)
    try:
        robot.root_physx_view.set_masses(torch.tensor(masses, device=env.unwrapped.device,
                                                       dtype=torch.float32))
        applied = "set_masses"
    except Exception as exc:  # noqa: BLE001 - recorded, never silently ignored
        applied = f"set_masses failed: {type(exc).__name__}"

    zero = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
    for _ in range(settle_steps):
        backend.policy.set_command(zero, dt=0.02)
        actions = backend.policy.act(backend.observation(zero))["actions"]
        env.step(torch.tensor([actions], device=env.unwrapped.device, dtype=torch.float32))

    command = {"vx": float(speed), "vy": 0.0, "wz": 0.0}
    rows = {"t": [], "joint_vel": [], "root_quat_xyzw": [], "cmd": [], "root_pos": []}
    start = robot.data.root_pos_w[0].detach().cpu().numpy().copy()
    for step in range(int(distance_m / max(speed, 1e-3) / 0.02) + 200):
        backend.policy.set_command(command, dt=0.02)
        actions = backend.policy.act(backend.observation(command))["actions"]
        env.step(torch.tensor([actions], device=env.unwrapped.device, dtype=torch.float32))
        data = robot.data
        pos = data.root_pos_w[0].detach().cpu().numpy()
        rows["t"].append(step * 0.02)
        rows["joint_vel"].append(data.joint_vel[0].detach().cpu().numpy().copy())
        rows["root_quat_xyzw"].append(data.root_quat_w[0].detach().cpu().numpy().copy())
        rows["cmd"].append([command["vx"], 0.0, 0.0])
        rows["root_pos"].append(pos.copy())
        if float(np.linalg.norm(pos[:2] - start[:2])) >= distance_m:
            break
    travelled = float(np.linalg.norm(np.asarray(rows["root_pos"])[-1][:2] - start[:2]))
    out = {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}
    return {"arrays": out, "travelled_m": travelled, "mode": applied,
            "arm_mass_total": float(masses[arm_idx].sum()), "steps": len(rows["t"])}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from isaaclab.app import AppLauncher

    # `enable_cameras=False` made Kit die at startup on the session-12 image (crash reporter, appState
    # "startup", 8 launches in a row); the tour's launcher runs with cameras enabled and starts reliably, so this
    # test starts the same way and simply never renders.
    app = AppLauncher(argparse.Namespace(headless=True, device="cuda:0", enable_cameras=True,
                                         livestream=0, kit_args="")).app
    try:
        from policy.locomotion.eval import scene_env as se
        from scripts.jeplo_nav import JeploIsaacBackend

        os.environ["JEPLO_MODELS"] = str(Path(args.models))
        parts = [float(v) for v in args.start.split(",")]
        yaw = parts[2] if len(parts) > 2 else 0.0
        task = se.task_for_embodiment(args.embodiment)
        env, _scene = se.build_loco_env(args.scene, [(parts[0], parts[1], yaw, 0.0)], task=task, seed=args.seed,
                                        episode_length_s=600.0, with_cameras=False)
        robot = env.unwrapped.scene["robot"]
        backend = JeploIsaacBackend(env, se)
        keep = robot.root_physx_view.get_masses()[0].detach().cpu().numpy().astype(np.float64)
        names = list(robot.data.body_names)
        arm_idx = [names.index(n) for n in ("base_link", "link1", "link2", "link3", "link4", "link5", "link6")
                   if n in names]
        summary = {"conditions": {}, "arm_bodies": [names[i] for i in arm_idx], "body_count": len(names),
                   "mass_before": float(keep.sum())}
        for speed_name, speed in (("low", args.speed_low), ("high", args.speed_high)):
            for arm_name, scale in (("arm", 1.0), ("no_arm_mass", args.arm_mass_scale)):
                key = f"{speed_name}_{arm_name}"
                result = run_one(env, backend, speed=speed, distance_m=args.distance_m, arm_scale=scale,
                                 settle_steps=args.settle_steps, keep_masses=keep, arm_idx=arm_idx)
                np.savez_compressed(out / f"{key}.npz", **result["arrays"])
                summary["conditions"][key] = {"speed": speed, "arm_scale": scale,
                                              "travelled_m": round(result["travelled_m"], 3),
                                              "arm_mass_total": round(result["arm_mass_total"], 3),
                                              "mode": result["mode"], "steps": result["steps"]}
                print(f"[floor] {key}: travelled {result['travelled_m']:.2f} m, arm mass "
                      f"{result['arm_mass_total']:.3f} kg ({result['mode']})", flush=True)
        (out / "floor_runs.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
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
