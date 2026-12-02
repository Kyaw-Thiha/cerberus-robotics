"""Job Q3 hold bisect: Lab's own scripted Franka lift, one env config per A/B, per-frame hold log.

Configs (all over Lab's own `IsaacContrib-Lift-Cube-Franka-IK-Abs`):
  baseline                     — the GA tree as shipped
  no_newton                    — sim.use_newton_actuators = False (the W2a default)
  grasp_wait_1s                — the state machine's GRASP_OBJECT wait 0.3 s -> 1.0 s
  solver_iter                  — arm+cube solver position/velocity iterations 8/0 -> 32/4

Per run it logs finger joint positions, the gripper's applied force, cube z, eef z, and the first frame where the
cube stops following the eef (leaves the fingers). A run counts as a hold if the cube stays >0.05 m up for 20 steps.

    /isaac-sim/python.sh docs/arena_spike/q7_hold_ab.py --report <json> [--configs baseline,no_newton]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--report", default="/workspace/cerberus-data/s17/q/q7_hold_ab.json")
_ap.add_argument("--configs", default="baseline,no_newton,grasp_wait_1s,solver_iter")
_ap.add_argument("--runs", type=int, default=5)
_ap.add_argument("--steps", type=int, default=900)
ARGS = _ap.parse_args()
sys.argv = ["q7_hold_ab"]  # AppLauncher must not see our flags

from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True)
simulation_app = launcher.app

import importlib.util

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TASK = "IsaacContrib-Lift-Cube-Franka-IK-Abs"
SM_PATH = "/workspace/isaaclab/scripts/environments/state_machine/lift_cube_sm.py"

CONFIGS = {
    "baseline": ({}, None),
    "no_newton": ({"sim.use_newton_actuators": False}, None),
    "grasp_wait_1s": ({}, 1.0),
    "solver_iter": (
        {
            "scene.robot.spawn.articulation_props.solver_position_iteration_count": 32,
            "scene.robot.spawn.articulation_props.solver_velocity_iteration_count": 4,
        },
        None,
    ),
}


def run_one(sm_mod, overrides: dict, grasp_wait: float | None, runs: int, steps: int) -> dict:
    env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1, overrides=overrides or None)
    env = gym.make(TASK, cfg=env_cfg)
    with torch.inference_mode():
        env.reset()
    u = env.unwrapped
    if grasp_wait is not None:
        sm_mod.PickSmWaitTime.GRASP_OBJECT = grasp_wait
    else:
        sm_mod.PickSmWaitTime.GRASP_OBJECT = 0.3

    actions = torch.zeros(u.action_space.shape, device=u.device)
    actions[:, 3] = 1.0
    desired_orientation = torch.zeros((u.num_envs, 4), device=u.device)
    desired_orientation[:, 1] = 1.0
    sm = sm_mod.PickAndLiftSm(env_cfg.sim.dt * env_cfg.decimation, u.num_envs, u.device, position_threshold=0.01)

    fingers = [n for n in u.scene["robot"].data.joint_names if "finger" in n]
    gids, _ = u.scene["robot"].find_joints(fingers)
    out = {"config_runs": []}
    for _ in range(runs):
        with torch.inference_mode():
            env.reset()
        start_z = float(u.scene["object"].data.root_pos_w[0, 2])
        best_rise, held, left_frame = 0.0, 0, None
        prev_eef, prev_cube = None, None
        rows = []
        for step in range(steps):
            with torch.inference_mode():
                env.step(actions)
                ee = u.scene["ee_frame"].data.target_pos_w.torch[..., 0, :].clone() - u.scene.env_origins
                eeq = u.scene["ee_frame"].data.target_quat_w.torch[..., 0, :].clone()
                obj = u.scene["object"].data
                obj_pos = obj.root_pos_w.torch - u.scene.env_origins
                des = u.command_manager.get_command("object_pose")[..., :3]
                actions = sm.compute(
                    torch.cat([ee, eeq], dim=-1),
                    torch.cat([obj_pos, desired_orientation], dim=-1),
                    torch.cat([des, desired_orientation], dim=-1),
                )
                fpos = u.scene["robot"].data.joint_pos[0, gids].tolist()
                try:
                    feff = u.scene["robot"].data.applied_torque[0, gids].tolist()
                except Exception:  # noqa: BLE001
                    feff = None
                eef_z = float(ee[0, 2])
                cube_z = float(obj.root_pos_w[0, 2])
            rise = cube_z - start_z
            best_rise = max(best_rise, rise)
            held = held + 1 if rise > 0.05 else 0
            if left_frame is None and prev_eef is not None and eef_z - prev_eef > 0.0008 and abs(cube_z - prev_cube) < 0.3 * (eef_z - prev_eef):
                left_frame = {"step": step, "eef_z": round(eef_z, 4), "cube_z": round(cube_z, 4),
                              "fingers": [round(v, 5) for v in fpos], "force": feff}
            prev_eef, prev_cube = eef_z, cube_z
            if step % 20 == 0:
                rows.append({"step": step, "eef_z": round(eef_z, 4), "cube_z": round(cube_z, 4),
                             "fingers": [round(v, 5) for v in fpos], "force": feff})
            if held >= 20:
                break
        out["config_runs"].append({
            "start_z": round(start_z, 5), "best_rise_m": round(best_rise, 5), "held": held >= 20,
            "left_fingers": left_frame, "steps": len(rows) and step + 1, "log": rows[-12:],
        })
    return out


def main() -> None:
    a = ARGS
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("lab_lift_sm", SM_PATH)
    sm_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm_mod)

    report = {"task": TASK, "runs_per_config": a.runs, "results": {}}
    for name in a.configs.split(","):
        overrides, grasp_wait = CONFIGS[name]
        report["results"][name] = run_one(sm_mod, overrides, grasp_wait, a.runs, a.steps)
        holds = sum(1 for r in report["results"][name]["config_runs"] if r["held"])
        print(f"[q7] {name}: holds {holds}/{a.runs}", flush=True)
    Path(a.report).write_text(json.dumps(report, indent=1))


try:
    main()
except Exception:  # noqa: BLE001
    import traceback

    Path("/workspace/cerberus-data/s17/q/q7_hold_ab.json").write_text(
        json.dumps({"status": "failed", "error": traceback.format_exc()[-4000:]}, indent=1)
    )
finally:
    import os

    os._exit(0)
