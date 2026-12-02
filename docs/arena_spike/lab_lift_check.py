"""Job Q3 (3): does Lab's own scripted Franka lift a cube on THIS stack? Same env + same state machine, instrumented.

Runs `IsaacContrib-Lift-Cube-Franka-IK-Abs` with the state machine class from Lab's own
`scripts/environments/state_machine/lift_cube_sm.py`, and prints the object's z per 25 steps plus the max rise.
A lift counts if the object rises >0.05 m above its reset height and stays there for 20 steps.
No Arena, no Lightwheel, no our-controller.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.argv = ["lab_lift_check"]

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app

import importlib.util

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TASK = "IsaacContrib-Lift-Cube-Franka-IK-Abs"
OUT = Path("/workspace/cerberus-data/s17/q/lab_lift_check.json")

report: dict = {"task": TASK, "status": "running"}
try:
    spec = importlib.util.spec_from_file_location(
        "lab_lift_sm", "/workspace/isaaclab/scripts/environments/state_machine/lift_cube_sm.py"
    )
    sm_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm_mod)

    env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    env = gym.make(TASK, cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    actions = torch.zeros(u.action_space.shape, device=u.device)
    actions[:, 3] = 1.0
    desired_orientation = torch.zeros((u.num_envs, 4), device=u.device)
    desired_orientation[:, 1] = 1.0
    sm = sm_mod.PickAndLiftSm(env_cfg.sim.dt * env_cfg.decimation, u.num_envs, u.device, position_threshold=0.01)

    start_z = float(u.scene["object"].data.root_pos_w[0, 2])
    zs: list[float] = []
    held = 0
    best_rise = 0.0
    for step in range(1400):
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
            z = float(obj.root_pos_w[0, 2])
        zs.append(round(z, 4))
        rise = z - start_z
        best_rise = max(best_rise, rise)
        held = held + 1 if rise > 0.05 else 0
        if step % 25 == 0:
            print(f"step {step:4d} object_z {z:.4f} rise {rise:+.4f}", flush=True)
        if held >= 20:
            report["lifted"] = True
            break
    report.update({
        "status": "done",
        "start_z": round(start_z, 5),
        "best_rise_m": round(best_rise, 5),
        "final_z": zs[-1] if zs else None,
        "steps": len(zs),
        "lifted": report.get("lifted", False),
        "z_tail": zs[-40:],
    })
except Exception:  # noqa: BLE001 - the report must be written whatever fails
    import traceback

    report["status"] = "failed"
    report["error"] = traceback.format_exc()[-3000:]
finally:
    OUT.write_text(json.dumps(report, indent=1))
    print("lab_lift_check written", OUT, flush=True)
    import os

    os._exit(0)
