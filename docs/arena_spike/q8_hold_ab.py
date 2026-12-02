"""Job Q3 hold bisect v2: Lab's own scripted Franka lift, baseline vs use_newton_actuators=False.

Each config writes its OWN file (<outdir>/<config>.json) as soon as it finishes, so one config failing cannot
overwrite another's result (the q7 mistake). `--pilot` builds one env, prints the parsed sim flag and the actuator
group classes, and exits — run that first, it costs seconds and proves the override path.

The flag is set on the PARSED cfg object (env_cfg.sim.use_newton_actuators = False) before gym.make, which is what
SimulationContext reads; hydra rejects it at parse time on this tree.

    /isaac-sim/python.sh docs/arena_spike/q8_hold_ab.py --pilot
    /isaac-sim/python.sh docs/arena_spike/q8_hold_ab.py --configs baseline,no_newton --runs 10
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--outdir", default="/workspace/cerberus-data/s17/q/q8")
_ap.add_argument("--configs", default="baseline,no_newton")
_ap.add_argument("--runs", type=int, default=10)
_ap.add_argument("--steps", type=int, default=300)
_ap.add_argument("--pilot", action="store_true")
_ap.add_argument("--task", default="IsaacContrib-Lift-Cube-Franka-IK-Abs",
                 help="Lab lift task id; the W2a tree may only have the non-contrib Isaac-Lift-Cube-Franka-IK-Abs")
ARGS = _ap.parse_args()
sys.argv = ["q8_hold_ab"]

from isaaclab.app import AppLauncher

launcher = AppLauncher(headless=True)
simulation_app = launcher.app

import importlib.util

import gymnasium as gym
import torch
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TASK = ARGS.task
SM_PATH = "/workspace/isaaclab/scripts/environments/state_machine/lift_cube_sm.py"
OUT = Path(ARGS.outdir)


def build(no_newton: bool):
    global TASK
    try:
        env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    except Exception as exc:
        alt = "Isaac-Lift-Cube-Franka-IK-Abs"
        if TASK == alt:
            raise
        print(f"[q8] {TASK} unavailable ({type(exc).__name__}); falling back to {alt}", flush=True)
        TASK = alt
        env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    if no_newton:
        env_cfg.sim.use_newton_actuators = False
    env = gym.make(TASK, cfg=env_cfg)
    return env_cfg, env


def describe(env_cfg, env) -> dict:
    robot = env.unwrapped.scene["robot"]
    groups = {}
    for name, act in getattr(robot, "actuators", {}).items():
        groups[name] = type(act).__name__
    return {
        "task": TASK,
        "sim.use_newton_actuators": bool(env_cfg.sim.use_newton_actuators),
        "context_flag": bool(getattr(env.unwrapped.sim.cfg, "use_newton_actuators", None)),
        "actuator_groups": groups,
        "finger_joint_names": [n for n in robot.data.joint_names if "finger" in n],
    }


def run_one(sm_mod, no_newton: bool, runs: int, steps: int) -> dict:
    env_cfg, env = build(no_newton)
    u = env.unwrapped
    info = describe(env_cfg, env)
    with torch.inference_mode():
        env.reset()
    sm_mod.PickSmWaitTime.GRASP_OBJECT = 0.3
    actions = torch.zeros(u.action_space.shape, device=u.device)
    actions[:, 3] = 1.0
    desired_orientation = torch.zeros((u.num_envs, 4), device=u.device)
    desired_orientation[:, 1] = 1.0
    sm = sm_mod.PickAndLiftSm(env_cfg.sim.dt * env_cfg.decimation, u.num_envs, u.device, position_threshold=0.01)
    fingers = [n for n in u.scene["robot"].data.joint_names if "finger" in n]
    gids, _ = u.scene["robot"].find_joints(fingers)

    out = {"env": info, "runs": []}
    for _ in range(runs):
        with torch.inference_mode():
            env.reset()
        start_z = float(u.scene["object"].data.root_pos_w[0, 2])
        best, held, left, prev = 0.0, 0, None, None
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
                fpos = [round(float(v), 5) for v in u.scene["robot"].data.joint_pos[0, gids].tolist()]
                try:
                    feff = [round(float(v), 4) for v in u.scene["robot"].data.applied_torque[0, gids].tolist()]
                except Exception:  # noqa: BLE001
                    feff = None
                eef_z = float(ee[0, 2])
                cube_z = float(obj.root_pos_w[0, 2])
            rise = cube_z - start_z
            best = max(best, rise)
            held = held + 1 if rise > 0.05 else 0
            if (
                left is None
                and prev is not None
                and eef_z - prev[0] > 0.0008
                and abs(cube_z - prev[1]) < 0.3 * (eef_z - prev[0])
            ):
                left = {"step": step, "eef_z": round(eef_z, 4), "cube_z": round(cube_z, 4),
                        "fingers": fpos, "force": feff}
            prev = (eef_z, cube_z)
            if step % 30 == 0:
                rows.append({"step": step, "eef_z": round(eef_z, 4), "cube_z": round(cube_z, 4),
                             "fingers": fpos, "force": feff})
            if held >= 20:
                break
        out["runs"].append({"start_z": round(start_z, 5), "best_rise_m": round(best, 5),
                            "held": held >= 20, "steps": step + 1, "left_fingers": left, "log": rows[-10:]})
    out["held_count"] = sum(1 for r in out["runs"] if r["held"])
    out["runs_requested"] = runs
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Lab's lift_cube_sm.py on the W2a tree parses argv AND builds its own AppLauncher at module level, so it
    # cannot be imported as a module there. Execute only the part above that statement: imports + the state
    # machine classes (PickAndLiftSm, PickSmWaitTime), none of the app bootstrap.
    src = Path(SM_PATH).read_text()
    cut = src.find("args_cli = parser.parse_args()")
    if cut == -1:
        spec = importlib.util.spec_from_file_location("lab_lift_sm", SM_PATH)
        sm_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sm_mod)
    else:
        import types

        sm_mod = types.ModuleType("lab_lift_sm_vendored")
        sm_mod.__file__ = SM_PATH
        exec(compile(src[:cut], SM_PATH, "exec"), sm_mod.__dict__)  # noqa: S102 - vendoring Lab's own file
    if ARGS.pilot:
        name = ARGS.configs.split(",")[0]
        env_cfg, env = build(name == "no_newton")
        rep = {"config": name, **describe(env_cfg, env)}
        (OUT / f"pilot_{name}.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1), flush=True)
        return
    names = ARGS.configs.split(",")
    if len(names) > 1:
        raise SystemExit("one config per process (Isaac allows a single SimulationContext); loop in the shell")
    for name in names:
        res = run_one(sm_mod, name == "no_newton", ARGS.runs, ARGS.steps)
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(f"[q8] {name}: held {res['held_count']}/{res['runs_requested']}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - never lose a finished config's file
        import traceback

        (OUT / "error.json").write_text(json.dumps({"error": traceback.format_exc()[-4000:]}, indent=1))
        print(traceback.format_exc()[-2000:], flush=True)
    finally:
        import os

        os._exit(0)
