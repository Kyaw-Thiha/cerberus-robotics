#!/usr/bin/env python3
"""One servo, two robots: control (a) vs control (c) with identical controller code.

Question: when Go2+ARX5 fails to pick, is it the robot or the kitchen/physics? This script drives **Arena's own
Franka** (`--robot franka`) and **our Go2+ARX5 with the patched asset** (`--robot go2arx5`) with the *same* phase
machine, the same action convention (6 relative pose deltas + 1 gripper), the same clamps, the same cube placement
relative to each robot's base, and the same per-attempt measurements. A difference between the two can then only come
from the robot.

Per attempt it records, every few control steps and always at the close phase:
  * finger opening (metres between the two pad bodies, and each body's joint position where available),
  * the pad-mid -> cube-centre vector expressed in the end-effector frame at the first close step (the number that
    says whether the pads straddle the object),
  * the cube height at lift (and how far it rose from its start).

    python docs/arena_spike/scripted_pick_compare.py --robot franka --attempts 10 --report <json>
    CERBERUS_GO2_ARX5_USD=.../go2_arx5_fixed.usd python docs/arena_spike/scripted_pick_compare.py --robot go2arx5 ...

CPU-testable parts: `--dry-run` validates the phase machine on synthetic poses (no Isaac).
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

# --- robot-specific facts, and nothing else ---------------------------------------------------------------
ROBOTS = {
    "franka": {"eef_obs": True, "pads": ("panda_leftfinger", "panda_rightfinger"), "eef_body": "panda_hand",
               "cube": None, "base_z": 0.78},
    "go2arx5": {"eef_obs": True, "pads": ("link7", "link8"), "eef_body": "eef_link",
                "cube": None, "base_z": 0.40},
}
CUBE_OFFSET_FWD_M = 0.35   # cube is placed this far in front of the robot base, at counter height, for both robots
CUBE_COUNTER_Z_M = 0.93    # counter top + half cube
CLAMP_M = 0.02
CLOSE_STEPS = 25
OPEN_STEPS = 15
GRIP_OPEN, GRIP_CLOSE = 1.0, -1.0


def phase_target(phase: str, cube, bowl, closed: int):
    """The phase machine. Pure function of state, so it can be tested without Isaac.

    Returns (target_xyz, gripper_command, next_phase or None). `cube`/`bowl` are 3-vectors.
    """
    if phase == "approach":
        return (cube[0], cube[1], cube[2] + 0.10), GRIP_OPEN, None
    if phase == "descend":
        return (cube[0], cube[1], cube[2]), GRIP_OPEN, None
    if phase == "close":
        return (cube[0], cube[1], cube[2]), GRIP_CLOSE, ("lift" if closed <= 0 else None)
    if phase == "lift":
        return (cube[0], cube[1], cube[2] + 0.12), GRIP_CLOSE, None
    if phase == "transfer":
        return (bowl[0], bowl[1], bowl[2] + 0.12), GRIP_CLOSE, None
    if phase == "place":
        return (bowl[0], bowl[1], bowl[2] + 0.01), GRIP_CLOSE, None
    if phase == "open":
        return (bowl[0], bowl[1], bowl[2] + 0.01), GRIP_OPEN, ("retreat" if closed <= 0 else None)
    if phase == "retreat":
        return (bowl[0], bowl[1], bowl[2] + 0.15), GRIP_OPEN, "done"
    return (cube[0], cube[1], cube[2] + 0.10), GRIP_OPEN, "done"


def advance(phase: str, closed: int, dist_m: float) -> tuple[str, int]:
    """Phase transitions, pure. `dist_m` is the distance from the eef to the phase's target this step."""
    if phase == "approach" and dist_m < 0.015:
        return "descend", closed
    if phase == "descend" and dist_m < 0.012:
        return "close", CLOSE_STEPS
    if phase == "close":
        closed -= 1
        return ("lift", closed) if closed <= 0 else (phase, closed)
    if phase == "lift" and dist_m < 0.015:
        return "transfer", closed
    if phase == "transfer" and dist_m < 0.02:
        return "place", closed
    if phase == "place" and dist_m < 0.015:
        return "open", OPEN_STEPS
    if phase == "open":
        closed -= 1
        return ("retreat", closed) if closed <= 0 else (phase, closed)
    if phase == "retreat" and dist_m < 0.02:
        return "done", closed
    return phase, closed


def dry_run() -> int:
    """Exercise the phase machine without Isaac: it must visit every phase and end at done."""
    seen, phase, closed = [], "approach", CLOSE_STEPS
    cube, bowl = [0.5, 0.0, 0.93], [0.8, 0.0, 0.93]
    dist = 0.5  # the servo closes the gap geometrically; model it as shrinking every step
    for _ in range(400):
        target, grip, _ = phase_target(phase, cube, bowl, closed)
        seen.append(phase)
        phase, closed = advance(phase, closed, dist)
        dist = max(0.0, dist - 0.01)
        if phase == "done":
            break
    ok = phase == "done" and {"approach", "descend", "close", "lift", "place"} <= set(seen)
    print(json.dumps({"ok": ok, "phases": sorted(set(seen)), "steps": len(seen)}, indent=2))
    return 0 if ok else 1


def _t(x):
    from common.cerberus_compat.isaac_data import as_tensor

    return as_tensor(x)


def build_env(robot: str, args):
    """(env, cube_key, cfg) for the requested robot. Both paths end in Arena's builder."""
    import gymnasium as gym

    if robot == "franka":
        from isaaclab_arena.environment_spec.arena_env_graph_conversion_utils import (
            build_arena_env_from_graph_spec,
        )
        from isaaclab_arena.environment_spec.arena_env_graph_spec import (
            ArenaEnvGraphSpec,
        )
        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

        from docs.arena_spike.control_a_franka import SPEC

        spec = ArenaEnvGraphSpec(**SPEC)
        arena_env = build_arena_env_from_graph_spec(spec, enable_cameras=False)
        builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=1, solve_relations=True, device=args.device))
        name, cfg, _ = builder.build_registered()
        return gym.make(name, cfg=cfg).unwrapped, "pick_cube", cfg

    from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb

    parser2 = argparse.ArgumentParser()
    emb.add_environment_cli_args(parser2)
    ns = parser2.parse_args(["--pick_kind", "arena", "--pick_object", "dex_cube", "--headless"])
    factory = emb.get_arena_classes()[emb.ENV_FACTORY_CLASS]()
    arena_env = factory.get_env(ns)
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

    builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=1, solve_relations=False,
                                                            mimic=False, device=args.device))
    name, cfg, _ = builder.build_registered()
    return gym.make(name, cfg=cfg).unwrapped, "dex_cube", cfg


def run(args) -> dict:
    report: dict = {"status": "running", "robot": args.robot, "attempts": []}
    out = Path(args.report)

    def write():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str))

    write()
    from isaaclab.app import AppLauncher

    app = AppLauncher({"headless": True, "enable_cameras": False, "device": args.device}).app
    import torch

    env, cube_key, cfg = build_env(args.robot, args)
    report["env"] = {"class": type(env).__name__, "cube_key": cube_key, "physics": type(cfg.sim.physics).__name__}
    print(f"[cmp] {args.robot}: {report['env']}", flush=True)
    write()

    spec = ROBOTS[args.robot]
    success_term = getattr(cfg.terminations, "success", None)
    act_dim = int(env.action_space.shape[-1])

    def body_pos(name):
        return _t(env.scene["robot"].data.body_pos_w[0, env.scene["robot"].data.body_names.index(name)])

    def pad_state():
        p0, p1 = (body_pos(spec["pads"][0]), body_pos(spec["pads"][1]))
        return p0, p1, float((p0 - p1).norm())

    def rot_matrix_to_vec(quat):
        # (pad_mid - cube) in the eef frame needs the eef rotation; use the rotation matrix from the quaternion
        w, x, y, z = [float(v) for v in quat]
        r = torch.tensor([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]],
                         device=env.device)
        return r

    for attempt in range(args.attempts):
        env.reset()
        robot_base = _t(env.scene["robot"].data.root_pos_w[0])
        counter_z = CUBE_COUNTER_Z_M
        # same pose relative to each robot: CUBE_OFFSET_FWD_M in front (+x of the env), on the counter plane
        cube_pose = torch.tensor([[robot_base[0] + CUBE_OFFSET_FWD_M, robot_base[1], counter_z, 1.0, 0.0, 0.0, 0.0]],
                                 device=env.device)
        cube = env.scene[cube_key]
        cube.write_root_pose_to_sim(cube_pose)
        cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
        for _ in range(10):
            env.step(torch.zeros((1, act_dim), device=env.device))
        cube0 = _t(cube.data.root_pos_w[0]).clone()
        if args.grasp_forward_offset_m:
            # shift the target along the robot->cube direction: negative pulls it toward the robot, positive pushes it
            # away. Same convention for both robots, so the bracket is comparable.
            robot_xy = _t(env.scene["robot"].data.root_pos_w[0])[:2]
            d = (cube0[:2] - robot_xy)
            n = float(d.norm()) or 1.0
            cube0 = cube0 + torch.tensor([d[0] / n, d[1] / n, 0.0], device=env.device) * args.grasp_forward_offset_m
        # InteractiveScene has keys()/__getitem__ but no __contains__ (membership would call scene[0]).
        bowl_pos = _t(env.scene["bowl"].data.root_pos_w[0]).clone() if "bowl" in set(env.scene.keys()) else \
            cube0 + torch.tensor([0.2, 0.0, 0.0], device=env.device)

        phase, closed, opening, close_metrics, lift_z = "approach", CLOSE_STEPS, [], None, None
        status = "max_steps"
        for step in range(args.steps):
            eef_pos = _t(env.obs_buf["policy"]["eef_pos"][0])
            target, grip, nxt = phase_target(phase, cube0.tolist(), bowl_pos.tolist(), closed)
            dist = float((eef_pos - torch.tensor(target, device=env.device)).norm())
            phase, closed = advance(phase, closed, dist)
            if phase == "close" and close_metrics is None:
                p0, p1, gap = pad_state()
                eef_quat = _t(env.obs_buf["policy"]["eef_quat"][0])
                mid = (p0 + p1) / 2.0
                vec_world = mid - _t(cube.data.root_pos_w[0])
                vec_eef = rot_matrix_to_vec(eef_quat).T @ vec_world
                close_metrics = {"pad_gap_m": round(gap, 4),
                                 "pad_mid_minus_cube_in_eef_m": [round(float(v), 4) for v in vec_eef],
                                 "distance_m": round(float(vec_eef.norm()), 4)}
            if phase == "lift":
                lift_z = float(_t(cube.data.root_pos_w[0])[2] - cube0[2])
            action = torch.zeros((1, act_dim), device=env.device)
            delta = (torch.tensor(target, device=env.device) - eef_pos).clamp(-CLAMP_M, CLAMP_M)
            action[0, 0:3] = delta
            action[0, -1] = grip
            env.step(action)
            if phase == "done":
                status = "script_done"
                break
            if step % 5 == 0:
                p0, p1, gap = pad_state()
                opening.append({"step": step, "phase": phase, "gap_m": round(gap, 4)})
            if phase == "done":
                status = "script_done"
                break
            if success_term is not None and bool(success_term.func(env, **success_term.params)[0]):
                status = "success"
                break
        entry = {"attempt": attempt, "status": status, "opening": opening[-80:],
                 "close": close_metrics,
                 "cube_start": [round(float(v), 4) for v in cube0],
                 "cube_end": [round(float(v), 4) for v in _t(cube.data.root_pos_w[0])],
                 "lift_rise_m": None if lift_z is None else round(lift_z, 4)}
        report["attempts"].append(entry)
        print(f"[cmp] {args.robot} attempt {attempt}: {status} close={close_metrics}", flush=True)
        write()
    report["status"] = "done"
    report["successes"] = sum(1 for a in report["attempts"] if a["status"] == "success")
    write()
    print(json.dumps({"robot": args.robot, "successes": report["successes"]}, indent=2))
    try:
        app.close()
    finally:
        os._exit(0 if report["successes"] else 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=tuple(ROBOTS), default="franka")
    ap.add_argument("--attempts", type=int, default=10)
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--report", default="data/reports/s17q/compare.json")
    ap.add_argument("--grasp_forward_offset_m", type=float, default=0.0,
                    help="shift the grasp target along the robot->cube direction (metres)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        return dry_run()
    try:
        run(args)
    except BaseException as exc:  # the report must survive whatever Kit does
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps({"status": "failed", "robot": args.robot,
                                                 "error": f"{type(exc).__name__}: {exc}",
                                                 "tb": traceback.format_exc()[-3000:]}, indent=2))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
