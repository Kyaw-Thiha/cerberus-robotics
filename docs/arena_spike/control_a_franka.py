#!/usr/bin/env python3
"""Control (a): an Arena-native robot picks the same cube in the same kitchen.

The question this answers: when our Go2 + ARX5 cannot pick, is that our **asset** or the **kitchen/physics/stack**?
Arena's own Franka IK embodiment, in the same `lightwheel_kitchen_one_wall_coastal` kitchen, with the same
`dex_cube` and `bowl_ycb_robolab`, failing would point at the kitchen or the physics; succeeding would point at our
robot.

Construction is Arena's own: an `ArenaEnvGraphSpec` (the same schema its KitchenBench YAMLs use) parsed from a dict,
`build_arena_env_from_graph_spec`, then `ArenaEnvBuilder.make_registered()`. The pick itself is a closed-loop
relative-pose servo over the env's 7-D action space (6 pose deltas + gripper), because Arena ships no scripted
picker.

    python docs/arena_spike/control_a_franka.py --attempts 10 --report <json> [--capture-dir DIR] [--dry-run]

`--dry-run` touches no Isaac: it validates the spec dict against the same pydantic model the loader uses.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

KITCHEN = "lightwheel_kitchen_one_wall_coastal"
PICK = "pick_cube"
BOWL = "bowl"

# Same kitchen, same cube, same destination, same relation prim paths as
# isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_pick_and_place.yaml (release/0.4.0), with the
# embodiment swapped for Arena's own Franka IK and the object for the cube every failed run used.
SPEC: dict = {
    "env_name": "control_a_franka_cube_pick_place",
    "embodiment": {"id": "franka", "registry_name": "franka_ik", "params": {}},
    "background": {"id": "kitchen", "registry_name": KITCHEN, "params": {"collision_mode": "mesh"}},
    "objects": [
        {"id": PICK, "registry_name": "dex_cube", "params": {}},
        {"id": BOWL, "registry_name": "bowl_ycb_robolab", "params": {}},
    ],
    "object_references": [
        {"id": "right_counter_top", "parent_id": "kitchen",
         "prim_path": "counter_main_main_group/top_geometry_right", "object_type": "base"},
        {"id": "floor", "parent_id": "kitchen", "prim_path": "floor_room/geometry", "object_type": "base"},
    ],
    "relations": [
        {"kind": "is_anchor", "subject": "right_counter_top", "reference": None, "params": {}},
        {"kind": "is_anchor", "subject": "floor", "reference": None, "params": {}},
        {"kind": "on", "subject": PICK, "reference": "right_counter_top", "params": {}},
        {"kind": "on", "subject": BOWL, "reference": "right_counter_top", "params": {}},
        {"kind": "position_limits_box", "subject": PICK, "reference": None,
         "params": {"x_min": 0.55, "x_max": 0.85, "y_min": -0.35, "y_max": 0.05}},
        {"kind": "position_limits_box", "subject": BOWL, "reference": None,
         "params": {"x_min": 0.85, "x_max": 1.10, "y_min": -0.35, "y_max": 0.05}},
    ],
    "task": {
        "composition": "atomic",
        "description": "pick up the cube and place it in the bowl",
        "subtasks": [{"kind": "PickAndPlaceTask",
                      "params": {"pick_up_object": PICK, "destination_location": BOWL,
                                 "background_scene": "kitchen", "episode_length_s": 20.0}}],
    },
}

ROBOT_XY_Z = (0.30, -0.45, 0.78)  # UNVERIFIED: Franka's base on the kitchen floor in front of the counter, raised to
# counter height because the plain Franka embodiment has no stand (Arena's DROID does). Tuned on the first attempt if
# the counter is out of reach.
CLAMP_M = 0.02      # metres per control step
CLOSE_STEPS = 25
OPEN_STEPS = 15
GRIP_OPEN, GRIP_CLOSE = 1.0, -1.0


RELATION_KINDS = {"is_anchor", "on", "next_to", "rotate_around_solution", "position_limits_box",
                  "requires_reachability", "at_position"}


def _structure_problems() -> list[str]:
    """Checks that need no Isaac: the schema's required keys, id cross-references and relation kinds."""
    problems: list[str] = []
    for key in ("env_name", "embodiment", "background", "objects", "relations", "task"):
        if key not in SPEC:
            problems.append(f"missing key {key!r}")
    ids = {SPEC["embodiment"]["id"], SPEC["background"]["id"], *(o["id"] for o in SPEC["objects"])}
    refs = {r["id"] for r in SPEC.get("object_references", [])}
    for relation in SPEC["relations"]:
        if relation["kind"] not in RELATION_KINDS:
            problems.append(f"unknown relation kind {relation['kind']!r}")
        for field in ("subject", "reference"):
            value = relation.get(field)
            if value is not None and value not in ids | refs:
                problems.append(f"{relation['kind']}.{field} = {value!r} is not an asset or reference id")
    for reference in SPEC.get("object_references", []):
        if reference["parent_id"] not in {SPEC["background"]["id"], *(o["id"] for o in SPEC["objects"])}:
            problems.append(f"reference {reference['id']} has unknown parent {reference['parent_id']}")
    for subtask in SPEC["task"]["subtasks"]:
        for field in ("pick_up_object", "destination_location", "background_scene"):
            value = subtask["params"].get(field)
            if value not in ids:
                problems.append(f"task param {field} = {value!r} is not an asset id")
    return problems


def dry_run() -> int:
    """Structural checks always; the pydantic model when isaaclab is importable (it is not, off the pod)."""
    problems = _structure_problems()
    validated = None
    try:
        from isaaclab_arena.environment_spec.arena_env_graph_spec import (
            ArenaEnvGraphSpec,
        )

        validated = ArenaEnvGraphSpec(**SPEC).env_name
    except ImportError as exc:
        validated = f"needs the pod: {exc}"
    print(json.dumps({"ok": not problems, "problems": problems, "pydantic": validated,
                      "env_name": SPEC["env_name"], "objects": [o["id"] for o in SPEC["objects"]],
                      "relations": [r["kind"] for r in SPEC["relations"]]}, indent=2))
    return 0 if not problems else 1


def _pose_of(env, name: str):
    from common.cerberus_compat.isaac_data import as_tensor

    return as_tensor(env.scene[name].data.root_pos_w)[0]


def _eef(env):
    from common.cerberus_compat.isaac_data import as_tensor

    pos = as_tensor(env.obs_buf["policy"]["eef_pos"][0])
    quat = as_tensor(env.obs_buf["policy"]["eef_quat"][0])
    return pos, quat


def run(args) -> dict:
    report: dict = {"status": "running", "attempts": [], "spec": SPEC["env_name"]}
    out = Path(args.report)

    def write() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str))

    write()
    from isaaclab.app import AppLauncher

    app = AppLauncher({"headless": True, "enable_cameras": bool(args.capture_dir), "device": args.device}).app
    import gymnasium as gym
    import torch
    from isaaclab_arena.environment_spec.arena_env_graph_conversion_utils import (
        build_arena_env_from_graph_spec,
    )
    from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

    spec = ArenaEnvGraphSpec(**SPEC)
    arena_env = build_arena_env_from_graph_spec(spec, enable_cameras=False)
    builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=1, solve_relations=True, device=args.device))
    name, env_cfg, _ = builder.build_registered()
    if os.environ.get("CERBERUS_NEWTON_ACTUATORS", "").lower() in ("off", "0", "false"):
        env_cfg.sim.use_newton_actuators = False
    report["env_name"] = name
    report["physics"] = type(env_cfg.sim.physics).__name__
    print(f"[control-a] env {name}, physics {report['physics']}", flush=True)
    env = gym.make(name, cfg=env_cfg).unwrapped
    write()

    success_term = getattr(env_cfg.terminations, "success", None)
    act_dim = int(env.action_space.shape[-1])
    report["action_dim"] = act_dim

    def success() -> bool:
        if success_term is None:
            return False
        return bool(success_term.func(env, **success_term.params)[0])

    for attempt in range(args.attempts):
        env.reset()
        trace: list[dict] = []
        cube = _pose_of(env, PICK)
        bowl = _pose_of(env, BOWL)
        phase = "approach"
        closed = 0
        status = "max_steps"
        for step in range(args.steps):
            eef_pos, _ = _eef(env)
            target = cube.clone()
            grip = GRIP_OPEN
            if phase in ("approach", "descend"):
                target[2] = cube[2] + (0.10 if phase == "approach" else 0.0)
                if phase == "descend" and float((eef_pos - target).norm()) < 0.012:
                    phase, closed = "close", CLOSE_STEPS
            elif phase == "close":
                grip = GRIP_CLOSE
                closed -= 1
                if closed <= 0:
                    phase = "lift"
            elif phase == "lift":
                grip = GRIP_CLOSE
                target = cube.clone()
                target[2] = cube[2] + 0.12
                if float((eef_pos - target).norm()) < 0.015:
                    phase = "transfer"
            elif phase == "transfer":
                grip = GRIP_CLOSE
                target = bowl.clone()
                target[2] = bowl[2] + 0.12
                if float((eef_pos - target).norm()) < 0.02:
                    phase = "place"
            elif phase == "place":
                grip = GRIP_CLOSE
                target = bowl.clone()
                target[2] = bowl[2] + 0.01
                if float((eef_pos - target).norm()) < 0.015:
                    phase, closed = "open", OPEN_STEPS
            elif phase == "open":
                grip = GRIP_OPEN
                closed -= 1
                if closed <= 0:
                    phase = "retreat"
            elif phase == "retreat":
                target = bowl.clone()
                target[2] = bowl[2] + 0.15
                if float((eef_pos - target).norm()) < 0.02:
                    status = "script_done"
                    break
            delta = (target - eef_pos).clamp(-CLAMP_M, CLAMP_M)
            action = torch.zeros((1, act_dim), device=env.device)
            action[0, 0:3] = delta
            action[0, -1] = grip
            env.step(action)
            if step % 4 == 0:
                trace.append({"step": step, "phase": phase,
                              "eef": [round(float(v), 4) for v in eef_pos],
                              "cube": [round(float(v), 4) for v in cube],
                              "success": success()})
            if success():
                status = "success"
                break
        entry = {"attempt": attempt, "status": status, "trace": trace[-60:],
                 "cube_final": [round(float(v), 4) for v in _pose_of(env, PICK)],
                 "success": success()}
        report["attempts"].append(entry)
        print(f"[control-a] attempt {attempt}: {status}", flush=True)
        write()
    report["status"] = "done"
    report["successes"] = sum(1 for a in report["attempts"] if a["success"])
    write()
    print(json.dumps({"successes": report["successes"], "attempts": len(report["attempts"])}, indent=2))
    try:
        app.close()
    finally:
        os._exit(0 if report["successes"] else 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attempts", type=int, default=10)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--report", default="data/reports/s17q/control_a.json")
    ap.add_argument("--capture-dir", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        return dry_run()
    try:
        run(args)
    except BaseException as exc:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                                                 "tb": traceback.format_exc()[-3000:]}, indent=2))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
