#!/usr/bin/env python3
"""Record 500 deterministic teacher rollouts from a usable checkpoint into an HDF5 dataset.

Simulator path (UNTESTED IN SIMULATOR): builds the teacher env with the same variant teacher.yaml,
loads the RSL-RL checkpoint, rolls out parallel envs until --num-rollouts episodes finish, and saves
per-episode ``actions`` (T,10) + ``obs/policy`` (T,D) under ``data/demo_N``. CPU ``--dry-run`` prints
the plan only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "script": "record_teacher_rollouts",
        "status": "DRY_RUN",
        "checkpoint": str(args.checkpoint),
        "out": str(args.out),
        "num_rollouts": int(args.num_rollouts),
        "num_envs": int(args.num_envs),
        "steps_per_env_episode": int(args.steps),
        "seed": int(args.seed),
        "teacher_config": str(args.teacher_config) if args.teacher_config else None,
        "label": "UNTESTED IN SIMULATOR",
    }


def _run(args: argparse.Namespace) -> int:
    import h5py
    import numpy as np
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    zero_friction = False
    if args.teacher_config:
        import policy.manipulation.skills.articulated_open.staged_reset_buffer as srb

        cfg_path = Path(args.teacher_config).resolve()
        srb.DEFAULT_TEACHER_CONFIG = cfg_path
        zero_friction = common.zero_handle_friction_requested(
            yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        )
    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import (
        check_checkpoint_format,
        make_runner,
    )
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    register.register_all()
    task_id = register.TASK_ID_DRAWER if args.task == "drawer" else register.TASK_ID_DOOR
    env_cfg = load_env_cfg(task_id)
    if zero_friction and not common.zero_out_handle_friction_cfg(env_cfg):
        raise RuntimeError("L3 zero_handle_friction: env cfg has no cabinet_physics_material params")
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = int(args.seed)
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=args.leg_models,
        seed=int(args.seed),
        staged_reset=None,
        experiment_tag="record_teacher_rollouts",
    )
    agent_cfg = load_agent_cfg(task_id)
    agent_cfg.logger = "tensorboard"
    agent_cfg.device = str(args.device)
    agent_cfg.seed = int(args.seed)
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    vec = RslRlVecEnvWrapper(env)
    vec.num_actions = int(env.action_dim)
    check_checkpoint_format(str(args.checkpoint))
    runner = make_runner(vec, agent_cfg, log_dir=None, device=str(args.device))
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=str(args.device))
    obs = vec.get_observations().to(args.device)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env_ep_chunks: list[list[dict[str, Any]]] = [[] for _ in range(int(args.num_envs))]
    completed = 0
    demo_index = 0
    steps_since_reset = 0
    t0 = time.monotonic()
    fh = h5py.File(str(out), "w")
    data_grp = fh.create_group("data")
    try:
        with torch.inference_mode():
            while completed < int(args.num_rollouts):
                actions = policy(obs)
                obs_np = obs.detach().cpu().numpy()
                act_np = actions.detach().cpu().numpy()
                obs, _rew, dones, _extras = vec.step(actions.to(args.device))
                steps_since_reset += 1
                dones_np = dones.detach().cpu().numpy().astype(bool).reshape(-1)
                for i in range(int(args.num_envs)):
                    env_ep_chunks[i].append({"obs": obs_np[i].copy(), "action": act_np[i].copy()})
                for i in range(int(args.num_envs)):
                    if dones_np[i] and completed < int(args.num_rollouts):
                        ep = env_ep_chunks[i]
                        if ep:
                            g = data_grp.create_group(f"demo_{demo_index}")
                            g.create_dataset("actions", data=np.stack([r["action"] for r in ep]))
                            g.create_dataset("obs/policy", data=np.stack([r["obs"] for r in ep]))
                            g.attrs["success"] = False
                            demo_index += 1
                            completed += 1
                        env_ep_chunks[i] = []
                if steps_since_reset >= int(args.steps):
                    # Force-finish any envs that did not signal done at the episode cap.
                    for i in range(int(args.num_envs)):
                        if env_ep_chunks[i] and completed < int(args.num_rollouts):
                            ep = env_ep_chunks[i]
                            g = data_grp.create_group(f"demo_{demo_index}")
                            g.create_dataset("actions", data=np.stack([r["action"] for r in ep]))
                            g.create_dataset("obs/policy", data=np.stack([r["obs"] for r in ep]))
                            demo_index += 1
                            completed += 1
                            env_ep_chunks[i] = []
                    steps_since_reset = 0
        fh.attrs["num_rollouts"] = demo_index
        fh.attrs["checkpoint"] = str(args.checkpoint)
        fh.attrs["recipe_label"] = str(getattr(env, "_recipe", {}).get("label", ""))
    finally:
        fh.close()
        env.close()
    summary = {"status": "MEASURED", "rollouts": demo_index, "out": str(out),
               "wall_clock_s": time.monotonic() - t0}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=("drawer", "door"), default="drawer")
    ap.add_argument("--num-rollouts", type=int, default=500)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--leg_models", default=None)
    ap.add_argument("--teacher_config", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, sort_keys=True))
        return 0
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    try:
        return _run(args)
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
