#!/usr/bin/env python3
"""Resume articulated_open teacher training from an RSL-RL checkpoint to an absolute iteration budget.

CPU ``--dry_run`` validates argument construction and the resume plan without Isaac Lab/torch; the
GPU path builds the same teacher env/recipe as scripts/train_articulated_open_teacher.py, loads the
checkpoint via OnPolicyRunner.load, continues learning, and saves model_<iteration>.pt every
``--save_interval`` iterations (periodic RSL-RL saves plus the final model). Deterministic evals
at 200/300/400 are launched by scripts/drawer_teacher_continue.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Resume the articulated_open teacher from a checkpoint.")
    p.add_argument("--resume_from", "--resume-from", dest="resume_from", required=True)
    p.add_argument("--task", choices=("drawer", "door"), default="drawer")
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument(
        "--max_iterations",
        type=int,
        default=400,
        help="absolute total iteration budget (not additional iterations)",
    )
    p.add_argument("--epoch_iterations", type=int, default=50)
    p.add_argument("--save_interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--teacher_config", "--teacher-config", dest="teacher_config", default=None)
    p.add_argument("--log_dir", "--log-dir", dest="log_dir", default=None)
    p.add_argument("--leg_models", default=os.environ.get("JEPLO_V2_MODELS") or None)
    p.add_argument("--handle_distance_m", type=float, default=None)
    p.add_argument("--run_name", default="drawer_teacher_continue")
    p.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true")
    p.add_argument(
        "--dry_run_loaded_iter",
        type=int,
        default=98,
        help="assumed checkpoint iter for --dry_run only (model_98.pt has iter=98)",
    )
    return p


def validate_args(args: argparse.Namespace) -> None:
    if int(args.num_envs) <= 0:
        raise ValueError(f"--num_envs must be > 0, got {args.num_envs}")
    if int(args.max_iterations) <= 0:
        raise ValueError(f"--max_iterations must be > 0, got {args.max_iterations}")
    if int(args.epoch_iterations) <= 0:
        raise ValueError(f"--epoch_iterations must be > 0, got {args.epoch_iterations}")
    if int(args.save_interval) <= 0:
        raise ValueError(f"--save_interval must be > 0, got {args.save_interval}")
    if int(args.seed) < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")
    if not str(args.resume_from).strip():
        raise ValueError("--resume_from must be non-empty")
    if int(args.dry_run_loaded_iter) < 0:
        raise ValueError(f"--dry_run_loaded_iter must be >= 0, got {args.dry_run_loaded_iter}")


def _patch_teacher_config(args: argparse.Namespace) -> None:
    if not args.teacher_config:
        return
    import policy.manipulation.skills.articulated_open.staged_reset_buffer as srb

    srb.DEFAULT_TEACHER_CONFIG = Path(str(args.teacher_config)).resolve()


def _leg_models_exists(path: str | None) -> bool:
    if not path:
        return False
    p = Path(str(path))
    if p.is_dir():
        return (p / "policy.onnx").is_file() and (p / "sensor_estimator.onnx").is_file()
    return p.is_file() and p.with_name("policy.onnx").is_file()


def preflight(args: argparse.Namespace) -> None:
    if not Path(str(args.resume_from)).is_file():
        raise SystemExit(f"--resume_from checkpoint does not exist: {args.resume_from!r}")
    if args.teacher_config and not Path(str(args.teacher_config)).is_file():
        raise SystemExit(f"--teacher_config does not exist: {args.teacher_config!r}")
    _patch_teacher_config(args)
    from policy.manipulation.skills.articulated_open import env_cfg as skill_env_cfg

    recipe = skill_env_cfg.recipe_config()
    if not recipe["pin_base"] and not _leg_models_exists(args.leg_models):
        raise SystemExit(
            "--leg_models (or JEPLO_V2_MODELS) must point to the frozen arm-aware v2 ONNX pair "
            f"when recipe.pin_base is false; got {args.leg_models!r}"
        )


def build_dry_run_payload(args: argparse.Namespace) -> dict[str, Any]:
    _patch_teacher_config(args)
    from policy.manipulation.skills.articulated_open import env_cfg as skill_env_cfg
    from policy.manipulation.skills.articulated_open.teacher_continue import resume_plan

    plan = resume_plan(
        int(args.dry_run_loaded_iter),
        max_iterations=int(args.max_iterations),
        save_interval=int(args.save_interval),
    )
    recipe = skill_env_cfg.recipe_config()
    return {
        "schema": "cerberus.articulated_open_teacher.continue_plan/1",
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "resume_from": str(args.resume_from),
        "task": args.task,
        "num_envs": int(args.num_envs),
        "seed": int(args.seed),
        "max_iterations": int(args.max_iterations),
        "epoch_iterations": int(args.epoch_iterations),
        "save_interval": int(args.save_interval),
        "teacher_config": str(args.teacher_config) if args.teacher_config else None,
        "recipe": recipe,
        "loaded_iter": int(args.dry_run_loaded_iter),
        "loaded_iter_source": "dry_run_loaded_iter (assumed; --dry_run does not load the checkpoint)",
        "resume_plan": plan,
        "restores": {
            "actor": "actor_state_dict incl. distribution.std_param (action std) and MLP weights/bias",
            "critic": "critic_state_dict MLP weights/bias",
            "optimizer": "optimizer_state_dict (Adam state + param_groups incl. adapted learning_rate)",
            "iteration": "OnPolicyRunner.current_learning_iteration = checkpoint['iter']",
            "not_restored": [
                "env/rollout state and episode buffers",
                "RNG streams (torch/numpy/env)",
                "observation normalizers (Lab cfg obs_normalization=false -> Identity)",
                "RND state (not configured)",
                "infos (checkpoint infos is None)",
            ],
            "source": "rsl_rl 5.5.1 OnPolicyRunner.load / PPO.load",
        },
        "only_gpu_confirms": [
            "checkpoint torch.load + OnPolicyRunner.load on the installed rsl-rl-lib",
            "Runner.learn continuing from checkpoint['iter'] with optimizer/Adam state",
            "periodic RSL-RL saves at it % save_interval == 0 and final model_<last>.pt",
            "deterministic evals at model_200/model_300/model_400 via scripts/drawer_teacher_continue.sh",
        ],
    }


def run_gpu(args: argparse.Namespace, app_launcher: Any) -> int:
    import gymnasium as gym  # noqa: F401 - registers gym env spaces used by Lab
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import make_runner
    from policy.manipulation.skills.articulated_open import env_cfg as skill_env_cfg
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_continue import (
        describe_checkpoint_dict,
        resume_plan,
    )
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
        reward_weight_sum,
    )

    register.register_all()
    task_id = register.TASK_ID_DRAWER if args.task == "drawer" else register.TASK_ID_DOOR
    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = int(args.seed)
    device = str(getattr(args, "device", None) or "cuda:0")
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = device

    log_dir = (
        Path(args.log_dir).resolve()
        if args.log_dir
        else Path(str(args.resume_from)).resolve().parent
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    agent_cfg = load_agent_cfg(task_id)
    agent_cfg.logger = "tensorboard"
    agent_cfg.max_iterations = int(args.max_iterations)
    agent_cfg.save_interval = int(args.save_interval)
    agent_cfg.seed = int(args.seed)
    agent_cfg.device = device
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=args.leg_models,
        seed=int(args.seed),
        staged_reset=None,
        handle_distance_m=args.handle_distance_m,
        experiment_tag=str(args.run_name),
    )
    if reward_weight_sum(env.reward_manager) <= 0.0:
        env.close()
        raise SystemExit("all active reward term weights are 0.0; refusing to continue training")
    vec = RslRlVecEnvWrapper(env)
    vec.num_actions = int(env.action_dim)
    runner = make_runner(vec, agent_cfg, log_dir=str(log_dir), device=device)
    runner.add_git_repo_to_log(__file__)

    state = torch.load(str(args.resume_from), map_location="cpu", weights_only=False)
    ckpt_meta = describe_checkpoint_dict(state)
    runner.load(str(args.resume_from))
    loaded_iter = int(runner.current_learning_iteration)
    plan = resume_plan(
        loaded_iter,
        max_iterations=int(args.max_iterations),
        save_interval=int(args.save_interval),
    )
    print(
        f"[continue] checkpoint={args.resume_from} loaded_iter={loaded_iter} "
        f"remaining={plan['iterations_remaining']} "
        f"optimizer_restored={ckpt_meta['has_optimizer_state_dict']} "
        f"std_param={ckpt_meta['actor_has_distribution_std_param']}",
        flush=True,
    )
    t0 = time.monotonic()
    try:
        runner.learn(
            num_learning_iterations=int(plan["iterations_remaining"]),
            init_at_random_ep_len=False,
        )
        elapsed = time.monotonic() - t0
        final_iter = int(runner.current_learning_iteration)
        alias_path = log_dir / f"model_{int(args.max_iterations)}.pt"
        if final_iter + 1 == int(args.max_iterations):
            runner.save(str(alias_path))
        result = {
            "schema": "cerberus.articulated_open_teacher.continue_result/1",
            "status": "MEASURED",
            "resume_from": str(args.resume_from),
            "log_dir": str(log_dir),
            "task": args.task,
            "num_envs": int(args.num_envs),
            "seed": int(args.seed),
            "device": device,
            "loaded_iter": loaded_iter,
            "final_iter": final_iter,
            "wall_clock_s": elapsed,
            "checkpoint_metadata": ckpt_meta,
            "plan": plan,
            "recipe_label": skill_env_cfg.recipe_config()["label"],
            "final_alias": str(alias_path) if alias_path.is_file() else None,
            "evals": "run scripts/drawer_teacher_continue.sh or scripts/eval_teacher.py at 200/300/400",
        }
        out_path = log_dir / "continue_result.json"
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        print(
            f"[continue] done final_iter={final_iter} wall={elapsed:.1f}s result={out_path}",
            flush=True,
        )
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001 - keep the written results
            traceback.print_exc()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args)
    if args.dry_run:
        print(json.dumps(build_dry_run_payload(args), indent=2, sort_keys=True, default=str))
        return 0
    from common.cerberus_compat.launcher import add_launcher_args

    parser = build_parser()
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    validate_args(args)
    try:
        preflight(args)
    except SystemExit as exc:
        print(f"[continue] REFUSING TO CONTINUE: {exc}", file=sys.stderr, flush=True)
        return 2
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        return run_gpu(args, app_launcher)
    except BaseException:  # noqa: BLE001 - Kit exits 0 on close; preserve failure
        traceback.print_exc()
        return 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
