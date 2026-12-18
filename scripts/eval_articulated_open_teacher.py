#!/usr/bin/env python3
"""Deterministic (or stochastic) evaluation of a trained articulated_open teacher checkpoint.

Reads the checkpoint, runs rollout episodes in ``ArticulatedOpenTeacherEnv`` and writes an eval
metrics JSON (status ``MEASURED_EVAL``) with the pre-registered 33%-held-1s predicate, per-stage
reach rates, Wilson 95% intervals and the active ``teacher.yaml`` curriculum label.

Run inside the Box E container with ``$ISAACLAB_PATH/isaaclab.sh -p``. The preflight check runs
before ``AppLauncher`` so no env_cfg/teacher_env (isaaclab/pxr) import happens first.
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
    p = argparse.ArgumentParser(description="Evaluate an articulated_open teacher checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--task", choices=("drawer", "door"), default="drawer")
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--target_episodes", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--leg_models", default=os.environ.get("JEPLO_V2_MODELS") or None,
                   help="frozen arm-aware v2 ONNX dir (sensor_estimator.onnx + policy.onnx)")
    p.add_argument("--out", required=True)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stochastic", action="store_true",
                   help="sample policy actions instead of the deterministic mean (default deterministic)")
    return p


def validate_args(args: argparse.Namespace) -> None:
    if int(args.num_envs) <= 0:
        raise ValueError(f"--num_envs must be > 0, got {args.num_envs}")
    if int(args.target_episodes) <= 0:
        raise ValueError(f"--target_episodes must be > 0, got {args.target_episodes}")
    if int(args.max_steps) <= 0:
        raise ValueError(f"--max_steps must be > 0, got {args.max_steps}")
    if int(args.seed) < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")
    if not str(args.out).strip():
        raise ValueError("--out must be non-empty")
    if not str(args.checkpoint).strip():
        raise ValueError("--checkpoint must be non-empty")


def leg_models_exists(path: str | None) -> bool:
    if not path:
        return False
    p = Path(str(path))
    if p.is_dir():
        return (p / "policy.onnx").is_file() and (p / "sensor_estimator.onnx").is_file()
    return p.is_file() and p.with_name("policy.onnx").is_file()


def preflight_eval(args: argparse.Namespace) -> None:
    """Fail fast before Kit startup using stdlib only (no isaaclab/pxr import)."""
    if not Path(str(args.checkpoint)).is_file():
        raise SystemExit(f"--checkpoint does not exist: {args.checkpoint!r}")
    if not leg_models_exists(args.leg_models):
        raise SystemExit(
            "--leg_models (or JEPLO_V2_MODELS) must point to the frozen arm-aware v2 ONNX pair "
            f"(sensor_estimator.onnx + policy.onnx); got {args.leg_models!r}"
        )


def wilson_interval_list(successes: int, episodes: int) -> list[float]:
    from policy.manipulation.eval.harness import wilson_interval

    low, high = wilson_interval(int(successes), int(episodes))
    return [float(low), float(high)]


def build_eval_extra(
    *,
    checkpoint: str,
    num_envs: int,
    epochs: dict[str, Any],
    nsteps: int,
    ee_frac_sum: float,
    grasp_frac_sum: float,
    stochastic: bool,
) -> dict[str, Any]:
    return {
        "checkpoint": str(checkpoint),
        "eval_num_envs": int(num_envs),
        "eval_steps": int(nsteps),
        "deterministic": not bool(stochastic),
        "policy_stochastic": bool(stochastic),
        "wilson95_success_33": wilson_interval_list(
            int(epochs.get("successes_33", 0)), int(epochs.get("episodes_completed", 0))
        ),
        "wilson95_reached_75": wilson_interval_list(
            int(epochs.get("reached_75_episodes", 0)), int(epochs.get("episodes_completed", 0))
        ),
        "ee_at_handle_step_fraction": float(ee_frac_sum) / max(int(nsteps), 1),
        "grasp_acquired_step_fraction": float(grasp_frac_sum) / max(int(nsteps), 1),
        "episode_max_fractions": [float(x) for x in epochs.get("episode_max_fractions", [])],
        "episode_max_held_s": [float(x) for x in epochs.get("episode_max_held_s", [])],
    }


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, out)
    return out


def run_eval(args: argparse.Namespace, app: Any) -> int:
    import numpy as np
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import make_runner
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
        success_parameters_for_tracker,
    )
    from policy.manipulation.skills.articulated_open.teacher_metrics import (
        TeacherMetricsTracker,
    )

    register.register_all()
    task_id = register.TASK_ID_DRAWER if args.task == "drawer" else register.TASK_ID_DOOR
    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = int(args.seed)
    device = str(args.device)
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = device
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=args.leg_models,
        seed=int(args.seed),
        staged_reset=False,
        experiment_tag="eval",
    )
    agent_cfg = load_agent_cfg(task_id)
    agent_cfg.logger = "tensorboard"
    agent_cfg.device = device
    agent_cfg.seed = int(args.seed)
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    vec = RslRlVecEnvWrapper(env)
    vec.num_actions = int(env.action_dim)
    runner = make_runner(vec, agent_cfg, log_dir=None, device=device)
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=device)
    obs = vec.get_observations().to(device)
    # Reset the metrics tracker AFTER wrapper init/get_observations (their reset counts envs).
    params = success_parameters_for_tracker()
    env.metrics = TeacherMetricsTracker(
        env.machine,
        env.num_envs,
        open_threshold=params["open_threshold"],
        hold_time_s=params["hold_time_s"],
        control_dt=float(env.step_dt),
        secondary_threshold=params["secondary_threshold"],
    )
    ee_frac_sum = 0.0
    grasp_frac_sum = 0.0
    nsteps = 0
    t0 = time.monotonic()
    while env.metrics.episodes < int(args.target_episodes) and nsteps < int(args.max_steps):
        with torch.inference_mode():
            if args.stochastic:
                actions = policy(obs, stochastic_output=True)
            else:
                actions = policy(obs)
            obs, rew, dones, extras = vec.step(actions.to(device))
        flags = env._state_flags()
        ee_frac_sum += float(np.mean(flags["ee_at_handle"]))
        grasp_frac_sum += float(np.mean(flags["grasp_acquired"]))
        nsteps += 1
        if nsteps % 50 == 0:
            print(
                f"[eval-progress] steps={nsteps} episodes={env.metrics.episodes} "
                f"succ33={env.metrics.successes_33}",
                flush=True,
            )
    elapsed = time.monotonic() - t0
    snap = env.metrics.snapshot()
    episodes_epochs = {
        **snap,
        "episode_max_fractions": [float(x) for x in env.metrics._episode_max_fraction],
        "episode_max_held_s": [float(x) for x in env.metrics._episode_max_held_s],
    }
    payload = env.metrics_payload(
        iteration=0,
        total_iterations=0,
        wall_clock_s=elapsed,
        iterations_per_sec=None,
        status="MEASURED_EVAL",
        leg_models=args.leg_models,
        checkpoint_dir=str(args.checkpoint),
        extra=build_eval_extra(
            checkpoint=str(args.checkpoint),
            num_envs=int(args.num_envs),
            epochs=episodes_epochs,
            nsteps=nsteps,
            ee_frac_sum=ee_frac_sum,
            grasp_frac_sum=grasp_frac_sum,
            stochastic=bool(args.stochastic),
        ),
    )
    write_json_atomic(args.out, payload)
    print(
        "[eval] episodes=%d success33=%.3f reached75=%.3f stages=%s curriculum=%s"
        % (
            env.metrics.episodes,
            payload.get("success_rate_33") or 0.0,
            payload.get("success_rate_75") or 0.0,
            payload.get("per_stage_reach_rate"),
            payload.get("curriculum_label"),
        ),
        flush=True,
    )
    try:
        env.close()
    except Exception:  # noqa: BLE001 - keep the written result
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    from common.cerberus_compat.launcher import add_launcher_args

    parser = build_parser()
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    validate_args(args)
    try:
        preflight_eval(args)
    except SystemExit as exc:
        print(f"[eval] REFUSING TO EVAL: {exc}", file=sys.stderr, flush=True)
        return 2
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return run_eval(args, app)
    except BaseException:  # noqa: BLE001 - Kit exits 0 on close; preserve failure
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)  # app.close() would swallow the failure and exit 0
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            app.close()


if __name__ == "__main__":
    raise SystemExit(main())
