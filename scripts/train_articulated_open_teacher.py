#!/usr/bin/env python3
"""Train the articulated_open teacher (10-D interface, RSL-RL PPO) and write per-epoch checkpoints/results.
``--dry_run`` validates config/metrics on CPU; the GPU path refuses zero-reward TODO_TUNE weights unless allowed."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUT_DIR = "outputs/articulated_open_teacher"
EXPERIMENT_NAME = "s18_articulated_open_teacher"
PER_EPOCH_DIRNAME = "results"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the articulated_open RL teacher (RSL-RL PPO, Box E).")
    p.add_argument("--task", choices=("drawer", "door"), default="drawer")
    p.add_argument("--num_envs", type=int, default=64)
    p.add_argument("--max_iterations", type=int, default=3000)
    p.add_argument("--epoch_iterations", type=int, default=100, help="Iterations between result files/checkpoints.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--experiment_name", default=EXPERIMENT_NAME)
    p.add_argument("--run_name", default="drawer_boxE")
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--leg_models", default=os.environ.get("JEPLO_V2_MODELS") or None,
                   help="frozen arm-aware v2 ONNX dir (only needed when recipe.pin_base is false)")
    p.add_argument("--handle_distance_m", type=float, default=None,
                   help="override teacher.yaml recipe.handle_distance_m")
    p.add_argument("--allow_zero_reward", action="store_true",
                   help="diagnostic only: allow training while teacher.yaml reward weights are TODO_TUNE")
    p.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true",
                   help="CPU-only config + synthetic metrics validation (no Isaac Lab/torch/ONNX)")
    return p


def validate_args(args: argparse.Namespace) -> None:
    if int(args.num_envs) <= 0:
        raise ValueError(f"--num_envs must be > 0, got {args.num_envs}")
    if int(args.max_iterations) <= 0:
        raise ValueError(f"--max_iterations must be > 0, got {args.max_iterations}")
    if int(args.epoch_iterations) <= 0:
        raise ValueError(f"--epoch_iterations must be > 0, got {args.epoch_iterations}")
    if int(args.seed) < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")
    if not str(args.run_name).strip():
        raise ValueError("--run_name must be non-empty")


def task_id_for(task: str) -> str:
    from policy.manipulation.skills.articulated_open import register

    return register.TASK_ID_DRAWER if task == "drawer" else register.TASK_ID_DOOR


def leg_models_status(path: str | None) -> dict[str, Any]:
    if not path:
        return {"path": None, "exists": False, "files": []}
    p = Path(str(path))
    if p.is_dir():
        files = sorted(x.name for x in p.iterdir() if x.is_file())
        exists = (p / "policy.onnx").is_file() and (p / "sensor_estimator.onnx").is_file()
    else:
        files = [p.name] if p.is_file() else []
        exists = p.is_file() and (p.with_name("policy.onnx")).is_file()
    return {"path": str(path), "exists": bool(exists), "files": files}


def check_gpu_preconditions(args: argparse.Namespace) -> list[str]:
    """Fail fast before paying for Kit startup; returns warnings that are not fatal."""
    from policy.manipulation.skills.articulated_open.env_cfg import (
        load_teacher_config,
        recipe_config,
    )
    from policy.manipulation.skills.articulated_open.teacher_env import (
        reward_weights_placeholders,
    )

    teacher_cfg = load_teacher_config()
    recipe = recipe_config(teacher_cfg)
    placeholders = reward_weights_placeholders(teacher_cfg)
    if placeholders and not args.allow_zero_reward:
        raise SystemExit(
            "teacher.yaml reward weights are still TODO_TUNE placeholders "
            f"({len(placeholders)} terms, e.g. {placeholders[:3]}); fill them with numeric weights "
            "per docs/articulated_open_teacher_runbook.md §0 before training, or pass "
            "--allow_zero_reward for a zero-reward diagnostic only"
        )
    if not recipe["pin_base"]:
        status = leg_models_status(args.leg_models)
        if not status["exists"]:
            raise SystemExit(
                "--leg_models (or JEPLO_V2_MODELS) must point to the frozen arm-aware v2 ONNX pair "
                f"(sensor_estimator.onnx + policy.onnx) when recipe.pin_base is false; got {args.leg_models!r}"
            )
    warnings = []
    if placeholders:
        warnings.append(f"zero-reward diagnostic: {len(placeholders)} TODO_TUNE reward weight terms")
    return warnings


def preflight_before_launcher(args: argparse.Namespace) -> None:
    """Fail fast BEFORE Kit startup without importing isaaclab/pxr (pip pxr breaks Kit extension loading).
    Reads teacher.yaml directly to detect TODO_TUNE weights and missing leg models."""
    import yaml

    cfg_path = REPO_ROOT / "policy/manipulation/skills/articulated_open/teacher.yaml"
    teacher_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    placeholders = []
    for task, entry in (teacher_cfg.get("tasks") or {}).items():
        if not isinstance(entry, dict):
            continue
        for stage in entry.get("stages") or []:
            if not isinstance(stage, dict):
                continue
            for term, value in (stage.get("reward_weights") or {}).items():
                if isinstance(value, str) and value.strip().startswith("TODO_TUNE"):
                    placeholders.append(f"{task}.{stage.get('name')}.{term}")
    if placeholders and not args.allow_zero_reward:
        raise SystemExit(
            "teacher.yaml reward weights are still TODO_TUNE placeholders "
            f"({len(placeholders)} terms, e.g. {placeholders[:3]}); fill them with numeric weights "
            "per docs/articulated_open_teacher_runbook.md §0 before training, or pass "
            "--allow_zero_reward for a zero-reward diagnostic only"
        )
    recipe = teacher_cfg.get("recipe") or {}
    pin_base = bool(recipe.get("pin_base", True)) if isinstance(recipe, dict) else True
    if not pin_base:
        status = leg_models_status(args.leg_models)
        if not status["exists"]:
            raise SystemExit(
                "--leg_models (or JEPLO_V2_MODELS) must point to the frozen arm-aware v2 ONNX pair "
                f"(sensor_estimator.onnx + policy.onnx) when recipe.pin_base is false; got {args.leg_models!r}"
            )


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - run note only
        return None


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write JSON to a temp file and os.replace it (safe to rsync after the rename)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    data = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    return p


def epoch_result_path(out_dir: str | Path, iteration: int) -> Path:
    return Path(out_dir) / PER_EPOCH_DIRNAME / f"epoch_{int(iteration):07d}.json"


def run_dry_run(args: argparse.Namespace) -> int:
    """CPU-only config validation + synthetic tracker/stage/buffer rollout."""
    import numpy as np

    from policy.manipulation.skills.articulated_open import env_cfg
    from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
        StagedResetBuffer,
        load_teacher_config,
    )
    from policy.manipulation.skills.articulated_open.stages import load_stage_machine
    from policy.manipulation.skills.articulated_open.teacher_env import (
        TEACHER_ACTION_DIM,
        StagedResetHook,
        reward_weights_placeholders,
        sanitize_base_velocity,
        snapshot_from_arrays,
        split_teacher_action,
        success_parameters_for_tracker,
    )
    from policy.manipulation.skills.articulated_open.teacher_metrics import (
        TeacherMetricsTracker,
        build_metrics_payload,
    )

    validate_args(args)
    task_key = "drawer" if args.task == "drawer" else "door"
    machine = load_stage_machine(task_key)
    buffer = StagedResetBuffer.from_teacher_yaml(task=task_key)
    teacher_cfg = load_teacher_config()
    placeholders = reward_weights_placeholders(teacher_cfg)
    recipe = env_cfg.recipe_config(teacher_cfg)
    params = success_parameters_for_tracker()
    spec = env_cfg.interface_action_spec()
    split = split_teacher_action(np.zeros((1, TEACHER_ACTION_DIM)))
    assert split[0].shape == (1, 7) and split[1].shape == (1, 3)
    sample_vel = sanitize_base_velocity(np.array([[5.0, -5.0, 0.3]]))
    assert sample_vel.shape == (1, 3)

    num_envs = min(int(args.num_envs), 8)
    tracker = TeacherMetricsTracker(
        machine,
        num_envs,
        open_threshold=params["open_threshold"],
        hold_time_s=params["hold_time_s"],
        control_dt=0.05,
        secondary_threshold=params["secondary_threshold"],
    )
    hook = StagedResetHook(machine, buffer, seed=int(args.seed), snapshot_every=2)
    env_ids = np.arange(num_envs)
    # Synthetic rollout: half the envs open to 40% (held >=1 s at dt=0.05), one to 80%.
    for step in range(tracker.hold_steps_needed + 2):
        frac = np.zeros(num_envs, dtype=np.float64)
        if step >= 2:
            frac[num_envs // 2:] = 0.40
            frac[-1] = 0.80
        tracker.update(
            frac,
            ee_at_handle=frac >= 0.0,
            grasp_acquired=frac > 0.0,
            unlatched=np.ones(num_envs, dtype=bool) if task_key == "door" else None,
        )
        snaps = {
            i: snapshot_from_arrays(
                robot_root_state=[0.0] * 13,
                robot_joint_pos=[0.0] * 18,
                robot_joint_vel=[0.0] * 18,
                cabinet_joint_pos=[float(frac[i])] * 4,
                cabinet_joint_vel=[0.0] * 4,
            )
            for i in env_ids
        }
        hook.on_step(tracker.stage_idx.copy(), tracker.stage_idx.copy(), snaps, step_counter=step)
    decisions = hook.decide_reset(env_ids)
    tracker.end_episodes(env_ids)
    result = build_metrics_payload(
        status="DRY_RUN",
        task=task_key,
        iteration=0,
        total_iterations=int(args.max_iterations),
        wall_clock_s=0.0,
        iterations_per_sec=None,
        tracker_snapshot=tracker.snapshot(),
        buffer_stage_counts=hook.stage_counts(),
        default_reset_count=hook.default_reset_count,
        resets_total=hook.resets_total,
        reward_weights_ready=not placeholders,
        leg_models=args.leg_models,
        checkpoint_dir=None,
        extra={
            "note": "synthetic CPU dry-run; NOT RUN in simulator",
            "simulated_envs": num_envs,
            "recipe": recipe,
            "recipe_label": recipe["label"],
            "switches": recipe["switches"],
            "lab_reward_weights": dict(env_cfg.LAB_REWARD_WEIGHTS),
        },
    )
    plan = {
        "schema": "cerberus.articulated_open_teacher.plan/1",
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "task": task_key,
        "task_id": task_id_for(task_key),
        "num_envs": int(args.num_envs),
        "max_iterations": int(args.max_iterations),
        "epoch_iterations": int(args.epoch_iterations),
        "seed": int(args.seed),
        "out_dir": str(args.out_dir),
        "epoch_result_pattern": str(epoch_result_path(args.out_dir, 0)).replace("0000000", "<iteration>"),
        "metrics_json": str(Path(args.out_dir) / "metrics.json"),
        "action_spec": {
            "dim": TEACHER_ACTION_DIM,
            "interface": spec["interface"],
            "names": spec["names"],
            "dims": spec["dims"],
            "split": {"arm_gripper": 7, "base_velocity": 3},
        },
        "stages": list(machine.stage_names),
        "staged_reset_buffer_capacity": buffer.capacity_per_stage,
        "recipe": recipe,
        "recipe_label": recipe["label"],
        "switches": recipe["switches"],
        "reward_weights_ready": not placeholders,
        "lab_reward_weights": dict(env_cfg.LAB_REWARD_WEIGHTS),
        "reward_weights_placeholders": placeholders,
        "leg_models": leg_models_status(args.leg_models),
        "synthetic_stage_resets": [
            {"env_id": int(i), "stage": s, "used_default_reset": snap is None}
            for i, s, snap in decisions
        ],
        "synthetic_metrics": result,
        "only_gpu_confirms": [
            "Isaac Lab ManagerBasedRLEnv construction + validate() of env_cfg under Lab 3.0",
            "10-D action_space through RslRlVecEnvWrapper (num_actions=10) and rsl_rl PPO update",
            "frozen arm-aware v2 leg-policy ONNX inference drives 12 leg joints per env",
            "mid360 raycaster depth contract in the skill env",
            "success termination start/hold semantics on the live cabinet joint limits",
            "staged-reset snapshot application to robot/cabinet PhysX state",
            "checkpointing + per-epoch result files + throughput/iterations-per-sec at env count",
            "teacher usability gate (>=50% on training objects, N_eval with Wilson CI)",
        ],
    }
    out_dir = Path(args.out_dir)
    write_json_atomic(out_dir / "dry_run_plan.json", plan)
    if args.dry_run:
        write_json_atomic(out_dir / "metrics.json", plan["synthetic_metrics"])
    print(
        f"[teacher] DRY_RUN task={task_key} stages={list(machine.stage_names)} "
        f"reward_weights_ready={not placeholders} leg_models_exists={plan['leg_models']['exists']} "
        f"wrote {out_dir / 'dry_run_plan.json'}"
    )
    return 0


def _config_to_jsonable(obj: Any) -> Any:
    try:
        from isaaclab.utils import to_dict

        return to_dict(obj)
    except Exception:  # noqa: BLE001 - logging only
        return {"repr": repr(obj)}


def run_gpu(args: argparse.Namespace, app_launcher: Any) -> int:
    import gymnasium as gym  # noqa: F401 - registers gym env spaces used by Lab
    import torch  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import make_runner
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.env_cfg import (
        load_teacher_config,
        recipe_config,
    )
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
        reward_weights_placeholders,
    )

    warnings = check_gpu_preconditions(args)
    register.register_all()
    task_id = task_id_for(args.task)
    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = int(args.num_envs)
    env_cfg.seed = int(args.seed)
    device = str(getattr(args, "device", None) or "cuda:0")
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = device

    run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir_name = f"{run_stamp}_{args.run_name}" if args.run_name else run_stamp
    log_dir = Path(args.out_dir) / args.experiment_name / run_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)

    agent_cfg = load_agent_cfg(task_id)
    # Lab PPO config (CabinetPPORunnerCfg) is kept unchanged except max_iterations; num_envs is
    # set on the env cfg above. logger/seed/device/obs_groups are launch plumbing only.
    agent_cfg.logger = "tensorboard"  # wandb off
    agent_cfg.max_iterations = int(args.max_iterations)
    agent_cfg.seed = int(args.seed)
    agent_cfg.device = device
    # CabinetPPORunnerCfg leaves obs_groups MISSING (sentinel); the skill env has one policy group.
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=args.leg_models,
        seed=int(args.seed),
        staged_reset=None,  # recipe.switches.staged_reset_buffer
        handle_distance_m=args.handle_distance_m,
        experiment_tag=str(args.run_name),
    )
    from policy.manipulation.skills.articulated_open.teacher_env import (
        reward_weight_sum,
    )

    if reward_weight_sum(env.reward_manager) <= 0.0 and not args.allow_zero_reward:
        env.close()
        raise SystemExit(
            "all active reward term weights in env_cfg are 0.0: teacher.yaml numeric weights are "
            "not wired into RewardsCfg yet (stage-reward wiring is a separate CPU patch; see "
            "docs/articulated_open_teacher_runbook.md E.1b). Refusing a zero-reward run."
        )
    vec = RslRlVecEnvWrapper(env)
    # Lab 3.0 wrapper sizes num_actions from action_manager.total_action_dim (7); pin it to the 10-D
    # teacher interface because rsl_rl sizes its actor from env.num_actions, not the gym action space.
    vec.num_actions = int(env.action_dim)
    runner = make_runner(vec, agent_cfg, log_dir=str(log_dir), device=device)
    runner.add_git_repo_to_log(__file__)

    config_snapshot = {
        "schema": "cerberus.articulated_open_teacher.train_config/1",
        "commit": _git_commit(),
        "task": args.task,
        "task_id": task_id,
        "num_envs": int(args.num_envs),
        "max_iterations": int(args.max_iterations),
        "epoch_iterations": int(args.epoch_iterations),
        "seed": int(args.seed),
        "device": device,
        "leg_models": args.leg_models,
        "logger": "tensorboard",
        "reward_weights_placeholders": reward_weights_placeholders(load_teacher_config()),
        "recipe": recipe_config(),
        "switches": recipe_config()["switches"],
        "warnings": warnings,
        "env_cfg": _config_to_jsonable(env_cfg),
        "agent_cfg": _config_to_jsonable(agent_cfg),
    }
    write_json_atomic(log_dir / "train_config.json", config_snapshot)

    iteration_done = 0
    total_wall = 0.0
    last_payload: dict[str, Any] | None = None
    epoch_scores: dict[int, float] = {}
    try:
        while iteration_done < int(args.max_iterations):
            n = min(int(args.epoch_iterations), int(args.max_iterations) - iteration_done)
            t0 = time.monotonic()
            runner.learn(
                num_learning_iterations=n,
                init_at_random_ep_len=(iteration_done == 0),
            )
            elapsed = time.monotonic() - t0
            total_wall += elapsed
            iteration_done += n
            payload = env.metrics_payload(
                iteration=iteration_done,
                total_iterations=int(args.max_iterations),
                wall_clock_s=total_wall,
                iterations_per_sec=(n / elapsed) if elapsed > 0 else None,
                status="MEASURED",
                leg_models=env.leg_models,
                checkpoint_dir=str(log_dir),
                extra={
                    "commit": _git_commit(),
                    "epoch_iterations": n,
                    "epoch_wall_clock_s": elapsed,
                    "smoke": int(args.max_iterations) <= 20,
                },
            )
            write_json_atomic(epoch_result_path(log_dir, iteration_done), payload)
            write_json_atomic(log_dir / PER_EPOCH_DIRNAME / "latest.json", payload)
            score = payload.get("success_rate_33")
            if isinstance(score, (int, float)) and not isinstance(score, bool):
                epoch_scores[int(iteration_done)] = float(score)
            last_payload = payload
            # Per-epoch result files are not cumulative: reset episode counters for the next epoch.
            env.metrics.reset()
            ckpts = sorted(glob.glob(str(log_dir / "model_*.pt")))
            print(
                f"[teacher] epoch iteration={iteration_done}/{args.max_iterations} "
                f"wall={elapsed:.1f}s iter/s={(n / elapsed) if elapsed > 0 else 0:.3f} "
                f"checkpoints={len(ckpts)} results={epoch_result_path(log_dir, iteration_done)}",
                flush=True,
            )
        from policy.manipulation.skills.articulated_open.eval_teacher import (
            list_checkpoint_iterations,
            select_checkpoints,
        )

        selection = select_checkpoints(
            epoch_scores, list_checkpoint_iterations(log_dir), final_window_frac=0.2
        )
        write_json_atomic(log_dir / "checkpoint_selection.json", selection)
        if last_payload is not None:
            last_payload["checkpoints"] = sorted(
                os.path.basename(p) for p in glob.glob(str(log_dir / "model_*.pt"))
            )
            last_payload["checkpoint_selection"] = selection
            write_json_atomic(log_dir / "metrics.json", last_payload)
        print(f"[teacher] checkpoint_selection {selection}", flush=True)
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001 - keep the written results
            traceback.print_exc()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if "--dry_run" in argv or "--dry-run" in argv:
        args = parser.parse_args(argv)
        validate_args(args)
        return run_dry_run(args)
    from common.cerberus_compat.launcher import add_launcher_args

    add_launcher_args(parser)
    args = parser.parse_args(argv)
    validate_args(args)
    try:
        preflight_before_launcher(args)
    except SystemExit as exc:
        print(f"[teacher] REFUSING TO TRAIN: {exc}", file=sys.stderr, flush=True)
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
