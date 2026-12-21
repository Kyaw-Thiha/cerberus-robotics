#!/usr/bin/env python3
# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Thin training entry for the JEPLO concurrent teacher-student CTS port on Lab 3.0.

UNTESTED IN SIMULATOR (needs Isaac Sim 6.2 / Isaac Lab 3.0 / rsl-rl-lib 5.5.1 / torch 2.11).
Top-level imports are stdlib + PyYAML only; torch / gymnasium / isaaclab / rsl_rl are imported
lazily inside ``main``/``_run_after_launch`` so the CPU laptop can test the parser and config
helpers without a simulator.

Usage (inside the GPU container):
    <isaaclab python> policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py \\
        --task <task-id> [--config <yaml>] [--resume-checkpoint <v1.pt>] \\
        --iterations 17000 [--max-minutes 360] [--throughput-json <json>] [--reproduction-mode]

Iteration target semantics:
* ``--iterations N`` = NEW iterations this run after a warm start/resume (no subtraction);
* ``--max-iterations`` / ``--max_total_iterations`` = ABSOLUTE total target (JEPLO semantics,
  remaining = max_total - completed); mutually exclusive with ``--iterations``;
* remaining iterations are printed in a loud ITERATION PLAN banner before training.

All hyperparameters come from ``policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml``
(adapted-v1 command of docs/locomotion_v2_recipe.md section 2.1: 4096 envs, 17000 total
iterations, student_env_ratio 0.25, warmup_iters (0,0), lr 3e-4, payload 1.0-2.5 kg).

``--resume-checkpoint`` auto-detects:
* same-layout JEPLO CTS checkpoint -> full resume via ``runner.load`` (optimizers/iteration/
  curriculum restored);
* v1 (45-D frame, 845 obs) checkpoint into the arm-aware v2 layout -> warm start via
  ``checkpoint_io.plan_layout_warm_start`` + ``jeplo_layout.weight_expansion`` (zero columns for
  arm inputs; fresh optimizers). The absolute iteration/logging/learning-rate schedule counter is
  kept from the checkpoint; by default
  ``run.reset_iteration_counters_on_warm_start: true`` resets the env-facing curriculum/schedule
  counters (``common_step_counter`` + terrain progress) to 0 for the NEW arm-aware phase. Real v1
  checkpoint fact: ``completed_iterations=16200`` (so the default absolute 17000 target would leave
  only 800 iterations; pass ``--iterations N`` for N new iterations). This is the INFERRED
  warm-start trick documented in docs/jeplo_lab3_port/observation_layout.md.

``--max-minutes`` stops gracefully at the next iteration boundary and still saves the final
checkpoint. ``--throughput-json`` writes the first-window env-steps/second JSON using
``arm_aware_v2/throughput_logging.ThroughputLogger`` (same schema/format).

``--reproduction-mode`` is the only switch for the reproduction run (flat arm-stowed task,
JEPLO v1 layout, no arm payload events). No second script.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path


def _load_local_module(filename: str, module_name: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


try:  # normal package import on the GPU box
    from . import config as _config
except ImportError:  # CPU tests load this file by path
    _config = _load_local_module("config.py", "_jeplo_rl_config_for_train")


def build_parser() -> argparse.ArgumentParser:
    """CLI parser (AppLauncher args are appended in ``main`` after launch args are available)."""
    parser = argparse.ArgumentParser(description="Train the JEPLO CTS policy on Isaac Lab 3.0 / rsl-rl-lib 5.5.1.")
    parser.add_argument("--task", type=str, default=None, help="Gym task id override (default from config).")
    parser.add_argument("--config", type=Path, default=None, help="Override jeplo_lab3_cts.yaml path.")
    parser.add_argument("--num-envs", "--num_envs", dest="num_envs", type=int, default=None)
    parser.add_argument(
        "--iterations",
        dest="iterations",
        type=int,
        default=None,
        help="NEW iterations to run this invocation after a warm start/resume (no subtraction of completed "
        "iterations). Mutually exclusive with --max-iterations/--max-total-iterations.",
    )
    parser.add_argument(
        "--max-iterations",
        "--max_iterations",
        "--max-total-iterations",
        "--max_total_iterations",
        dest="max_iterations",
        type=int,
        default=None,
        help="ABSOLUTE total iteration target (JEPLO semantics: run max_total - completed more). "
        "Mutually exclusive with --iterations.",
    )
    parser.add_argument(
        "--reset-iteration-counters-on-warm-start",
        "--no-reset-iteration-counters-on-warm-start",
        dest="reset_iteration_counters_on_warm_start",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="On a layout-expansion warm start reset the env curriculum/schedule counters "
        "(common_step_counter/terrain state) to 0 for the new arm-aware phase (default from config: true).",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--save-interval",
        "--save_interval",
        dest="save_interval",
        type=int,
        default=None,
        help="Checkpoint save interval in iterations (default from config training.save_interval).",
    )
    parser.add_argument("--run-name", "--run_name", dest="run_name", type=str, default=None)
    parser.add_argument(
        "--logger",
        type=str,
        default=None,
        choices=("tensorboard", "wandb", "neptune"),
        help="rsl-rl Logger backend override.",
    )
    parser.add_argument(
        "--resume-checkpoint",
        "--resume_checkpoint",
        dest="resume_checkpoint",
        type=str,
        default=None,
        help="JEPLO v1 or ported CTS checkpoint; same layout resumes, v1->v2 warm-starts.",
    )
    parser.add_argument(
        "--max-minutes",
        "--max_minutes",
        dest="max_minutes",
        type=float,
        default=None,
        help="Stop gracefully after this many wall-clock minutes (checked at iteration boundaries).",
    )
    parser.add_argument(
        "--throughput-json",
        "--throughput_json",
        dest="throughput_json",
        type=Path,
        default=None,
        help="Env-steps/second JSON output path (default from config run.throughput_json).",
    )
    parser.add_argument(
        "--reproduction-mode",
        "--reproduction_mode",
        "--reproduction",
        dest="reproduction_mode",
        action="store_true",
        default=False,
        help="Reproduction run: flat arm-stowed task, JEPLO v1 layout, no arm payload events.",
    )
    return parser


def resolve_task_id(cfg: dict, args: argparse.Namespace) -> str:
    """Pick the gym task id: explicit --task wins, then reproduction vs arm-aware from config."""
    explicit = getattr(args, "task", None)
    if explicit:
        return str(explicit)
    reproduction = bool(
        getattr(args, "reproduction_mode", False)
        or cfg.get("run", {}).get("reproduction_mode", False)
        or not cfg["observation"]["arm_aware"]
    )
    key = "reproduction" if reproduction else "arm_aware"
    task_id = cfg["tasks"].get(key)
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError(f"config tasks.{key} is empty")
    return task_id


def compute_remaining_iterations(max_total_iterations: int, current_learning_iteration: int) -> int:
    """JEPLO train.py semantics: max_total_iterations is a TOTAL target, not an increment."""
    if max_total_iterations < 0:
        raise ValueError(f"max_total_iterations must be >= 0, got {max_total_iterations}")
    if current_learning_iteration < 0:
        raise ValueError(f"current_learning_iteration must be >= 0, got {current_learning_iteration}")
    return max(int(max_total_iterations) - int(current_learning_iteration), 0)


def apply_arm_payload(
    env_cfg, cfg: dict, *, reproduction_mode: bool = False, apply_fn=None
) -> dict:
    """Apply the configured arm-payload events to ``env_cfg`` without swallowing failures.

    Skipped (and reported) only when ``env.arm_payload.enabled`` is false or in reproduction
    mode (which disables the payload anyway). Any failure while applying an enabled payload is
    re-raised: an arm-aware run must never silently train with a missing/wrong payload.
    """
    payload_cfg = cfg["env"]["arm_payload"]
    is_reproduction = bool(reproduction_mode or cfg.get("run", {}).get("reproduction_mode", False))
    if is_reproduction or not bool(payload_cfg.get("enabled")):
        reason = "reproduction_mode" if is_reproduction else "arm_payload.enabled is false (payload disabled)"
        report = {"applied": False, "reason": reason}
        print(f"[arm-payload] skipped: {reason}")
        return report
    if apply_fn is None:
        from policy.locomotion.core.arm_payload import (
            apply_jeplo_payload_events as apply_fn,
        )
    report = apply_fn(
        env_cfg,
        mass_range_kg=payload_cfg["range_kg"],
        base_mass_kg=float(payload_cfg["base_mass_kg"]),
        mount_xyz_m=tuple(float(v) for v in payload_cfg["mount_xyz_m"]),
        jitter_m=float(payload_cfg.get("com_jitter_m", 0.0)),
        extend_authors_range=bool(payload_cfg.get("extend_authors_range", True)),
    )
    print(f"[arm-payload] {report}")
    return report


def run_training_and_final_export(
    runner, remaining_iterations: int, log_dir: str, cfg: dict
) -> dict:
    """Run the requested iterations and ALWAYS export the deploy ONNX pair as the final step.

    The default config has ``export_onnx_on_save: true``, so the runner's final checkpoint save
    also exports; this explicit final call guarantees ``policy.onnx`` + ``sensor_estimator.onnx``
    exist even when 0 iterations run or the run stops early on ``--max-minutes``.
    """
    train_result: dict = {}
    if int(remaining_iterations) > 0:
        train_result.update(runner.learn(int(remaining_iterations)) or {})
    else:
        print("[train_jeplo_lab3] nothing to run (remaining iterations = 0)")
    export_dir = None
    if bool(cfg["training"].get("export_onnx_on_save", True)):
        export_dir = str(Path(log_dir) / "exported")
        runner.export_policy_onnx(export_dir)
        print(f"[train_jeplo_lab3] final ONNX export -> {export_dir}")
    train_result["exported_onnx_dir"] = export_dir
    return train_result


def resolve_remaining_iterations(cfg: dict, current_learning_iteration: int) -> tuple[int, str]:
    """Resolve how many NEW iterations to run and which CLI/config semantics produced it.

    * ``training.iterations`` (CLI ``--iterations N``) = NEW iterations after warm start/resume,
      never reduced by the loaded iteration counter;
    * otherwise ``training.max_total_iterations`` (CLI ``--max-iterations``/``--max-total-iterations``)
      is the JEPLO ABSOLUTE total target: remaining = max(0, total - completed).
    """
    training = cfg["training"]
    new_iterations = training.get("iterations")
    if new_iterations is not None:
        value = int(new_iterations)
        if value < 0:
            raise ValueError(f"training.iterations must be >= 0, got {new_iterations}")
        return value, "new_iterations"
    total = int(training["max_total_iterations"])
    return compute_remaining_iterations(total, current_learning_iteration), "absolute_total"


def print_iteration_plan(
    *,
    current_learning_iteration: int,
    remaining: int,
    semantics: str,
    cfg: dict,
    resume_report: dict | None,
) -> None:
    """Print the iteration plan loudly so a small remaining count (e.g. 800 from 16200/17000) cannot be missed."""
    training = cfg["training"]
    if semantics == "new_iterations":
        mode = f"NEW iterations this run = {remaining} (--iterations / training.iterations; ignores completed counter)"
    else:
        mode = (
            f"ABSOLUTE total target = {int(training['max_total_iterations'])}; "
            f"completed = {int(current_learning_iteration)} -> remaining = {remaining}"
        )
    print("=" * 78)
    print("[train_jeplo_lab3] ITERATION PLAN")
    print(f"  {mode}")
    if resume_report and resume_report.get("mode") == "warm_start_zero_columns":
        print(
            "  warm start: reset_iteration_counters_on_warm_start="
            f"{resume_report.get('reset_iteration_counters_on_warm_start')} "
            "(env curriculum/schedule counters start at 0 for the new arm-aware phase; "
            "absolute iteration/logging/learning-rate schedule counter is kept)"
        )
    print("=" * 78)


def apply_args_to_config(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply CLI overrides (including --reproduction-mode) to a deep copy of the config."""
    reproduction = bool(
        getattr(args, "reproduction_mode", False) or cfg.get("run", {}).get("reproduction_mode", False)
    )
    return _config.apply_cli_overrides(
        cfg,
        num_envs=getattr(args, "num_envs", None),
        max_iterations=getattr(args, "max_iterations", None),
        iterations=getattr(args, "iterations", None),
        seed=getattr(args, "seed", None),
        run_name=getattr(args, "run_name", None),
        logger=getattr(args, "logger", None),
        max_minutes=getattr(args, "max_minutes", None),
        throughput_json=getattr(args, "throughput_json", None),
        reproduction_mode=reproduction,
        resume_checkpoint=getattr(args, "resume_checkpoint", None),
        reset_iteration_counters_on_warm_start=getattr(
            args, "reset_iteration_counters_on_warm_start", None
        ),
        save_interval=getattr(args, "save_interval", None),
    )


def make_log_dir(cfg: dict) -> str:
    """Run directory under <repo>/<run.output_root>/<experiment_name>/<timestamp>[_<run_name>]."""
    root = _config.resolve_repo_path(cfg["run"]["output_root"])
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = str(cfg["training"].get("run_name") or "")
    dirname = f"{stamp}_{run_name}" if run_name else stamp
    log_dir = root / str(cfg["training"].get("experiment_name", "jeplo_lab3")) / dirname
    log_dir.mkdir(parents=True, exist_ok=True)
    return str(log_dir)


CRASH_JSON_SCHEMA = "cerberus.crash/1"


def write_crash_json(path, exc: BaseException, *, context: str = "train_jeplo_lab3"):
    """Write a small crash status JSON next to the run outputs; return the path (or None)."""
    if path is None:
        return None
    import traceback

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CRASH_JSON_SCHEMA,
        "context": context,
        "status": "crashed",
        "exit_code": 3,
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def run_with_simulation_app(
    simulation_app,
    body,
    *,
    crash_path=None,
    exit_fn=None,
    context: str = "train_jeplo_lab3",
):
    """Run ``body`` with a live Kit app; never let ``SimulationApp.close()`` hide a crash.

    On any exception: print the traceback, write ``crash.json`` next to the outputs when
    ``crash_path`` is given, flush stdout/stderr, then exit non-zero (``os._exit(3)`` after
    flushing, as scripts/jeplo_nav.py and v1_inference_check.py do). ``exit_fn`` is injectable
    so the pure logic can be tested with a stub app without killing the test process.
    """
    import os
    import traceback

    if exit_fn is None:
        exit_fn = os._exit
    try:
        return body()
    except BaseException as exc:  # record any crash before Kit shutdown can hide it
        traceback.print_exc()
        try:
            write_crash_json(crash_path, exc, context=context)
        except Exception as write_exc:  # noqa: BLE001 - never mask the original traceback
            print(f"[WARNING] could not write crash.json ({crash_path}): {write_exc}")
        sys.stdout.flush()
        sys.stderr.flush()
        exit_fn(3)
        raise
    finally:
        try:
            simulation_app.close()
        except Exception:  # noqa: BLE001 - best-effort shutdown
            pass


def _to_numpy_dict(state_dict: dict) -> dict:
    import numpy as np

    out = {}
    for key, value in state_dict.items():
        if hasattr(value, "detach"):
            out[key] = value.detach().cpu().numpy()
        elif isinstance(value, np.ndarray):
            out[key] = value
        else:
            out[key] = np.asarray(value)
    return out


def _to_tensor_dict(arrays: dict, device):
    import torch

    out = {}
    for key, value in arrays.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
        else:
            out[key] = torch.from_numpy(value).to(device)
    return out


def _expected_policy_shapes(layout, cfg: dict, num_actions: int):
    from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io

    policy_cfg = cfg["policy"]
    return checkpoint_io.expected_jeplo_policy_shapes(
        actor_input_dim=layout.teacher_actor_input_dim,
        critic_input_dim=layout.critic_input_dim,
        proprio_hist_dim=layout.proprio_hist_dim,
        height_scan_dim=layout.height_scan_dim,
        priv_dim=layout.priv_dim,
        jepa_feature_dim=layout.jepa_feature_dim,
        num_actions=num_actions,
        actor_hidden_dims=tuple(int(v) for v in policy_cfg["actor_hidden_dims"]),
        critic_hidden_dims=tuple(int(v) for v in policy_cfg["critic_hidden_dims"]),
        noise_std_key=str(policy_cfg.get("noise_std_key", "std")),
    )


def _expected_estimator_shapes(layout, cfg: dict, num_actions: int):
    from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io

    estimator_cfg = cfg["estimator"]
    return checkpoint_io.expected_jeplo_estimator_shapes(
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=int(estimator_cfg["num_depth_channels"]),
        action_hist_dim=int(num_actions) * int(estimator_cfg["update_interval"]),
        sigreg_knots=int(estimator_cfg["sigreg_knots"]),
    )


def load_or_warm_start_checkpoint(
    runner,
    checkpoint_path: str,
    layout,
    cfg: dict,
    device: str,
    *,
    reset_iteration_counters_on_warm_start: bool | None = None,
) -> dict:
    """Load a JEPLO checkpoint: same layout -> full resume; v1 -> v2 -> zero-column warm start.

    Torch-facing (UNTESTED WITHOUT TORCH / UNTESTED IN SIMULATOR). Returns a small report dict.
    On the layout-expansion warm start, if ``reset_iteration_counters_on_warm_start`` (default from
    ``run.reset_iteration_counters_on_warm_start``: true) the env-facing curriculum/schedule
    counters (``common_step_counter`` and terrain curriculum state restored by the env) are reset
    to 0 for the NEW arm-aware phase; the absolute iteration counter used for logging/checkpoint
    names and any iteration-based learning-rate schedule is kept from the checkpoint.
    """
    import torch

    from policy.locomotion.jeplo_layout.layout_spec import jeplo_v1_layout
    from policy.locomotion.jeplo_layout.weight_expansion import (
        arm_aware_expansion_specs,
        remap_state_dict_arrays,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io

    loaded = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy_sd = checkpoint_io.extract_policy_state_dict(loaded)
    estimator_sd = checkpoint_io.extract_estimator_state_dict(loaded)
    old_layout = jeplo_v1_layout()
    num_actions = int(runner.env.num_actions)
    plan = checkpoint_io.plan_layout_warm_start(
        policy_sd,
        estimator_sd,
        old_policy_shapes=_expected_policy_shapes(old_layout, cfg, num_actions),
        new_policy_shapes=_expected_policy_shapes(layout, cfg, num_actions),
        old_estimator_shapes=_expected_estimator_shapes(old_layout, cfg, num_actions),
        new_estimator_shapes=_expected_estimator_shapes(layout, cfg, num_actions),
    )
    if plan["mode"] == "same_layout":
        print(f"[resume] same-layout checkpoint {checkpoint_path}: full runner.load (optimizer/iteration/curriculum)")
        runner.load(checkpoint_path, load_optimizer=True, map_location=device)
        return {"mode": "resume", "path": str(checkpoint_path)}

    if not layout.arm_aware:
        raise ValueError(
            "Checkpoint shapes do not match the selected layout and cannot be expanded into a non-arm-aware layout."
        )

    specs = arm_aware_expansion_specs(old_layout, layout)
    policy_arrays = _to_numpy_dict(policy_sd)
    policy_subset = {key: spec for key, spec in specs.items() if key in policy_arrays}
    expanded_policy_arrays, expanded_policy_keys = remap_state_dict_arrays(policy_arrays, policy_subset)
    checkpoint_io.assert_state_dict_matches(
        expanded_policy_arrays,
        _expected_policy_shapes(layout, cfg, num_actions),
        name="policy (warm-started arm-aware layout)",
    )
    runner.alg.policy.load_state_dict(_to_tensor_dict(expanded_policy_arrays, device), strict=True)

    expanded_estimator_keys = []
    if estimator_sd is not None:
        estimator_arrays = _to_numpy_dict(estimator_sd)
        estimator_subset = {key: spec for key, spec in specs.items() if key in estimator_arrays}
        expanded_estimator_arrays, expanded_estimator_keys = remap_state_dict_arrays(
            estimator_arrays, estimator_subset
        )
        checkpoint_io.assert_state_dict_matches(
            expanded_estimator_arrays,
            _expected_estimator_shapes(layout, cfg, num_actions),
            name="estimator (warm-started arm-aware layout)",
        )
        runner._estimator.load_state_dict(_to_tensor_dict(expanded_estimator_arrays, device), strict=True)

    # Absolute iteration counter (logging / checkpoint names / learning-rate schedule counter)
    # is kept from the checkpoint. Env-facing curriculum/schedule counters are reset by default.
    if "completed_iterations" in loaded:
        loaded_completed = int(loaded["completed_iterations"])
    elif "iter" in loaded:
        loaded_completed = int(loaded["iter"]) + 1
    else:
        loaded_completed = 0
    runner.current_learning_iteration = loaded_completed
    runner.alg.set_iteration(runner.current_learning_iteration)

    reset_counters = (
        bool(cfg.get("run", {}).get("reset_iteration_counters_on_warm_start", True))
        if reset_iteration_counters_on_warm_start is None
        else bool(reset_iteration_counters_on_warm_start)
    )
    curriculum_state = loaded.get("curriculum_state")
    checkpoint_common_step = (
        int(curriculum_state.get("common_step_counter", 0))
        if isinstance(curriculum_state, dict)
        else None
    )
    if reset_counters:
        # The env reads common_step_counter for reward schedules (_update_reward_weights:
        # lin_vel_z_l2 0..1500, base_height_l2 0..5000), gain curriculum (>=5000), in-place
        # rotation resets (>=1000), model height_map, estimator/depth cadence (%5); restoring
        # the checkpoint's 16200*24 counter would start the NEW arm-aware phase fully advanced.
        # Reset to 0 and do NOT restore saved terrain progress; fresh env terrain starts at 0.
        runner._restore_curriculum_state({"common_step_counter": 0})
        runner.tot_timesteps = 0
        counters_reset = True
    else:
        if curriculum_state is not None:
            runner._restore_curriculum_state(curriculum_state)
        default_timesteps = (
            runner.current_learning_iteration
            * runner.num_steps_per_env
            * int(runner.env.num_envs)
            * int(runner.gpu_world_size)
        )
        runner.tot_timesteps = int(loaded.get("tot_timesteps", default_timesteps))
        counters_reset = False
    # Fresh optimizers on layout change (Adam shapes for expanded layers differ); normalizer none.
    report = {
        "mode": "warm_start_zero_columns",
        "path": str(checkpoint_path),
        "expanded_policy_keys": expanded_policy_keys,
        "expanded_estimator_keys": list(expanded_estimator_keys),
        "optimizer_state_loaded": False,
        "iteration": runner.current_learning_iteration,
        "completed_iterations_from_checkpoint": loaded_completed,
        "iteration_is_absolute": True,
        "reset_iteration_counters_on_warm_start": reset_counters,
        "curriculum_counters_reset": counters_reset,
        "checkpoint_common_step_counter": checkpoint_common_step,
        "env_common_step_counter_after_warm_start": int(runner._step_counter()),
        "tot_timesteps_after_warm_start": int(runner.tot_timesteps),
        "label": "INFERRED warm-start trick (see docs/jeplo_lab3_port/observation_layout.md)",
    }
    print(f"[warm-start] {report}")
    return report


def _run_after_launch(args: argparse.Namespace, cfg: dict, *, log_dir: str | None = None) -> dict:
    """Everything after AppLauncher has created the Kit app. Imports heavy libs lazily."""
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion  # noqa: F401  -- registers platform/arm-aware tasks
    from policy.locomotion.jeplo_layout.layout_spec import (
        ObservationLayout,
        arm_aware_layout,
        jeplo_v1_layout,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl.runner import OnPolicyRunnerTeacherCTS
    from policy.locomotion.tasks.arm_aware_v2.throughput_logging import ThroughputLogger

    try:
        from policy.locomotion.plugins.jeplo_lab3.env import (
            register as jeplo_env_register,
        )

        if hasattr(jeplo_env_register, "register_all"):
            jeplo_env_register.register_all()
    except ImportError as exc:
        print(f"[info] jeplo_lab3 env register not importable ({exc}); relying on task registration")

    from common.cerberus_compat.cfg_registry import load_env_cfg

    task_id = resolve_task_id(cfg, args)
    print(f"[train_jeplo_lab3] task={task_id} layout_arm_aware={cfg['observation']['arm_aware']}")
    env_cfg = load_env_cfg(task_id)

    # Observation layout from config; validate against env cfg if the env exposes its own dims.
    layout = arm_aware_layout() if cfg["observation"]["arm_aware"] else jeplo_v1_layout()
    if cfg["observation"]["history_length"] != 10 or cfg["observation"]["height_scan_dim"] != 300:
        layout = ObservationLayout(
            arm_aware=bool(cfg["observation"]["arm_aware"]),
            history_length=int(cfg["observation"]["history_length"]),
            height_scan_dim=int(cfg["observation"]["height_scan_dim"]),
        )
        layout.check_consistency()
    if hasattr(env_cfg, "obs_proprio_dim") or hasattr(env_cfg, "arm_aware"):
        env_layout = ObservationLayout.from_env_cfg(env_cfg)
        if env_layout.to_dict() != layout.to_dict():
            raise ValueError(
                "Env cfg observation layout does not match the selected training layout:\n"
                f" env_cfg={env_layout.to_dict()}\n selected={layout.to_dict()}"
            )

    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = int(cfg["training"]["num_envs"])
    elif hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = int(cfg["training"]["num_envs"])
    else:
        raise ValueError("env cfg exposes neither scene.num_envs nor num_envs")
    env_cfg.seed = int(cfg["training"]["seed"])
    if getattr(args, "device", None):
        env_cfg.sim.device = args.device
    if hasattr(env_cfg, "is_play_env"):
        env_cfg.is_play_env = False

    payload_report = apply_arm_payload(
        env_cfg, cfg, reproduction_mode=bool(getattr(args, "reproduction_mode", False))
    )

    env = gym.make(task_id, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    device = str(getattr(args, "device", None) or getattr(env_cfg.sim, "device", "cuda:0"))
    if "cuda" in device and not torch.cuda.is_available():
        print(f"[WARNING] requested device {device} but CUDA is unavailable; using cpu")
        device = "cpu"

    log_dir = make_log_dir(cfg) if log_dir is None else str(log_dir)
    print(f"[train_jeplo_lab3] log_dir={log_dir}")
    runner_cfg = _config.runner_config(cfg)
    throughput_path = _config.resolve_repo_path(cfg["run"]["throughput_json"])
    throughput_logger = ThroughputLogger(
        throughput_path,
        window_s=float(cfg["run"]["measure_throughput_minutes"]) * 60.0,
        num_envs=int(env.num_envs),
    )
    max_minutes = None if cfg["run"].get("max_minutes") is None else float(cfg["run"]["max_minutes"])
    runner = OnPolicyRunnerTeacherCTS(
        env,
        runner_cfg,
        log_dir=log_dir,
        device=device,
        layout=layout,
        throughput_logger=throughput_logger,
        max_minutes=max_minutes,
    )
    runner.add_git_repo_to_log(__file__)

    resume_path = cfg["run"].get("resume_checkpoint")
    resume_report = None
    if resume_path:
        resolved = str(_config.resolve_repo_path(resume_path))
        print(f"[train_jeplo_lab3] resume/warm-start checkpoint: {resolved}")
        resume_report = load_or_warm_start_checkpoint(runner, resolved, layout, cfg, device)

    params_dir = Path(log_dir) / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    try:
        dump_yaml(str(params_dir / "env.yaml"), env_cfg)
    except Exception as exc:  # noqa: BLE001 - diagnostic dump only
        print(f"[WARNING] could not dump env.yaml: {exc}")
    try:
        dump_yaml(str(params_dir / "agent.yaml"), runner_cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARNING] could not dump agent.yaml: {exc}")
    with open(params_dir / "train_config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "config": cfg,
                "layout": layout.to_dict(),
                "arm_payload": payload_report,
                "resume": resume_report,
            },
            handle,
            indent=2,
            sort_keys=True,
            default=str,
        )

    remaining, semantics = resolve_remaining_iterations(cfg, runner.current_learning_iteration)
    print_iteration_plan(
        current_learning_iteration=runner.current_learning_iteration,
        remaining=remaining,
        semantics=semantics,
        cfg=cfg,
        resume_report=resume_report,
    )
    result = {
        "remaining_iterations": remaining,
        "iteration_semantics": semantics,
        "resume": resume_report,
        "last_loss_dict": None,
    }
    try:
        result.update(run_training_and_final_export(runner, remaining, log_dir, cfg))
        result["resume"] = resume_report
        return result
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001 - best-effort close
            print(f"[WARNING] env.close failed: {exc}")


def main(argv=None) -> int:
    parser = build_parser()
    from isaaclab.app import AppLauncher

    from common.cerberus_compat.launcher import add_launcher_args

    add_launcher_args(parser)
    args = parser.parse_args(argv)
    cfg = _config.load_config(getattr(args, "config", None))
    cfg = apply_args_to_config(cfg, args)

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    log_dir = make_log_dir(cfg)
    run_with_simulation_app(
        simulation_app,
        lambda: _run_after_launch(args, cfg, log_dir=log_dir),
        crash_path=Path(log_dir) / "crash.json",
        context="train_jeplo_lab3",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
