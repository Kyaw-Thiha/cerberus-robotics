#!/usr/bin/env python3
# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Training entry for the whole-body joint-body policy (legs + arm, two value heads).

Top-level imports are stdlib + PyYAML only; torch/gymnasium/isaaclab are imported lazily so the CPU
laptop can test the parser and config helpers without a simulator. ``--smoke`` runs 64 envs x 20
updates in one env, saves, reloads in a new runner, runs 1 update and exports; ``--probe`` runs 5
updates at ``--num-envs`` and reports updates_per_hour, num_envs and peak GPU memory.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
RL_DIR = Path(__file__).resolve().parent
CONFIG_DIR = RL_DIR.parent / "configs"
TASK_CONFIG_MODULE = REPO_ROOT / "policy" / "locomotion" / "tasks" / "whole_body_v1" / "config.py"


def _load_local(filename: str, module_name: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_task_config_module():
    name = "_whole_body_task_config_for_train"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TASK_CONFIG_MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _crash_helpers():
    try:
        from .train_jeplo_lab3 import run_with_simulation_app, write_crash_json

        return run_with_simulation_app, write_crash_json
    except ImportError:
        module = _load_local("train_jeplo_lab3.py", "_whole_body_train_jeplo_helpers")
        return module.run_with_simulation_app, module.write_crash_json


def load_task_config(name_or_path: str = "joint_body_v1") -> dict:
    """Load the core whole-body task config (switches, rewards, stages) by name or path."""
    module = _load_task_config_module()
    if not Path(name_or_path).suffix:
        return module.load_config(TASK_CONFIG_MODULE.parent / "configs" / f"{name_or_path}.yaml")
    return module.load_config(name_or_path)


def task_config_hash(task_cfg: dict) -> str:
    return _load_task_config_module().config_hash(task_cfg)


def resolve_training_config(config_arg: str | None) -> Path:
    if config_arg is None:
        return CONFIG_DIR / "whole_body_joint_body_v1.yaml"
    path = Path(config_arg)
    if path.suffix in (".yaml", ".yml"):
        return path
    return CONFIG_DIR / f"whole_body_{Path(config_arg).name}.yaml"


_TRAINING_SECTIONS = ("meta", "training", "algorithm", "policy", "estimator", "run")
_TRAINING_TOP_KEYS = set(_TRAINING_SECTIONS) | {"task_config", "smoke"}


def _validate_training_config(cfg: dict, path: Path) -> None:
    unknown = sorted(set(cfg) - _TRAINING_TOP_KEYS)
    if unknown:
        raise ValueError(f"training config {path} has unknown key(s): {unknown}")
    for section in _TRAINING_SECTIONS:
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ValueError(f"training config missing section {section!r}")
    if "normalize_advantage_per_group" in cfg["algorithm"] and not isinstance(
        cfg["algorithm"]["normalize_advantage_per_group"], bool
    ):
        raise ValueError("algorithm.normalize_advantage_per_group must be a bool")
    reset = cfg["algorithm"].get("action_noise_reset")
    if reset is not None:
        if not isinstance(reset, dict) or not reset:
            raise ValueError("algorithm.action_noise_reset must be a non-empty mapping of joint name to std")
        for name, value in reset.items():
            if not isinstance(name, str) or not name:
                raise ValueError("algorithm.action_noise_reset keys must be joint names")
            if float(value) <= 0.0:
                raise ValueError(f"algorithm.action_noise_reset.{name} must be > 0")


def configure_arm_gravity_ramp(env, train_cfg: dict) -> None:
    """Tell the env how many control steps make one training update for the gravity ramp."""
    env.unwrapped.configure_arm_gravity_training(int(train_cfg["training"]["num_steps_per_env"]))


def load_training_config(config_arg: str | None) -> dict:
    import yaml

    path = resolve_training_config(config_arg)
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"training config {path} did not parse to a mapping")
    if "extends" in cfg:
        extends = cfg.pop("extends")
        if not isinstance(extends, str) or not extends:
            raise ValueError(f"training config {path} extends must be a config name")
        # By path: importing the policy package here would start Isaac Lab before the simulator app.
        cfg = _load_task_config_module().deep_merge(load_training_config(extends), cfg)
    _validate_training_config(cfg, path)
    return cfg


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    out = json.loads(json.dumps(cfg))
    if getattr(args, "num_envs", None) is not None:
        out["training"]["num_envs"] = int(args.num_envs)
    if getattr(args, "iterations", None) is not None:
        out["training"]["iterations"] = int(args.iterations)
    elif getattr(args, "smoke", False):
        out["training"]["iterations"] = int(out.get("smoke", {}).get("updates", 20))
    elif getattr(args, "probe", False):
        out["training"]["iterations"] = int(out.get("smoke", {}).get("probe_updates", 5))
    if getattr(args, "seed", None) is not None:
        out["training"]["seed"] = int(args.seed)
    if getattr(args, "save_interval", None) is not None:
        out["training"]["save_interval"] = int(args.save_interval)
    if getattr(args, "max_minutes", None) is not None:
        out["run"]["max_minutes"] = float(args.max_minutes)
    if getattr(args, "quick_test_minutes", None) is not None:
        out["run"]["quick_test_minutes"] = float(args.quick_test_minutes)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the whole-body joint-body policy.")
    parser.add_argument("--config", type=str, default="joint_body_v1", help="task/training config name or yaml path")
    parser.add_argument("--stage", choices=("short", "long"), default="short")
    parser.add_argument("--num-envs", dest="num_envs", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--max-minutes", dest="max_minutes", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None, help="whole-body checkpoint to resume")
    parser.add_argument(
        "--fresh-clock",
        action="store_true",
        default=False,
        help="with --resume start a new stage clock and time budget",
    )
    parser.add_argument("--init", type=str, default=None, help="v2.1/v2/v1 checkpoint to warm start from")
    parser.add_argument("--out", type=str, default=None, help="output directory")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-interval", dest="save_interval", type=int, default=None)
    parser.add_argument("--quick-test-minutes", dest="quick_test_minutes", type=float, default=None)
    parser.add_argument("--result", type=str, default=None, help="result json path")
    parser.add_argument("--smoke", action="store_true", default=False)
    parser.add_argument("--probe", action="store_true", default=False)
    parser.add_argument("--headless", action="store_true", default=False)
    return parser


def make_log_dir(train_cfg: dict, out_dir: str | None) -> str:
    if out_dir is not None:
        path = Path(out_dir)
    else:
        root = REPO_ROOT / str(train_cfg["run"].get("output_root", "policy/locomotion/checkpoints/whole_body"))
        stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S")
        path = root / stamp
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def print_started(num_envs: int, device: str, task_name: str) -> None:
    """Started marker printed only after the env exists (Kit is up)."""
    print(f"[train_whole_body] STARTED num_envs={num_envs} device={device} task={task_name}", flush=True)


def resolve_device(requested: str | None) -> str:
    """Simulator runs use cuda:0; never fall back silently when CUDA is missing."""
    import torch

    device = str(requested or "cuda:0")
    if "cuda" in device and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {device} but CUDA is unavailable")
    return device


def train_result(
    *,
    smoke_ok,
    updates_per_hour,
    num_envs,
    updates_this_run,
    updates_total,
    minutes,
    last_checkpoint,
    stage_log,
    config_hash,
    early_error_m=None,
    final_error_m=None,
    short_ok=None,
    short_reasons=None,
    n=None,
    no_fall_rate=None,
    no_fall_wilson_low=None,
    no_fall_wilson_high=None,
    median_pos_error_m=None,
    export_ok=None,
    status="OK",
    **extra,
) -> dict:
    payload = {
        "status": status,
        "smoke_ok": smoke_ok,
        "updates_per_hour": updates_per_hour,
        "num_envs": num_envs,
        "updates_done": updates_total,
        "updates_this_run": updates_this_run,
        "updates_total": updates_total,
        "minutes": minutes,
        "last_checkpoint": last_checkpoint,
        "stage_log": stage_log,
        "config_hash": config_hash,
        "early_error_m": early_error_m,
        "final_error_m": final_error_m,
        "short_ok": short_ok,
        "short_reasons": short_reasons,
        "n": n,
        "no_fall_rate": no_fall_rate,
        "no_fall_wilson_low": no_fall_wilson_low,
        "no_fall_wilson_high": no_fall_wilson_high,
        "median_pos_error_m": median_pos_error_m,
        "export_ok": export_ok,
    }
    payload.update(extra)
    return payload


def _quick_summary(record: dict | None) -> dict:
    if record is None:
        return {}
    standing = record["groups"][0]
    return {
        "n": int(standing["n"]),
        "no_fall_rate": float(standing["no_fall_rate"]),
        "no_fall_wilson_low": float(standing["wilson_low"]),
        "no_fall_wilson_high": float(standing["wilson_high"]),
        "median_pos_error_m": standing["median_pos_error_m"],
        "early_error_m": None,
    }


def _runner_payload(
    runner,
    *,
    updates_this_run: int,
    minutes: float,
    smoke_ok=None,
    status="OK",
    quick_summary: dict | None = None,
) -> dict:
    gate = runner.gate_result or quick_summary or {}
    return train_result(
        status=status,
        smoke_ok=smoke_ok,
        updates_per_hour=updates_this_run / minutes * 60.0 if minutes > 0 else 0.0,
        num_envs=int(runner.num_envs),
        updates_this_run=updates_this_run,
        updates_total=int(runner.alg.updates_done),
        minutes=minutes,
        last_checkpoint=runner.last_checkpoint,
        stage_log=runner.stage_log or [{"stage": runner.stage_clock.stage}],
        config_hash=runner.config_hash,
        early_error_m=gate.get("early_error_m", runner.early_error_m),
        final_error_m=runner.final_error_m,
        short_ok=gate.get("short_ok"),
        short_reasons=gate.get("short_reasons"),
        n=gate.get("n"),
        no_fall_rate=gate.get("no_fall_rate"),
        no_fall_wilson_low=gate.get("no_fall_wilson_low"),
        no_fall_wilson_high=gate.get("no_fall_wilson_high"),
        median_pos_error_m=gate.get("median_pos_error_m"),
        export_ok=runner.export_ok,
    )


def write_result(path: str | Path | None, payload: dict) -> None:
    if path is None:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def run_training(
    env,
    task_cfg: dict,
    train_cfg: dict,
    log_dir: str,
    device: str,
    stage: str,
    init_path: str | None = None,
    resume_path: str | None = None,
    result_path: str | Path | None = None,
    fresh_clock: bool = False,
):
    """Run the configured iterations with a live env; returns (runner, result payload)."""
    from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_runner import (
        WholeBodyRunner,
    )

    budget_minutes = train_cfg.get("run", {}).get("max_minutes")
    runner = WholeBodyRunner(
        env,
        train_cfg,
        task_cfg,
        log_dir=log_dir,
        device=device,
        stage=stage,
        time_budget_s=None if budget_minutes is None else float(budget_minutes) * 60.0,
        max_minutes=budget_minutes,
    )
    if init_path:
        runner.load(init_path, load_optimizer=False)
    if resume_path:
        runner.load(resume_path, load_optimizer=True, fresh_clock=fresh_clock)
    updates_before = int(runner.alg.updates_done)
    started = time.monotonic()
    try:
        learn_result = runner.learn(int(train_cfg["training"]["iterations"]))
    except BaseException:
        if runner.last_checkpoint is not None:
            payload = _runner_payload(
                runner,
                updates_this_run=int(runner.alg.updates_done) - updates_before,
                minutes=(time.monotonic() - started) / 60.0,
                smoke_ok=None,
                status="FAILED",
            )
            write_result(result_path, payload)
        raise
    minutes = (time.monotonic() - started) / 60.0
    updates_this_run = int(learn_result["updates_run"])
    payload = _runner_payload(
        runner, updates_this_run=updates_this_run, minutes=minutes, smoke_ok=None
    )
    payload["stopped_by_time"] = bool(learn_result["stopped_by_time"])
    payload["restart_events"] = runner.restart_events
    return runner, payload


def run_smoke_on_env(
    env,
    task_cfg: dict,
    train_cfg: dict,
    log_dir: str,
    device: str,
    init_path: str | None = None,
    result_path: str | Path | None = None,
) -> dict:
    """One env: 64 envs x 20 updates, save, new runner reload, 1 update, quick test, export."""
    from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_runner import (
        WholeBodyRunner,
    )

    smoke_cfg = dict(train_cfg.get("smoke", {}))
    smoke_updates = int(smoke_cfg.get("updates", 20))
    outline = json.loads(json.dumps(train_cfg))
    outline["training"]["export_onnx_on_save"] = False
    outline["training"]["iterations"] = smoke_updates
    outline["run"]["max_minutes"] = None
    outline["_smoke"] = True
    smoke_dir = Path(log_dir) / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    updates_before = 0
    runner = WholeBodyRunner(env, outline, task_cfg, log_dir=str(smoke_dir), device=device, stage="short")
    try:
        if init_path:
            runner.load(init_path, load_optimizer=False)
        updates_before = int(runner.alg.updates_done)
        first = runner.learn(smoke_updates)
        ckpt = runner.last_checkpoint
        if ckpt is None or not Path(ckpt).is_file():
            raise RuntimeError("smoke run did not save a checkpoint")

        reloaded = WholeBodyRunner(env, outline, task_cfg, log_dir=str(smoke_dir), device=device, stage="short")
        reloaded.load(ckpt, load_optimizer=True)
        reloaded.policy.train()
        second = reloaded.learn(1)
        record = reloaded.quick_test(kind="smoke")
        export_dir = smoke_dir / "exported"
        try:
            reloaded.export_policy_onnx(str(export_dir))
            reloaded.export_ok = any(export_dir.glob("*.onnx"))
        except Exception as exc:  # noqa: BLE001 - export is not needed for training; report it, do not block
            reloaded.export_ok = False
            print(f"[WARNING] smoke ONNX export failed: {exc}", flush=True)
    except BaseException:
        if runner.last_checkpoint is not None:
            payload = _runner_payload(
                runner,
                updates_this_run=int(runner.alg.updates_done) - updates_before,
                minutes=(time.monotonic() - started) / 60.0,
                smoke_ok=False,
                status="FAILED",
            )
            write_result(result_path, payload)
        raise
    minutes = (time.monotonic() - started) / 60.0
    updates_this_run = int(first["updates_run"]) + int(second["updates_run"])
    payload = _runner_payload(
        reloaded,
        updates_this_run=updates_this_run,
        minutes=minutes,
        smoke_ok=True,
        quick_summary=_quick_summary(record),
    )
    payload["smoke_quick_test"] = {
        "kind": record["kind"],
        "rounds": record["rounds"],
        "n_per_group": record["n_per_group"],
        "rates": record["rates"],
    }
    return payload


def run_probe_on_env(
    env,
    task_cfg: dict,
    train_cfg: dict,
    log_dir: str,
    device: str,
    result_path: str | Path | None = None,
) -> dict:
    """5-update throughput/memory probe for one --num-envs launch."""
    import torch

    from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_runner import (
        WholeBodyRunner,
    )

    probe_updates = int(train_cfg.get("smoke", {}).get("probe_updates", 5))
    outline = json.loads(json.dumps(train_cfg))
    outline["training"]["export_onnx_on_save"] = False
    outline["training"]["iterations"] = probe_updates
    outline["run"]["max_minutes"] = None
    outline["_smoke"] = True
    probe_dir = Path(log_dir) / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    runner = WholeBodyRunner(env, outline, task_cfg, log_dir=str(probe_dir), device=device, stage="short")
    started = time.monotonic()
    updates_before = int(runner.alg.updates_done)
    try:
        learn_result = runner.learn(probe_updates)
    except BaseException:
        if runner.last_checkpoint is not None:
            payload = _runner_payload(
                runner,
                updates_this_run=int(runner.alg.updates_done) - updates_before,
                minutes=(time.monotonic() - started) / 60.0,
                smoke_ok=None,
                status="FAILED",
            )
            write_result(result_path, payload)
        raise
    minutes = (time.monotonic() - started) / 60.0
    peak_gb = float(torch.cuda.max_memory_allocated()) / 1e9 if torch.cuda.is_available() else 0.0
    payload = _runner_payload(
        runner, updates_this_run=int(learn_result["updates_run"]), minutes=minutes, smoke_ok=None
    )
    payload["peak_gpu_memory_gb"] = peak_gb
    payload["probe"] = True
    return payload


def launch_and_run(
    args: argparse.Namespace,
    task_cfg: dict,
    train_cfg: dict,
    task_name: str,
    log_dir: str,
    app_launcher_cls,
    run_after_launch,
):
    """Create the Kit app and run ``run_after_launch`` under the crash-safe wrapper."""
    app_launcher = app_launcher_cls(args)
    simulation_app = app_launcher.app
    run_with_simulation_app, _ = _crash_helpers()
    crash_path = Path(log_dir) / "crash.json"
    return run_with_simulation_app(
        simulation_app,
        lambda: run_after_launch(args, train_cfg, task_cfg, task_name, log_dir),
        crash_path=crash_path,
        context="train_whole_body",
    )


def _run_after_launch(args, train_cfg: dict, task_cfg: dict, task_name: str, log_dir: str):
    """Everything after AppLauncher has created the Kit app. Heavy imports live here."""
    import gymnasium as gym
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from policy.locomotion.plugins.jeplo_lab3.env.register import (
        WHOLE_BODY_TRAIN_TASK_ID,
        register_whole_body,
    )
    from policy.locomotion.plugins.jeplo_lab3.env.tasks.whole_body_env_cfg import (
        WholeBodyEnvCfg,
    )

    print("[train_whole_body] after launch: registering whole-body tasks", flush=True)
    register_whole_body()
    device = resolve_device(getattr(args, "device", None))

    from policy.locomotion.tasks.whole_body_v1.stages import long_start

    env_stage = long_start(task_cfg) if args.stage == "long" else args.stage
    env_cfg = WholeBodyEnvCfg(config_name=task_name, stage=env_stage, play=False)
    if getattr(args, "smoke", False):
        num_envs = int(train_cfg.get("smoke", {}).get("num_envs", 64))
    else:
        num_envs = int(train_cfg["training"]["num_envs"])
    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = num_envs
    elif hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = num_envs
    env_cfg.seed = int(train_cfg["training"]["seed"])
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = device

    env = gym.make(WHOLE_BODY_TRAIN_TASK_ID, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    configure_arm_gravity_ramp(env, train_cfg)
    print_started(num_envs, device, task_name)

    params_dir = Path(log_dir) / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    try:
        dump_yaml(str(params_dir / "env.yaml"), env_cfg)
    except Exception as exc:  # noqa: BLE001 - diagnostic dump only
        print(f"[WARNING] could not dump env.yaml: {exc}")
    with open(params_dir / "train_config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {"task_config": task_cfg, "training_config": train_cfg, "device": device, "num_envs": num_envs},
            handle,
            indent=2,
            sort_keys=True,
            default=str,
        )
    try:
        result_path = getattr(args, "result", None)
        if getattr(args, "smoke", False):
            payload = run_smoke_on_env(
                env, task_cfg, train_cfg, log_dir, device,
                init_path=getattr(args, "init", None), result_path=result_path,
            )
        elif getattr(args, "probe", False):
            payload = run_probe_on_env(env, task_cfg, train_cfg, log_dir, device, result_path=result_path)
        else:
            _, payload = run_training(
                env,
                task_cfg,
                train_cfg,
                log_dir,
                device,
                args.stage,
                init_path=getattr(args, "init", None),
                resume_path=getattr(args, "resume", None),
                result_path=result_path,
                fresh_clock=bool(getattr(args, "fresh_clock", False)),
            )
        write_result(getattr(args, "result", None), payload)
        return payload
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
    task_name = args.config if not Path(args.config).suffix else "joint_body_v1"
    task_cfg = load_task_config(args.config)
    train_cfg = apply_overrides(load_training_config(task_name), args)
    log_dir = make_log_dir(train_cfg, args.out)
    launch_and_run(
        args, task_cfg, train_cfg, task_name, log_dir, AppLauncher, _run_after_launch
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
