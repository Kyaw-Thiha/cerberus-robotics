#!/usr/bin/env python3
# This file is part of the JEPLO port glue (GPL-3.0 plugin; see plugin README.md).
"""Training entry for the precise leg policy (arm/body reference replay).

Same CLI and flow as ``train_whole_body.py`` (``--smoke`` -> 64 envs x 20 updates, save, reload,
1 update, quick test, export), but builds the precise env and reads the training config next to the
precise task configs. Top-level imports are stdlib + yaml so the CPU laptop can test parsing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[5]
RL_DIR = Path(__file__).resolve().parent
PRECISE_CONFIG_DIR = REPO_ROOT / "policy" / "locomotion" / "tasks" / "precise_body_v1" / "configs"
TRAIN_CONFIG_DIR = RL_DIR.parent / "configs"
PRECISE_TRAIN_TASK_ID = "Isaac-PreciseBody-JeploLab3-v1"
ENV_ENTRY_POINT = "policy.locomotion.plugins.jeplo_lab3.env.tasks.precise_body_env:PreciseBodyEnv"
ENV_CFG_ENTRY_POINT = (
    "policy.locomotion.plugins.jeplo_lab3.env.tasks.precise_body_env_cfg:PreciseBodyEnvCfg"
)


def _twb():
    name = "_train_whole_body_for_precise"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("train_whole_body.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def resolve_training_config(config_arg: str | None) -> Path:
    if config_arg is None:
        return PRECISE_CONFIG_DIR / "precise_controller_v1.yaml"
    path = Path(config_arg)
    if path.suffix in (".yaml", ".yml"):
        return path
    candidate = PRECISE_CONFIG_DIR / f"{Path(config_arg).name}.yaml"
    if candidate.is_file():
        return candidate
    return TRAIN_CONFIG_DIR / f"whole_body_{Path(config_arg).name}.yaml"


def load_training_config(config_arg: str | None) -> dict[str, Any]:
    import yaml

    twb = _twb()
    path = resolve_training_config(config_arg)
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"training config {path} did not parse to a mapping")
    twb._validate_training_config(cfg, path)
    return cfg


def resolve_task_config_path(task_name: str) -> Path:
    precise = PRECISE_CONFIG_DIR / f"{task_name}.yaml"
    if precise.is_file():
        return precise
    return REPO_ROOT / "policy" / "locomotion" / "tasks" / "whole_body_v1" / "configs" / f"{task_name}.yaml"


def load_task_config(task_name: str) -> dict[str, Any]:
    twb = _twb()
    module = twb._load_task_config_module()
    path = resolve_task_config_path(task_name)
    task_cfg = module.load_config(path)
    if not isinstance(task_cfg, dict):
        raise ValueError(f"task config {path} did not parse to a mapping")
    return task_cfg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the precise leg-policy body controller.")
    parser.add_argument("--config", type=str, default="precise_controller_v1", help="training config name or yaml path")
    parser.add_argument("--stage", choices=("short", "long"), default="short")
    parser.add_argument("--num-envs", dest="num_envs", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--max-minutes", dest="max_minutes", type=float, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--fresh-clock", action="store_true", default=False)
    parser.add_argument("--init", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-interval", dest="save_interval", type=int, default=None)
    parser.add_argument("--quick-test-minutes", dest="quick_test_minutes", type=float, default=None)
    parser.add_argument("--result", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None, help="rollout shard dir(s) or npz files, comma separated")
    parser.add_argument("--smoke", action="store_true", default=False)
    parser.add_argument("--probe", action="store_true", default=False)
    parser.add_argument("--headless", action="store_true", default=False)
    return parser


def _reference_shards(dataset_arg: str | None, *, allow_missing: bool) -> tuple[str, ...]:
    if dataset_arg is None:
        default_dir = REPO_ROOT / "outputs" / "precise_body_v1" / "rollouts"
        return tuple(str(p) for p in sorted(default_dir.glob("*.npz"))) if default_dir.is_dir() else ()
    shards: list[str] = []
    for item in str(dataset_arg).split(","):
        item = item.strip()
        if not item:
            continue
        path = Path(item)
        if path.is_dir():
            shards.extend(str(p) for p in sorted(path.glob("*.npz")))
        elif path.is_file():
            shards.append(str(path))
        elif not allow_missing:
            raise FileNotFoundError(f"reference dataset shard not found: {path}")
    return tuple(shards)


def _print_started(num_envs: int, device: str, task_name: str) -> None:
    print(f"[train_precise_body] STARTED num_envs={num_envs} device={device} task={task_name}", flush=True)


def _run_after_launch(args, train_cfg: dict, task_cfg: dict, task_name: str, log_dir: str):
    import gymnasium as gym
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from policy.locomotion.core.platforms.registry import register_task
    from policy.locomotion.plugins.jeplo_lab3.env.tasks.precise_body_env_cfg import PreciseBodyEnvCfg

    twb = _twb()
    try:
        register_task(PRECISE_TRAIN_TASK_ID, ENV_CFG_ENTRY_POINT, None, entry_point=ENV_ENTRY_POINT)
    except ValueError as exc:
        if "already registered" not in str(exc):
            raise
    device = twb.resolve_device(getattr(args, "device", None))

    from policy.locomotion.tasks.whole_body_v1.stages import long_start

    env_stage = long_start(task_cfg) if args.stage == "long" else args.stage
    env_cfg = PreciseBodyEnvCfg(
        config_name=str(resolve_task_config_path(str(train_cfg["task_config"]))),
        stage=env_stage,
        play=False,
    )
    shards = _reference_shards(args.dataset, allow_missing=bool(getattr(args, "smoke", False)))
    env_cfg.reference_shards = shards
    if getattr(args, "smoke", False):
        num_envs = int(train_cfg.get("smoke", {}).get("num_envs", 64))
    else:
        num_envs = int(train_cfg["training"]["num_envs"])
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = int(train_cfg["training"]["seed"])
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = device

    env = gym.make(PRECISE_TRAIN_TASK_ID, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    _print_started(num_envs, device, str(train_cfg["task_config"]))

    params_dir = Path(log_dir) / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    try:
        dump_yaml(str(params_dir / "env.yaml"), env_cfg)
    except Exception as exc:  # noqa: BLE001 - diagnostic dump only
        print(f"[WARNING] could not dump env.yaml: {exc}")
    with open(params_dir / "train_config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "task_config": task_cfg,
                "training_config": train_cfg,
                "device": device,
                "num_envs": num_envs,
                "reference_shards": list(shards),
            },
            handle,
            indent=2,
            sort_keys=True,
            default=str,
        )
    try:
        result_path = getattr(args, "result", None)
        if getattr(args, "smoke", False):
            payload = twb.run_smoke_on_env(
                env, task_cfg, train_cfg, log_dir, device,
                init_path=getattr(args, "init", None), result_path=result_path,
            )
        elif getattr(args, "probe", False):
            payload = twb.run_probe_on_env(env, task_cfg, train_cfg, log_dir, device, result_path=result_path)
        else:
            _, payload = twb.run_training(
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
        twb.write_result(result_path, payload)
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
    twb = _twb()
    train_cfg = twb.apply_overrides(load_training_config(args.config), args)
    task_name = str(train_cfg["task_config"])
    task_cfg = load_task_config(task_name)
    log_dir = twb.make_log_dir(train_cfg, args.out)
    twb.launch_and_run(
        args, task_cfg, train_cfg, task_name, log_dir, AppLauncher, _run_after_launch
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
