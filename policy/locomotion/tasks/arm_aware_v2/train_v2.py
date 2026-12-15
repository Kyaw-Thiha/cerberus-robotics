#!/usr/bin/env python3
"""Train the arm-aware v2 leg policy with Isaac Lab RSL-RL PPO.

CPU-IMPOSSIBLE (needs Isaac Sim / torch / rsl-rl on the GPU box) — UNTESTED IN SIMULATOR.
Structure copies ``policy/locomotion/train.py``; every hyperparameter comes from
``policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`` (via ``config.py``).

Usage (inside the v6-ga container, after the app/mounts wrappers):
    /workspace/isaaclab/isaaclab.sh -p policy/locomotion/tasks/arm_aware_v2/train_v2.py \\
        --headless

Box A helpers:
    --smoke_steps 200        create the env and step zero actions for N steps, then exit (16 envs via --num_envs).
    --throughput_probe_s N  step for at least N seconds (default from YAML runbook minutes) and exit after writing
                            the throughput JSON. During real training the JSON is written at the first window
                            automatically.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _load_config_module():
    """Load the pure config helper by file path (do not import policy.locomotion before AppLauncher)."""
    path = Path(__file__).with_name("config.py")
    spec = importlib.util.spec_from_file_location("_arm_aware_v2_config_train", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


from isaaclab.app import AppLauncher

from policy.cli_common import (
    add_launcher_args,
    local_rank,
)

_CONFIG_MOD = _load_config_module()
TRAIN_TASK_ID = _CONFIG_MOD.TRAIN_TASK_ID
apply_training_to_agent_cfg = _CONFIG_MOD.apply_training_to_agent_cfg
load_config = _CONFIG_MOD.load_config
resolve_repo_path = _CONFIG_MOD.resolve_repo_path
_CFG = load_config()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Cerberus arm-aware v2 leg policy with RSL-RL PPO.")
    parser.add_argument("--task", type=str, default=TRAIN_TASK_ID)
    parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
    parser.add_argument("--config_yaml", type=Path, default=None, help="Override arm_aware_v2.yaml path.")
    parser.add_argument("--num_envs", type=int, default=None, help="Override YAML training.num_envs (smoke only).")
    parser.add_argument("--max_iterations", type=int, default=None, help="Override YAML training.max_updates.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--logger", type=str, default="tensorboard")
    parser.add_argument("--smoke_steps", type=int, default=0, help="Step zero actions for N env steps and exit.")
    parser.add_argument(
        "--throughput_probe_s",
        type=float,
        default=0.0,
        help="If >0, step for at least this many seconds and exit after writing the throughput JSON.",
    )
    parser.add_argument(
        "--throughput_json",
        type=Path,
        default=None,
        help="Output JSON path (default: config training.throughput_json).",
    )
    parser.add_argument("--device", type=str, default=None)
    add_launcher_args(parser)
    parser.set_defaults(enable_cameras=True)  # the v6 image family dies headless if cameras are disabled
    return parser


class _ThroughputVecEnv:
    """Proxy around the RSL-RL vec env that feeds cumulative env steps into ThroughputLogger."""

    def __init__(self, env, logger):
        self._env = env
        self._logger = logger

    def __getattr__(self, name):
        return getattr(self._env, name)

    def step(self, action):
        outcome = self._env.step(action)
        self._logger.update(int(self._env.num_envs))
        return outcome


def _apply_yaml_to_env_cfg(env_cfg, cfg: dict, args_cli) -> None:
    """env_cfg's own __post_init__ already read the YAML; apply only CLI smoke overrides here."""
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = int(args_cli.num_envs)
    if args_cli.seed is not None:
        env_cfg.seed = int(args_cli.seed)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device


def _run(args_cli, cfg: dict, app_launcher) -> int:
    import gymnasium as gym
    import torch
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion  # noqa: F401  -- registers the platform + arm-aware v2 tasks
    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.rsl_rl_compat import make_runner
    from policy.locomotion.core.best_checkpoint_runner import (
        BestCheckpointOnPolicyRunner,
    )
    from policy.locomotion.core.script_utils import checkpoints_root, new_run_log_dir
    from policy.locomotion.tasks.arm_aware_v2.throughput_logging import ThroughputLogger

    task_id = args_cli.task or TRAIN_TASK_ID
    env_cfg = load_env_cfg(task_id)
    agent_cfg = load_agent_cfg(task_id)
    lr_note = apply_training_to_agent_cfg(agent_cfg, cfg)
    print(f"[train_v2] {lr_note}")
    agent_cfg.seed = int(args_cli.seed if args_cli.seed is not None else cfg["training"]["seed"])
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = int(args_cli.max_iterations)
    if args_cli.run_name:
        agent_cfg.run_name = args_cli.run_name
    if hasattr(agent_cfg, "logger"):
        agent_cfg.logger = args_cli.logger
    if args_cli.device is not None:
        agent_cfg.device = args_cli.device
    if not hasattr(agent_cfg, "device"):
        agent_cfg.device = args_cli.device or "cuda:0"
    _apply_yaml_to_env_cfg(env_cfg, cfg, args_cli)
    if args_cli.num_envs is None and env_cfg.scene.num_envs != int(cfg["training"]["num_envs"]):
        env_cfg.scene.num_envs = int(cfg["training"]["num_envs"])
    env_cfg.seed = agent_cfg.seed

    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError("Distributed training is not supported when using CPU device.")
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{local_rank(app_launcher)}"
        agent_cfg.device = f"cuda:{local_rank(app_launcher)}"
        agent_cfg.seed = agent_cfg.seed + local_rank(app_launcher)
        env_cfg.seed = agent_cfg.seed

    # log directory under policy/locomotion/checkpoints/<experiment_name>/<stamp>_<run_name>
    locomotion_dir = str(Path(__file__).resolve().parents[2])
    log_dir = new_run_log_dir(checkpoints_root(locomotion_dir, agent_cfg), agent_cfg)
    env_cfg.log_dir = log_dir

    env = gym.make(task_id, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(agent_cfg, "clip_actions", None))

    throughput_cfg = cfg["runbook"]["measure_throughput_minutes"]
    window_s = float(args_cli.throughput_probe_s) if args_cli.throughput_probe_s > 0.0 else float(throughput_cfg) * 60.0
    json_path = args_cli.throughput_json or resolve_repo_path(cfg["training"]["throughput_json"])
    logger = ThroughputLogger(json_path, window_s=window_s, num_envs=int(env.num_envs))

    probe_seconds = float(args_cli.throughput_probe_s) if args_cli.throughput_probe_s > 0.0 else 0.0
    if args_cli.smoke_steps > 0 or probe_seconds > 0.0:
        import time

        obs = env.get_observations()
        raw_env = env.unwrapped
        action_dim = int(raw_env.action_space.shape[-1]) if hasattr(raw_env, "action_space") else int(env.num_actions)
        zeros = torch.zeros((env.num_envs, action_dim), dtype=torch.float32, device=raw_env.device)
        start = time.monotonic()
        steps = 0
        while True:
            if probe_seconds > 0.0:
                if time.monotonic() - start >= probe_seconds and steps > 0:
                    break
            elif steps >= int(args_cli.smoke_steps):
                break
            obs, _rew, _done, _extras = env.step(zeros)
            logger.update(int(env.num_envs))
            steps += 1
            if probe_seconds > 0.0 and logger.written:
                break
        logger.finalize()
        print(f"[train_v2] smoke/probe finished: steps={steps} env_steps={steps * env.num_envs} "
              f"obs_shape={tuple(getattr(obs, 'shape', []))} action_shape={tuple(zeros.shape)}")
        env.close()
        return 0

    wrapped = _ThroughputVecEnv(env, logger)
    runner = make_runner(wrapped, agent_cfg, log_dir=log_dir, device=agent_cfg.device, runner_cls=BestCheckpointOnPolicyRunner)
    runner.add_git_repo_to_log(__file__)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    with open(os.path.join(log_dir, "params", "train_v2_note.txt"), "w", encoding="utf-8") as f:
        f.write(lr_note + "\n")
    import time

    started = time.time()
    try:
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    finally:
        logger.finalize()
        env.close()
        print(f"Training time: {round(time.time() - started, 2)} seconds")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args_cli = parser.parse_args(argv)
    cfg = load_config(args_cli.config_yaml) if args_cli.config_yaml is not None else _CFG
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app
    try:
        return _run(args_cli, cfg, app_launcher)
    except Exception:  # noqa: BLE001 - Kit exits 0 on close; print the traceback as the only evidence
        import traceback

        traceback.print_exc()
        return 1
    finally:
        sys.stdout.flush()
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
