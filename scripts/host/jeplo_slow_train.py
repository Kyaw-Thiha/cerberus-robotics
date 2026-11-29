#!/usr/bin/env python3
"""Continue the authors' JEPLO policy with the arm modelled as a randomised payload.

Why this file exists instead of just calling their ``scripts/train.py``: their script builds the environment
from the *registered* task through Hydra, which composes the config before any of our code can touch it, and
importing their config module before ``AppLauncher`` has run fails (``isaaclab.sim`` needs the Kit app). So this
reproduces their script's ~40 lines of setup -- same env class, same agent cfg, same runner, same iteration
semantics -- with two differences:

1. the environment config is instantiated directly (no Hydra), so the arm payload can be applied to ``events``
   before the env is built;
2. the only config change is the payload (``apply_jeplo_payload_events``); their reward, terrain, LiDAR sensor,
   network, PPO hyperparameters and rsl_rl are the authors' own.

Everything else follows their train.py: max_iterations is a TOTAL target, so a resume runs
``max_total - current_learning_iteration`` further iterations.

    cd third_party/jeplo/training
    python /workspace/cerberus/scripts/host/jeplo_arm_payload_train.py \
        --num_envs 4096 --max-total-iterations 16500 --learning-rate 3e-4 \
        --resume-checkpoint logs/rsl_rl/go2_loco/pretrained/model_15000.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from datetime import datetime
from pathlib import Path

REPO = Path("/workspace/cerberus")
TRAINING = REPO / "third_party" / "jeplo" / "training"
TASK = "Unitree-Go2-Locomotion"


def _load_arm_payload():
    path = REPO / "policy" / "locomotion" / "core" / "arm_payload.py"
    spec = importlib.util.spec_from_file_location("_arm_payload_continue", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(
        description="JEPLO continuation with an arm payload (authors' stack)."
    )
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument(
        "--max-total-iterations",
        type=int,
        default=16500,
        help="TOTAL, like their train.py",
    )
    parser.add_argument("--payload-range", type=float, nargs=2, default=(1.0, 2.5))
    parser.add_argument("--mount", type=float, nargs=3, default=(0.0, 0.0, 0.07))
    parser.add_argument(
        "--base-mass",
        type=float,
        default=7.277,
        help="the authors' Go2 base-link mass, read back from their env (not our fused 6.921)",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--run-name", default="s12b_arm_payload")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--student-env-ratio", type=float, default=0.25)
    parser.add_argument("--warmup-iters", type=int, nargs=2, default=(0, 0))
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--widen-commands", action="store_true",
                        help="continuous planar commands [-1, 1] m/s instead of the authors' 0.5-1.0 step band")
    parser.add_argument("--gui", action="store_true")
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()
    args_cli.headless = not args_cli.gui
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import go2_parkour.tasks  # noqa: F401  (registers Unitree-Go2-Locomotion and its cfg entries)
    import gymnasium as gym
    import torch
    from go2_parkour.rsl_rl_wrapper import RslRlVecEnvWrapper
    from go2_parkour.tasks.go2_loco_env_cfg import Go2LocoEnvCfg
    from go2_parkour.tasks.go2_loco_ppo_cfg import Go2LocoPPOCfg
    from isaaclab.utils.io import dump_yaml
    from rsl_rl.runners.on_policy_runner_teacher_cts import (
        OnPolicyRunnerTeacherCTS,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    env_cfg = Go2LocoEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device or "cuda:0"
    env_cfg.is_play_env = False

    arm_payload = _load_arm_payload()
    report = arm_payload.apply_jeplo_payload_events(
        env_cfg,
        mass_range_kg=args_cli.payload_range,
        base_mass_kg=args_cli.base_mass,
        mount_xyz_m=args_cli.mount,
        extend_authors_range=True,
    )
    print(f"[jeplo-payload] {report}", flush=True)

    agent_cfg = Go2LocoPPOCfg()
    agent_cfg.max_iterations = args_cli.max_total_iterations
    agent_cfg.seed = args_cli.seed
    agent_cfg.run_name = args_cli.run_name
    agent_cfg.resume = bool(args_cli.resume_checkpoint)

    log_root = os.path.abspath(
        os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    )
    log_dir = os.path.join(
        log_root, f"{args_cli.run_name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    )
    os.makedirs(log_dir, exist_ok=True)

    env = gym.make(TASK, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env)
    train_cfg = agent_cfg.to_dict()
    train_cfg["algorithm"]["student_env_ratio"] = args_cli.student_env_ratio
    train_cfg["algorithm"]["warmup_iters"] = tuple(args_cli.warmup_iters)
    train_cfg["algorithm"]["learning_rate"] = args_cli.learning_rate
    train_cfg["save_interval"] = args_cli.save_interval
    train_cfg["onnx_test_samples"] = 10  # their runner requires a positive value; the CTS student export is optional
    # SESSION 14 (item 4b), the one distribution change: the authors' direct-mode command ranges are a step
    # distribution of 0.5-1.0 m/s per axis with a zero-out probability (their go2_loco_env.py:
    # _cmd_commands_low = [0.5, 0.5, -2.0], _high = [1.0, 1.0, 2.0], _cmd_not_zero_out_prob = [0.9, 0.75, 0.5]).
    # Here the two linear ranges are widened to 0.0-1.0 per axis BEFORE the random sign, i.e. continuous speeds in
    # [-1, 1] including 0.1-0.5 m/s; the zero-out probabilities, the yaw range, the terrain curriculum, the reward,
    # the PPO settings and the arm payload events are the authors' (plus the payload) unchanged.
    if args_cli.widen_commands:
        cmd_low = torch.tensor([0.0, 0.0, -2.0], device=env.unwrapped.device)
        cmd_high = torch.tensor([1.0, 1.0, 2.0], device=env.unwrapped.device)
        env.unwrapped._cmd_commands_low = cmd_low
        env.unwrapped._cmd_commands_high = cmd_high
        print(f"[jeplo-slow] direct-mode command ranges widened to continuous [-1, 1] m/s "
              f"(low={cmd_low.tolist()}, high={cmd_high.tolist()}); zero-out probabilities unchanged", flush=True)
        train_cfg["widen_commands"] = True

    train_cfg["launch_command"] = " ".join(sys.argv)
    train_cfg["launch_cwd"] = os.getcwd()
    train_cfg["wandb_run_name"] = args_cli.run_name
    train_cfg["arm_payload"] = report

    # Their runner refuses to run without a wandb project name; WANDB_MODE=disabled (set by the launcher)
    # makes it a local no-op rather than a network call.
    runner = OnPolicyRunnerTeacherCTS(
        env, train_cfg, log_dir=log_dir, device=agent_cfg.device, wandb_project="cerberus-s12b"
    )
    if args_cli.resume_checkpoint:
        print(f"[jeplo-payload] resuming from {args_cli.resume_checkpoint}", flush=True)
        runner.load(args_cli.resume_checkpoint)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), train_cfg)

    remaining = max(agent_cfg.max_iterations - runner.current_learning_iteration, 0)
    print(
        f"[jeplo-payload] iteration {runner.current_learning_iteration} done; running {remaining} more "
        f"to reach {agent_cfg.max_iterations}. log_dir={log_dir}",
        flush=True,
    )
    if remaining:
        runner.learn(num_learning_iterations=remaining)

    env.close()
    simulation_app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
