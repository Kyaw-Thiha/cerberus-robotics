#!/usr/bin/env python3
"""Arm-motion stability eval runner for arm-aware v2 (or v1 arm-stowed) checkpoints.

CPU-IMPOSSIBLE (needs Isaac Sim / torch / rsl-rl); UNTESTED IN SIMULATOR.
Thin GPU glue only:
- random velocity commands are sampled inside the capability YAML envelope (``configs/capabilities``);
- the arm is driven by the reachable-pose-set events every 3-6 s (IK interface) or by direct joint targets
  (``--joint-target-interface``, >= 256 episodes);
- the policy runs >= 4096 env-episodes for the standard gate (one episode per env);
- JSON output carries no-fall rate, base-velocity tracking error, the push-recovery hook (the curve is
  produced by the existing ``push_recovery_eval.py`` and loaded from ``--push-recovery-csv`` — never
  rewritten here), optional arm-stowed v1 comparison and joint-target-interface results, and the
  ``verdict()`` from the fixed gate spec.  ``--baseline-json`` is required; the runner refuses without it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _load_file_module(relative_path: str, name: str):
    """Load a pure module by file path (avoids importing policy.locomotion before AppLauncher)."""
    path = Path(_REPO_ROOT) / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_CONFIG = _load_file_module("policy/locomotion/tasks/arm_aware_v2/config.py", "_arm_aware_v2_config_preapp")
_CORE = _load_file_module("policy/locomotion/eval/arm_eval_core.py", "_arm_eval_core_preapp")
_GATE = _load_file_module("policy/locomotion/eval/arm_motion_stability_spec.py", "_arm_stability_gate_preapp")
_CFG = _CONFIG.load_config()


def _build_parser() -> argparse.ArgumentParser:
    from policy.cli_common import add_launcher_args

    # AppLauncher also registers --device; resolve so the launcher option wins instead of raising.
    parser = argparse.ArgumentParser(
        description="Arm-motion stability eval for an arm-aware v2 / v1 checkpoint.",
        conflict_handler="resolve",
    )
    parser.add_argument("--task", type=str, default=_CONFIG.PLAY_TASK_ID)
    parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--policy-mode", choices=("v1", "v2"), default="v2")
    parser.add_argument("--baseline-json", type=str, required=True, help="Required Phase 0 arm-stowed baseline JSON.")
    parser.add_argument("--eval-protocol", type=str, default="arm_motion_stability_v2")
    parser.add_argument(
        "--capability-config",
        type=str,
        default=str(_CONFIG.resolve_repo_path(_CFG["eval"]["capability_config"])),
    )
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=int(_CFG["training"]["seed"]))
    parser.add_argument("--joint-target-interface", action="store_true", default=False)
    parser.add_argument("--push-recovery-csv", type=str, default=None)
    parser.add_argument("--arm-stowed-json", type=str, default=None)
    parser.add_argument("--joint-target-json", type=str, default=None)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    add_launcher_args(parser)
    # LiDAR-only eval: RTX renderer stalls at startup under --headless when cameras are requested.
    parser.set_defaults(enable_cameras=False)
    return parser


def _load_policy(env, agent_cfg, checkpoint: str, device: str):
    from common.cerberus_compat.rsl_rl_compat import (
        check_checkpoint_format,
        make_runner,
    )

    check_checkpoint_format(checkpoint)
    runner = make_runner(env, agent_cfg, log_dir=None, device=device)
    runner.load(checkpoint)
    return runner.get_inference_policy(device=device)


def _run(args_cli, capability: dict, baseline: dict) -> int:
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion
    from common.cerberus_compat.cfg_registry import load_agent_cfg, load_env_cfg
    from common.cerberus_compat.isaac_data import as_tensor
    from policy.locomotion.tasks.arm_aware_v2.env_cfg import (
        configure_arm_interface,
        strip_arm_obs_for_v1_eval,
    )

    env_cfg = load_env_cfg(args_cli.task)
    env_cfg.scene.num_envs = int(args_cli.num_episodes)
    env_cfg.seed = int(args_cli.seed)
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    if args_cli.policy_mode == "v1":
        strip_arm_obs_for_v1_eval(env_cfg)
    if args_cli.joint_target_interface:
        configure_arm_interface(env_cfg, "joint_target")
    else:
        configure_arm_interface(env_cfg, "ee_ik")

    env = gym.make(args_cli.task, cfg=env_cfg)
    raw_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=getattr(load_agent_cfg(args_cli.task), "clip_actions", None))
    agent_cfg = load_agent_cfg(args_cli.task)
    device = str(raw_env.device)
    if hasattr(agent_cfg, "device"):
        agent_cfg.device = device
    policy = _load_policy(env, agent_cfg, args_cli.checkpoint, device)

    num_envs = int(args_cli.num_episodes)
    command_term = raw_env.command_manager.get_term("base_velocity")
    command_np = _CORE.sample_capability_commands(num_envs, capability, seed=int(args_cli.seed))
    commands = torch.as_tensor(command_np, device=raw_env.device, dtype=torch.float32)

    def apply_fixed_commands() -> None:
        command_term.vel_command_b[:, :3] = commands

    obs = env.get_observations()
    apply_fixed_commands()
    obs = env.get_observations()

    asset = raw_env.scene["robot"]
    finished = torch.zeros(num_envs, dtype=torch.bool, device=raw_env.device)
    fell = torch.zeros(num_envs, dtype=torch.bool, device=raw_env.device)
    error_sum = torch.zeros(num_envs, dtype=torch.float32, device=raw_env.device)
    error_count = torch.zeros(num_envs, dtype=torch.float32, device=raw_env.device)
    max_steps = int(raw_env.max_episode_length)
    steps_run = 0
    with torch.inference_mode():
        for step in range(max_steps):
            apply_fixed_commands()
            actions = policy(obs)
            obs, _rew, dones, extras = env.step(actions)
            steps_run = step + 1
            apply_fixed_commands()
            actual_xy = as_tensor(asset.data.root_lin_vel_b)[:, :2].to(torch.float32)
            error_xy = torch.linalg.norm(commands[:, :2] - actual_xy, dim=1)
            active = ~finished
            error_sum += torch.where(active, error_xy, torch.zeros_like(error_xy))
            error_count += active.float()
            timeouts = extras.get("time_outs") if isinstance(extras, dict) else None
            if timeouts is None:
                timeouts = torch.zeros_like(dones, dtype=torch.bool)
            timeouts = timeouts.bool()
            newly_fell = dones.bool() & ~timeouts & active
            fell |= newly_fell
            finished |= dones.bool()
            if bool(finished.all()):
                break

    no_fall_rate = float((~fell).float().mean().item())
    tracking_error = float((error_sum / error_count.clamp(min=1.0)).mean().item())
    no_fall = {
        "rate": no_fall_rate,
        "env_episodes": num_envs,
        "random_arm_motion": True,
        "commands_in_capability_range": True,
    }
    joint_target_metrics = None
    if args_cli.joint_target_interface:
        joint_target_metrics = {
            "env_episodes": num_envs,
            "arm_joint_targets_commanded_directly": True,
            "no_fall_rate": no_fall_rate,
            "velocity_tracking_error": tracking_error,
        }
    elif args_cli.joint_target_json:
        other = _CORE.load_json_if_present(args_cli.joint_target_json)
        joint_target_metrics = other.get("joint_target_interface", other) if isinstance(other, dict) else None

    curve = None
    if args_cli.push_recovery_csv:
        curve = _CORE.load_push_recovery_curve_csv(args_cli.push_recovery_csv)

    arm_stowed = baseline.get("arm_stowed_v1")
    if args_cli.arm_stowed_json:
        other = _CORE.load_json_if_present(args_cli.arm_stowed_json)
        if isinstance(other, dict):
            if "arm_stowed_v1" in other:
                arm_stowed = other["arm_stowed_v1"]
            elif isinstance(other.get("no_fall"), dict):
                arm_stowed = {
                    "no_fall_rate": other["no_fall"].get("rate"),
                    "velocity_tracking_error": other.get("velocity_tracking_error"),
                    "env_episodes": other["no_fall"].get("env_episodes"),
                }
            else:
                arm_stowed = other

    measured = _CORE.assemble_measured_payload(
        eval_protocol=args_cli.eval_protocol,
        no_fall=no_fall,
        velocity_tracking_error=tracking_error,
        push_recovery_curve=curve,
        arm_stowed_v1=arm_stowed if isinstance(arm_stowed, dict) else None,
        joint_target_interface=joint_target_metrics,
    )
    spec = _GATE.load_spec()
    gate_verdict = _GATE.verdict(measured, baseline, spec=spec)

    hook_command = _CORE.push_recovery_hook_command(
        args_cli.checkpoint,
        task=args_cli.task,
        output_csv=str(Path(args_cli.output).with_suffix("")) + "_push_recovery.csv",
    )
    output = {
        "schema": "cerberus.arm_motion_stability_eval/1",
        "label": "MEASURED",
        "eval_protocol": args_cli.eval_protocol,
        "policy_mode": args_cli.policy_mode,
        "arm_interface": "joint_target" if args_cli.joint_target_interface else "ee_ik",
        "checkpoint": args_cli.checkpoint,
        "task": args_cli.task,
        "seed": int(args_cli.seed),
        "env_episodes": num_envs,
        "steps_run": steps_run,
        "capability_config": args_cli.capability_config,
        "no_fall": no_fall,
        "velocity_tracking_error": tracking_error,
        "velocity_tracking_metric": "mean over env-episodes of mean per-step ||command_xy - base_lin_vel_b_xy|| (m/s)",
        "joint_target_interface": joint_target_metrics,
        "push_recovery_curve": curve,
        "push_recovery_hook": {
            "reuses": "policy/locomotion/eval/push_recovery_eval.py",
            "command": hook_command,
            "csv_provided": curve is not None,
        },
        "measured": measured,
        "verdict": gate_verdict,
    }
    out_path = Path(args_cli.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[arm_eval] wrote {out_path}: no_fall={no_fall_rate:.3f} tracking_error={tracking_error:.4f} "
          f"gate_pass={gate_verdict['pass']} adversarial_gate={gate_verdict['adversarial_gate']}")
    env.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args_cli = parser.parse_args(argv)
    args_cli.enable_cameras = False
    if args_cli.num_episodes is None:
        if args_cli.joint_target_interface:
            args_cli.num_episodes = int(_CFG["eval"]["joint_target_interface_episodes"])
        else:
            args_cli.num_episodes = int(_CFG["eval"]["no_fall_episodes"])
    min_episodes = (
        int(_CFG["eval"]["joint_target_interface_episodes"])
        if args_cli.joint_target_interface
        else int(_CFG["eval"]["no_fall_episodes"])
    )
    if int(args_cli.num_episodes) < min_episodes:
        print(
            f"[arm_eval] refusing: --num-episodes {args_cli.num_episodes} < required {min_episodes} "
            f"for interface {'joint_target' if args_cli.joint_target_interface else 'ee_ik'}",
            file=sys.stderr,
        )
        return 2
    capability = _CORE.load_capability(args_cli.capability_config)
    try:
        baseline = _CORE.load_baseline_json(args_cli.baseline_json, args_cli.eval_protocol)
    except _GATE.BaselineRequiredError as exc:
        print(f"[arm_eval] refusing without a valid baseline: {exc}", file=sys.stderr)
        return 2

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app
    try:
        return _run(args_cli, capability, baseline)
    except Exception:  # noqa: BLE001 - Kit exits 0 on close; traceback is the only failure evidence
        import traceback

        traceback.print_exc()
        return 1
    finally:
        sys.stdout.flush()
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
