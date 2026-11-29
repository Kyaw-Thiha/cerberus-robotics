#!/usr/bin/env python3
"""Does the arm's mass break the released JEPLO policy? A direct test in the AUTHORS' own environment.

The question this answers, without our scene in the way: the released checkpoint was trained on a 12-joint
Go2. Our robot carries a 3.5 kg ARX5 arm (1.624 kg more than the spawned Go2 articulation reports) on a
mount 0.07 m above the base origin. This script runs the released policy in the authors' env twice -- payload
0 kg and payload 1.624 kg -- and measures the same quantities for both, so "the arm's mass is the cause" is a
measurement rather than a hypothesis.

What is measured (all on the same seeds/envs/commands, both runs):
- falls (the env's own death signal, plus the base-height minimum),
- velocity tracking error against the env's own sampled command,
- joint-velocity band energy above 8 Hz, front vs rear (the session-10 front-leg-shake metric, name-matched),
- roll/pitch rate p99 of the base.

Pod-only: needs the authors' training stack (``go2_parkour`` + their ``rsl_rl``) installed, and a GPU.
Run from ``third_party/jeplo/training`` so their relative ``logs/rsl_rl/...`` paths resolve:

    cd third_party/jeplo/training
    python /workspace/cerberus/scripts/host/jeplo_mass_test.py --payload 0 --out /workspace/cerberus-data/s12b/mass_0.json
    python /workspace/cerberus/scripts/host/jeplo_mass_test.py --payload 1.624 --out .../mass_1624.json

The payload is applied by ``apply_jeplo_payload_events`` (policy/locomotion/core/arm_payload.py): the authors'
own startup mass event is re-pointed at an add of the payload with ``recompute_inertia``, and their CoM event at
the mass-weighted mount offset. Nothing else in their configuration is touched.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/workspace/cerberus")
FALL_Z_M = (
    0.15  # a base this low is on its belly, whatever the env's own death test says
)
FRONT_LEGS = ("FL", "FR")
REAR_LEGS = ("RL", "RR")
BAND_HZ = 8.0
ENERGY_WINDOW_S = 2.0


def _load_arm_payload():
    """Load our payload helpers by path: importing policy.locomotion would drag in isaaclab_tasks."""
    path = REPO / "policy" / "locomotion" / "core" / "arm_payload.py"
    spec = importlib.util.spec_from_file_location("_arm_payload_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _band_energy(vel: np.ndarray, dt: float) -> dict[str, float]:
    """Share of joint-velocity signal energy above BAND_HZ, per leg group, on a 2 s window.

    vel: (T, J) for one environment. Uses a Hann-windowed periodogram-free FFT: the ratio of summed
    spectral power above the band to total power is the same quantity the session-10 audit reported.
    """
    if vel.shape[0] < 8:
        return {}
    window = np.hanning(vel.shape[0])[:, None]
    spectrum = np.fft.rfft((vel - vel.mean(axis=0)) * window, axis=0)
    freqs = np.fft.rfftfreq(vel.shape[0], d=dt)
    power = np.abs(spectrum) ** 2
    band = freqs >= BAND_HZ
    total = float(power.sum())
    hi = float(power[band].sum())
    return {"energy_frac_above_band": hi / total if total > 0 else 0.0}


def _body_masses(robot):
    """Per-body masses as a 2-D array, across Isaac Lab versions.

    2.3.2 exposes them only through the PhysX view; 3.0 adds ``data.body_mass``. The proxy array on 3.0
    carries a ``.torch`` view, and the raw view returns an (num_envs, num_bodies) array.
    """
    data = getattr(robot, "data", None)
    masses = getattr(data, "body_mass", None)
    if masses is None:
        view = getattr(robot, "root_physx_view", None) or getattr(
            robot, "root_view", None
        )
        masses = (
            view.get_masses()
            if view is not None and hasattr(view, "get_masses")
            else None
        )
    if masses is None:
        raise RuntimeError("cannot read body masses from this Isaac Lab version")
    if hasattr(masses, "torch"):
        masses = masses.torch
    if hasattr(masses, "detach"):
        masses = masses.detach().cpu().numpy()
    return masses


def main() -> int:
    parser = argparse.ArgumentParser(
        description="JEPLO released policy: arm mass on/off, in the authors' env."
    )
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument(
        "--steps", type=int, default=1000, help="policy steps (50 Hz), so 1000 = 20 s"
    )
    parser.add_argument(
        "--payload", type=float, default=None, help="fixed payload kg (mass test)"
    )
    parser.add_argument(
        "--mass-range",
        type=float,
        nargs=2,
        default=None,
        help="random payload kg (training-style)",
    )
    parser.add_argument("--mount", type=float, nargs=3, default=[0.0, 0.0, 0.07])
    parser.add_argument("--base-mass", type=float, default=6.921)
    parser.add_argument("--load-run", default="pretrained")
    parser.add_argument("--checkpoint", default=".*")
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Explicit checkpoint file. Preferred over --load-run/--checkpoint: this Lab's get_checkpoint_path "
        "resolver doubled the log path in a run dir this script does not own.",
    )
    parser.add_argument("--label", default="")
    parser.add_argument("--widen-commands", action="store_true",
                        help="session 14: sample continuous planar commands [-1, 1] m/s (the widened set) instead of "
                             "the authors' 0.5-1.0 step band, so a policy can be judged on both")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gui", action="store_true")

    # AppLauncher owns the remaining args (device etc.); it must run before any Isaac import.
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()
    args_cli.headless = not args_cli.gui
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    import go2_parkour.tasks  # noqa: F401  (registers Unitree-Go2-Locomotion)
    import gymnasium as gym
    import torch
    from go2_parkour.rsl_rl_wrapper import RslRlVecEnvWrapper
    from go2_parkour.tasks.go2_loco_ppo_cfg import Go2LocoPPOCfg
    from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg
    from rsl_rl.runners.on_policy_runner_teacher_cts import (
        OnPolicyRunnerTeacherCTS,
    )

    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)

    env_cfg = parse_env_cfg(
        "Unitree-Go2-Locomotion", device=args_cli.device, num_envs=args_cli.num_envs
    )
    env_cfg.is_play_env = True
    env_cfg.seed = args_cli.seed
    env_cfg.events.randomize_push_robot = None  # a mass test, not a push test

    arm_payload = _load_arm_payload()
    patch = arm_payload.apply_jeplo_payload_events(
        env_cfg,
        payload_kg=args_cli.payload,
        mass_range_kg=args_cli.mass_range,
        base_mass_kg=args_cli.base_mass,
        mount_xyz_m=args_cli.mount,
    )
    print(f"[mass-test] payload patch: {json.dumps(patch)}")

    env = gym.make("Unitree-Go2-Locomotion", cfg=env_cfg)
    if args_cli.widen_commands:
        env.unwrapped._cmd_commands_low = torch.tensor([0.0, 0.0, -2.0], device=env.unwrapped.device)
        env.unwrapped._cmd_commands_high = torch.tensor([1.0, 1.0, 2.0], device=env.unwrapped.device)
        print("[mass-test] command ranges widened to continuous [-1, 1] m/s", flush=True)
    agent_cfg = Go2LocoPPOCfg()
    train_cfg = agent_cfg.to_dict()
    train_cfg["algorithm"]["student_env_ratio"] = 0.25

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunnerTeacherCTS(
        env, train_cfg, log_dir=None, device=args_cli.device
    )
    if args_cli.checkpoint_path:
        checkpoint = str(Path(args_cli.checkpoint_path).resolve())
    else:
        checkpoint = get_checkpoint_path(
            "logs/rsl_rl/go2_loco", args_cli.load_run, args_cli.checkpoint
        )
    print(f"[mass-test] checkpoint {checkpoint}")
    runner.load(checkpoint, load_optimizer=False)
    policy = runner.get_teacher_inference_policy(device=args_cli.device)

    raw = env.unwrapped
    robot = raw.scene["robot"]
    joint_names = [str(name) for name in robot.joint_names]
    masses = _body_masses(robot)
    base_mass = float(masses[0, 0])
    total_mass = float(masses[0].sum())
    print(
        f"[mass-test] base link mass {base_mass:.3f} kg, total {total_mass:.3f} kg, {len(joint_names)} joints"
    )

    # name-matched front/rear joint columns: the runtime order is not the doc order, so never index by position
    def indices(prefixes):
        out = []
        for i, name in enumerate(joint_names):
            if any(name.startswith(p) for p in prefixes):
                out.append(i)
        return out

    front_idx, rear_idx = indices(FRONT_LEGS), indices(REAR_LEGS)
    print(
        f"[mass-test] front joints {[joint_names[i] for i in front_idx]}, rear {[joint_names[i] for i in rear_idx]}"
    )

    obs, extras = env.get_observations()
    dt = float(env_cfg.sim.dt) * int(env_cfg.decimation)

    steps = args_cli.steps
    n = args_cli.num_envs
    cmd_hist = np.zeros((steps, n, 3), dtype=np.float32)
    vel_hist = np.zeros((steps, n, 3), dtype=np.float32)
    z_hist = np.zeros((steps, n), dtype=np.float32)
    angvel_hist = np.zeros((steps, n, 2), dtype=np.float32)
    jointvel_hist = np.zeros((steps, n, len(joint_names)), dtype=np.float32)
    died_hist = np.zeros((steps, n), dtype=bool)

    for step in range(steps):
        with torch.inference_mode():
            actions = policy(obs)
            obs, _rew, dones, _extras = env.step(actions)
        died = (
            dones.bool().reshape(-1)
            if torch.is_tensor(dones)
            else torch.as_tensor(dones).reshape(-1)
        )
        died_hist[step] = died.detach().cpu().numpy()
        with torch.no_grad():
            cmd = torch.cat([raw._cmd_lin_vel, raw._cmd_ang_vel], dim=-1)
            cmd_hist[step] = cmd.detach().cpu().numpy()
            vel_hist[step, :, :2] = (
                robot.data.root_lin_vel_b[:, :2].detach().cpu().numpy()
            )
            vel_hist[step, :, 2] = (
                robot.data.root_ang_vel_b[:, 2].detach().cpu().numpy()
            )
            z_hist[step] = robot.data.root_pos_w[:, 2].detach().cpu().numpy()
            angvel_hist[step] = robot.data.root_ang_vel_b[:, :2].detach().cpu().numpy()
            jointvel_hist[step] = robot.data.joint_vel.detach().cpu().numpy()

    alive = ~died_hist
    track_err = np.linalg.norm(cmd_hist[:, :, :2] - vel_hist[:, :, :2], axis=-1)
    alive_count = int(alive.sum())

    window = round(ENERGY_WINDOW_S / dt)
    front_energy, rear_energy = [], []
    for env_id in range(n):
        for start in range(0, steps - window + 1, window):
            segment = jointvel_hist[start : start + window, env_id, :]
            if not alive[start : start + window, env_id].all():
                continue
            fe = _band_energy(segment[:, front_idx], dt)["energy_frac_above_band"]
            re_ = _band_energy(segment[:, rear_idx], dt)["energy_frac_above_band"]
            front_energy.append(fe)
            rear_energy.append(re_)

    def p99(values):
        values = np.asarray(values, dtype=np.float64)
        return float(np.percentile(values, 99)) if values.size else None

    summary = {
        "label": args_cli.label,
        "checkpoint": checkpoint,
        "payload_patch": patch,
        "base_mass_kg_readback": round(base_mass, 4),
        "total_mass_kg_readback": round(total_mass, 4),
        "num_envs": n,
        "widened_commands": bool(getattr(args_cli, "widen_commands", False)),
        "steps": steps,
        "policy_dt_s": dt,
        "joint_names": joint_names,
        "front_joints": [joint_names[i] for i in front_idx],
        "rear_joints": [joint_names[i] for i in rear_idx],
        "falls": {
            "death_events": int(died_hist.sum()),
            "env_seconds": round(alive_count * dt, 3),
            "death_rate_per_env_s": round(
                float(died_hist.sum()) / max(alive_count * dt, 1e-9), 5
            ),
            "base_z_min_m": round(float(z_hist.min()), 4),
            "base_z_below_fall_threshold": int((z_hist < FALL_Z_M).sum()),
        },
        "tracking": {
            "mean_abs_err_mps": round(float(np.abs(track_err[alive]).mean()), 4),
            "p95_abs_err_mps": round(
                float(np.percentile(np.abs(track_err[alive]), 95)), 4
            ),
            "mean_cmd_mps": round(
                float(np.linalg.norm(cmd_hist[:, :, :2], axis=-1)[alive].mean()), 4
            ),
            "mean_actual_mps": round(
                float(np.linalg.norm(vel_hist[:, :, :2], axis=-1)[alive].mean()), 4
            ),
        },
        "attitude_rate_p99_radps": p99(np.linalg.norm(angvel_hist[alive], axis=-1)),
        "band_energy": {
            "band_hz_low": BAND_HZ,
            "window_s": ENERGY_WINDOW_S,
            "front_mean_frac": round(float(np.mean(front_energy)), 5)
            if front_energy
            else None,
            "rear_mean_frac": round(float(np.mean(rear_energy)), 5)
            if rear_energy
            else None,
            "front_over_rear": (
                round(float(np.mean(front_energy)) / float(np.mean(rear_energy)), 4)
                if front_energy and np.mean(rear_energy) > 0
                else None
            ),
            "windows": len(front_energy),
        },
    }

    out = Path(args_cli.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out.with_suffix(".npz"),
        cmd=cmd_hist,
        vel=vel_hist,
        base_z=z_hist,
        angvel=angvel_hist,
        joint_vel=jointvel_hist,
        died=died_hist,
        joint_names=np.asarray(joint_names, dtype="U32"),
    )
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "label",
                    "falls",
                    "tracking",
                    "band_energy",
                    "attitude_rate_p99_radps",
                )
            },
            indent=2,
        )
    )
    print(f"[mass-test] wrote {out} and {out.with_suffix('.npz')}")

    env.close()
    simulation_app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
