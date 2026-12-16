#!/usr/bin/env python3
# Copyright (c) 2026 Cerberus (glue; plugin GPL-3.0, see README.md).
"""Thin env smoke test for the JEPLO Lab 3.0 tasks (flat v1 / ArmAware-v2 / ArmAware-v2-JointTargets).

UNTESTED IN SIMULATOR.  Import-safe on the CPU laptop (only stdlib at module level; torch / gymnasium /
isaaclab / policy imports happen inside :func:`_run_after_launch` after ``AppLauncher``).  Runs:

    python policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py \\
        --task Isaac-Go2-Arx5-JeploLab3-ArmAware-v2 --num-envs 4 --steps 50 \\
        --out outputs/s18_status/box_a/step3b_smoke_arm_aware.json --headless

Launches the Kit app headless, registers the plugin tasks, builds the task with ``num_envs``, resets,
logs observation shapes and finite checks, steps with small random leg actions and records per-step wall
time with the warm-up excluded (CUDA-synchronized when on GPU).  Prints the sanity values from
``env/README_box.md`` after reset:
- ``robot.data.joint_stiffness[:, leg_ids].max()`` MUST be 0;
- ``env._delta_masses`` abs-max is non-zero for non-Play tasks (Play has no mass randomization event, so
  the check is recorded as not applicable there);
- 19 JEPLO contact slots + 2 arm-body contact slots exist, and the privileged width matches the layout
  (69 for arm-aware, 50 for flat v1; policy obs 1051 / 845).
Writes a JSON report (also on failure) and exits non-zero if any check fails.

Used by Box A step 3b for the three task ids: ``Isaac-Go2-Arx5-JeploLab3-v1``,
``Isaac-Go2-Arx5-JeploLab3-ArmAware-v2``, ``Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SCHEMA = "cerberus.jeplo_lab3_env_smoke/1"
DEFAULT_TASK = "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2"
DEFAULT_NUM_ENVS = 4
DEFAULT_STEPS = 50
DEFAULT_OUT = "outputs/s18_status/smoke_arm_aware.json"
DEFAULT_SEED = 0
RANDOM_ACTION_SCALE = 0.25
JEPLO_CONTACT_SLOT_COUNT = 19
ARM_CONTACT_SLOT_COUNT = 2


def build_parser() -> argparse.ArgumentParser:
    """CLI flags (AppLauncher's own flags are added in main after its lazy import)."""
    parser = argparse.ArgumentParser(
        description="Smoke-test a JEPLO Lab 3.0 env task (shapes, finite, sanity, step time)."
    )
    parser.add_argument("--task", type=str, default=DEFAULT_TASK, help="Registered gym task id.")
    parser.add_argument("--num-envs", "--num_envs", dest="num_envs", type=int, default=DEFAULT_NUM_ENVS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Timed env steps (warm-up excluded).")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT, help="Output JSON path.")
    return parser


def expected_layout(arm_aware: bool) -> dict[str, int]:
    """Expected (policy, priv) observation widths from the single layout source semantics."""
    if arm_aware:
        return {"policy_obs_dim": 1051, "priv_width": 69}
    return {"policy_obs_dim": 845, "priv_width": 50}


def _obs_shapes_and_finiteness(obs: Any, torch_module: Any) -> tuple[dict[str, list[int]], bool]:
    if not isinstance(obs, dict):
        raise TypeError(f"expected observation dict, got {type(obs).__name__}")
    shapes = {str(k): list(v.shape) for k, v in obs.items()}
    finite = True
    for value in obs.values():
        if not bool(torch_module.isfinite(value).all().item()):
            finite = False
    return shapes, finite


def assemble_report(
    *,
    task: str,
    num_envs: int,
    steps: int,
    warmup_steps: int,
    obs_shapes: dict[str, Any],
    finite: dict[str, Any],
    step_times_s: list[float],
    sanity: dict[str, Any],
    checks: dict[str, bool],
    failures: list[str],
    seed: int = DEFAULT_SEED,
    error: str | None = None,
) -> dict[str, Any]:
    """Build the JSON report (pure, CPU-testable)."""
    times = [float(t) for t in step_times_s]
    mean_s = statistics.mean(times) if times else None
    summary = {
        "warmup_steps": int(warmup_steps),
        "count": len(times),
        "mean": mean_s,
        "median": statistics.median(times) if times else None,
        "min": min(times) if times else None,
        "max": max(times) if times else None,
        "per_step": times,
    }
    if mean_s is not None and mean_s > 0.0:
        summary["env_steps_per_second"] = float(num_envs) / mean_s
        summary["env_step_rate_hz"] = 1.0 / mean_s
    else:
        summary["env_steps_per_second"] = None
        summary["env_step_rate_hz"] = None
    ok = bool(all(checks.values()) and not failures and error is None)
    return {
        "schema": SCHEMA,
        "label": "MEASURED (GPU box smoke script run); CPU-only import/lint checks never execute the simulator",
        "task": str(task),
        "num_envs": int(num_envs),
        "steps": int(steps),
        "seed": int(seed),
        "ok": ok,
        "checks": {str(k): bool(v) for k, v in checks.items()},
        "failures": list(failures),
        "error": error,
        "obs_shapes": obs_shapes,
        "finite": finite,
        "sanity": sanity,
        "step_time_s": summary,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write the JSON report and flush+fsync it so a later app.close() cannot drop it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _reset_obs(result: Any) -> Any:
    """DirectRLEnv.reset returns (obs, extras); tolerate a bare obs too."""
    if isinstance(result, tuple) and len(result) == 2:
        return result[0]
    return result


def _step_parts(result: Any):
    """Lab 3.0 DirectRLEnv.step returns 5 items; tolerate the 4-item form."""
    if not isinstance(result, tuple):
        raise TypeError(f"env.step returned {type(result).__name__}, expected tuple")
    if len(result) == 5:
        obs, reward, terminated, truncated, extras = result
    elif len(result) == 4:
        obs, reward, terminated, truncated = result
        extras = {}
    else:
        raise ValueError(f"env.step returned {len(result)} items, expected 4 or 5")
    return obs, reward, terminated, truncated, extras


def _unwrap_single(value: Any):
    """Single ProxyArray/tensor unwrap (Lab 3.0 ``.torch`` property or plain tensor)."""
    inner = getattr(value, "torch", None)
    if inner is not None and not callable(inner):
        return inner
    return value


def _run_after_launch(args: argparse.Namespace) -> dict[str, Any]:
    """Everything after AppLauncher; imports heavy libraries lazily."""
    import gymnasium as gym
    import torch

    import policy.locomotion  # noqa: F401 - registers platform/arm-aware tasks
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from policy.locomotion.plugins.jeplo_lab3.env import register as jeplo_env_register

    if hasattr(jeplo_env_register, "register_all"):
        jeplo_env_register.register_all()

    task_id = str(args.task)
    num_envs = int(args.num_envs)
    steps = int(args.steps)
    if num_envs <= 0:
        raise ValueError(f"--num-envs must be > 0, got {num_envs}")
    if steps < 0:
        raise ValueError(f"--steps must be >= 0, got {steps}")
    try:
        gym.spec(task_id)
    except Exception as exc:
        raise RuntimeError(
            f"gym task id {task_id!r} is not registered; known ids: {getattr(jeplo_env_register, 'TASK_IDS', ())}"
        ) from exc

    env_cfg = load_env_cfg(task_id)
    if hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = num_envs
    elif hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = num_envs
    else:
        raise ValueError("env cfg exposes neither scene.num_envs nor num_envs")
    env_cfg.seed = DEFAULT_SEED
    if getattr(args, "device", None):
        env_cfg.sim.device = args.device
    arm_aware = bool(getattr(env_cfg, "arm_aware", False))
    is_play_env = bool(getattr(env_cfg, "is_play_env", False))
    expected = expected_layout(arm_aware)

    torch.manual_seed(DEFAULT_SEED)
    env = gym.make(task_id, cfg=env_cfg, render_mode=None)
    raw = env.unwrapped
    failures: list[str] = []
    checks: dict[str, bool] = {}
    sanity: dict[str, Any] = {}
    obs_shapes: dict[str, Any] = {}
    finite_summary: dict[str, Any] = {"reset": False, "all_steps": False}

    try:
        reset_result = env.reset()
        obs = _reset_obs(reset_result)
        shapes, finite_reset = _obs_shapes_and_finiteness(obs, torch)
        obs_shapes["reset"] = shapes
        finite_summary["reset"] = bool(finite_reset)

        expected_policy = int(expected["policy_obs_dim"])
        expected_priv = int(expected["priv_width"])
        policy_width = int(shapes["policy"][1]) if len(shapes.get("policy", [])) == 2 else -1
        depth_shape_ok = shapes.get("depth") == [num_envs, 2, 25, 60]
        checks["policy_obs_shape"] = policy_width == expected_policy
        checks["depth_shape"] = bool(depth_shape_ok)
        checks["obs_finite_after_reset"] = bool(finite_reset)
        if not checks["policy_obs_shape"]:
            failures.append(f"policy width {policy_width} != expected {expected_policy}")
        if not checks["depth_shape"]:
            failures.append(f"depth shape {shapes.get('depth')} != {[num_envs, 2, 25, 60]}")
        if not finite_reset:
            failures.append("non-finite observation after reset")

        # ---- README_box sanity prints after reset -------------------------------------------
        robot = raw._robot
        try:
            joint_stiffness = _unwrap_single(robot.data.joint_stiffness)
            joint_stiffness = torch.as_tensor(joint_stiffness, device=raw.device)
            leg_ids = raw._leg_joint_ids_t
            stiffness_max = float(joint_stiffness[:, leg_ids].max().item())
        except Exception as exc:  # noqa: BLE001 - surface as a check failure, keep JSON
            stiffness_max = None
            failures.append(f"could not read robot.data.joint_stiffness: {type(exc).__name__}: {exc}")
        sanity["joint_stiffness_max_after_reset"] = stiffness_max
        sanity["joint_stiffness_max_is_zero"] = bool(stiffness_max is not None and stiffness_max == 0.0)
        checks["joint_stiffness_max_zero"] = bool(sanity["joint_stiffness_max_is_zero"])
        if not checks["joint_stiffness_max_zero"]:
            failures.append(f"joint stiffness max after reset is not 0: {stiffness_max}")

        try:
            delta_masses = _unwrap_single(raw._delta_masses)
            delta_masses = torch.as_tensor(delta_masses, device=raw.device)
            delta_mass_absmax = float(delta_masses.abs().max().item())
        except Exception as exc:  # noqa: BLE001
            delta_mass_absmax = None
            failures.append(f"could not read env._delta_masses: {type(exc).__name__}: {exc}")
        delta_mass_nonzero = bool(delta_mass_absmax is not None and delta_mass_absmax > 0.0)
        sanity["delta_mass_absmax"] = delta_mass_absmax
        sanity["delta_mass_nonzero"] = delta_mass_nonzero
        sanity["is_play_env"] = is_play_env
        sanity["delta_mass_check_applicable"] = bool(not is_play_env)
        checks["delta_mass_nonzero"] = bool(delta_mass_nonzero or is_play_env)
        if not is_play_env and not delta_mass_nonzero:
            failures.append(f"delta_mass abs-max is zero on a non-Play task: {delta_mass_absmax}")

        contact_map = getattr(raw, "_contact_force_map", None)
        arm_contact_map = getattr(raw, "_arm_contact_force_map", None)
        contact_slots = len(contact_map) if contact_map is not None else -1
        arm_contact_slots = len(arm_contact_map) if arm_contact_map is not None else -1
        sanity["contact_slots"] = int(contact_slots)
        sanity["arm_contact_slots"] = int(arm_contact_slots)
        sanity["contact_slots_valid"] = int(raw._contact_force_valid.numel())
        sanity["arm_contact_slots_valid"] = int(raw._arm_contact_force_valid.numel())
        sensor_body_names = list(getattr(raw._contact_sensor, "body_names", []) or [])
        sanity["contact_sensor_body_names"] = sensor_body_names
        print(f"[smoke_arm_aware] contact_sensor.body_names={sensor_body_names}")
        checks["contact_slots_19"] = bool(contact_slots == JEPLO_CONTACT_SLOT_COUNT)
        checks["arm_contact_slots_2"] = bool(arm_contact_slots == ARM_CONTACT_SLOT_COUNT)
        if contact_slots != JEPLO_CONTACT_SLOT_COUNT:
            failures.append(f"contact map has {contact_slots} slots, expected {JEPLO_CONTACT_SLOT_COUNT}")
        if arm_contact_slots != ARM_CONTACT_SLOT_COUNT:
            failures.append(f"arm contact map has {arm_contact_slots} slots, expected {ARM_CONTACT_SLOT_COUNT}")

        priv_width = int(getattr(raw.cfg, "obs_priv_dim", getattr(raw, "_priv_width", -1)))
        sanity["priv_width"] = priv_width
        sanity["priv_width_expected"] = expected_priv
        sanity["policy_obs_dim"] = policy_width
        sanity["policy_obs_dim_expected"] = expected_policy
        sanity["arm_aware"] = arm_aware
        sanity["arm_interface"] = str(getattr(env_cfg, "arm_interface", "ik"))
        sanity["arm_occlusion_mask"] = bool(getattr(env_cfg, "arm_occlusion_mask", False))
        checks["priv_width"] = bool(priv_width == expected_priv)
        if priv_width != expected_priv:
            failures.append(f"priv width {priv_width} != expected {expected_priv}")
        print(
            "[smoke_arm_aware] sanity: "
            f"joint_stiffness_max={stiffness_max} delta_mass_absmax={delta_mass_absmax} "
            f"contact_slots={contact_slots} arm_contact_slots={arm_contact_slots} "
            f"priv_width={priv_width}/{expected_priv} policy_dim={policy_width}/{expected_policy} "
            f"play={is_play_env} interface={sanity['arm_interface']}"
        )

        # ---- timed steps (warm-up excluded) ------------------------------------------------
        device_has_cuda = "cuda" in str(raw.device) and torch.cuda.is_available()

        def _sync() -> None:
            if device_has_cuda:
                torch.cuda.synchronize()

        action_dim = int(getattr(env_cfg, "action_space", 12))

        def _random_action():
            action = (torch.rand((num_envs, action_dim), device=raw.device) * 2.0 - 1.0) * RANDOM_ACTION_SCALE
            return action

        warmup_steps = 1 if steps > 0 else 0
        if warmup_steps:
            _sync()
            _step_parts(env.step(_random_action()))
            _sync()

        step_times: list[float] = []
        all_finite = True
        shape_ok_all_steps = True
        last_shapes = None
        for _ in range(steps):
            action = _random_action()
            _sync()
            t0 = time.perf_counter()
            result = env.step(action)
            _sync()
            dt = time.perf_counter() - t0
            step_times.append(dt)
            obs_i, reward_i, _term, _trunc, _extras = _step_parts(result)
            shapes_i, finite_i = _obs_shapes_and_finiteness(obs_i, torch)
            last_shapes = shapes_i
            all_finite = bool(all_finite and finite_i)
            if not bool(torch.isfinite(reward_i).all().item()):
                all_finite = False
            policy_w_i = int(shapes_i["policy"][1]) if len(shapes_i.get("policy", [])) == 2 else -1
            if policy_w_i != expected_policy or shapes_i.get("depth") != [num_envs, 2, 25, 60]:
                shape_ok_all_steps = False
        obs_shapes["last_step"] = last_shapes
        finite_summary["all_steps"] = all_finite
        checks["obs_finite_all_steps"] = bool(all_finite)
        checks["obs_shape_all_steps"] = bool(shape_ok_all_steps)
        if not all_finite:
            failures.append("non-finite obs or reward during timed steps")
        if not shape_ok_all_steps:
            failures.append("obs shape mismatch during timed steps")
        report = assemble_report(
            task=task_id,
            num_envs=num_envs,
            steps=steps,
            warmup_steps=warmup_steps,
            obs_shapes=obs_shapes,
            finite=finite_summary,
            step_times_s=step_times,
            sanity=sanity,
            checks=checks,
            failures=failures,
        )
        return report
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001 - best-effort close
            print(f"[smoke_arm_aware] env.close failed: {exc}")


def main(argv: list[str] | None = None, *, exit_fn: Any = None) -> int:
    parser = build_parser()
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)
    if hasattr(args, "headless"):
        args.headless = True
    if hasattr(args, "enable_cameras"):
        args.enable_cameras = False
    out_path = Path(args.out)

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    report: dict[str, Any] | None = None
    rc = 0
    try:
        report = _run_after_launch(args)
        if not report.get("ok", False):
            rc = 1
    except BaseException:  # noqa: BLE001 - always write the JSON report with the traceback
        err = traceback.format_exc()
        print(err, file=sys.stderr)
        report = assemble_report(
            task=str(args.task),
            num_envs=int(args.num_envs),
            steps=int(args.steps),
            warmup_steps=0,
            obs_shapes={},
            finite={"reset": False, "all_steps": False},
            step_times_s=[],
            sanity={},
            checks={},
            failures=["exception during smoke run"],
            error=err,
        )
        rc = 1
    # Write + flush + fsync the result BEFORE close(): SimulationApp.close() exits 0 and eats
    # anything after it (docs/dev_machine.md:138), so output-writing must happen first.
    if report is not None:
        _write_json(out_path, report)
        print(f"[smoke_arm_aware] wrote {out_path} ok={report['ok']}")
    sys.stdout.flush()
    sys.stderr.flush()
    if rc != 0:
        # Repo crash/exit pattern: preserve the non-zero rc even if close() would exit 0.
        (exit_fn or os._exit)(rc)
        return rc
    try:
        simulation_app.close()
    except BaseException as exc:  # noqa: BLE001 - clean run already wrote its JSON; close is last
        print(f"[smoke_arm_aware] app close raised: {type(exc).__name__}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
