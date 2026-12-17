#!/usr/bin/env python3
"""Box A step 4: load the untrained v2 JEPLO export as a frozen leg policy in the Sim 6.2 skill env.

**UNTESTED IN SIMULATOR** (the simulator path below is not run on the CPU laptop; CPU tests only
check the parser/pure helpers and that heavy imports stay lazy). The S16 PPO path died silently at
its first step on a box, so this script logs every stage, runs under a SIGALRM watchdog, and always
writes a JSON with ``last_stage_reached`` even on failure or timeout.

Skill environment: ``Cerberus-Go2Arx5-ArticulatedOpen-v0`` from
``policy/manipulation/skills/articulated_open/env_cfg.py`` (floating base; arm joint-target action +
base velocity command; the leg bridge is intentionally not in that package). The untrained v2 ONNX
pair is produced by the other track's ``policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py``
(``policy.onnx`` + ``sensor_estimator.onnx``, 620-D history contract). The leg policy consumes the
base velocity command and drives the 12 leg joints by joint name; the script holds the arm by
commanding its current joint positions and steps the env for >= 100 steps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
# Deploy modules live under plugins/jeplo_lab3/deploy (no generic top-level ``deploy`` package);
# inserting the plugin root matches the deploy tests and makes ``from deploy import ...`` work.
_PLUGIN_ROOT = _REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3"
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))
DEFAULT_TASK_ID = "Cerberus-Go2Arx5-ArticulatedOpen-v0"
MIN_STEPS = 100
SENSOR_OFFSET_POS = (0.275, 0.0, 0.148)
SENSOR_OFFSET_QUAT_XYZW_X180 = (1.0, 0.0, 0.0, 0.0)


class WatchdogTimeout(TimeoutError):
    """Raised by the SIGALRM watchdog."""


def _alarm_handler(signum, frame):
    raise WatchdogTimeout("frozen skill-env smoke exceeded its watchdog timeout")


@contextmanager
def watchdog(timeout_s: float):
    """Install a wall-clock SIGALRM watchdog (main thread, Linux)."""
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.setitimer(signal.ITIMER_REAL, 0.0)
    try:
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
        if old_timer[0] > 0.0:
            signal.setitimer(signal.ITIMER_REAL, old_timer[0], old_timer[1])


def _quat_rotate_xyzw(q, v):
    """Rotate vector v by XYZW quaternion q (pure numpy; Lab 3.0 convention)."""
    import numpy as np

    q = np.asarray(q, dtype=np.float64).reshape(4)
    v = np.asarray(v, dtype=np.float64).reshape(3)
    xyz = q[:3]
    w = q[3]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def _quat_mul_xyzw(a, b):
    import numpy as np

    ax, ay, az, aw = (float(v) for v in np.asarray(a, dtype=np.float64).reshape(4))
    bx, by, bz, bw = (float(v) for v in np.asarray(b, dtype=np.float64).reshape(4))
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--models",
        default=os.environ.get("JEPLO_V2_MODELS"),
        help="directory holding the untrained v2 policy.onnx + sensor_estimator.onnx "
        "(from policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py; or set JEPLO_V2_MODELS)",
    )
    p.add_argument("--task", default=DEFAULT_TASK_ID, help="hierarchical skill env task id")
    p.add_argument("--steps", type=int, default=MIN_STEPS, help=f"policy steps (>= {MIN_STEPS})")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout-s", type=float, default=600.0, help="watchdog timeout for the whole run")
    p.add_argument("--out", required=True, help="JSON result path (always written, even on timeout)")
    return p


class StageLog:
    """Track the last reached stage and timestamps for the JSON result."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.last_stage = "init"
        self.stages: list[dict[str, Any]] = []

    def enter(self, stage: str, detail: str = "") -> None:
        self.last_stage = stage
        entry = {
            "stage": stage,
            "elapsed_s": round(time.monotonic() - self.started, 3),
            "detail": detail,
        }
        self.stages.append(entry)
        print(f"[frozen-skill] stage={stage} elapsed={entry['elapsed_s']:.3f}s {detail}", flush=True)

    def payload(
        self,
        *,
        status: str,
        ok: bool,
        steps_completed: int,
        steps_requested: int,
        error: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out = {
            "schema": "cerberus.box_a.frozen_policy_in_skill_env/1",
            "label": "UNTESTED IN SIMULATOR before a pod run; this JSON is written by the simulator wrapper",
            "status": status,
            "ok": bool(ok),
            "last_stage_reached": self.last_stage,
            "stages": list(self.stages),
            "elapsed_s": round(time.monotonic() - self.started, 3),
            "steps_requested": int(steps_requested),
            "steps_completed": int(steps_completed),
            "error": error,
        }
        if extra:
            out.update(extra)
        return out


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write the JSON and flush+fsync it so a later app.close() cannot drop it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _np(tensor) -> Any:
    import numpy as np

    if hasattr(tensor, "detach"):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _make_lidar_cfg(update_period: float):
    from isaaclab.sensors import RayCasterCfg

    from common.cerberus_description.go2_arx5_spec import GO2_ARX5_BASE_PRIM_REL_PATH
    from policy.locomotion.plugins.jeplo_lab3.env.sensor.lidar_pattern import (
        RaySphericalSlicePatternCfg,
    )
    from policy.locomotion.plugins.jeplo_lab3.env.sensor.mid360_raycaster import (
        Mid360RayCaster,
    )

    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + GO2_ARX5_BASE_PRIM_REL_PATH,
        offset=RayCasterCfg.OffsetCfg(pos=SENSOR_OFFSET_POS, rot=SENSOR_OFFSET_QUAT_XYZW_X180),
        ray_alignment="base",
        pattern_cfg=RaySphericalSlicePatternCfg(),
        max_distance=2.0,
        mesh_prim_paths=["/World/GroundPlane"],
        update_period=float(update_period),
        debug_vis=False,
        class_type=Mid360RayCaster,
    )


def _run(
    args, stages: StageLog, app_holder: dict[str, Any] | None = None
) -> tuple[str, bool, int, dict[str, Any]]:
    """Simulator path (all heavy imports are lazy inside this function).

    ``simulation_app`` is stored in ``app_holder["app"]`` and closed by :func:`main` AFTER the
    result JSON is written+fsynced (SimulationApp.close() exits 0 and would otherwise turn a
    clean run into ``status: failed``).
    """
    steps_completed = 0
    extra: dict[str, Any] = {
        "task": args.task,
        "models": str(args.models),
        "timeout_s": float(args.timeout_s),
        "seed": int(args.seed),
        "dcpc_channels_note": (
            "zero-goal by construction (goal == current EE): the 3 displacement channels are always 0; "
            "do not read action quality from them"
        ),
    }
    simulation_app = None
    env = None
    try:
        stages.enter("imports", "torch/isaaclab/gymnasium/deploy")
        import gymnasium as gym
        import torch
        from deploy import jepa_encoder_infer as je
        from deploy import lidar_to_depth_image as l2d
        from deploy.quat import projected_gravity_xyzw
        from isaaclab.app import AppLauncher

        from common.cerberus_compat.cfg_registry import load_env_cfg
        from common.cerberus_compat.isaac_data import as_tensor

        if not args.models:
            raise SystemExit("--models (or JEPLO_V2_MODELS) is required")
        if args.steps < MIN_STEPS:
            raise SystemExit(f"--steps must be >= {MIN_STEPS}")
        if args.timeout_s <= 0:
            raise SystemExit("--timeout-s must be positive")

        stages.enter("launch_app", "AppLauncher")
        app_launcher = AppLauncher(args)
        simulation_app = app_launcher.app
        if app_holder is not None:
            app_holder["app"] = simulation_app

        stages.enter("register_and_cfg", args.task)
        # policy.locomotion.__init__ imports isaaclab_tasks.utils, so every policy.* import must
        # happen AFTER AppLauncher (Kit started).
        from policy.locomotion.tasks.arm_aware_v2 import arm_kinematics as kin
        from policy.locomotion.tasks.arm_aware_v2.dcpc import dcpc_message
        from policy.manipulation.skills.articulated_open import (
            register as skill_register,
        )

        skill_register.register_all()
        env_cfg = load_env_cfg(args.task)
        env_cfg.scene.num_envs = 1
        env_cfg.seed = int(args.seed)
        if getattr(args, "device", None) and hasattr(getattr(env_cfg, "sim", None), "device"):
            env_cfg.sim.device = args.device

        stages.enter("augment_env_cfg", "mid360 lidar on skill scene")
        dt = float(getattr(env_cfg.sim, "dt", 0.01))
        decimation = int(getattr(env_cfg, "decimation", 1) or 1)
        lidar_cfg = _make_lidar_cfg(dt * decimation)
        # SF-8(a): the skill cfg's ArticulatedOpenSceneCfg is owned by the manipulation track; a declared
        # `mid360` scene field is requested there (status file REQUESTS). Meanwhile this setattr + __dict__
        # fallback is what Lab 3.0 InteractiveScene reads via vars(cfg) (interactive_scene.py:153,184).
        try:
            env_cfg.scene.mid360 = lidar_cfg
        except Exception:  # noqa: BLE001 - configclass instances without dynamic attrs
            env_cfg.scene.__dict__["mid360"] = lidar_cfg
        extra["env"] = {
            "sim_dt": dt,
            "decimation": decimation,
            "control_dt": dt * decimation,
            "action_space": str(getattr(getattr(env_cfg, "actions", None), "__class__", None)),
        }

        stages.enter("load_models", str(args.models))
        encoder, actor = je.open_onnx_sessions(args.models, arm_aware=True)

        stages.enter("make_env", args.task)
        env = gym.make(args.task, cfg=env_cfg)
        raw = env.unwrapped
        robot = raw.scene["robot"]
        sensor = raw.scene["mid360"]
        data = robot.data
        runtime_leg_ids, runtime_leg_names = robot.find_joints(list(je.JOINT_ORDER), preserve_order=True)
        if list(runtime_leg_names) != list(je.JOINT_ORDER):
            raise RuntimeError(f"leg joint order mismatch: {runtime_leg_names}")
        arm_ids, arm_names = robot.find_joints(list(je.ARM_JOINT_NAMES), preserve_order=True)
        if list(arm_names) != list(je.ARM_JOINT_NAMES):
            raise RuntimeError(f"arm joint order mismatch: {arm_names}")
        runtime_leg_ids = [int(i) for i in runtime_leg_ids]
        arm_ids = [int(i) for i in arm_ids]
        default_joint_pos = _np(as_tensor(data.default_joint_pos))[0]
        default_leg = {name: float(default_joint_pos[idx]) for name, idx in zip(je.JOINT_ORDER, runtime_leg_ids)}
        default_arm = {name: float(default_joint_pos[idx]) for name, idx in zip(je.ARM_JOINT_NAMES, arm_ids)}
        runner = je.LegPolicyRunner(
            encoder,
            actor,
            default_joint_pos=default_leg,
            arm_aware=True,
            arm_default_joint_pos=default_arm,
            arm_pos_scale=1.0,
            arm_vel_scale=1.0,
            dcpc_scale=1.0,
        )
        depth_accumulator = l2d.SphericalDepthAccumulator(seed=int(args.seed))
        depth_latest = depth_accumulator.depth_image.astype("float32")
        cmd_term = raw.command_manager.get_term("base_velocity") if hasattr(raw, "command_manager") else None
        total_action_dim = int(env.action_space.shape[-1]) if hasattr(env, "action_space") else 0

        stages.enter("reset", f"action_dim={total_action_dim}")
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            reset_result = reset_result[0]
        del reset_result
        leg_ids_t = torch.tensor(runtime_leg_ids, device=raw.device, dtype=torch.long)
        arm_ids_t = torch.tensor(arm_ids, device=raw.device, dtype=torch.long)

        stages.enter("run_steps", f"requested={args.steps}")
        for step in range(int(args.steps)):
            root_quat = _np(as_tensor(data.root_quat_w))[0].astype("float64")
            root_pos = _np(as_tensor(data.root_pos_w))[0].astype("float64")
            sensor_pos = root_pos + _quat_rotate_xyzw(root_quat, SENSOR_OFFSET_POS)
            sensor_quat = _quat_mul_xyzw(root_quat, SENSOR_OFFSET_QUAT_XYZW_X180)
            hits = _np(as_tensor(sensor.data.ray_hits_w))[0]
            published = depth_accumulator.update_hits(hits, sensor_pos, sensor_quat, step)
            if published is not None:
                depth_latest = published.astype("float32")

            ang_src = getattr(data, "root_com_ang_vel_b", None)
            if ang_src is None:
                ang_src = data.root_ang_vel_b
            base_ang_vel = _np(as_tensor(ang_src))[0].astype("float32")
            projected_gravity = projected_gravity_xyzw(root_quat).astype("float32")
            if cmd_term is not None:
                cmd_vals = _np(cmd_term.vel_command_b)[0].astype("float32")
            else:
                cmd_vals = torch.zeros(3, device=raw.device).cpu().numpy().astype("float32")

            q_all = _np(as_tensor(data.joint_pos))[0]
            qd_all = _np(as_tensor(data.joint_vel))[0]
            leg_pos = {name: float(q_all[idx]) for name, idx in zip(je.JOINT_ORDER, runtime_leg_ids)}
            leg_vel = {name: float(qd_all[idx]) for name, idx in zip(je.JOINT_ORDER, runtime_leg_ids)}
            arm_pos = {name: float(q_all[idx]) for name, idx in zip(je.ARM_JOINT_NAMES, arm_ids)}
            arm_vel = {name: float(qd_all[idx]) for name, idx in zip(je.ARM_JOINT_NAMES, arm_ids)}
            q_arm = [arm_pos[name] for name in je.ARM_JOINT_NAMES]
            pos_cur, _ = kin.forward_kinematics(q_arm)
            jac = kin.geometric_jacobian(q_arm)
            # SF-8(b): goal == current EE -> zero-goal by construction; the 3 displacement channels are
            # always 0 (manipulability still comes from FK/Jacobian). Smoke-only; do not judge actions from it.
            dcpc = dcpc_message(pos_cur, pos_cur, jac)
            observation = {
                "base_ang_vel": base_ang_vel,
                "projected_gravity": projected_gravity,
                "command": {"vx": float(cmd_vals[0]), "vy": float(cmd_vals[1]), "wz": float(cmd_vals[2])},
                "joint_pos": leg_pos,
                "joint_vel": leg_vel,
                "arm_joint_pos": arm_pos,
                "arm_joint_vel": arm_vel,
                "dcpc": dcpc,
                "depth": depth_latest,
            }
            result = runner.act(observation)
            targets = torch.as_tensor(
                result["joint_targets_array"], device=raw.device, dtype=torch.float32
            ).reshape(1, 12)
            if hasattr(robot, "set_joint_position_target_index"):
                robot.set_joint_position_target_index(target=targets, joint_ids=leg_ids_t)
            else:
                robot.set_joint_position_target(targets, joint_ids=runtime_leg_ids)
            actions = torch.zeros((1, total_action_dim), device=raw.device, dtype=torch.float32)
            # Hold the arm near its measured pose; gripper command 0 (the skill arm action term is absolute).
            if total_action_dim >= 6:
                actions[0, :6] = torch.as_tensor(q_arm, device=raw.device, dtype=torch.float32)
            env.step(actions)
            steps_completed = step + 1
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == int(args.steps):
                print(
                    f"[frozen-skill] step {steps_completed}/{args.steps} "
                    f"action0={float(result['actions'][0]):.4f} depth_sha={hash(depth_latest.tobytes())}",
                    flush=True,
                )
        extra["last_action"] = [float(v) for v in result["actions"]]
        extra["estimator_calls"] = runner.estimator_calls
        extra["actor_calls"] = runner.actor_calls
        return "ok", True, steps_completed, extra
    except WatchdogTimeout as exc:
        return "timeout", False, steps_completed, {**extra, "error_detail": str(exc)}
    except BaseException as exc:  # noqa: BLE001 - always write the JSON
        traceback.print_exc()
        return "failed", False, steps_completed, {**extra, "error_detail": f"{type(exc).__name__}: {exc}"}
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
        # simulation_app is closed last by main(), after the result JSON is written.


def main(argv: list[str] | None = None, *, exit_fn: Any = None) -> int:
    parser = build_parser()
    from common.cerberus_compat.launcher import add_launcher_args

    add_launcher_args(parser)
    args = parser.parse_args(argv)
    if args.steps < MIN_STEPS:
        parser.error(f"--steps must be >= {MIN_STEPS}")
    if not args.models:
        parser.error("--models (or JEPLO_V2_MODELS) is required")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--timeout-s must be finite and > 0")
    stages = StageLog()
    app_holder: dict[str, Any] = {"app": None}
    try:
        with watchdog(float(args.timeout_s)):
            status, ok, completed, extra = _run(args, stages, app_holder)
    except WatchdogTimeout as exc:
        status, ok, completed, extra = "timeout", False, 0, {"error_detail": str(exc)}
    except BaseException as exc:  # noqa: BLE001
        traceback.print_exc()
        status, ok, completed, extra = "failed", False, 0, {
            "error_detail": f"{type(exc).__name__}: {exc}"
        }
    error = extra.get("error_detail") if not ok else None
    payload = stages.payload(
        status=status,
        ok=ok,
        steps_completed=completed,
        steps_requested=int(args.steps),
        error=error,
        extra=extra,
    )
    # Write + flush + fsync BEFORE simulation_app.close() (close exits 0 per docs/dev_machine.md:138).
    _write_json(Path(args.out), payload)
    print(
        f"[frozen-skill] wrote {args.out} status={status} last_stage={payload['last_stage_reached']} "
        f"steps={completed}/{args.steps}",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    rc = 0 if ok else (124 if status == "timeout" else 1)
    if rc != 0:
        # Repo crash/exit pattern: preserve the non-zero rc even if close() would exit 0.
        (exit_fn or os._exit)(rc)
        return rc
    app = app_holder.get("app")
    if app is not None:
        try:
            app.close()
        except BaseException as exc:  # noqa: BLE001 - clean run already wrote its JSON; close is last
            print(f"[frozen-skill] app close raised: {type(exc).__name__}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
