#!/usr/bin/env python3
"""Pre-registered carry test: strict scripted pick expert grasps+lifts the cube, then constant base
velocity for 10 s at the three policy capability speeds (min_nonzero_speed, midpoint, max vx).

64 episodes per speed, v2 legs (frozen ONNX bridge), base free, strict pick expert
(data_source=scripted). The kitchen scene has no Mid360 sensor, so the leg bridge receives JEPLO
no-hit depth (constant 1.0); the 20 Hz kitchen control loop runs the bridge through
LegRateScheduler (50 Hz ticks). ``--source attached_cube`` is the labelled fallback variant where
the cube is attached to the gripper pads and the arm is held stowed/closed by construction.
``--dry-run`` exercises the pure planning/reporting helpers on synthetic input (CPU only); the
simulator path is UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.box_g import boxg_common as common


def _load_by_path(relative: str, name: str):
    path = _REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = _load_by_path("policy/locomotion/eval/replay_eval_core.py", "_replay_eval_core_for_carry")

V21_CONFIG = "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2_1.yaml"
DEFAULT_EPISODES = 64
DEFAULT_CARRY_SECONDS = 10.0
DEFAULT_DT_S = 0.05
DEFAULT_PICK_STEPS = 400
DEFAULT_SEED = 42
DEFAULT_SOURCE = "expert"
SOURCES = ("expert", "attached_cube")


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    speeds = core.carry_speeds_from_capability(args.capability_config)
    cfg = yaml.safe_load(Path(_REPO_ROOT / V21_CONFIG).read_text(encoding="utf-8")) or {}
    return {
        "script": "carry_test",
        "status": "DRY_RUN",
        "carry_source": str(args.source),
        "source_label": "attached_cube" if args.source == "attached_cube" else "scripted_expert",
        "leg_policy": "arm-aware v2 frozen ONNX (FrozenLegBridge)",
        "leg_models": str(args.leg_models),
        "base_free": True,
        "episodes_per_speed": int(args.num_episodes),
        "carry_duration_s": float(args.carry_seconds),
        "control_dt_s": float(args.dt),
        "carry_steps": round(float(args.carry_seconds) / float(args.dt)),
        "capability_config": str(args.capability_config),
        "speeds": speeds,
        "speed_names": list(core.CARRY_SPEED_NAMES),
        "carry_arm_pose_rad": [float(v) for v in cfg["carry"]["arm_joint_pos_rad"]],
        "fall_definition": {"tilt_deg": 45.0, "drop_m": 0.15},
        "object_retained_definition": "cube centre within 5 cm of gripper pads at end of carry",
        "depth_source": "no_hit_constant (kitchen scene has no Mid360)",
        "pre_settle_steps": "10 (strict expert default)",
        "label": "UNTESTED IN SIMULATOR",
    }


def dry_run_synthetic(args: argparse.Namespace) -> dict[str, Any]:
    speeds = core.carry_speeds_from_capability(args.capability_config)
    cube = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    pads = np.array([[0.02, 0.0, 0.0], [0.08, 0.0, 0.0]])
    dist, retained = core.carry_object_retained(cube, pads)
    rows = [
        core.carry_report_row(
            speed_name=name, speed_mps=speeds[name], no_fall=int(args.num_episodes) - 2,
            retained=int(retained.sum()), tilt_max_deg=[2.0, 4.0, 8.0], n=int(args.num_episodes),
            source=str(args.source),
        )
        for name in core.CARRY_SPEED_NAMES
    ]
    return {
        "synthetic_retained": [bool(v) for v in retained],
        "synthetic_distance_m": [float(v) for v in dist],
        "synthetic_rows": rows,
    }


def _install_free_base_robot() -> None:
    """Replace the Arena fixed-base robot cfg builder with a free-base, gravity-enabled cfg."""
    import common.cerberus_worlds.arena_assets.go2_arx5_embodiment as emb
    from common.cerberus_description.go2_arx5_cfg import make_go2_arx5_cfg

    def make_robot_cfg():
        robot = make_go2_arx5_cfg(fix_base=False)
        return robot.replace(
            prim_path=emb.ROBOT_PRIM_PATH,
            init_state=robot.init_state.replace(pos=emb.layout.ROBOT_BASE_POS),
        )

    emb.make_robot_cfg = make_robot_cfg


class _CarryLegDriver:
    """Drive the 12 Go2 legs from the frozen arm-aware v2 ONNX policy (20 Hz outer steps)."""

    def __init__(self, leg_models: str, env: Any, *, seed: int = 0) -> None:
        import torch

        plugin_root = _REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3"
        if str(plugin_root) not in sys.path:
            sys.path.insert(0, str(plugin_root))
        from deploy import jepa_encoder_infer as je
        from deploy.quat import projected_gravity_xyzw

        self.je = je
        self.projected_gravity_xyzw = projected_gravity_xyzw
        self.torch = torch
        bridge = core._leg_bridge()
        self.bridge = bridge
        self.kin = bridge._arm_kinematics()
        self.robot = env.scene["robot"]
        self.num_envs = int(env.num_envs)
        self.leg_ids, leg_names = self.robot.find_joints(list(je.JOINT_ORDER), preserve_order=True)
        if [str(n) for n in leg_names] != list(je.JOINT_ORDER):
            raise RuntimeError(f"leg joint order mismatch: {leg_names}")
        self.arm_ids, arm_names = self.robot.find_joints(list(je.ARM_JOINT_NAMES), preserve_order=True)
        if [str(n) for n in arm_names] != list(je.ARM_JOINT_NAMES):
            raise RuntimeError(f"arm joint order mismatch: {arm_names}")
        default_q = self.robot.data.default_joint_pos[0].detach().cpu().numpy()
        default_leg = {n: float(default_q[i]) for n, i in zip(je.JOINT_ORDER, self.leg_ids)}
        default_arm = {n: 0.0 for n in je.ARM_JOINT_NAMES}
        self.frozen = bridge.FrozenLegBridge(
            str(leg_models), self.num_envs,
            default_joint_pos=default_leg, arm_default_joint_pos=default_arm, seed=int(seed),
        )
        self.scheduler = bridge.LegRateScheduler(float(env.step_dt))
        self.depth = np.stack([self.frozen.depth_image(i) for i in range(self.num_envs)], axis=0)
        self.last_targets = None

    def reset(self, env_ids: list[int] | None = None) -> None:
        self.scheduler.reset()
        self.frozen.reset(env_ids)

    def _apply_targets(self, targets: np.ndarray) -> None:
        torch = self.torch
        target = torch.as_tensor(targets, device=self.robot.device, dtype=torch.float32)
        if hasattr(self.robot, "set_joint_position_target_index"):
            self.robot.set_joint_position_target_index(target=target, joint_ids=self.leg_ids)
        else:
            self.robot.set_joint_position_target(target, joint_ids=list(self.leg_ids))
        self.last_targets = targets

    def act(self, command: np.ndarray, *, arm_goal_q: np.ndarray | None = None) -> np.ndarray:
        torch = self.torch
        robot = self.robot
        data = robot.data
        q_all = data.joint_pos.detach().cpu().numpy().astype(np.float64)
        qd_all = data.joint_vel.detach().cpu().numpy().astype(np.float64)
        ang_vel = data.root_com_ang_vel_b.detach().cpu().numpy().astype(np.float64)
        root_quat = data.root_quat_w.detach().cpu().numpy().astype(np.float64)
        pg_all = self.projected_gravity_xyzw(root_quat)
        arm_measured = q_all[:, self.arm_ids]
        arm_goal = arm_measured if arm_goal_q is None else np.asarray(arm_goal_q, dtype=np.float64)
        cmd = np.asarray(command, dtype=np.float64).reshape(self.num_envs, 3)
        targets = self.last_targets
        updates = self.scheduler.updates_for_step()
        for _ in range(updates):
            out = np.zeros((self.num_envs, 12), dtype=np.float32)
            for i in range(self.num_envs):
                pos_goal, _ = self.kin.forward_kinematics(arm_goal[i])
                pos_cur, _ = self.kin.forward_kinematics(arm_measured[i])
                jac = self.kin.geometric_jacobian(arm_measured[i])
                dcpc = self.bridge.bridge_dcpc(pos_goal, pos_cur, jac)
                obs = self.bridge.leg_observation(
                    base_ang_vel=ang_vel[i],
                    projected_gravity=pg_all[i],
                    command_xyz=cmd[i],
                    leg_pos={n: float(q_all[i, j]) for n, j in zip(self.je.JOINT_ORDER, self.leg_ids)},
                    leg_vel={n: float(qd_all[i, j]) for n, j in zip(self.je.JOINT_ORDER, self.leg_ids)},
                    arm_pos={n: float(q_all[i, j]) for n, j in zip(self.je.ARM_JOINT_NAMES, self.arm_ids)},
                    arm_vel={n: float(qd_all[i, j]) for n, j in zip(self.je.ARM_JOINT_NAMES, self.arm_ids)},
                    dcpc=dcpc,
                    depth=self.depth[i],
                )
                out[i] = self.frozen.act(i, obs)["joint_targets_array"]
            targets = out
        if targets is None:
            targets = np.zeros((self.num_envs, 12), dtype=np.float32)
        self._apply_targets(targets.astype(np.float32))
        return targets


def _make_adapter(env_state: dict[str, Any], num_envs: int, dt: float) -> Any:
    from policy.manipulation.eval import vision_sim

    state = dict(env_state)
    state.setdefault("env_id", "go2_arx5_kitchen_pick_and_place")
    state.setdefault("scene", "lightwheel:1:1")
    state.setdefault("camera_mode", "none")
    state.setdefault("camera_sensors", {})
    state.setdefault("image_resolution", [224, 224])
    state.setdefault("control_rate_hz", 1.0 / float(dt))
    state.setdefault("dt", float(dt))
    state.setdefault("object_height_m", 0.04)
    return vision_sim.IsaacPickPlaceEnvAdapter(state)


def _attach_cube_to_pads(raw_env: Any, pick_name: str, eef_pos: np.ndarray, eef_quat: np.ndarray) -> None:
    import torch

    cube = raw_env.scene[pick_name]
    pose = np.concatenate([np.asarray(eef_pos, dtype=np.float32), np.asarray(eef_quat, dtype=np.float32)], axis=1)
    cube.write_root_pose_to_sim(torch.as_tensor(pose, device=raw_env.device, dtype=torch.float32))
    cube.write_root_velocity_to_sim(torch.zeros((pose.shape[0], 6), device=raw_env.device, dtype=torch.float32))


def _drive_carry(
    args: argparse.Namespace,
    *,
    adapter: Any,
    raw_env: Any,
    leg_driver: _CarryLegDriver,
    pick_name: str,
    speed_mps: float,
    arm_hold: str,
    carry_steps: int,
    dt: float,
) -> dict[str, Any]:

    from policy.manipulation.eval.baselines import ScriptedExpertPolicy

    n = int(args.num_episodes)
    robot = raw_env.scene["robot"]
    action_hold = np.zeros((n, 7), dtype=np.float32)
    action_hold[:, 6] = -1.0  # keep gripper closed during carry

    # Reset all slots.
    obs = adapter.reset_slots(list(range(n)), [int(args.seed) + i for i in range(n)])
    leg_driver.reset()
    leg_driver.act(np.zeros((n, 3), dtype=np.float64))

    pick_failure: str | None = None
    initial_cube_z = obs["cube_pos"][:, 2].copy()
    if args.source == "expert":
        expert = ScriptedExpertPolicy(
            config_path=str(_REPO_ROOT / "configs" / "pick_place_demos.yaml"), control_dt=dt,
            pre_settle_steps=None, strict_place_flow=True,
        )
        expert.reset_slots(list(range(n)), [int(args.seed) + i for i in range(n)])
        lifted = np.zeros(n, dtype=bool)
        for _pick_step in range(int(args.max_pick_steps)):
            act = expert(obs)
            leg_driver.act(np.zeros((n, 3), dtype=np.float64))
            nxt = adapter.step(act)
            cube_z = nxt["cube_pos"][:, 2]
            lifted |= (cube_z > initial_cube_z + 0.05) & (act[:, 6] < 0.0)
            obs = nxt
            failures = []
            for slot in range(n):
                st = expert._slots.get(slot)
                if st is not None and getattr(st["machine"], "failed", False):
                    failures.append(str(st["machine"].failure_reason))
            if failures:
                pick_failure = f"expert_failed: {failures[0]}"
                break
            if bool(lifted.all()):
                break
        if pick_failure is None and not bool(lifted.all()):
            pick_failure = f"expert_lift_timeout: {int((~lifted).sum())}/{n} envs did not lift >5 cm"
        if pick_failure is not None:
            return {"status": "NOT RUN", "carry_source": "expert", "reason": pick_failure}
        arm_pose_now = robot.data.joint_pos[:, leg_driver.arm_ids].detach().cpu().numpy().astype(np.float64)
        arm_hold_q = arm_pose_now
    else:
        # Attached-cube variant: cube follows the gripper pads by construction; arm holds stowed.
        _attach_cube_to_pads(raw_env, pick_name, obs["eef_pos"], obs["eef_quat"])
        arm_hold_q = None

    root_z = robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64)
    root_q = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
    initial_z = root_z.copy()
    tilt = common.tilt_deg_from_quat_xyzw(root_q)
    fallen = common.fall_flags(root_z, tilt, initial_z=initial_z)
    max_tilt = tilt.copy()
    command = np.tile(np.array([speed_mps, 0.0, 0.0]), (n, 1))
    for _ in range(int(carry_steps)):
        leg_driver.act(command, arm_goal_q=arm_hold_q)
        obs = adapter.step(action_hold)
        if args.source == "attached_cube":
            _attach_cube_to_pads(raw_env, pick_name, obs["eef_pos"], obs["eef_quat"])
        root_z = robot.data.root_pos_w[:, 2].detach().cpu().numpy().astype(np.float64)
        root_q = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64)
        tilt = common.tilt_deg_from_quat_xyzw(root_q)
        max_tilt = np.maximum(max_tilt, tilt)
        fallen |= common.fall_flags(root_z, tilt, initial_z=initial_z)

    dist, retained = core.carry_object_retained(obs["cube_pos"], obs["eef_pos"])
    no_fall = int((~fallen).sum())
    return {
        "status": "MEASURED",
        "carry_source": str(args.source),
        "episodes_lifted": int(n),
        "no_fall_count": no_fall,
        "retained_count": int(retained.sum()),
        "tilt_max_deg": [float(v) for v in max_tilt],
        "final_cube_pad_distance_m": [float(v) for v in dist],
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    from policy.manipulation.eval import sim_runner

    speeds = core.carry_speeds_from_capability(args.capability_config)
    names = list(args.speed_names or core.CARRY_SPEED_NAMES)
    for name in names:
        if name not in core.CARRY_SPEED_NAMES:
            raise SystemExit(f"unknown speed name {name!r}; expected {list(core.CARRY_SPEED_NAMES)}")
    carry_steps = round(float(args.carry_seconds) / float(args.dt))
    _install_free_base_robot()
    eval_cfg = {
        "parallel_envs": int(args.num_episodes),
        "eval_task": "go2_arx5_kitchen_pick_and_place",
        "max_episode_steps": int(args.max_pick_steps + carry_steps + 20),
        "dt": float(args.dt),
        "device": str(args.device),
        "seed": int(args.seed),
    }
    state = sim_runner._build_eval_env(eval_cfg)
    raw_env = state["env"]
    adapter = _make_adapter(state, int(args.num_episodes), float(args.dt))
    leg_driver = _CarryLegDriver(str(args.leg_models), raw_env, seed=int(args.seed))
    rows = []
    for name in names:
        t0 = time.monotonic()
        raw = _drive_carry(
            args, adapter=adapter, raw_env=raw_env, leg_driver=leg_driver,
            pick_name=state["pick_name"], speed_mps=float(speeds[name]), arm_hold=name,
            carry_steps=carry_steps, dt=float(args.dt),
        )
        raw["wall_clock_s"] = time.monotonic() - t0
        if raw["status"] != "MEASURED":
            row = {"speed_name": name, "speed_mps": float(speeds[name]), **raw}
        else:
            row = core.carry_report_row(
                speed_name=name, speed_mps=float(speeds[name]),
                no_fall=int(raw["no_fall_count"]), retained=int(raw["retained_count"]),
                tilt_max_deg=raw["tilt_max_deg"], n=int(args.num_episodes), source=str(args.source),
            )
            row["episodes_lifted"] = int(raw["episodes_lifted"])
            row["final_cube_pad_distance_m"] = raw["final_cube_pad_distance_m"]
            row["wall_clock_s"] = raw["wall_clock_s"]
        rows.append(row)
        common.write_json(Path(args.out_dir) / f"carry_{args.source}_{name}.json", row)
    return {"script": "carry_test", "status": "MEASURED", "carry_source": str(args.source),
            "capability_config": str(args.capability_config), "speeds": speeds, "rows": rows}


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    ap.add_argument("--leg_models", required=True, help="frozen arm-aware v2 ONNX dir (policy.onnx + sensor_estimator.onnx)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)
    ap.add_argument("--capability-config", default=core.CAPABILITY_CARRY_CONFIG)
    ap.add_argument("--speed-names", nargs="*", default=None)
    ap.add_argument("--num-episodes", type=int, default=DEFAULT_EPISODES)
    ap.add_argument("--carry-seconds", type=float, default=DEFAULT_CARRY_SECONDS)
    ap.add_argument("--dt", type=float, default=DEFAULT_DT_S)
    ap.add_argument("--max-pick-steps", type=int, default=DEFAULT_PICK_STEPS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    ap = build_parser(add_launcher=not cpu_only)
    args = ap.parse_args(argv)
    plan = build_plan(args)
    if args.dry_run:
        plan["synthetic"] = dry_run_synthetic(args)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if not Path(args.leg_models).exists():
        print(f"[carry_test] --leg_models not found: {args.leg_models}", file=sys.stderr)
        return 2
    if args.num_episodes <= 0 or args.carry_seconds <= 0 or args.dt <= 0:
        print("[carry_test] --num-episodes, --carry-seconds and --dt must be > 0", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args.enable_cameras = False
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    app = launcher.app
    summary = None
    try:
        summary = _run(args)
        common.write_json(out_dir / "carry_summary.json", summary)
        for row in summary["rows"]:
            print(f"[carry_test] {row['speed_name']}: {row}", flush=True)
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    return 0 if summary and summary.get("status") == "MEASURED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
