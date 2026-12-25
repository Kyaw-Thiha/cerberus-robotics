#!/usr/bin/env python3
"""Arm sag check for the pinned Go2 + ARX5 base: gravity compensation switch off vs on.

Simulator path steps fixed-base robots at two base tilts (level, 25 deg pitch) by spawn
orientation, 64 arm poses (normal, low, floor pick), 0 and 0.3 kg hand payload, switch off
and on. `--dry-run` runs the same metrics with a static CPU fake that uses the real Isaac Lab
3.0 signatures. Simulator path is UNTESTED IN SIMULATOR (no Isaac Sim on the laptop).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import shlex
import sys
import time
import traceback
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _expose_cpu_packages() -> None:
    """Keep CPU dry runs importable without executing policy/locomotion/__init__.py (Isaac registration)."""
    if importlib.util.find_spec("isaaclab_tasks") is not None:
        return
    for name, rel in (
        ("policy", "policy"),
        ("policy.locomotion", "policy/locomotion"),
        ("policy.locomotion.tasks", "policy/locomotion/tasks"),
        ("policy.locomotion.plugins", "policy/locomotion/plugins"),
    ):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(_REPO_ROOT / rel)]
            sys.modules[name] = module


_expose_cpu_packages()

from common.cerberus_description import go2_arx5_spec as spec  # noqa: E402
from policy.locomotion.tasks.whole_body_v1 import gravity  # noqa: E402

ARM_JOINTS = tuple(spec.ARX5_ARM_JOINTS)
FINGER_JOINTS = tuple(spec.GRIPPER_JOINT_NAMES)
DEFAULT_POOL = "outputs/whole_body_v3/target_pool.npz"
DEFAULT_NORMAL = "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
POSE_COUNTS = {"normal": 22, "low": 21, "floor_pick": 21}
BASE_TILTS_DEG = (0.0, 25.0)
PAYLOADS_KG = (0.0, 0.3)
SWITCHES = ("off", "on")
PHYSICS_DT = 0.005
SETTLE_S = 1.5
SAMPLE_S = 1.0
GOAL_HAND_CM = 1.0
GOAL_TORQUE_SHARE = 0.8
GOAL_QD_RMS_RAD_S = 0.05  # no shaking: joint speed RMS over the last second

KP = torch.tensor([spec.ARX5_ACTUATOR_GAINS[j].stiffness for j in ARM_JOINTS], dtype=torch.float64)
LIMIT = torch.tensor([spec.ARX5_ACTUATOR_GAINS[j].effort_limit for j in ARM_JOINTS], dtype=torch.float64)


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return torch.tensor(
        [[sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
          cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]],
        dtype=torch.float64,
    )


def _hold_torque(q: torch.Tensor, quat_xyzw: torch.Tensor, payload_kg: float = 0.0) -> torch.Tensor:
    """Holding torque for the arm links and a point payload at eef_link (matches static_hold)."""
    fingers = torch.zeros((q.shape[0], len(FINGER_JOINTS)), dtype=q.dtype, device=q.device)
    return gravity.arm_point_load_torques(
        q.to(torch.float64), fingers, quat_xyzw.to(torch.float64), float(payload_kg)
    )


def _hand_offset_cm(q_target: torch.Tensor, q_real: torch.Tensor) -> torch.Tensor:
    pt = gravity.arm_hand_position(q_target.to(torch.float64))
    pr = gravity.arm_hand_position(q_real.to(torch.float64))
    return torch.linalg.norm(pt - pr, dim=-1) * 100.0


def load_poses(normal_path: str | Path, pool_path: str | Path) -> tuple[torch.Tensor, list[str]]:
    """64 arm-joint targets: normal (reachable set), low and floor pick (v3 pool), deterministic rows."""
    normal = np.load(normal_path)["poses"]
    pool = np.load(pool_path)
    low = pool["low_arm"]
    floor = pool["floor_arm"]
    rows = []
    names = []
    for family, arr, count in (
        ("normal", normal, POSE_COUNTS["normal"]),
        ("low", low, POSE_COUNTS["low"]),
        ("floor_pick", floor, POSE_COUNTS["floor_pick"]),
    ):
        idx = np.linspace(0, arr.shape[0] - 1, count, dtype=np.int64)
        rows.append(np.asarray(arr[idx], dtype=np.float64))
        names.extend([family] * count)
    q = torch.tensor(np.concatenate(rows, axis=0), dtype=torch.float64)
    if q.shape != (sum(POSE_COUNTS.values()), len(ARM_JOINTS)):
        raise ValueError(f"pose matrix shape {tuple(q.shape)}")
    return q, names


@contextlib.contextmanager
def _config_switch(mode: str):
    previous = spec.ARM_GRAVITY_COMPENSATION
    spec.ARM_GRAVITY_COMPENSATION = replace(previous, arm_gravity_compensation=mode)
    try:
        yield
    finally:
        spec.ARM_GRAVITY_COMPENSATION = previous


def _set_position_target(robot, target: torch.Tensor, joint_ids: torch.Tensor) -> None:
    target_command = getattr(getattr(robot, "actuators", None), "target_command", None)
    if target_command is not None and hasattr(target_command, "set_position_index"):
        target_command.set_position_index(value=target, joint_ids=joint_ids)
    elif hasattr(robot, "set_joint_position_target_index"):
        robot.set_joint_position_target_index(target=target, joint_ids=joint_ids)
    else:
        robot.set_joint_position_target(target, joint_ids=joint_ids)


def _applied_effort(robot) -> torch.Tensor:
    actuators = getattr(robot, "actuators", None)
    if actuators is not None and hasattr(actuators, "applied_effort"):
        value = actuators.applied_effort
    else:
        value = robot.data.applied_torque
    return value.torch if hasattr(value, "torch") else value


def _as_tensor(value):
    proxy = getattr(value, "torch", None)
    return proxy if proxy is not None and not callable(proxy) else value


def _record_case(hist_pos: torch.Tensor, hist_vel: torch.Tensor, hist_effort: torch.Tensor,
                 q_target: torch.Tensor, names: list[str]) -> dict[str, Any]:
    """Metrics over the sample window. Shapes: (steps, envs, 6)."""
    gap_deg = torch.rad2deg(q_target.unsqueeze(0) - hist_pos)
    per_joint = []
    for i, joint in enumerate(ARM_JOINTS):
        g = gap_deg[..., i].reshape(-1)
        speed = torch.sqrt((hist_vel[..., i] ** 2).mean(dim=0))
        per_joint.append(
            {
                "joint": joint,
                "gap_median_deg": float(g.median()),
                "gap_p95_abs_deg": float(g.abs().quantile(0.95)),
                "speed_rms_rad_s_max": float(speed.max()),
            }
        )
    hand = _hand_offset_cm(
        q_target.repeat(hist_pos.shape[0], 1), hist_pos.reshape(-1, len(ARM_JOINTS))
    ).reshape(hist_pos.shape[:2])
    share = hist_effort.abs() / LIMIT.unsqueeze(0).unsqueeze(0)
    pose_speed = torch.sqrt((hist_vel ** 2).mean(dim=-1))
    pose_speed_rms = torch.sqrt((pose_speed ** 2).mean(dim=0))
    family_hand = {}
    for family in POSE_COUNTS:
        if family not in names:
            continue
        mask = torch.tensor([n == family for n in names], dtype=torch.bool)
        vals = hand[:, mask]
        family_hand[family] = {
            "hand_cm_median": float(vals.median()),
            "hand_cm_p95": float(vals.quantile(0.95)),
            "hand_cm_max": float(vals.max()),
        }
    return {
        "per_joint": per_joint,
        "hand_offset_cm": {
            "median": float(hand.median()),
            "p95": float(hand.quantile(0.95)),
            "max": float(hand.max()),
            "by_family": family_hand,
        },
        "torque_share": {
            "max": float(share.max()),
            "p95": float(share.quantile(0.95)),
            "max_over_0p8_poses": int((share.max(dim=-1).values.max(dim=0).values > GOAL_TORQUE_SHARE).sum()),
        },
        "shaking": {
            "joint_speed_rms_rad_s_max": float(pose_speed_rms.max()),
            "joint_speed_rms_rad_s_median": float(pose_speed_rms.median()),
            "threshold_rad_s": GOAL_QD_RMS_RAD_S,
        },
    }


def evaluate_goal(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Goal: <=1 cm hand without load on low targets, no shaking, torque <80% (all switch-on cases)."""
    on = {k: v for k, v in results.items() if k.endswith("_on")}
    low_no_load = {
        k: v["hand_offset_cm"]["by_family"]["low"]["hand_cm_max"]
        for k, v in on.items()
        if "_0kg_" in k
    }
    hand_ok = bool(low_no_load) and max(low_no_load.values()) <= GOAL_HAND_CM
    torque_max = max(v["torque_share"]["max"] for v in on.values())
    torque_ok = torque_max <= GOAL_TORQUE_SHARE
    shaking_max = max(v["shaking"]["joint_speed_rms_rad_s_max"] for v in on.values())
    shaking_ok = shaking_max <= GOAL_QD_RMS_RAD_S
    return {
        "hand_error_max_cm_no_load_low": max(low_no_load.values()) if low_no_load else None,
        "hand_error_limit_cm": GOAL_HAND_CM,
        "hand_ok": hand_ok,
        "torque_share_max": torque_max,
        "torque_share_limit": GOAL_TORQUE_SHARE,
        "torque_ok": torque_ok,
        "shaking_qd_rms_max_rad_s": shaking_max,
        "shaking_limit_rad_s": GOAL_QD_RMS_RAD_S,
        "shaking_ok": shaking_ok,
        "pass": bool(hand_ok and torque_ok and shaking_ok),
    }


def _run_case(engine, pose_q: torch.Tensor, names: list[str], tilt_deg: float, payload_kg: float,
              switch: str, settle_steps: int, sample_steps: int) -> dict[str, Any]:
    with _config_switch(switch):
        before = len(getattr(engine, "effort_writes", []))
        engine.select(tilt_deg)
        engine.zero_effort_targets()
        if switch == "off":
            start_max = float(engine.effort_target().abs().max())
            if start_max != 0.0:
                raise AssertionError(f"off case started with nonzero effort target: {start_max}")
        engine.reset_state(pose_q, tilt_deg, payload_kg, switch_on=(switch == "on"))
        for _ in range(settle_steps):
            engine.step(pose_q, switch_on=(switch == "on"))
        pos_hist, vel_hist, effort_hist = [], [], []
        for _ in range(sample_steps):
            engine.step(pose_q, switch_on=(switch == "on"))
            # Metrics run on the CPU in the pose table's precision; the simulator tensors live on the GPU.
            pos_hist.append(engine.arm_joint_pos().detach().cpu().double())
            vel_hist.append(engine.arm_joint_vel().detach().cpu().double())
            effort_hist.append(engine.arm_effort().detach().cpu().double())
        writes = len(getattr(engine, "effort_writes", [])) - before
        target_max = float(engine.effort_target().abs().max())
        if switch == "off" and target_max != 0.0:
            raise AssertionError(f"off case left a stale effort target: {target_max}")
    metrics = _record_case(
        torch.stack(pos_hist), torch.stack(vel_hist), torch.stack(effort_hist), pose_q, names
    )
    if hasattr(engine, "effort_writes"):
        metrics["effort_writes_this_case"] = int(writes)
    metrics["effort_target_max_abs"] = target_max
    return metrics


class DryRunEngine:
    """Static CPU fake with the real Isaac Lab 3.0 target/effort writer signatures.

    Never clears the effort target itself: the script must do it per case, so a missing zero
    write leaves stale feed-forward and trips the off-case assertion.
    """

    def __init__(self, num_envs: int, arm_joint_ids: list[int]):
        n = int(num_envs)
        self.num_envs = n
        self.arm_ids = list(arm_joint_ids)
        self.arm_ids_t = torch.tensor(self.arm_ids, dtype=torch.long)
        self.joint_names = [*ARM_JOINTS, *FINGER_JOINTS]
        self.body_names = ["base", "eef_link"]
        self.data = _DryData(n)
        self.actuators = _DryActuators(n, self.joint_names, self.arm_ids)
        self.selected_tilt: float | None = None
        self.effort_writes: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.position_writes: list[torch.Tensor] = []
        self.actuators.applied_effort.torch = self.data.applied_torque

    def select(self, tilt_deg: float) -> None:
        """Pick the robot for this case; effort calls before this fail, as in the simulator."""
        self.selected_tilt = float(tilt_deg)

    def zero_effort_targets(self) -> None:
        assert self.selected_tilt is not None, "select() a robot first"
        gravity.clear_arm_gravity_compensation(self, self.arm_ids_t)

    def effort_target(self) -> torch.Tensor:
        return self.actuators.target_command.effort[:, self.arm_ids_t].clone()

    def reset_state(self, pose_q, tilt_deg, payload_kg, *, switch_on: bool) -> None:
        del switch_on
        n = self.num_envs
        self.data.root_quat_w = _quat_from_rpy(0.0, math.radians(tilt_deg), 0.0).expand(n, -1).clone()
        self.data.joint_pos.zero_()
        self.data.joint_pos[:, self.arm_ids] = pose_q.to(torch.float32)
        self.data.joint_vel.zero_()
        self.data.applied_torque.zero_()
        base_mass = torch.ones(n, 2, dtype=torch.float32)
        base_mass[:, 1] = 0.001 + float(payload_kg)
        self.data.body_mass = base_mass
        self._payload = float(payload_kg)
        self._q_eq = None

    def step(self, pose_q, *, switch_on: bool) -> None:
        q_target = pose_q.to(torch.float32)
        _set_position_target(self, q_target, self.arm_ids_t)
        self.position_writes.append(q_target.clone())
        gravity.apply_arm_gravity_compensation(self, self.arm_ids_t)
        ff = self.actuators.target_command.effort.clone().to(torch.float64)
        if bool(ff.abs().sum()) or switch_on:
            self.effort_writes.append((ff.clone(), self.arm_ids_t.clone()))
        quat = self.data.root_quat_w.double()
        q_eq = self._q_eq if self._q_eq is not None else pose_q
        for _ in range(4):
            hold = _hold_torque(q_eq, quat, self._payload)
            q_eq = pose_q + (ff - hold) / KP
        self._q_eq = q_eq
        self.data.joint_pos[:, self.arm_ids] = q_eq.to(torch.float32)
        torque = (KP * (pose_q - q_eq) + ff).clamp(min=-LIMIT, max=LIMIT)
        self.data.applied_torque[:, self.arm_ids] = torque.to(torch.float32)

    def arm_joint_pos(self):
        return _as_tensor(self.data.joint_pos)[:, self.arm_ids_t]

    def arm_joint_vel(self):
        return _as_tensor(self.data.joint_vel)[:, self.arm_ids_t]

    def arm_effort(self):
        return _applied_effort(self)[:, self.arm_ids_t]


class _DryData:
    def __init__(self, n: int):
        self.joint_pos = torch.zeros(n, len(ARM_JOINTS) + len(FINGER_JOINTS), dtype=torch.float32)
        self.joint_vel = torch.zeros_like(self.joint_pos)
        self.applied_torque = torch.zeros_like(self.joint_pos)
        self.root_quat_w = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)
        self.body_mass = torch.ones(n, 2)


class _DryTargetCommand:
    """Real Lab 3.0 keyword-only targets on a plain CPU tensor stand-in."""

    def __init__(self, n: int):
        self.position = torch.zeros(n, len(ARM_JOINTS), dtype=torch.float32)
        self.effort = torch.zeros(n, len(ARM_JOINTS), dtype=torch.float32)
        self.effort_calls: list[dict[str, Any]] = []
        self.position_calls = 0

    def set_position_index(self, *, value, joint_ids=None, env_ids=None, full_data=False) -> None:
        value_t = torch.as_tensor(value, dtype=torch.float32).reshape(self.position.shape[0], -1)
        self.position.copy_(value_t[:, : self.position.shape[1]])
        self.position_calls += 1

    def set_effort_index(self, *, value, joint_ids=None, env_ids=None, full_data=False) -> None:
        value_t = torch.as_tensor(value, dtype=torch.float32).reshape(self.effort.shape)
        self.effort.copy_(value_t)
        self.effort_calls.append({"value": value_t.clone(), "joint_ids": joint_ids, "env_ids": env_ids})


class _DryActuators:
    def __init__(self, n: int, joint_names: list[str], arm_ids: list[int]):
        self.target_command = _DryTargetCommand(n)
        self.applied_effort = _DryValue(n, len(joint_names))

    def __getitem__(self, name):  # base_legs-style lookup used by gain code
        return object()


class _DryValue:
    def __init__(self, n: int, joints: int):
        self.torch = torch.zeros(n, joints, dtype=torch.float32)


# ---------------------------------------------------------------- simulator path
class _IsaacEngine:
    """Two fixed-base robot groups (spawned level and pitched) on Isaac Lab 3.0; UNTESTED IN SIMULATOR."""

    def __init__(self, num_envs: int, device: str | None = None):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.utils import configclass

        from common.cerberus_description.go2_arx5_cfg import GO2_ARX5_FIXED_BASE_CFG

        pitch_deg = float(max(BASE_TILTS_DEG))

        def robot_cfg(name: str, x: float, pitch: float):
            angle = math.radians(pitch)
            quat_xyzw = (0.0, math.sin(angle / 2.0), 0.0, math.cos(angle / 2.0))
            return GO2_ARX5_FIXED_BASE_CFG.replace(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                init_state=GO2_ARX5_FIXED_BASE_CFG.init_state.replace(
                    pos=(x, 0.0, 0.4), rot=quat_xyzw
                ),
            )

        @configclass
        class SagSceneCfg(InteractiveSceneCfg):
            light = AssetBaseCfg(
                prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8))
            )
            robot_level = robot_cfg("RobotLevel", -0.8, 0.0)
            robot_pitch = robot_cfg("RobotPitch", 0.8, pitch_deg)

        self.sim_dt = PHYSICS_DT
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYSICS_DT, device=device))
        self.scene = InteractiveScene(SagSceneCfg(num_envs=num_envs, env_spacing=3.0))
        self.sim.reset()
        self.num_envs = int(num_envs)
        self.pitch_deg = pitch_deg
        self.robots = {0.0: self.scene["robot_level"], pitch_deg: self.scene["robot_pitch"]}
        self._meta: dict[float, dict[str, Any]] = {}
        self.robot = None
        self._meta_current: dict[str, Any] | None = None
        for tilt, robot in self.robots.items():
            ids, _ = robot.find_joints(list(ARM_JOINTS), preserve_order=True)
            body_ids, _ = robot.find_bodies(["eef_link"], preserve_order=True)
            joint_names = [str(n) for n in robot.joint_names]
            self._meta[tilt] = {
                "arm_ids_t": torch.tensor([int(v) for v in ids], dtype=torch.long, device=robot.device),
                "all_joint_ids": torch.arange(len(joint_names), dtype=torch.long, device=robot.device),
                "eef_body": int(body_ids[0]),
                "default_masses": _as_tensor(robot.data.body_mass).clone(),
            }

    def select(self, tilt_deg: float):
        key = float(tilt_deg)
        if key not in self.robots:
            raise ValueError(f"tilt {tilt_deg} not in {sorted(self.robots)}")
        self.robot = self.robots[key]
        self._meta_current = self._meta[key]
        return self.robot, self._meta_current

    def zero_effort_targets(self) -> None:
        assert self.robot is not None
        gravity.clear_arm_gravity_compensation(self.robot, self._meta_current["arm_ids_t"])

    def effort_target(self) -> torch.Tensor:
        assert self.robot is not None
        return gravity.effort_target_values(self.robot, self._meta_current["arm_ids_t"])

    def reset_state(self, pose_q, tilt_deg, payload_kg, *, switch_on: bool) -> None:
        del switch_on
        robot, meta = self.select(tilt_deg)
        n = self.num_envs
        env_ids = torch.arange(n, dtype=torch.long, device=robot.device)
        q_all = _as_tensor(robot.data.default_joint_pos).clone().to(torch.float32)
        q_all[:, meta["arm_ids_t"]] = pose_q.to(device=robot.device, dtype=torch.float32)
        zeros = torch.zeros_like(q_all)
        robot.write_joint_position_to_sim_index(
            position=q_all, joint_ids=meta["all_joint_ids"], env_ids=env_ids
        )
        robot.write_joint_velocity_to_sim_index(
            velocity=zeros, joint_ids=meta["all_joint_ids"], env_ids=env_ids
        )
        masses = meta["default_masses"].clone()
        eef = meta["eef_body"]
        masses[:, eef] = masses[:, eef] + float(payload_kg)
        robot.set_masses_index(
            masses=masses[:, [eef]].to(robot.device), body_ids=[eef], env_ids=env_ids
        )

    def step(self, pose_q, *, switch_on: bool) -> None:
        del switch_on
        robot, meta = self.robot, self._meta_current
        assert robot is not None
        q_target = pose_q.to(device=robot.device, dtype=torch.float32)
        _set_position_target(robot, q_target, meta["arm_ids_t"])
        gravity.apply_arm_gravity_compensation(robot, meta["arm_ids_t"])
        self.scene.write_data_to_sim()
        self.sim.step()
        self.scene.update(PHYSICS_DT)

    def arm_joint_pos(self):
        return _as_tensor(self.robot.data.joint_pos)[:, self._meta_current["arm_ids_t"]]

    def arm_joint_vel(self):
        return _as_tensor(self.robot.data.joint_vel)[:, self._meta_current["arm_ids_t"]]

    def arm_effort(self):
        return _applied_effort(self.robot)[:, self._meta_current["arm_ids_t"]]


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    ap.add_argument("--normal-poses", default=DEFAULT_NORMAL)
    ap.add_argument("--pool", default=DEFAULT_POOL)
    ap.add_argument("--out", default="outputs/s25_status/arm/arm_sag_test.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--data-dir", default=None, help="host cerberus-data dir used by the box wrapper")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=False)
    return ap


def _out_path(args: argparse.Namespace) -> Path:
    out = Path(args.out)
    return out if out.is_absolute() else _REPO_ROOT / out


def _box_command(args: argparse.Namespace, out_path: Path) -> str:
    from scripts.box import box_jobs

    data = box_jobs.host_data_dir(args)
    argv = ["--out", box_jobs.to_container(out_path, data), "--headless"]
    if args.device:
        argv += ["--device", str(args.device)]
    inner = box_jobs.container_inner(
        "scripts/box/arm_sag_test.py", argv, data_dir=data, python_exe=box_jobs.ISAACLAB_SH
    )
    return shlex.join(box_jobs.host_command(inner))


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_envs != sum(POSE_COUNTS.values()):
        raise ValueError(f"num_envs must be {sum(POSE_COUNTS.values())} (one environment per pose)")
    normal_path = Path(args.normal_poses)
    pool_path = Path(args.pool)
    if not normal_path.is_absolute():
        normal_path = _REPO_ROOT / normal_path
    if not pool_path.is_absolute():
        pool_path = _REPO_ROOT / pool_path
    pose_q, names = load_poses(normal_path, pool_path)
    if args.dry_run:
        engine = DryRunEngine(args.num_envs, arm_joint_ids=list(range(len(ARM_JOINTS))))
        settle_steps, sample_steps = 1, 2
    else:
        engine = _IsaacEngine(args.num_envs, device=args.device)
        settle_steps = round(SETTLE_S / PHYSICS_DT)
        sample_steps = round(SAMPLE_S / PHYSICS_DT)
    results: dict[str, dict[str, Any]] = {}
    for tilt in BASE_TILTS_DEG:
        for payload in PAYLOADS_KG:
            for switch in SWITCHES:
                key = f"tilt{tilt:g}deg_{payload:g}kg_{switch}"
                print(f"[arm_sag_test] {key}", flush=True)
                results[key] = _run_case(
                    engine, pose_q, names, tilt, payload, switch, settle_steps, sample_steps
                )
    goal = evaluate_goal(results)
    report = {
        "schema": "cerberus.arm_sag_test.v1",
        "mode": "dry_run" if args.dry_run else "simulator",
        "source": "CPU_STATIC_FAKE" if args.dry_run else "SIMULATOR",
        "simulator_status": "NOT RUN (dry run)" if args.dry_run else "RAN",
        "poses": {
            "count": int(pose_q.shape[0]),
            "by_family": dict(POSE_COUNTS),
            "normal_source": str(normal_path),
            "low_floor_source": str(pool_path),
        },
        "base_tilts_deg": list(BASE_TILTS_DEG),
        "base_tilt_method": "two 64-env fixed-base robot groups spawned level and pitched 25 deg via init_state.rot; no root pose writes",
        "payloads_kg": list(PAYLOADS_KG),
        "switches": list(SWITCHES),
        "physics_dt_s": PHYSICS_DT,
        "settle_s": settle_steps * PHYSICS_DT,
        "sample_last_s": sample_steps * PHYSICS_DT,
        "gravity_compensation": {
            "arm_gravity_compensation": spec.ARM_GRAVITY_COMPENSATION.arm_gravity_compensation,
            "torque_share_max_cfg": spec.ARM_GRAVITY_COMPENSATION.torque_share_max,
            "urdf": str(gravity.DEFAULT_URDF),
        },
        "results": results,
        "goal": goal,
        "box_command": _box_command(args, _out_path(args)),
    }
    if args.dry_run:
        off_writes = sum(
            v.get("effort_writes_this_case", 0)
            for k, v in results.items()
            if k.endswith("_off")
        )
        report["dry_run_checks"] = {
            "effort_writes_off": int(off_writes),
            "effort_writer_calls": len(engine.actuators.target_command.effort_calls),
            "position_writer_calls": int(engine.actuators.target_command.position_calls),
            "off_stale_asserted": True,
        }
    return report


def _write_report(args: argparse.Namespace, report: dict[str, Any]) -> Path:
    out = _out_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return out


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in raw)
    args = build_parser(add_launcher=not cpu_only).parse_args(raw)
    if args.dry_run:
        report = run(args)
        out = _write_report(args, report)
        print(f"[arm_sag_test] wrote {out} goal_pass={report['goal']['pass']}", flush=True)
        return 0 if report["goal"]["pass"] else 1
    from isaaclab.app import AppLauncher

    started = time.monotonic()
    app = AppLauncher(args).app
    try:
        report = run(args)
        report["launch_wall_clock_s"] = time.monotonic() - started
        out = _write_report(args, report)
        print(f"[arm_sag_test] wrote {out} goal_pass={report['goal']['pass']}", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()
    # A missed goal is a result, not a crash: the queue must not retry it.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
