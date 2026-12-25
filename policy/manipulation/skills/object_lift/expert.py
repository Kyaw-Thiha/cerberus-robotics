"""Closed-loop scripted expert for the floor_pick and counter_pick skills (pure numpy).

All positions are in the shared heading frame (the same frame as whole-body hand targets and
env.hand_state()). The expert reads the real hand and object state each control step, advances a
path point at a constant speed from the phase start to the goal independent of the actual hand,
adds a slow clamped integral correction (path point minus actual hand), and commands that pose.
Phases: approach, descend, close, check the grasp, lift, hold; one retry if the grasp fails.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

EXPERT_YAML = Path(__file__).with_name("expert.yaml")
NOMINAL_BASE_HEIGHT_M = 0.38
BODY_COMMON_PATH = (
    Path(__file__).resolve().parents[4] / "policy/locomotion/eval/body_common.py"
)
CAMERA_CONFIG_PATH = Path(__file__).resolve().parents[2] / "skills/policy_camera.yaml"


@dataclass(frozen=True)
class ExpertCommand:
    hand_pos: np.ndarray  # heading frame, (3,)
    hand_quat: np.ndarray  # heading frame xyzw, (4,)
    gripper: float  # +1 open, -1 close
    phase: str
    done: bool = False
    success: bool = False
    failure_tag: str | None = None
    attempts: int = 1


def load_expert_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else EXPERT_YAML
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{cfg_path}: expert config must be a mapping")
    return dict(data)


def _load_body_common():
    name = "_object_lift_body_common"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, BODY_COMMON_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def look_pose_target(key: str = "floor_pick") -> tuple[np.ndarray, np.ndarray]:
    """The named look pose from policy_camera.yaml as a heading-frame hand target (pos, quat).

    Uses the same FK (``body_common.stowed_hand_pose`` / ``arm_kinematics.forward_kinematics``)
    that the whole-body hand-target sampler uses for look poses.
    """
    data = yaml.safe_load(CAMERA_CONFIG_PATH.read_text(encoding="utf-8"))
    poses = (data or {}).get("look_poses") or {}
    if key not in poses:
        raise KeyError(f"policy_camera.yaml has no look pose {key!r}; known: {sorted(poses)}")
    joints = [float(v) for v in poses[key]]
    if len(joints) != 6:
        raise ValueError(f"look pose {key!r} must have 6 joints, got {len(joints)}")
    pos, quat = _load_body_common().stowed_hand_pose(joints)
    return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)


def _quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    qx = np.array([sr, 0.0, 0.0, cr])
    qy = np.array([0.0, sp, 0.0, cp])
    qz = np.array([0.0, 0.0, sy, cy])
    return _quat_mul(_quat_mul(qz, qy), qx)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    out = np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=float,
    )
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _quat_rotate(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return rot @ vec


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def grasp_yaw(object_pos: np.ndarray, object_yaw: float, yaw_mode: str) -> float:
    """Hand yaw: point at the object from the base; for a narrow box pick the fitting side."""
    psi = math.atan2(float(object_pos[1]), float(object_pos[0]))
    if yaw_mode == "radial":
        return psi
    if yaw_mode == "narrow_side":
        # TCP y (finger closing axis) is parallel to the box narrow side at object_yaw +- pi/2.
        candidates = [object_yaw + math.pi / 2.0, object_yaw - math.pi / 2.0]
        return min(candidates, key=lambda yaw: abs(_wrap_angle(yaw - psi)))
    raise ValueError(f"unknown grasp yaw mode {yaw_mode!r}")


def grasp_pitch_deg(distance_m: float, cfg: Mapping[str, Any]) -> float:
    """Grasp pitch from the distance table in expert.yaml (same table for both bodies)."""
    table = cfg.get("grasp_pitch_table")
    if not table:
        return float(cfg["hand_orientation_pitch_deg"])
    for row in sorted(table, key=lambda item: float(item["max_distance_m"])):
        if float(distance_m) <= float(row["max_distance_m"]) + 1e-12:
            return float(row["pitch_deg"])
    return float(table[-1]["pitch_deg"])


def _grasp_target(object_pos: np.ndarray, object_yaw: float, cfg: Mapping[str, Any], yaw_mode: str):
    roll = 0.0
    distance_m = math.hypot(float(object_pos[0]), float(object_pos[1]))
    pitch = math.radians(grasp_pitch_deg(distance_m, cfg))
    yaw = grasp_yaw(object_pos, object_yaw, yaw_mode)
    quat = _quat_from_euler_xyz(roll, pitch, yaw)
    target = np.asarray(object_pos, dtype=float) + np.array(
        [0.0, 0.0, float(cfg["grasp_z_offset_m"])]
    )
    floor_z = -NOMINAL_BASE_HEIGHT_M
    target[2] = max(target[2], floor_z + float(cfg["min_grasp_floor_clearance_m"]))
    return target, quat


class ObjectLiftExpert:
    """Deterministic per-env state machine; call ``reset`` once, then ``step`` each control step."""

    def __init__(
        self,
        expert_cfg: Mapping[str, Any],
        success_params: Mapping[str, Any],
        *,
        seed: int = 0,
        object_yaw: float = 0.0,
        yaw_mode: str = "radial",
    ) -> None:
        self.cfg = dict(expert_cfg)
        self.params = dict(success_params)
        self.rng = np.random.default_rng(int(seed) + 7919)
        self.object_yaw = float(object_yaw)
        self.yaw_mode = str(yaw_mode)
        self.reset()

    def reset(self) -> None:
        self.phase = "approach"
        self.phase_steps = 0
        self.attempts = 1
        self.close_count = 0
        self.held_s = 0.0
        self.integral = np.zeros(3)
        self.path_point: np.ndarray | None = None
        self.start_object_z: float | None = None
        self.lift_goal: np.ndarray | None = None
        self.target_quat = _quat_from_euler_xyz(0.0, 0.0, 0.0)
        self.done = False
        self.success = False
        self.failure_tag: str | None = None

    def _enter(self, phase: str, actual: np.ndarray) -> None:
        self.phase = phase
        self.phase_steps = 0
        self.path_point = actual.copy()
        self.integral = np.zeros(3)
        if phase == "close":
            self.close_count = 0

    def _speed(self, phase: str) -> float:
        table = {
            "approach": "approach_speed_m_s",
            "descend": "descend_speed_m_s",
            "lift": "lift_speed_m_s",
            "hold": None,
            "close": None,
        }
        key = table[phase]
        return 0.0 if key is None else float(self.cfg[key])

    def _grasp_ok(self, state: Mapping[str, Any]) -> bool:
        contact = np.asarray(state["finger_contact"], dtype=bool).reshape(-1)
        if contact.shape[0] != 2 or not bool(np.all(contact)):
            return False
        dist = float(np.linalg.norm(np.asarray(state["object_pos"]) - np.asarray(state["ee_pos"])))
        return dist <= float(self.params["max_grasp_distance_m"])

    def _goal(self, state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        object_pos = np.asarray(state["object_pos"], dtype=float)
        if self.start_object_z is None:
            self.start_object_z = float(object_pos[2])
        grasp_point, grasp_quat = _grasp_target(object_pos, self.object_yaw, self.cfg, self.yaw_mode)
        if self.phase == "approach":
            return self._approach_goal(grasp_point), grasp_quat
        if self.phase in ("descend", "close"):
            return grasp_point, grasp_quat
        if self.lift_goal is None:
            lift_height = float(self.params["lift_height_m"]) + float(self.cfg["lift_margin_m"])
            self.lift_goal = np.array(
                [grasp_point[0], grasp_point[1], float(self.start_object_z) + lift_height],
                dtype=float,
            )
        return self.lift_goal, grasp_quat

    def _approach_goal(self, grasp_point: np.ndarray) -> np.ndarray:
        return grasp_point + np.array([0.0, 0.0, float(self.cfg["approach_height_m"])])

    def _noise_quat(self, base: np.ndarray) -> np.ndarray:
        sigma = float(self.cfg["noise_std_rad"])
        if sigma <= 0.0:
            return base
        axis = self.rng.normal(size=3)
        norm = float(np.linalg.norm(axis))
        axis = axis / max(norm, 1e-12)
        angle = float(self.rng.normal(0.0, sigma))
        half = 0.5 * angle
        noise = np.concatenate([axis * math.sin(half), [math.cos(half)]])
        return _quat_mul(base, noise)

    def step(self, state: Mapping[str, Any]) -> ExpertCommand:
        if self.done:
            raise RuntimeError("expert episode already finished; call reset()")
        self.phase_steps += 1
        dt = float(self.cfg["control_dt_s"])
        actual = np.asarray(state["ee_pos"], dtype=float)
        goal, quat = self._goal(state)
        self.target_quat = quat
        if self.path_point is None:
            self.path_point = actual.copy()
        speed = self._speed(self.phase)
        step_len = speed * dt
        delta = goal - self.path_point
        dist = float(np.linalg.norm(delta))
        if step_len > 0.0 and dist > 0.0:
            self.path_point = self.path_point + delta * min(1.0, step_len / dist)
        # Slow integral correction so a steady tracking offset (bias/lag) goes to zero.
        self.integral = self.integral + (self.path_point - actual) * dt * float(
            self.cfg["integral_gain_per_s"]
        )
        inorm = float(np.linalg.norm(self.integral))
        max_integral = float(self.cfg["max_integral_m"])
        if inorm > max_integral and inorm > 0.0:
            self.integral = self.integral * (max_integral / inorm)
        command = self.path_point + self.integral
        # Safety clip of the per-step command jump; it still leads the path point by the integral.
        cmd_prev = getattr(self, "_last_command", None)
        if cmd_prev is not None:
            jump = command - cmd_prev
            jnorm = float(np.linalg.norm(jump))
            cap = float(self.cfg["max_path_step_m"])
            if jnorm > cap:
                command = cmd_prev + jump * (cap / jnorm)
        self._last_command = command.copy()
        noise = self.rng.normal(0.0, float(self.cfg["noise_std_m"]), size=3)
        cmd_pos = command + noise
        cmd_quat = self._noise_quat(quat)
        gripper = -1.0 if self.phase in ("close", "lift", "hold") else 1.0
        base_cmd = ExpertCommand(cmd_pos, cmd_quat, gripper, self.phase, attempts=self.attempts)
        goal_err = float(np.linalg.norm(goal - actual))
        path_done = float(np.linalg.norm(goal - self.path_point)) <= float(self.cfg["path_done_tol_m"])

        if bool(state.get("robot_fallen", False)):
            return self._finish("fall", base_cmd)
        if self.phase_steps > int(self.cfg["max_phase_steps"]):
            return self._finish("reach", base_cmd)

        if self.phase == "approach":
            if path_done and goal_err <= float(self.cfg["pos_tol_m"]):
                self._enter("descend", actual)
                self.lift_goal = None
            return base_cmd
        if self.phase == "descend":
            if path_done and goal_err <= float(self.cfg["fine_pos_tol_m"]):
                self._enter("close", actual)
            return base_cmd
        if self.phase == "close":
            self.close_count += 1
            if self.close_count >= int(self.cfg["close_steps"]):
                if self._grasp_ok(state):
                    self._enter("lift", actual)
                elif self.attempts <= int(self.cfg["retry_limit"]):
                    self.attempts += 1
                    self._enter("approach", actual)
                    self.lift_goal = None
                    return ExpertCommand(self.path_point + self.integral, cmd_quat, 1.0, "approach", attempts=self.attempts)
                else:
                    return self._finish("grasp", base_cmd)
            return base_cmd
        if self.phase == "lift":
            if not self._grasp_ok(state):
                return self._finish("drop", base_cmd)
            if path_done and goal_err <= float(self.cfg["pos_tol_m"]):
                self._enter("hold", actual)
            return base_cmd
        if self.phase == "hold":
            if not self._grasp_ok(state):
                return self._finish("drop", base_cmd)
            self.held_s += dt
            if self.held_s >= float(self.params["hold_time_s"]) + float(self.cfg["hold_margin_s"]):
                return self._finish(None, base_cmd, success=True)
            return base_cmd
        raise RuntimeError(f"unknown phase {self.phase!r}")

    def _finish(self, tag: str | None, command: ExpertCommand, *, success: bool = False) -> ExpertCommand:
        self.done = True
        self.success = success
        self.failure_tag = tag
        phase = "hold" if success else (tag or self.phase)
        return ExpertCommand(
            hand_pos=command.hand_pos,
            hand_quat=command.hand_quat,
            gripper=command.gripper,
            phase=phase,
            done=True,
            success=success,
            failure_tag=tag,
            attempts=self.attempts,
        )
