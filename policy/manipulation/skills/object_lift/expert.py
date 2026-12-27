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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from policy.manipulation.skills.object_lift import grasp_chooser as chooser

EXPERT_YAML = Path(__file__).with_name("expert.yaml")
VARIANTS_YAML = Path(__file__).with_name("variants.yaml")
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
    base_lin_vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    base_yaw_rate: float = 0.0


def load_expert_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else EXPERT_YAML
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{cfg_path}: expert config must be a mapping")
    return dict(data)


def load_variants(skill: str, path: str | Path | None = None) -> dict[str, Any]:
    """Named script variants for a skill (empty mapping when none are defined)."""
    vpath = Path(path) if path is not None else VARIANTS_YAML
    if not vpath.is_file():
        return {}
    data = yaml.safe_load(vpath.read_text(encoding="utf-8")) or {}
    variants = (data.get("skills") or {}).get(skill) or {}
    if not isinstance(variants, Mapping):
        raise ValueError(f"{vpath}: variants for {skill!r} must be a mapping")
    return dict(variants)


def variant_names(skill: str) -> tuple[str, ...]:
    return tuple(load_variants(skill))


def load_variant_config(skill: str, variant: str = "default") -> dict[str, Any]:
    """Expert and chooser config for one named variant; unknown names raise."""
    expert_cfg = load_expert_config()
    chooser_cfg = chooser.load_chooser_config()
    variants = load_variants(skill)
    if variant in ("", "default"):
        variant = next(iter(variants), "default") if variants else "default"
    if variants and variant not in variants:
        raise ValueError(f"{skill}: unknown variant {variant!r}; known: {sorted(variants)}")
    override = dict(variants.get(variant) or {})
    expert_part = dict(override.get("expert") or {})
    expert_cfg.update(expert_part)
    chooser_part = dict(override.get("chooser") or {})
    if chooser_part:
        skill_cfg = dict(chooser_cfg["skills"][skill])
        skill_cfg.update(chooser_part)
        chooser_cfg = {**chooser_cfg, "skills": {**chooser_cfg["skills"], skill: skill_cfg}}
    return {"skill": skill, "variant": variant, "expert": expert_cfg, "chooser": chooser_cfg}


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
        initial_object_pos: np.ndarray | None = None,
        object_size: Any = None,
        object_shape: str | None = None,
        support_z: float | None = None,
        obstacles: Any = (),
        nominal_height: float = NOMINAL_BASE_HEIGHT_M,
        skill: str | None = None,
        chooser_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        self.cfg = dict(expert_cfg)
        self.params = dict(success_params)
        self.rng = np.random.default_rng(int(seed) + 7919)
        self.object_yaw = float(object_yaw)
        self.yaw_mode = str(yaw_mode)
        self.initial_object_pos = None if initial_object_pos is None else np.asarray(initial_object_pos, dtype=float)
        self.skill = str(skill) if skill is not None else (
            "counter_pick" if yaw_mode == "narrow_side" else "floor_pick"
        )
        self.object_size = np.asarray(
            self.cfg["default_object_size_m"] if object_size is None else object_size, dtype=float
        )
        default_shape = (self.cfg.get("default_object_shape") or {}).get(self.skill, "box")
        self.object_shape = str(default_shape if object_shape is None else object_shape)
        self.nominal_height = float(nominal_height)
        self.support_z = -self.nominal_height if support_z is None else float(support_z)
        self.obstacles = tuple(obstacles)
        self.chooser_cfg = dict(chooser.load_chooser_config() if chooser_cfg is None else chooser_cfg)
        self.reset()

    def reset(self) -> None:
        zone = (self.cfg.get("good_zone_m") or {}).get(self.skill)
        self.good_zone = None if zone is None else (float(zone[0]), float(zone[1]))
        self.phase = "step" if self.good_zone is not None else "approach"
        self.settle_steps_count = 0
        self.stepped = False
        self.reference_robot_yaw: float | None = None
        self.grasp_offset: np.ndarray | None = None
        self.frozen_grasp: np.ndarray | None = None
        self.frozen_quat: np.ndarray | None = None
        self.phase_steps = 0
        self.attempts = 1
        self.close_count = 0
        self.held_s = 0.0
        self.integral = np.zeros(3)
        self.path_point: np.ndarray | None = None
        self.start_object_z: float | None = None
        self.lift_goal: np.ndarray | None = None
        self.target_quat = _quat_from_euler_xyz(0.0, 0.0, 0.0)
        self.candidate: chooser.GraspCandidate | None = None
        self.rejected_reasons: dict[str, int] = {}
        self._last_command: np.ndarray | None = None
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
            "step": None,
            "settle": None,
            "approach": "approach_speed_m_s",
            "descend": "descend_speed_m_s",
            "lift": "lift_speed_m_s",
            "hold": None,
            "close": None,
        }
        key = table[phase]
        return 0.0 if key is None else float(self.cfg[key])

    def _scene(self, object_pos: np.ndarray, actual: np.ndarray) -> chooser.SceneGeometry:
        return chooser.scene_geometry(
            object_pos,
            self.object_yaw,
            self.object_size,
            object_shape=self.object_shape,
            support_z=self.support_z,
            nominal_height=self.nominal_height,
            obstacles=self.obstacles,
        )

    def _robot_yaw(self, state: Mapping[str, Any]) -> float:
        if "robot_yaw" in state:
            return float(state["robot_yaw"])
        quat = state.get("root_quat_world")
        if quat is None:
            return 0.0
        x, y, z, w = (float(v) for v in quat)
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _choose(self, object_pos: np.ndarray, actual: np.ndarray, robot_yaw: float = 0.0) -> bool:
        scene = self._scene(object_pos, actual)
        choice = chooser.choose_grasp(
            self.skill, scene, self.chooser_cfg, current_hand=actual, yaw_mode=None if self.skill != "counter_pick" else self.yaw_mode
        )
        self.candidate = choice.best
        self.rejected_reasons = choice.rejected_reasons()
        if choice.best is None:
            return False
        self.target_quat = choice.best.quat
        self.reference_robot_yaw = float(robot_yaw)
        self.grasp_offset = choice.best.grasp_pos - np.asarray(object_pos, dtype=float)
        self.frozen_grasp = None
        self.frozen_quat = None
        return True

    def _live_targets(self, state: Mapping[str, Any], object_pos: np.ndarray):
        """Re-attach the chosen grasp height and approach direction to the live object pose."""
        cand = self.candidate
        assert cand is not None
        ref = 0.0 if self.reference_robot_yaw is None else self.reference_robot_yaw
        delta = self._wrap_delta(self._robot_yaw(state) - ref)
        offset = np.zeros(3) if self.grasp_offset is None else self.grasp_offset
        grasp = np.asarray(object_pos, dtype=float) + offset
        yaw_q = _quat_from_euler_xyz(0.0, 0.0, -delta)
        quat = _quat_mul(yaw_q, cand.quat)
        rot = chooser.quat_to_matrix(yaw_q)
        direction = rot @ cand.approach_dir
        standoff = float(self.chooser_cfg["grasp"]["approach_standoff_m"])
        return grasp, quat, grasp - direction * standoff, direction

    @staticmethod
    def _wrap_delta(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def _grasp_ok(self, state: Mapping[str, Any]) -> bool:
        contact = np.asarray(state["finger_contact"], dtype=bool).reshape(-1)
        if contact.shape[0] != 2 or not bool(np.all(contact)):
            return False
        dist = float(np.linalg.norm(np.asarray(state["object_pos"]) - np.asarray(state["ee_pos"])))
        return dist <= float(self.params["max_grasp_distance_m"])

    def _object_between_fingertips(self, state: Mapping[str, Any], actual: np.ndarray, object_pos: np.ndarray) -> bool:
        if self.candidate is None:
            return False
        quat = np.asarray(state.get("ee_quat", self.candidate.quat), dtype=float)
        rot = chooser.quat_to_matrix(quat)
        local = rot.T @ (object_pos - actual)
        width = chooser.object_width_across(rot, self.object_yaw, self.object_size, self.object_shape)
        lateral_allow = chooser.load_robot_geometry().open_half_m - 0.5 * width + float(
            self.chooser_cfg["grasp"]["fingers_between_margin_m"]
        )
        forward_allow = chooser.load_robot_geometry().palm_offset_m
        vertical_allow = 0.5 * float(self.object_size[2]) + 0.005
        return (
            abs(float(local[1])) <= max(lateral_allow, 0.0) + 1e-12
            and abs(float(local[0])) <= forward_allow + 1e-12
            and abs(float(local[2])) <= vertical_allow + 1e-12
        )

    def _box_depth_ahead(self) -> float:
        """Centre-to-surface distance of a box along the approach; 0 for round objects, which slip out."""
        if self.object_shape != "box" or self.candidate is None:
            return 0.0
        c, s = math.cos(self.object_yaw), math.sin(self.object_yaw)
        x, y, z = (float(v) for v in self.candidate.approach_dir)
        along = np.abs([c * x + s * y, -s * x + c * y, z])
        return float(np.min(0.5 * np.asarray(self.object_size, dtype=float) / np.maximum(along, 1e-9)))

    def _goal(self, state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        object_pos = np.asarray(state["object_pos"], dtype=float)
        if self.start_object_z is None:
            self.start_object_z = float(object_pos[2])
        cand = self.candidate
        if cand is None:
            return object_pos, self.target_quat
        if self.phase == "close" and self.frozen_grasp is not None and self.frozen_quat is not None:
            return self.frozen_grasp, self.frozen_quat
        grasp, quat, approach_start, _direction = self._live_targets(state, object_pos)
        if self.phase in ("approach", "step", "settle"):
            return approach_start, quat
        if self.phase == "descend":
            return grasp, quat
        if self.phase == "close":
            return grasp, quat
        if self.lift_goal is None:
            lift_height = float(self.params["lift_height_m"]) + float(self.cfg["lift_margin_m"])
            held = self.frozen_grasp if self.frozen_grasp is not None else grasp
            # The hand may hold the object above its middle, so rise from where it gripped.
            self.lift_goal = np.array(
                [held[0], held[1], max(float(self.start_object_z), float(held[2])) + lift_height],
                dtype=float,
            )
        return self.lift_goal, quat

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

    def _timeout_tag(self) -> str:
        if self.phase in ("lift", "hold"):
            return "lift"
        if self.phase == "close":
            return "grasp"
        return "reach"

    def step(self, state: Mapping[str, Any]) -> ExpertCommand:
        if self.done:
            raise RuntimeError("expert episode already finished; call reset()")
        self.phase_steps += 1
        dt = float(self.cfg["control_dt_s"])
        actual = np.asarray(state["ee_pos"], dtype=float)
        object_pos = np.asarray(state["object_pos"], dtype=float)
        if self.start_object_z is None:
            self.start_object_z = float(object_pos[2])
        base_lin_vel = np.zeros(2)
        base_yaw_rate = 0.0

        if bool(state.get("robot_fallen", False)):
            return self._finish("fall", ExpertCommand(actual.copy(), self.target_quat, 1.0, "fall", attempts=self.attempts))
        if self.phase_steps > int(self.cfg["max_phase_steps"]):
            return self._finish(self._timeout_tag(), ExpertCommand(actual.copy(), self.target_quat, 1.0, self.phase, attempts=self.attempts))

        robot_yaw = self._robot_yaw(state)
        if self.phase == "step":
            assert self.good_zone is not None
            low, high = self.good_zone
            dist = float(np.linalg.norm(object_pos[:2]))
            if low <= dist <= high or self.phase_steps > int(self.cfg["max_step_steps"]):
                if self.stepped:
                    self._enter("settle", actual)
                    self.settle_steps_count = 0
                else:
                    self._enter("approach", actual)
                    if not self._choose(object_pos, actual, robot_yaw):
                        return self._finish("reach", ExpertCommand(actual.copy(), self.target_quat, 1.0, "approach", attempts=self.attempts))
            else:
                # Small base steps bring an object outside the good arm zone back into it.
                self.stepped = True
                speed = float(self.cfg["step_speed_m_s"])
                base_lin_vel = np.array([speed if dist > high else -speed, 0.0], dtype=float)
                look_key = {"floor_pick": "floor_pick"}.get(self.skill, "pick")
                hold_pos, hold_quat = look_pose_target(look_key)
                return ExpertCommand(
                    hold_pos, hold_quat, 1.0, "step", attempts=self.attempts, base_lin_vel=base_lin_vel
                )
        if self.phase == "settle":
            # Stand still after stepping before choosing a grasp on the settled pose.
            settle_count = max(1, round(float(self.cfg["post_step_settle_s"]) / dt))
            look_key = {"floor_pick": "floor_pick"}.get(self.skill, "pick")
            hold_pos, hold_quat = look_pose_target(look_key)
            cmd = ExpertCommand(hold_pos, hold_quat, 1.0, "settle", attempts=self.attempts)
            self.settle_steps_count += 1
            if self.settle_steps_count >= settle_count:
                self._enter("approach", actual)
                # Carry on after the stepping limit only when a grasp exists.
                if not self._choose(object_pos, actual, robot_yaw):
                    return self._finish("reach", cmd)
            return cmd

        if self.candidate is None:
            if not self._choose(object_pos, actual, robot_yaw):
                return self._finish("reach", ExpertCommand(actual.copy(), self.target_quat, 1.0, self.phase, attempts=self.attempts))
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
        cmd_prev = self._last_command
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
        gripper = self._gripper_for_phase(self.phase)
        base_cmd = ExpertCommand(
            cmd_pos, cmd_quat, gripper, self.phase, attempts=self.attempts,
            base_lin_vel=base_lin_vel, base_yaw_rate=base_yaw_rate,
        )
        goal_err = float(np.linalg.norm(goal - actual))
        path_done = float(np.linalg.norm(goal - self.path_point)) <= float(self.cfg["path_done_tol_m"])

        if self.phase == "approach":
            if path_done and goal_err <= float(self.cfg["pos_tol_m"]):
                self._enter("descend", actual)
                self.lift_goal = None
            return base_cmd
        if self.phase == "descend":
            grasp_live, quat_live, _start, _direction = self._live_targets(state, object_pos)
            close_gap = float(np.linalg.norm(grasp_live - actual))
            trigger = float(self.chooser_cfg["grasp"]["closing_trigger_m"])
            arrived = path_done and goal_err <= float(self.cfg["fine_pos_tol_m"])
            # A finger already touching a deep box blocks the last bit: close here, do not push it over.
            touching = (
                bool(np.any(np.asarray(state["finger_contact"], dtype=bool)))
                and self._box_depth_ahead() - close_gap >= float(self.cfg["min_early_close_depth_m"])
            )
            if (
                (arrived or touching)
                and close_gap <= trigger + 1e-12
                and self._object_between_fingertips(state, actual, object_pos)
            ):
                self.frozen_grasp = (grasp_live if arrived else actual).copy()
                self.frozen_quat = quat_live.copy()
                self._enter("close", actual)
            return base_cmd
        if self.phase == "close":
            self.close_count += 1
            if self.close_count >= int(self.cfg["close_steps"]):
                if self._grasp_ok(state):
                    self._enter("lift", actual)
                elif self.attempts <= int(self.cfg["retry_limit"]):
                    self.attempts += 1
                    self.candidate = None
                    self.frozen_grasp = None
                    self.frozen_quat = None
                    self._enter("approach", actual)
                    self.lift_goal = None
                    if not self._choose(object_pos, actual, robot_yaw):
                        return self._finish("reach", base_cmd)
                    return ExpertCommand(
                        self.path_point + self.integral, cmd_quat, 1.0, "approach", attempts=self.attempts
                    )
                else:
                    return self._finish("grasp", base_cmd)
            return base_cmd
        return self._step_after_grasp(state, actual, base_cmd, path_done, goal_err, object_pos)

    def _gripper_for_phase(self, phase: str) -> float:
        return -1.0 if phase in ("close", "lift", "hold") else 1.0

    def _step_after_grasp(
        self, state: Mapping[str, Any], actual: np.ndarray, base_cmd: ExpertCommand,
        path_done: bool, goal_err: float, object_pos: np.ndarray,
    ) -> ExpertCommand:
        dt = float(self.cfg["control_dt_s"])
        # Count an unbroken hold at full height, like the success test: it may start before the lift ends.
        rise = float(object_pos[2]) - float(self.start_object_z)
        self.held_s = self.held_s + dt if rise >= float(self.params["lift_height_m"]) else 0.0
        if self.phase == "lift":
            if not self._grasp_ok(state):
                return self._finish("drop", base_cmd)
            lift_height = float(self.params["lift_height_m"])
            lifted_enough = float(object_pos[2]) - float(self.start_object_z) >= lift_height - 1e-6
            if path_done and (goal_err <= float(self.cfg["pos_tol_m"]) or lifted_enough):
                self._enter("hold", actual)
                if self.lift_goal is not None:
                    # Keep pushing toward the lift goal so a steady tracking bias cannot sag it back.
                    self.path_point = self.lift_goal.copy()
            return base_cmd
        if self.phase == "hold":
            if not self._grasp_ok(state):
                return self._finish("drop", base_cmd)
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
            base_lin_vel=command.base_lin_vel,
            base_yaw_rate=command.base_yaw_rate,
        )
