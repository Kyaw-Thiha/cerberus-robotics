"""Closed-loop scripted expert for floor_pick and counter_pick (pure numpy).

Positions are in the heading frame; phases approach, descend, close, check, lift, hold with one retry.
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
    """The named skill start/look pose from policy_camera.yaml as a heading-frame hand target.

    Uses ``skill_start_poses[key]`` when present, else ``look_poses[key]``, and the same FK
    (``body_common.stowed_hand_pose`` / ``arm_kinematics.forward_kinematics``) as the sampler.
    """
    from common.cerberus_description.sensors.arm_camera_config import policy_look_pose_joints

    joints = policy_look_pose_joints(key)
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
        upright_quat: Any = None,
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
        self.geometry = chooser.load_robot_geometry()
        self.object_local_axis: np.ndarray | None = None
        if self.object_shape == "cylinder" and upright_quat is not None:
            upright = chooser.quat_to_matrix(np.asarray(upright_quat, dtype=float))
            self.object_local_axis = upright.T @ np.array([0.0, 0.0, 1.0])
        self.reset()

    def reset(self) -> None:
        zone = (self.cfg.get("good_zone_m") or {}).get(self.skill)
        self.good_zone = None if zone is None else (float(zone[0]), float(zone[1]))
        self.phase = "step" if self.good_zone is not None else "approach"
        self.settle_steps_count = 0
        self.stepped = False
        self.step_steps_total = 0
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
        self.backoff_goal: np.ndarray | None = None
        self.early_backoffs = 0
        self.check_ref_local: np.ndarray | None = None
        self.hold_check_ref_local: np.ndarray | None = None
        self.check_lift_goal: np.ndarray | None = None
        self.release_goal: np.ndarray | None = None
        self.creep_ref_local: np.ndarray | None = None
        self.creep_down_goal: np.ndarray | None = None
        self.creep_return_phase: str | None = None
        self.creep_regrips = 0
        self.object_slip_m: float | None = None
        self.last_hold_depth_m: float | None = None

    def diagnostics(self) -> dict[str, Any]:
        possible = None if self.candidate is None else float(self.candidate.hold_depth_possible_m)
        return {
            "hold_depth_m": None if self.last_hold_depth_m is None else float(self.last_hold_depth_m),
            "hold_depth_possible_m": possible,
            "object_slip_m": None if self.object_slip_m is None else float(self.object_slip_m),
            "retries": int(max(0, self.attempts - 1)),
            "fail_reason": self.failure_tag if self.done and not self.success else None,
        }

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
            "hold_wait": None,
            "check_lift": "lift_speed_m_s",
            "check_wait": None,
            "put_down": "descend_speed_m_s",
            "release": None,
            "creep_down": "creep_put_down_speed_m_s",
            "creep_squeeze": None,
        }
        key = table[phase]
        return 0.0 if key is None else float(self.cfg[key])

    def _scene(self, object_pos: np.ndarray) -> chooser.SceneGeometry:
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
        scene = self._scene(object_pos)
        choice = chooser.choose_grasp(
            self.skill, scene, self.chooser_cfg, current_hand=actual,
            yaw_mode=None if self.skill != "counter_pick" else self.yaw_mode,
            max_grasp_distance_m=float(self.params["max_grasp_distance_m"]),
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
        self.backoff_goal = None
        self.early_backoffs = 0
        self.check_ref_local = None
        self.check_lift_goal = None
        self.creep_ref_local = None
        self.creep_return_phase = None
        return True

    def _live_targets(self, state: Mapping[str, Any], object_pos: np.ndarray):
        """Re-attach the chosen grasp height and approach direction to the live object pose."""
        cand = self.candidate
        assert cand is not None
        ref = 0.0 if self.reference_robot_yaw is None else self.reference_robot_yaw
        delta = _wrap_angle(self._robot_yaw(state) - ref)
        offset = np.zeros(3) if self.grasp_offset is None else self.grasp_offset
        grasp = np.asarray(object_pos, dtype=float) + offset
        yaw_q = _quat_from_euler_xyz(0.0, 0.0, -delta)
        quat = _quat_mul(yaw_q, cand.quat)
        rot = chooser.quat_to_matrix(yaw_q)
        direction = rot @ cand.approach_dir
        standoff = float(self.chooser_cfg["grasp"]["approach_standoff_m"])
        return grasp, quat, grasp - direction * standoff, direction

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

    def _hand_rot(self, state: Mapping[str, Any]) -> np.ndarray:
        quat = state.get("ee_quat")
        if quat is None:
            quat = self.frozen_quat if self.frozen_quat is not None else self.target_quat
        return chooser.quat_to_matrix(np.asarray(quat, dtype=float))

    def _object_axis(self, state: Mapping[str, Any]) -> np.ndarray | None:
        if self.object_shape != "cylinder":
            return None
        vertical = np.array([0.0, 0.0, 1.0])
        quat = state.get("object_quat_world")
        if quat is None or self.object_local_axis is None:
            return vertical
        world_axis = chooser.quat_to_matrix(np.asarray(quat, dtype=float)) @ self.object_local_axis
        yaw = self._robot_yaw(state)
        c, s = math.cos(-yaw), math.sin(-yaw)
        return np.array([c * world_axis[0] - s * world_axis[1], s * world_axis[0] + c * world_axis[1], world_axis[2]])

    def _local_object(self, state: Mapping[str, Any], actual: np.ndarray, object_pos: np.ndarray) -> np.ndarray:
        return chooser.position_between_fingers(self._hand_rot(state), actual, object_pos, state.get("gripper_pos"))

    def _hold_depth_now(self, state: Mapping[str, Any], actual: np.ndarray, object_pos: np.ndarray) -> float:
        return chooser.hold_depth(
            self._hand_rot(state), actual, object_pos, self.object_yaw,
            self.object_size, self.object_shape, self.geometry,
            object_axis=self._object_axis(state),
        )

    def _goal(self, state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        object_pos = np.asarray(state["object_pos"], dtype=float)
        if self.start_object_z is None:
            self.start_object_z = float(object_pos[2])
        cand = self.candidate
        if cand is None:
            return object_pos, self.target_quat
        if self.phase == "close" and self.frozen_grasp is not None and self.frozen_quat is not None:
            return self.frozen_grasp, self.frozen_quat
        if self.phase in ("hold_wait", "put_down") and self.frozen_grasp is not None:
            return self.frozen_grasp, self.frozen_quat if self.frozen_quat is not None else self.target_quat
        if self.phase == "release" and self.frozen_grasp is not None:
            goal = self.release_goal if self.release_goal is not None else self.frozen_grasp
            return goal, self.frozen_quat if self.frozen_quat is not None else self.target_quat
        if self.phase in ("check_lift", "check_wait") and self.check_lift_goal is not None:
            return self.check_lift_goal, self.frozen_quat if self.frozen_quat is not None else self.target_quat
        if self.phase in ("creep_down", "creep_squeeze") and self.creep_down_goal is not None:
            return self.creep_down_goal, self.frozen_quat if self.frozen_quat is not None else self.target_quat
        grasp, quat, approach_start, _direction = self._live_targets(state, object_pos)
        if self.phase in ("approach", "step", "settle"):
            line_up_height = self.chooser_cfg["skills"].get(self.skill, {}).get("line_up_above_m")
            if line_up_height is not None:
                # An open finger that comes down beside its line lands on the object: line up above it, then go down.
                actual = np.asarray(state["ee_pos"], dtype=float)
                top = float(object_pos[2]) + 0.5 * float(self.object_size[2])
                off_line = float(np.linalg.norm((approach_start - actual)[:2]))
                if actual[2] > top and off_line > float(self.chooser_cfg["grasp"]["line_up_tol_m"]):
                    approach_start = approach_start.copy()
                    approach_start[2] = max(float(approach_start[2]), top + float(line_up_height))
            return approach_start, quat
        if self.phase == "descend" and self.backoff_goal is not None:
            return self.backoff_goal, quat
        if self.phase in ("descend", "close"):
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
        if self.phase in ("lift", "hold", "hold_wait", "check_lift", "check_wait",
                          "put_down", "release", "creep_down", "creep_squeeze"):
            return "lift"
        if self.phase == "close":
            return "grasp"
        return "reach"

    def _out_of_zone(self, object_pos: np.ndarray) -> bool:
        """Too near, too far or too far to one side for a steady grasp from where the robot stands."""
        if self.good_zone is None:
            return False
        low, high = self.good_zone
        side_limit = float(self.cfg["good_side_m"].get(self.skill, math.inf))
        return not low <= float(np.linalg.norm(object_pos[:2])) <= high or abs(float(object_pos[1])) > side_limit

    def _step_again(self, actual: np.ndarray, object_pos: np.ndarray) -> ExpertCommand | None:
        """Before a new try, walk back into the good zone when the last try pushed the object out of it."""
        if not self._out_of_zone(object_pos) or self.step_steps_total >= int(self.cfg["max_step_steps"]):
            return None
        self._enter("step", actual)
        self.stepped = False
        self._last_command = None  # the robot frame moves while walking; the step limit must not refer to the old one
        return ExpertCommand(actual.copy(), self.target_quat, 1.0, "step", attempts=self.attempts)

    def _retry_after_grasp_failure(
        self, tag: str, actual: np.ndarray, object_pos: np.ndarray, robot_yaw: float,
        base_cmd: ExpertCommand,
    ) -> ExpertCommand:
        if self.attempts <= int(self.cfg["retry_limit"]):
            self.attempts += 1
            self.candidate = None
            self.frozen_grasp = None
            self.frozen_quat = None
            self.lift_goal = None
            self.backoff_goal = None
            self.early_backoffs = 0
            self.creep_ref_local = None
            self.check_ref_local = None
            self.check_lift_goal = None
            stepping = self._step_again(actual, object_pos)
            if stepping is not None:
                return stepping
            self._enter("approach", actual)
            if not self._choose(object_pos, actual, robot_yaw):
                return self._finish("reach", base_cmd)
            return ExpertCommand(
                self.path_point + self.integral, self.target_quat, 1.0, "approach",
                attempts=self.attempts,
            )
        return self._finish(tag, base_cmd)

    def _creep_command(
        self, state: Mapping[str, Any], actual: np.ndarray, object_pos: np.ndarray,
        base_cmd: ExpertCommand, cmd_quat: np.ndarray,
    ) -> ExpertCommand | None:
        if self.phase not in ("lift", "hold", "move", "place_descend"):
            return None
        if self.creep_ref_local is None or self.frozen_grasp is None:
            return None
        if not self._grasp_ok(state):
            return None
        local = self._local_object(state, actual, object_pos)
        if self.hold_check_ref_local is not None:
            total = float(np.linalg.norm(local - self.hold_check_ref_local))
            self.object_slip_m = max(0.0 if self.object_slip_m is None else self.object_slip_m, total)
        err = float(np.linalg.norm(local - self.creep_ref_local))
        if err <= float(self.cfg["creep_slip_max_m"]):
            return None
        self.last_hold_depth_m = self._hold_depth_now(state, actual, object_pos)
        if self.creep_regrips >= int(self.cfg["creep_regrips"]):
            return self._finish("creep", base_cmd)
        self.creep_regrips += 1
        self.creep_return_phase = self.phase
        rest_z = float(self.support_z) + 0.5 * float(self.object_size[2])
        target_z = float(actual[2]) + (rest_z - float(object_pos[2]))
        supports_regrip = self.phase in ("lift", "hold")
        if supports_regrip and float(object_pos[2]) > rest_z + 0.005 and target_z < float(actual[2]) - 1e-6:
            self.creep_down_goal = np.array([actual[0], actual[1], target_z], dtype=float)
            self._enter("creep_down", actual)
        elif supports_regrip:
            self.release_goal = actual.copy()
            self._enter("release", actual)
            self.path_point = self.release_goal.copy()
        else:
            self.creep_down_goal = actual.copy()
            self._enter("creep_squeeze", actual)
            self.path_point = actual.copy()
        return ExpertCommand(
            self.path_point + self.integral, cmd_quat, -1.0, self.phase,
            attempts=self.attempts, base_lin_vel=base_cmd.base_lin_vel,
            base_yaw_rate=base_cmd.base_yaw_rate,
        )

    def _step_hold_phases(
        self, state: Mapping[str, Any], actual: np.ndarray, base_cmd: ExpertCommand,
        path_done: bool, goal_err: float, object_pos: np.ndarray, robot_yaw: float,
    ) -> ExpertCommand | None:
        hcfg = self.cfg
        dt = float(hcfg["control_dt_s"])
        if self.phase == "hold_wait":
            need = max(1, round(float(hcfg["hold_check_settle_s"]) / dt))
            if self.phase_steps >= need:
                self.check_ref_local = self._local_object(state, actual, object_pos)
                self.check_lift_goal = self.frozen_grasp + np.array([0.0, 0.0, float(hcfg["hold_check_lift_m"])])
                self._enter("check_lift", actual)
            return base_cmd
        if self.phase == "check_lift":
            if path_done and goal_err <= float(hcfg["pos_tol_m"]):
                self._enter("check_wait", actual)
                self.path_point = self.check_lift_goal.copy()
            return base_cmd
        if self.phase == "check_wait":
            self.path_point = self.check_lift_goal.copy()
            need = max(1, round(float(hcfg["hold_check_wait_s"]) / dt))
            if self.phase_steps >= need:
                local = self._local_object(state, actual, object_pos)
                slip = float(np.linalg.norm(local - self.check_ref_local)) if self.check_ref_local is not None else float("inf")
                self.object_slip_m = max(0.0 if self.object_slip_m is None else self.object_slip_m, slip)
                self.last_hold_depth_m = self._hold_depth_now(state, actual, object_pos)
                if bool(self._grasp_ok(state)) and slip <= float(hcfg["hold_check_slip_max_m"]):
                    self.creep_ref_local = local.copy()
                    self.hold_check_ref_local = local.copy()
                    self._enter("lift", actual)
                    return base_cmd
                if self.attempts <= int(hcfg["retry_limit"]):
                    self.attempts += 1
                    self.object_slip_m = None
                    self.hold_check_ref_local = None
                    self._enter("put_down", actual)
                    return base_cmd
                return self._finish("slip", base_cmd)
            return base_cmd
        if self.phase == "put_down":
            if path_done and goal_err <= float(hcfg["pos_tol_m"]):
                self.release_goal = self.frozen_grasp.copy()
                self._enter("release", actual)
                self.path_point = self.release_goal.copy()
            return base_cmd
        if self.phase == "release":
            target_goal = self.release_goal if self.release_goal is not None else self.frozen_grasp
            self.path_point = target_goal.copy()
            if self.phase_steps >= max(1, int(hcfg["open_steps"])):
                self.candidate = None
                self.frozen_grasp = None
                self.frozen_quat = None
                self.lift_goal = None
                self.release_goal = None
                self.backoff_goal = None
                self.early_backoffs = 0
                self.check_ref_local = None
                self.hold_check_ref_local = None
                self.check_lift_goal = None
                self.creep_ref_local = None
                self.creep_return_phase = None
                self.object_slip_m = None
                stepping = self._step_again(actual, object_pos)
                if stepping is not None:
                    return stepping
                self._enter("approach", actual)
                if not self._choose(object_pos, actual, robot_yaw):
                    return self._finish("reach", base_cmd)
                return ExpertCommand(
                    self.path_point + self.integral, self.target_quat, 1.0, "approach",
                    attempts=self.attempts,
                )
            return base_cmd
        if self.phase == "creep_down":
            if path_done and goal_err <= float(hcfg["pos_tol_m"]):
                self.release_goal = self.creep_down_goal.copy()
                self._enter("release", actual)
                self.path_point = self.release_goal.copy()
            return base_cmd
        if self.phase == "creep_squeeze":
            self.path_point = self.creep_down_goal.copy()
            need = max(1, round(float(hcfg["creep_squeeze_s"]) / dt))
            if self.phase_steps >= need:
                self.creep_ref_local = self._local_object(state, actual, object_pos).copy()
                resumed = self.creep_return_phase or "lift"
                if resumed in ("lift", "hold"):
                    resumed = "lift"
                self._enter(resumed, actual)
                self.creep_return_phase = None
            return base_cmd
        return None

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
            self.step_steps_total += 1
            margin = float(self.cfg["step_stop_margin_m"])
            side = abs(float(object_pos[1]))
            side_limit = float(self.cfg["good_side_m"].get(self.skill, math.inf))
            in_zone = not self._out_of_zone(object_pos)
            near_edge = low - margin <= dist <= high + margin and side <= side_limit + margin
            if in_zone or (self.stepped and near_edge) or self.step_steps_total > int(self.cfg["max_step_steps"]):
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
                forward = 0.0 if low <= dist <= high else (speed if dist > high else -speed)
                sideways = math.copysign(speed, float(object_pos[1])) if side > side_limit else 0.0
                base_lin_vel = np.array([forward, sideways], dtype=float)
                hold_pos, hold_quat = look_pose_target("floor_pick" if self.skill == "floor_pick" else "pick")
                return ExpertCommand(
                    hold_pos, hold_quat, 1.0, "step", attempts=self.attempts, base_lin_vel=base_lin_vel
                )
        if self.phase == "settle":
            # Stand still after stepping before choosing a grasp on the settled pose.
            self.step_steps_total += 1
            settle_count = max(1, round(float(self.cfg["post_step_settle_s"]) / dt))
            hold_pos, hold_quat = look_pose_target("floor_pick" if self.skill == "floor_pick" else "pick")
            cmd = ExpertCommand(hold_pos, hold_quat, 1.0, "settle", attempts=self.attempts)
            self.settle_steps_count += 1
            if self.settle_steps_count >= settle_count:
                if self._out_of_zone(object_pos) and self.step_steps_total < int(self.cfg["max_step_steps"]):
                    self._enter("step", actual)
                    self.stepped = False
                else:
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
            if self.backoff_goal is not None:
                if path_done and goal_err <= float(self.cfg["fine_pos_tol_m"]):
                    self.backoff_goal = None
                    self.path_point = actual.copy()
                return base_cmd
            grasp_live, quat_live, _start, direction = self._live_targets(state, object_pos)
            close_gap = float(np.linalg.norm(grasp_live - actual))
            trigger = float(self.chooser_cfg["grasp"]["closing_trigger_m"])
            arrived = path_done and goal_err <= float(self.cfg["fine_pos_tol_m"])
            contact = bool(np.any(np.asarray(state["finger_contact"], dtype=bool)))
            between = self._object_between_fingertips(state, actual, object_pos)
            deep = False
            if self.candidate is not None:
                threshold = min(
                    float(self.cfg["early_close_min_thickness_m"]),
                    float(self.cfg["early_close_depth_fraction"]) * float(self.candidate.hold_depth_possible_m),
                )
                deep = self._hold_depth_now(state, actual, object_pos) >= threshold - 1e-12
            if contact or arrived:
                can_close = deep and between and (contact or close_gap <= trigger + 1e-12)
                if can_close:
                    self.frozen_grasp = (actual if contact and not arrived else grasp_live).copy()
                    self.frozen_quat = quat_live.copy()
                    self._enter("close", actual)
                    return base_cmd
                self.early_backoffs += 1
                if self.early_backoffs > int(self.cfg["early_close_max_backoffs"]):
                    return self._retry_after_grasp_failure(
                        "grasp", actual, object_pos, robot_yaw, base_cmd
                    )
                # Back off 3 cm from the current pose and re-centre on the live approach line.
                gap = max(float(np.dot(grasp_live - actual, direction)), 0.0)
                self.backoff_goal = grasp_live - direction * (
                    gap + float(self.cfg["early_close_backoff_m"])
                )
            return base_cmd
        if self.phase == "close":
            if self.frozen_grasp is not None and self.frozen_quat is not None:
                self.path_point = self.frozen_grasp.copy()
                self.target_quat = self.frozen_quat.copy()
            self.close_count += 1
            if self.close_count >= int(self.cfg["close_steps"]):
                if self._grasp_ok(state):
                    self._enter("hold_wait", actual)
                    self.path_point = self.frozen_grasp.copy()
                    self.check_ref_local = None
                    self.check_lift_goal = None
                else:
                    return self._retry_after_grasp_failure(
                        "grasp", actual, object_pos, robot_yaw, base_cmd
                    )
            return base_cmd
        creep_cmd = self._creep_command(state, actual, object_pos, base_cmd, cmd_quat)
        if creep_cmd is not None:
            return creep_cmd
        hold_cmd = self._step_hold_phases(
            state, actual, base_cmd, path_done, goal_err, object_pos, robot_yaw
        )
        if hold_cmd is not None:
            return hold_cmd
        return self._step_after_grasp(state, actual, base_cmd, path_done, goal_err, object_pos)

    def _gripper_for_phase(self, phase: str) -> float:
        closed = (
            "close", "lift", "hold", "hold_wait", "check_lift", "check_wait",
            "put_down", "creep_down", "creep_squeeze",
        )
        return -1.0 if phase in closed else 1.0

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
