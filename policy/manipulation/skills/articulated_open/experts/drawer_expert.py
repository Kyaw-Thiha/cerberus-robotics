"""Scripted drawer expert: handle-frame waypoint state machine emitting the env's 10-D actions.

Current env action interface (env_cfg.ActionsCfg) is absolute arm joint targets + binary gripper
(plus 3 zero base-velocity slots). The expert solves the desired TCP pose in the handle frame with
the pure-numpy ARX5 IK and rate-limits the commanded joint targets. Pure Python/numpy; simulator
execution is UNTESTED IN SIMULATOR (unit tests cover waypoint math and phase transitions).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).with_name("drawer_expert.yaml")
ACTION_DIM = 10
ARM_JOINTS = 6
GRIPPER_OPEN = 1.0
GRIPPER_CLOSE = -1.0
# ARX5 eef_link basis -> Lab EE frame basis (EE x = -ARX5 y, EE y = -ARX5 z, EE z = ARX5 x).
EE_FRAME_ROT = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
)


class ExpertPhase(str, Enum):
    PREGRASP = "pregrasp"
    APPROACH = "approach"
    CLOSE = "close"
    PULL = "pull"
    RELEASE = "release"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class DrawerExpertConfig:
    approach_offset_m: float = 0.10
    grasp_height_m: float = 0.0
    pull_target_fraction: float = 0.50
    approach_speed_m_s: float = 0.08
    pull_speed_m_s: float = 0.05
    close_steps: int = 15
    release_steps: int = 10
    max_phase_steps: int = 400
    waypoint_tolerance_m: float = 0.008
    max_pull_m: float = 0.24
    ik_iterations: int = 120
    max_joint_step_rad: float = 0.08
    drawer_axis_in_handle_frame: tuple[float, float, float] = (0.0, 0.0, -1.0)

    def __post_init__(self) -> None:
        for name in (
            "approach_offset_m",
            "approach_speed_m_s",
            "pull_speed_m_s",
            "waypoint_tolerance_m",
            "max_pull_m",
            "max_joint_step_rad",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"expert.{name} must be > 0, got {value!r}")
        if not math.isfinite(float(self.grasp_height_m)):
            raise ValueError("expert.grasp_height_m must be finite")
        if not (0.0 < float(self.pull_target_fraction) < 1.0):
            raise ValueError("expert.pull_target_fraction must be in (0, 1)")
        for name in ("close_steps", "release_steps", "max_phase_steps", "ik_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"expert.{name} must be a positive int, got {value!r}")
        axis = np.asarray(self.drawer_axis_in_handle_frame, dtype=np.float64)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 1e-9:
            raise ValueError(
                f"expert.drawer_axis_in_handle_frame must be a non-zero 3-vector, got {axis!r}"
            )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> DrawerExpertConfig:
        cfg_path = CONFIG_PATH if path is None else Path(path)
        with cfg_path.open(encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        if not isinstance(doc, Mapping) or not isinstance(doc.get("expert"), Mapping):
            raise ValueError(f"{cfg_path}: missing 'expert' mapping")
        raw = dict(doc["expert"])
        if "drawer_axis_in_handle_frame" in raw:
            axis = raw["drawer_axis_in_handle_frame"]
            if isinstance(axis, (str, bytes)) or not isinstance(axis, Sequence) or len(axis) != 3:
                raise ValueError("expert.drawer_axis_in_handle_frame must be a 3-item list")
            raw["drawer_axis_in_handle_frame"] = tuple(float(v) for v in axis)
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"{cfg_path}: unknown expert keys {unknown}")
        return cls(**raw)


@dataclass
class DrawerObservation:
    ee_pos: np.ndarray
    arm_q: np.ndarray
    handle_pos: np.ndarray
    handle_quat_xyzw: np.ndarray
    joint_fraction: float
    root_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    root_quat_xyzw: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))


def quat_to_matrix_xyzw(quat: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0.0:
        raise ValueError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def desired_ee_rotation(handle_quat_xyzw: Sequence[float]) -> np.ndarray:
    """Lab EE orientation aligned to the handle: EE x = -handle_y, EE y = handle_z, EE z = -handle_x."""
    h = quat_to_matrix_xyzw(handle_quat_xyzw)
    r = np.column_stack([-h[:, 1], h[:, 2], -h[:, 0]])
    if not np.isfinite(r).all():
        raise ValueError("non-finite handle rotation")
    return r


class DrawerExpert:
    """Waypoint machine: pre-grasp outward, approach, close, pull to target fraction, release."""

    def __init__(
        self,
        cfg: DrawerExpertConfig | None = None,
        *,
        ik_solver: Callable[..., tuple[np.ndarray, dict[str, Any]]] | None = None,
    ) -> None:
        self.cfg = cfg or DrawerExpertConfig.from_yaml()
        self._ik_solver = ik_solver or self._default_ik_solver
        self.phase = ExpertPhase.PREGRASP
        self._phase_steps = 0
        self._lock_steps = 0
        self._failed_reason: str | None = None
        self._outward = np.zeros(3)
        self._grasp_target = np.zeros(3)
        self._pregrasp_target = np.zeros(3)
        self._ee_des_rot = np.eye(3)
        self._virtual_pos = np.zeros(3)
        self._cmd_arm = np.zeros(ARM_JOINTS)
        self._pull_start = np.zeros(3)
        self._last_ik: dict[str, Any] = {}
        self._handle_quat = np.array([0.0, 0.0, 0.0, 1.0])

    def reset(self, obs: DrawerObservation) -> None:
        self.phase = ExpertPhase.PREGRASP
        self._phase_steps = 0
        self._lock_steps = 0
        self._failed_reason = None
        handle_pos = np.asarray(obs.handle_pos, dtype=np.float64).reshape(3)
        self._handle_quat = np.asarray(obs.handle_quat_xyzw, dtype=np.float64).reshape(4)
        h = quat_to_matrix_xyzw(self._handle_quat)
        axis = np.asarray(self.cfg.drawer_axis_in_handle_frame, dtype=np.float64)
        outward = h @ (axis / np.linalg.norm(axis))
        self._outward = outward / max(np.linalg.norm(outward), 1e-9)
        self._ee_des_rot = desired_ee_rotation(self._handle_quat)
        grasp = handle_pos + h[:, 1] * float(self.cfg.grasp_height_m)
        self._grasp_target = grasp
        self._pregrasp_target = grasp + self._outward * float(self.cfg.approach_offset_m)
        self._virtual_pos = np.asarray(obs.ee_pos, dtype=np.float64).reshape(3).copy()
        self._cmd_arm = np.asarray(obs.arm_q, dtype=np.float64).reshape(ARM_JOINTS).copy()
        self._pull_start = self._virtual_pos.copy()
        self._last_ik = {}

    @property
    def failed_reason(self) -> str | None:
        return self._failed_reason

    def _ik(self, target_world: np.ndarray, obs: DrawerObservation) -> tuple[np.ndarray, dict[str, Any]]:
        target_world = np.asarray(target_world, dtype=np.float64).reshape(3)
        root_pos = np.asarray(obs.root_pos, dtype=np.float64).reshape(3)
        root_rot = quat_to_matrix_xyzw(obs.root_quat_xyzw)
        r_arx_world = self._ee_des_rot @ EE_FRAME_ROT.T
        pos_local = root_rot.T @ (target_world - root_pos)
        r_local = root_rot.T @ r_arx_world
        q0 = np.asarray(obs.arm_q, dtype=np.float64).reshape(ARM_JOINTS)
        return self._ik_solver(pos_local, r_local, q0, self.cfg.ik_iterations)

    def _default_ik_solver(
        self, pos_local: np.ndarray, r_local: np.ndarray, q0: np.ndarray, iterations: int
    ) -> tuple[np.ndarray, dict[str, Any]]:
        from policy.manipulation.go2_arx5_stack.place_margin import (
            load_chain,
            quat_from_matrix,
            solve_ik,
        )

        kin = _cached_chain(load_chain)
        q, info = solve_ik(
            kin,
            pos_local,
            quat_from_matrix(r_local),
            q0,
            iterations=int(iterations),
        )
        return np.asarray(q, dtype=np.float64), dict(info)

    def _advance_phase(self) -> None:
        order = (
            ExpertPhase.PREGRASP,
            ExpertPhase.APPROACH,
            ExpertPhase.CLOSE,
            ExpertPhase.PULL,
            ExpertPhase.RELEASE,
            ExpertPhase.DONE,
        )
        idx = order.index(self.phase) + 1
        if idx < len(order):
            self.phase = order[idx]
            self._phase_steps = 0
            self._lock_steps = 0
        if self.phase is ExpertPhase.PULL:
            self._pull_start = self._virtual_pos.copy()

    def _fail(self, reason: str) -> None:
        self.phase = ExpertPhase.FAILED
        self._failed_reason = reason

    def _move_virtual(self, goal: np.ndarray, speed: float, dt: float) -> None:
        delta = np.asarray(goal, dtype=np.float64) - self._virtual_pos
        dist = float(np.linalg.norm(delta))
        step = float(speed) * float(dt)
        if dist <= step:
            self._virtual_pos = np.asarray(goal, dtype=np.float64).copy()
        elif dist > 1e-12:
            self._virtual_pos = self._virtual_pos + delta * (step / dist)

    def act(self, obs: DrawerObservation, *, dt: float = 0.05) -> tuple[np.ndarray, dict[str, Any]]:
        if dt <= 0.0 or not math.isfinite(float(dt)):
            raise ValueError(f"dt must be > 0, got {dt!r}")
        if self.phase is ExpertPhase.FAILED:
            return self._action(GRIPPER_OPEN), self._info(obs)

        ee_pos = np.asarray(obs.ee_pos, dtype=np.float64).reshape(3)
        measured_dist = float(np.linalg.norm(obs.ee_pos - self._pregrasp_target))
        speed = float(self.cfg.approach_speed_m_s)

        if self.phase is ExpertPhase.PREGRASP:
            self._move_virtual(self._pregrasp_target, speed, dt)
            tol = float(self.cfg.waypoint_tolerance_m)
            virtual_done = float(np.linalg.norm(self._virtual_pos - self._pregrasp_target)) <= 1e-6
            if virtual_done and measured_dist <= tol:
                self._advance_phase()
        elif self.phase is ExpertPhase.APPROACH:
            self._move_virtual(self._grasp_target, speed, dt)
            tol = float(self.cfg.waypoint_tolerance_m)
            virtual_done = float(np.linalg.norm(self._virtual_pos - self._grasp_target)) <= 1e-6
            if virtual_done and float(np.linalg.norm(ee_pos - self._grasp_target)) <= tol:
                self._advance_phase()
        elif self.phase is ExpertPhase.CLOSE:
            self._move_virtual(self._grasp_target, speed, dt)
            self._lock_steps += 1
            if self._lock_steps >= int(self.cfg.close_steps):
                self._advance_phase()
        elif self.phase is ExpertPhase.PULL:
            fraction = float(obs.joint_fraction)
            if fraction >= float(self.cfg.pull_target_fraction) - 1e-9:
                self._advance_phase()
            else:
                pulled = float(np.dot(self._virtual_pos - self._pull_start, self._outward))
                if pulled >= float(self.cfg.max_pull_m):
                    self._fail(
                        f"max_pull_m {self.cfg.max_pull_m} reached at joint_fraction={fraction:.4f}"
                    )
                else:
                    self._virtual_pos = (
                        self._virtual_pos + self._outward * float(self.cfg.pull_speed_m_s) * dt
                    )
        elif self.phase is ExpertPhase.RELEASE:
            self._lock_steps += 1
            if self._lock_steps >= int(self.cfg.release_steps):
                self._advance_phase()
        if self.phase not in (ExpertPhase.DONE, ExpertPhase.FAILED):
            self._phase_steps += 1
            if self._phase_steps > int(self.cfg.max_phase_steps):
                self._fail(f"phase {self.phase.value} exceeded max_phase_steps")
        # Gripper command follows the post-transition phase so release opens on the first release step.
        gripper = GRIPPER_CLOSE if self.phase in (ExpertPhase.CLOSE, ExpertPhase.PULL) else GRIPPER_OPEN

        q_ik, ik_info = self._ik(self._virtual_pos, obs)
        self._last_ik = ik_info
        if self.phase not in (ExpertPhase.FAILED, ExpertPhase.DONE):
            delta = np.clip(
                q_ik - self._cmd_arm,
                -float(self.cfg.max_joint_step_rad),
                float(self.cfg.max_joint_step_rad),
            )
            self._cmd_arm = self._cmd_arm + delta
        return self._action(gripper), self._info(obs)

    def _action(self, gripper: float) -> np.ndarray:
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        action[:ARM_JOINTS] = self._cmd_arm.astype(np.float32)
        action[ARM_JOINTS] = float(gripper)
        return action

    def _info(self, obs: DrawerObservation) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "failed_reason": self._failed_reason,
            "virtual_pos": self._virtual_pos.copy(),
            "pregrasp_target": self._pregrasp_target.copy(),
            "grasp_target": self._grasp_target.copy(),
            "outward": self._outward.copy(),
            "cmd_arm": self._cmd_arm.copy(),
            "ik": dict(self._last_ik),
            "ee_goal_distance": float(np.linalg.norm(obs.ee_pos - self._virtual_pos)),
        }


_CHAIN_CACHE: dict[str, Any] = {}


def _cached_chain(loader: Callable[..., Any]) -> Any:
    if "kin" not in _CHAIN_CACHE:
        _CHAIN_CACHE["kin"] = loader()
    return _CHAIN_CACHE["kin"]


__all__ = [
    "ACTION_DIM",
    "CONFIG_PATH",
    "EE_FRAME_ROT",
    "DrawerExpert",
    "DrawerExpertConfig",
    "DrawerObservation",
    "ExpertPhase",
    "desired_ee_rotation",
    "quat_to_matrix_xyzw",
]
