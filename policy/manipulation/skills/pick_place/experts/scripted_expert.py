"""Scripted pick-and-place expert: shares approach, descend, close and retry with object_lift."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from policy.manipulation.skills.object_lift import expert as lift_expert

PickPlaceCommand = lift_expert.ExpertCommand


class PickPlaceExpert(lift_expert.ObjectLiftExpert):
    """Pick with the shared chooser/close state machine, then place on the plate."""

    def __init__(
        self,
        expert_cfg: Mapping[str, Any],
        success_params: Mapping[str, Any],
        *,
        seed: int = 0,
        object_yaw: float = 0.0,
        object_size: Any = (0.04, 0.04, 0.04),
        nominal_height: float = 0.38,
        support_z: float = -0.08,
        obstacles: Any = (),
        chooser_cfg: Mapping[str, Any] | None = None,
        upright_quat: Any = None,
    ) -> None:
        self.pp_params = dict(success_params)
        adapted = dict(success_params)
        adapted.setdefault("max_grasp_distance_m", float(success_params["held_dist_tol_m"]))
        adapted.setdefault("hold_time_s", float(success_params["rest_time_s"]))
        super().__init__(
            expert_cfg, adapted, seed=seed, object_yaw=object_yaw, yaw_mode="radial",
            object_size=object_size, object_shape="box", support_z=support_z,
            obstacles=obstacles, nominal_height=nominal_height, skill="pick_place",
            chooser_cfg=chooser_cfg, upright_quat=upright_quat,
        )

    def reset(self) -> None:
        super().reset()
        self.phase = "approach"
        self.open_count = 0
        self.settle_s = 0.0
        self.place_goal: np.ndarray | None = None

    def _enter(self, phase: str, actual: np.ndarray) -> None:
        super()._enter(phase, actual)
        if phase == "open":
            self.open_count = 0

    def _speed(self, phase: str) -> float:
        table = {
            "move": "approach_speed_m_s",
            "place_descend": "descend_speed_m_s",
            "retreat": "lift_speed_m_s",
            "open": None,
            "rest": None,
        }
        if phase in table:
            key = table[phase]
            return 0.0 if key is None else float(self.cfg[key])
        return super()._speed(phase)

    def _gripper_for_phase(self, phase: str) -> float:
        if phase in ("move", "place_descend"):
            return -1.0
        if phase in ("open", "retreat", "rest"):
            return 1.0
        return super()._gripper_for_phase(phase)

    def _goal(self, state: Mapping[str, Any]):
        if self.phase in (
            "approach", "descend", "close", "lift", "hold_wait", "check_lift",
            "check_wait", "put_down", "release", "creep_down", "creep_squeeze",
        ):
            return super()._goal(state)
        cand = self.candidate
        assert cand is not None
        quat = self.frozen_quat if self.frozen_quat is not None else cand.quat
        plate = np.asarray(state["plate_center"], dtype=float)
        if self.place_goal is None:
            release_clearance = 0.005  # m above the object half-height
            self.place_goal = np.array(
                [
                    plate[0], plate[1],
                    plate[2] + 0.5 * float(self.object_size[2]) + release_clearance,
                ]
            )
        assert self.lift_goal is not None
        if self.phase == "move":
            return np.array([self.place_goal[0], self.place_goal[1], self.lift_goal[2]]), quat
        if self.phase == "retreat":
            return self.place_goal + np.array([0.0, 0.0, 0.06]), quat  # 6 cm above release
        return self.place_goal, quat

    def _timeout_tag(self) -> str:
        if self.phase == "close":
            return "grasp"
        if self.phase in (
            "lift", "move", "place_descend", "open", "retreat", "rest", "hold_wait",
            "check_lift", "check_wait", "put_down", "release", "creep_down", "creep_squeeze",
        ):
            return "lift"
        return "reach"

    def _step_after_grasp(
        self, state: Mapping[str, Any], actual: np.ndarray, base_cmd: Any,
        path_done: bool, goal_err: float, object_pos: np.ndarray,
    ):
        dt = float(self.cfg["control_dt_s"])
        pos_tol = float(self.cfg["pos_tol_m"])
        if self.phase == "lift":
            if not self._grasp_ok(state):
                return self._finish("drop", base_cmd)
            lift_height = float(self.pp_params["lift_height_m"])
            lifted_enough = float(object_pos[2]) - float(self.start_object_z) >= lift_height - 1e-6
            if path_done and (goal_err <= pos_tol or lifted_enough):
                self._enter("move", actual)
            return base_cmd
        if self.phase in ("move", "place_descend"):
            if not self._grasp_ok(state):
                return self._finish("drop", base_cmd)
            if self.phase == "move":
                self.blocked_s = 0.0
            elif path_done:
                self.blocked_s += dt  # a tilted cube reaches the plate before the hand reaches its goal
            if path_done and (goal_err <= pos_tol or self.blocked_s >= float(self.cfg["place_wait_s"])):
                self._enter("place_descend" if self.phase == "move" else "open", actual)
            return base_cmd
        if self.phase == "open":
            self.open_count += 1
            if self.open_count >= int(self.cfg.get("open_steps", 10)):
                self._enter("retreat", actual)
            return base_cmd
        if self.phase == "retreat":
            if path_done and goal_err <= pos_tol:
                self._enter("rest", actual)
            return base_cmd
        if self.phase == "rest":
            self.settle_s += dt
            target = float(self.pp_params["rest_time_s"]) + float(self.cfg["hold_margin_s"])
            if self.settle_s >= target:
                return self._finish(None, base_cmd, success=True)
            return base_cmd
        raise RuntimeError(f"unknown phase {self.phase!r}")
