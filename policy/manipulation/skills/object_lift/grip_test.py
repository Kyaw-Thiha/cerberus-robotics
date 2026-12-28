"""Grip test expert: close, lift, shake gently, then finish with the slip reported."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from policy.manipulation.skills.object_lift import expert as expert_mod


class GripTestExpert(expert_mod.ObjectLiftExpert):
    """The shared lift expert with a fixed hold and a gentle sideways/up-down shake."""

    def __init__(
        self,
        expert_cfg: Mapping[str, Any],
        success_params: Mapping[str, Any],
        *,
        seed: int = 0,
        object_yaw: float = 0.0,
        yaw_mode: str = "radial",
        object_size: Any = None,
        object_shape: str | None = None,
        support_z: float | None = None,
        nominal_height: float = expert_mod.NOMINAL_BASE_HEIGHT_M,
        skill: str = "floor_pick",
        chooser_cfg: Mapping[str, Any] | None = None,
        layout: Mapping[str, Any] | None = None,
        upright_quat: Any = None,
    ) -> None:
        del layout
        cfg = dict(expert_cfg)
        cfg["good_zone_m"] = {}
        cfg["lift_margin_m"] = 0.0
        params = dict(success_params)
        params["lift_height_m"] = float(cfg["grip_test"]["lift_height_m"])
        super().__init__(
            cfg, params, seed=seed, object_yaw=object_yaw, yaw_mode=yaw_mode,
            object_size=object_size, object_shape=object_shape, support_z=support_z,
            nominal_height=nominal_height, skill=skill, chooser_cfg=chooser_cfg,
            upright_quat=upright_quat,
        )
        self._shake_s = 0.0

    def reset(self) -> None:
        super().reset()
        self._shake_s = 0.0

    def _speed(self, phase: str) -> float:
        if phase == "shake":
            return float(self.cfg["grip_test"]["shake_speed_m_s"])
        return super()._speed(phase)

    def _gripper_for_phase(self, phase: str) -> float:
        if phase == "shake":
            return -1.0
        return super()._gripper_for_phase(phase)

    def _creep_command(self, state, actual, object_pos, base_cmd, cmd_quat):
        return None

    def _timeout_tag(self) -> str:
        if self.phase in ("lift", "shake"):
            return "lift"
        return super()._timeout_tag()

    def _goal(self, state: Mapping[str, Any]):
        if self.phase == "shake" and self.lift_goal is not None:
            gcfg = self.cfg["grip_test"]
            t = self._shake_s
            w = 2.0 * math.pi * float(gcfg["shake_hz"]) * t
            offset = np.array([
                0.0,
                float(gcfg["shake_sideways_m"]) * math.sin(w),
                float(gcfg["shake_up_down_m"]) * math.sin(2.0 * w),
            ])
            quat = self.frozen_quat if self.frozen_quat is not None else self.target_quat
            return self.lift_goal + offset, quat
        return super()._goal(state)

    def _slip_now(self, state: Mapping[str, Any], actual: np.ndarray, object_pos: np.ndarray) -> float:
        if self.creep_ref_local is None:
            return 0.0
        local = self._local_object(state, actual, object_pos)
        return float(np.linalg.norm(local - self.creep_ref_local))

    def _step_after_grasp(
        self, state: Mapping[str, Any], actual: np.ndarray, base_cmd: Any,
        path_done: bool, goal_err: float, object_pos: np.ndarray,
    ):
        dt = float(self.cfg["control_dt_s"])
        slip = self._slip_now(state, actual, object_pos)
        self.object_slip_m = max(0.0 if self.object_slip_m is None else self.object_slip_m, slip)
        self.last_hold_depth_m = self._hold_depth_now(state, actual, object_pos)
        if not self._grasp_ok(state):
            return self._finish("drop", base_cmd)
        slip_max = float(self.cfg["hold_check_slip_max_m"])
        if slip > slip_max:
            return self._finish("slip", base_cmd)
        if self.phase == "lift":
            if path_done and goal_err <= float(self.cfg["pos_tol_m"]):
                self._enter("shake", actual)
                self._shake_s = 0.0
            return base_cmd
        if self.phase == "shake":
            self._shake_s += dt
            if self._shake_s >= float(self.cfg["grip_test"]["shake_time_s"]):
                return self._finish(None, base_cmd, success=True)
            return base_cmd
        raise RuntimeError(f"unknown phase {self.phase!r}")


def _default_params(skill: str) -> dict[str, Any]:
    if skill == "pick_place":
        from policy.manipulation.skills.pick_place import success as skill_success

        params = skill_success.load_strict_success()
        params["max_grasp_distance_m"] = float(params["held_dist_tol_m"])
        params["hold_time_s"] = float(params["rest_time_s"])
        return params
    if skill == "counter_pick":
        from policy.manipulation.skills.counter_pick import success as skill_success
    else:
        from policy.manipulation.skills.floor_pick import success as skill_success
    return skill_success.load_strict_success()


def make_grip_test_expert(
    expert_cfg: Mapping[str, Any],
    params: Mapping[str, Any] | None,
    *,
    seed: int = 0,
    object_yaw: float = 0.0,
    object_size: Any = None,
    object_shape: str | None = None,
    support_z: float | None = None,
    nominal_height: float = expert_mod.NOMINAL_BASE_HEIGHT_M,
    skill: str = "floor_pick",
    chooser_cfg: Mapping[str, Any] | None = None,
    layout: Mapping[str, Any] | None = None,
    upright_quat: Any = None,
) -> GripTestExpert:
    yaw_mode = "narrow_side" if skill == "counter_pick" else "radial"
    if layout is not None:
        try:
            from policy.manipulation.demo_collection import scenes

            spec = scenes.OBJECT_SPECS.get(str(layout.get("object", "")))
            if spec is not None:
                yaw_mode = str(spec["grasp_yaw_mode"])
        except Exception:  # noqa: BLE001 - layout only improves the yaw mode choice
            pass
    success_params = _default_params(skill) if params is None else params
    return GripTestExpert(
        expert_cfg, success_params, seed=seed, object_yaw=object_yaw, yaw_mode=yaw_mode,
        object_size=object_size, object_shape=object_shape, support_z=support_z,
        nominal_height=nominal_height, skill=skill, chooser_cfg=chooser_cfg, layout=layout,
        upright_quat=upright_quat,
    )
