"""Scripted-expert and replay baselines for the eval harness (pure numpy; sim injected)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from policy.manipulation.datasets.obs_spec import (
    load_observation_spec,
    quat_conjugate,
    quat_mul,
)
from policy.manipulation.go2_arx5_stack.waypoints import (
    PickPlaceConfig,
    ScriptedPickPlace,
)
from policy.manipulation.skills.pick_place.success import load_strict_success

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_CONFIG_PATH = _REPO_ROOT / "configs" / "pick_place_demos.yaml"


def axis_angle_from_quat(q: np.ndarray) -> np.ndarray:
    """Axis-angle vector for an xyzw quaternion (shortest rotation)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n == 0.0:
        return np.zeros(3)
    q = q / n
    if q[3] < 0.0:
        q = -q
    w = float(np.clip(q[3], -1.0, 1.0))
    xyz_norm = float(np.linalg.norm(q[:3]))
    if xyz_norm < 1e-12:
        return np.zeros(3)
    angle = 2.0 * math.atan2(xyz_norm, w)
    return (q[:3] / xyz_norm) * angle


def yaw_from_quat(q: np.ndarray) -> float:
    x, y, z, w = [float(v) for v in np.asarray(q, dtype=np.float64)]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_axis_angle(axis: Sequence[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n == 0.0:
        return np.asarray([0.0, 0.0, 0.0, 1.0])
    a = a / n
    s = math.sin(angle / 2.0)
    return np.asarray([a[0] * s, a[1] * s, a[2] * s, math.cos(angle / 2.0)], dtype=np.float64)


DEFAULT_PRE_SETTLE_STEPS = 10  # scripts/arena_mimic_go2_arx5.py record --pre_settle_steps default
DEFAULT_BASE_XY = (1.5, -2.6)  # emb.DEFAULT_ROBOT_XY (kitchen frame; only used by nonzero forward offsets)


def offset_targets_forward(
    pick_pos: Sequence[float],
    place_pos: Sequence[float],
    base_xy: Sequence[float] = DEFAULT_BASE_XY,
    grasp_forward_offset_m: float = 0.0,
    place_forward_offset_m: float = 0.0,
) -> tuple[list[float], list[float]]:
    """Same target shift as scripts/arena_mimic_go2_arx5.py:offset_targets_forward (pure)."""
    pick = [float(v) for v in pick_pos]
    place = [float(v) for v in place_pos]
    grasp = float(grasp_forward_offset_m or 0.0)
    place_off = float(place_forward_offset_m or 0.0)
    if grasp == 0.0 and place_off == 0.0:
        return pick, place
    dx = pick[0] - float(base_xy[0])
    dy = pick[1] - float(base_xy[1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-12:
        return pick, place
    ux, uy = dx / norm, dy / norm
    if grasp:
        pick = [pick[0] - grasp * ux, pick[1] - grasp * uy, pick[2]]
        place = [place[0] - grasp * ux, place[1] - grasp * uy, place[2]]
    if place_off:
        place = [place[0] - place_off * ux, place[1] - place_off * uy, place[2]]
    return pick, place


class ScriptedExpertPolicy:
    """The pre-registered scripted pick_place expert driven through the same eval harness.

    Mirrors scripts/arena_mimic_go2_arx5.py ``record``: after every episode reset the expert holds the
    recorder's ``--pre_settle_steps`` (zero pose delta, gripper open) steps BEFORE reading the reset
    observation and planning. Those steps let the spawned cube drop onto the riser and let the env refresh
    the end-effector sensor buffers (FrameTransformer updates in ``scene.update`` during ``env.step``, not on
    reset); planning from the un-settled reset obs gave the wrong eef_quat/cube z and caused no_grasp.
    """

    uses_raw_obs = True

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        control_dt: float | None = None,
        pre_settle_steps: int | None = None,
        strict_place_flow: bool = True,
    ) -> None:
        path = Path(config_path) if config_path is not None else DEMO_CONFIG_PATH
        cfg = yaml.safe_load(path.read_text()) or {}
        spec = load_observation_spec()
        strict = load_strict_success()
        rec_cfg = cfg.get("recorder", {}) or {}
        pf = rec_cfg.get("place_fix", {}) or {}
        scoring = cfg.get("scoring", {}) or {}
        plate_size = scoring.get("plate_size_m", [0.10, 0.10])
        dt = float(control_dt if control_dt is not None else spec["env"]["control_dt_s"])
        self.object_height = float(scoring.get("object_height_m", 0.04))
        self.grasp_yaw_offset_deg = float(pf.get("grasp_yaw_deg", 0.0))
        self.grasp_pitch_deg = float(pf.get("grasp_pitch_deg", 90.0))
        self.grasp_forward_offset_m = float(pf.get("grasp_forward_offset_m", 0.0))
        self.place_forward_offset_m = float(pf.get("place_forward_offset_m", 0.0))
        self.base_xy = tuple(float(v) for v in (pf.get("robot_xy") or DEFAULT_BASE_XY))
        self.strict_place_flow = bool(pf.get("strict_place_flow", strict_place_flow))
        if pre_settle_steps is None:
            pre_settle_steps = int(rec_cfg.get("pre_settle_steps", DEFAULT_PRE_SETTLE_STEPS))
        if int(pre_settle_steps) < 0:
            raise ValueError(f"pre_settle_steps must be >= 0, got {pre_settle_steps!r}")
        self.pre_settle_steps = int(pre_settle_steps)
        config_kwargs: dict[str, Any] = {}
        if pf.get("hover_height") is not None:
            config_kwargs["hover_height"] = float(pf["hover_height"])
        if pf.get("max_phase_steps") is not None:
            config_kwargs["max_phase_steps"] = int(pf["max_phase_steps"])
        if pf.get("close_pause_steps") is not None:
            config_kwargs["close_pause_steps"] = int(pf["close_pause_steps"])
        if pf.get("open_pause_steps") is not None:
            config_kwargs["open_pause_steps"] = int(pf["open_pause_steps"])
        if pf.get("place_margin") is not None:
            config_kwargs["place_margin"] = float(pf["place_margin"])
        if pf.get("place_rot_tol") is not None:
            config_kwargs["place_rot_tol"] = float(pf["place_rot_tol"])
        self.config = PickPlaceConfig(
            cube_size=self.object_height,
            grasp_z_offset=float(pf.get("pick_center_dz", 0.0)),
            control_dt=dt,
            hold_mode=str(pf.get("hold", "as_run")),
            lift_speed_m_s=float(pf.get("lift_speed_m_s", 0.10)),
            lift_speed_scale=float(pf.get("lift_speed_scale", 1.0)),
            settle_delay_s=float(pf.get("settle_delay_s", 0.0)),
            descend_place_speed_scale=float(pf.get("descend_place_speed_scale", 1.0)),
            place_hold_steps=int(pf.get("place_hold_steps", 0)),
            strict_place_flow=self.strict_place_flow,
            strict_place_half_extents_m=(
                float(plate_size[0]) / 2.0,
                float(plate_size[1]) / 2.0,
            ),
            strict_place_z_tol_m=float(strict.get("place_z_tol_m", 0.015)),
            **config_kwargs,
        )
        self.strict_rest_s = float(strict.get("rest_time_s", 1.0))
        self._slots: dict[int, dict[str, Any]] = {}
        self._settle_remaining: dict[int, int] = {}

    def reset_slots(self, slot_indices: Sequence[int], seeds: Sequence[int] | None = None) -> None:
        for idx in slot_indices:
            slot = int(idx)
            self._slots.pop(slot, None)
            if self.pre_settle_steps > 0:
                self._settle_remaining[slot] = self.pre_settle_steps
            else:
                self._settle_remaining.pop(slot, None)

    def effective_spec(self) -> dict[str, Any]:
        """Flags the expert actually runs with (for the harness start audit log)."""
        c = self.config
        return {
            "policy": "scripted_expert",
            "cube_size": c.cube_size,
            "hover_height": c.hover_height,
            "grasp_z_offset": c.grasp_z_offset,
            "place_margin": c.place_margin,
            "control_dt": c.control_dt,
            "hold_mode": c.hold_mode,
            "lift_speed_m_s": c.lift_speed_m_s,
            "lift_speed_scale": c.lift_speed_scale,
            "settle_delay_s": c.settle_delay_s,
            "descend_place_speed_scale": c.descend_place_speed_scale,
            "place_hold_steps": c.place_hold_steps,
            "max_phase_steps": c.max_phase_steps,
            "close_pause_steps": c.close_pause_steps,
            "open_pause_steps": c.open_pause_steps,
            "grasp_yaw_deg": self.grasp_yaw_offset_deg,
            "grasp_pitch_deg": self.grasp_pitch_deg,
            "grasp_forward_offset_m": self.grasp_forward_offset_m,
            "place_forward_offset_m": self.place_forward_offset_m,
            "strict_place_flow": c.strict_place_flow,
            "strict_place_half_extents_m": list(c.strict_place_half_extents_m),
            "strict_place_z_tol_m": c.strict_place_z_tol_m,
            "strict_rest_s": self.strict_rest_s,
            "pre_settle_steps": self.pre_settle_steps,
        }

    def _init_slot(self, slot: int, raw_obs: Mapping[str, Any]) -> None:
        cube_pos = np.asarray(raw_obs["cube_pos"])[slot].astype(np.float64)
        plate_center = np.asarray(raw_obs["plate_center"])[slot].astype(np.float64)
        eef_quat = np.asarray(raw_obs["eef_quat"])[slot].astype(np.float64)
        yaw_deg = raw_obs.get("object_yaw_deg")
        if yaw_deg is not None:
            yaw = math.radians(float(np.asarray(yaw_deg).reshape(-1)[slot]))
        else:
            cube_quat = raw_obs.get("cube_quat")
            if cube_quat is not None:
                yaw = yaw_from_quat(np.asarray(cube_quat)[slot])
            else:
                cube_pose = raw_obs.get("cube_pose")
                if cube_pose is None:
                    raise ValueError("scripted_expert needs object_yaw_deg or cube_quat/cube_pose in raw obs")
                yaw = yaw_from_quat(np.asarray(cube_pose)[slot][3:7])
        q_yaw = quat_from_axis_angle((0.0, 0.0, 1.0), yaw + math.radians(self.grasp_yaw_offset_deg))
        q_pitch = quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(self.grasp_pitch_deg))
        q_des = quat_mul(quat_mul(q_yaw, q_pitch), eef_quat)
        machine = ScriptedPickPlace(self.config)
        place_pos = (
            float(plate_center[0]),
            float(plate_center[1]),
            float(plate_center[2]) - self.object_height / 2.0,
        )
        pick_pos, place_pos = offset_targets_forward(
            cube_pos,
            place_pos,
            self.base_xy,
            grasp_forward_offset_m=self.grasp_forward_offset_m,
            place_forward_offset_m=self.place_forward_offset_m,
        )
        machine.reset(pick_pos=tuple(float(v) for v in pick_pos), place_pos=tuple(float(v) for v in place_pos))
        self._slots[slot] = {"machine": machine, "q_des": q_des}

    def __call__(self, raw_obs: Mapping[str, Any]) -> np.ndarray:
        batch = len(np.asarray(raw_obs["eef_pos"]))
        actions = np.zeros((batch, 7), dtype=np.float32)
        actions[:, 6] = 1.0  # hold: zero pose delta, gripper open (same as the recorder's pre-settle hold)
        for slot in range(batch):
            pending = self._settle_remaining.get(slot, 0)
            if pending > 0:
                self._settle_remaining[slot] = pending - 1
                continue
            if slot not in self._slots:
                self._init_slot(slot, raw_obs)
            state = self._slots[slot]
            machine: ScriptedPickPlace = state["machine"]
            eef_pos = np.asarray(raw_obs["eef_pos"])[slot].astype(np.float64)
            eef_quat = np.asarray(raw_obs["eef_quat"])[slot].astype(np.float64)
            rot_err = axis_angle_from_quat(quat_mul(state["q_des"], quat_conjugate(eef_quat)))
            cube_pos = raw_obs.get("cube_pos")
            act = machine.step(
                tuple(float(v) for v in eef_pos),
                tuple(float(v) for v in rot_err),
                cube_pos=tuple(float(v) for v in np.asarray(cube_pos)[slot]) if cube_pos is not None else None,
            )
            actions[slot] = np.asarray(act.as_list(), dtype=np.float32)
        return actions


class ReplayPolicy:
    """Replay recorded demonstrator actions per seed (requires initial state reset by the env adapter)."""

    uses_raw_obs = True

    def __init__(self, actions_by_seed: Mapping[int, np.ndarray], *, hold_open: bool = True) -> None:
        self.actions_by_seed = {int(k): np.asarray(v, dtype=np.float32) for k, v in actions_by_seed.items()}
        self.hold_open = hold_open
        self._slots: dict[int, dict[str, Any]] = {}
        for seed, arr in self.actions_by_seed.items():
            if arr.ndim != 2 or arr.shape[1] != 7:
                raise ValueError(f"replay actions for seed {seed} must be (T,7), got {arr.shape}")

    def reset_slots(self, slot_indices: Sequence[int], seeds: Sequence[int] | None = None) -> None:
        if seeds is None:
            raise ValueError("ReplayPolicy.reset_slots requires seeds")
        for slot, seed in zip(slot_indices, seeds, strict=True):
            self._slots[int(slot)] = {"seed": int(seed), "step": 0}

    def __call__(self, raw_obs: Mapping[str, Any]) -> np.ndarray:
        batch = len(np.asarray(raw_obs["eef_pos"]))
        actions = np.zeros((batch, 7), dtype=np.float32)
        if self.hold_open:
            actions[:, 6] = 1.0
        for slot in range(batch):
            state = self._slots.get(slot)
            if state is None:
                continue
            arr = self.actions_by_seed.get(state["seed"])
            if arr is not None and state["step"] < len(arr):
                actions[slot] = arr[state["step"]]
            state["step"] += 1
        return actions


def load_replay_episodes(hdf5_path: str | Path, spec: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Load actions + initial_state per demo from the HDF5 for replay (h5py imported lazily)."""
    import h5py

    from policy.manipulation.datasets.vision_dataset import (
        _dataset_array,
        _demo_sort_key,
        read_initial_state,
    )

    spec = spec or load_observation_spec()
    episodes: list[dict[str, Any]] = []
    with h5py.File(hdf5_path, "r") as f:
        data = f["data"]
        for name in sorted((k for k in data if k.startswith("demo")), key=_demo_sort_key):
            ep = data[name]
            actions = _dataset_array(ep["actions"]).astype(np.float32)
            initial_state = None
            if "initial_state" in ep:
                initial_state = read_initial_state(ep["initial_state"])
            episodes.append({"demo": name, "actions": actions, "initial_state": initial_state})
    return episodes


def select_initial_states(
    episodes: Sequence[Mapping[str, Any]],
    demo_indices: Sequence[int],
    seeds: Sequence[int],
) -> dict[int, Any]:
    """Map each seed to the recorded initial_state of the matching demo index."""
    if len(demo_indices) != len(seeds):
        raise ValueError(f"need one demo index per seed: got {len(demo_indices)} demos for {len(seeds)} seeds")
    selected: dict[int, Any] = {}
    for seed, demo_idx in zip(seeds, demo_indices, strict=True):
        idx = int(demo_idx)
        if idx < 0 or idx >= len(episodes):
            raise ValueError(f"demo index {idx} out of range for {len(episodes)} episodes")
        initial_state = episodes[idx].get("initial_state")
        if initial_state is not None:
            selected[int(seed)] = initial_state
    return selected


def replay_maps(
    episodes: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
) -> tuple[dict[int, np.ndarray], dict[int, Any]]:
    """Map shared eval seeds (by index) to recorded episode actions and initial states."""
    actions_by_seed: dict[int, np.ndarray] = {}
    initial_by_seed: dict[int, Any] = {}
    for i, seed in enumerate(seeds):
        ep = episodes[i % len(episodes)]
        actions_by_seed[int(seed)] = ep["actions"]
        if ep.get("initial_state") is not None:
            initial_by_seed[int(seed)] = ep["initial_state"]
    return actions_by_seed, initial_by_seed
