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


class ScriptedExpertPolicy:
    """The pre-registered scripted pick_place expert driven through the same eval harness."""

    uses_raw_obs = True

    def __init__(self, *, config_path: str | Path | None = None, control_dt: float | None = None) -> None:
        path = Path(config_path) if config_path is not None else DEMO_CONFIG_PATH
        cfg = yaml.safe_load(path.read_text()) or {}
        spec = load_observation_spec()
        strict = load_strict_success()
        pf = cfg.get("recorder", {}).get("place_fix", {})
        scoring = cfg.get("scoring", {})
        plate_size = scoring.get("plate_size_m", [0.10, 0.10])
        dt = float(control_dt if control_dt is not None else spec["env"]["control_dt_s"])
        self.object_height = float(scoring.get("object_height_m", 0.04))
        self.grasp_yaw_offset_deg = float(pf.get("grasp_yaw_deg", 0.0))
        self.grasp_pitch_deg = float(pf.get("grasp_pitch_deg", 90.0))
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
            strict_place_flow=True,
            strict_place_half_extents_m=(
                float(plate_size[0]) / 2.0,
                float(plate_size[1]) / 2.0,
            ),
            strict_place_z_tol_m=float(strict.get("place_z_tol_m", 0.015)),
        )
        self.strict_rest_s = float(strict.get("rest_time_s", 1.0))
        self._slots: dict[int, dict[str, Any]] = {}

    def reset_slots(self, slot_indices: Sequence[int], seeds: Sequence[int] | None = None) -> None:
        for idx in slot_indices:
            self._slots.pop(int(idx), None)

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
        place_pos = (float(plate_center[0]), float(plate_center[1]), float(plate_center[2]) - self.object_height / 2.0)
        machine.reset(pick_pos=tuple(float(v) for v in cube_pos), place_pos=place_pos)
        self._slots[slot] = {"machine": machine, "q_des": q_des}

    def __call__(self, raw_obs: Mapping[str, Any]) -> np.ndarray:
        batch = len(np.asarray(raw_obs["eef_pos"]))
        actions = np.zeros((batch, 7), dtype=np.float32)
        actions[:, 6] = 1.0
        for slot in range(batch):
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
