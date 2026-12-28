"""Episode runner and HDF5 writer for scripted skill demos; only successful episodes are written."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from common.cerberus_description.sensors.arm_camera_config import (
    load_policy_camera_config,
    policy_camera_entry,
)

LABEL = "smoke test only, not study data"
FAILURE_TAGS: tuple[str, ...] = ("reach", "grasp", "lift", "drop", "fall")
ACTION_DIM = 7
ACTION_FULL_DIM = 10
OBS_KEYS: tuple[str, ...] = ("joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper_pos")
HAND_MOVE_MIN_M = 0.02
CAMERA_MOVE_MAX_M = 0.001


def selected_camera_resolution() -> int:
    _name, entry = policy_camera_entry(config=load_policy_camera_config())
    return int(entry["resolution"])


IMAGE_SHAPE: tuple[int, int, int] = (selected_camera_resolution(),) * 2 + (3,)
CAMERA_KEYS: tuple[str, ...] = ("wrist_cam_rgb",)


def summary_try_records(summary: Mapping[str, Any], setting: Mapping[str, Any],
                        config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Records for one settings batch from its summary, shared by the launcher and the ladder."""
    from policy.manipulation.demo_collection import scenes

    layout_skill = str(setting.get("layout_skill") or setting.get("skill"))
    seeds = [int(s) for s in (summary.get("seeds") or [])]
    episodes = list(summary.get("episodes") or [])
    by_seed: dict[int, Mapping[str, Any]] = {}
    for ep in episodes:
        if isinstance(ep, Mapping) and "seed" in ep:
            by_seed.setdefault(int(ep["seed"]), ep)
    masses = [float(v) for v in (config.get("step1") or {}).get("masses_kg", ())]
    mass_mid = 0.5 * (min(masses) + max(masses)) if masses else None

    def area_of(layout: Mapping[str, Any], cell: Sequence[int] | None) -> str:
        for key in ("area", "hard_area", "dev_area", "category"):
            if layout.get(key) not in (None, ""):
                return str(layout[key])
        mass = layout.get("object_mass_kg")
        if mass is not None and mass_mid is not None:
            try:
                return "light" if float(mass) <= mass_mid else "heavy"
            except (TypeError, ValueError):
                pass
        if cell is not None:
            return f"cell:{int(cell[0])},{int(cell[1])}"
        return "unknown"

    records: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds):
        ep = by_seed.get(seed)
        if ep is None and index < len(episodes) and isinstance(episodes[index], Mapping):
            ep = episodes[index]
        if not isinstance(ep, Mapping):
            continue
        layout = scenes.sample_layout(layout_skill, int(seed))
        cell = None
        try:
            cell = list(scenes.layout_cell(layout_skill, layout))
        except (KeyError, TypeError, ValueError):
            cell = None
        diag_raw = ep.get("diagnostics")
        diag = dict(diag_raw) if isinstance(diag_raw, Mapping) else None
        record: dict[str, Any] = {
            "skill": layout_skill, "seed": int(seed), "success": bool(ep.get("success")),
            "fail_reason": ep.get("reason") or ep.get("failure_tag"),
            "failure_tag": ep.get("failure_tag"), "diagnostics": diag,
            "hold_depth_m": None if diag is None else diag.get("hold_depth_m"),
            "hold_depth_possible_m": None if diag is None else diag.get("hold_depth_possible_m"),
            "slip_m": None if diag is None else diag.get("object_slip_m"),
            "cell": cell, "area": area_of(layout, cell),
            "object_mass_kg": setting["try_masses_kg"][index] if setting.get("try_masses_kg")
            else setting.get("object_mass_kg"),
            "layout_mass_kg": layout.get("object_mass_kg"),
            "object_friction": setting["try_frictions"][index] if setting.get("try_frictions")
            else setting.get("object_friction"),
            "layout_friction": layout.get("object_friction"),
        }
        frac = float(config.get("deep_hold_fraction", 0.0))
        if diag is not None and frac > 0.0:
            depth = record["hold_depth_m"]
            possible = record["hold_depth_possible_m"]
            threshold = diag.get("hold_depth_threshold_m")
            if threshold is None and isinstance(possible, (int, float)):
                threshold = frac * float(possible)
            record["deep"] = bool(isinstance(depth, (int, float)) and threshold is not None
                                  and float(depth) >= float(threshold))
        else:
            record["deep"] = False
        records.append(record)
    return records


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    failure_tag: str | None
    steps: int
    attempts: int
    expert_success: bool
    predicate_reason: str
    payload: dict[str, Any] | None = None


def camera_pose_frozen(hand_pos: Any, camera_pos: Any) -> bool:
    """True when the hand moved > 2 cm while the camera position moved < 1 mm."""
    hand = np.asarray(hand_pos, dtype=float)
    cam = np.asarray(camera_pos, dtype=float)
    if (
        hand.ndim != 2 or cam.ndim != 2
        or hand.shape[0] != cam.shape[0] or hand.shape[1] != 3 or cam.shape[1] != 3
        or hand.shape[0] < 2
    ):
        return False
    hand_move = float(np.linalg.norm(hand - hand[0], axis=1).max())
    cam_move = float(np.linalg.norm(cam - cam[0], axis=1).max())
    return hand_move > HAND_MOVE_MIN_M and cam_move < CAMERA_MOVE_MAX_M


def _to_np(value: Any, dtype: Any = None) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def run_episode(
    expert_factory: Callable[[int, Mapping[str, Any]], Any],
    env: Any,
    layout: Mapping[str, Any],
    *,
    seed: int,
    predicate: Callable[..., Any],
    predicate_params: Mapping[str, Any],
    command_adapter: Callable[[Any, Mapping[str, Any]], Any],
    control_dt_s: float = 0.05,
    max_steps: int = 900,
    settle_steps: int = 0,
    predicate_version: str = "object_lift_v1",
    skill: str = "",
) -> EpisodeResult:
    """Run one episode and score it with the frozen success predicate."""
    state = env.reset(layout, int(seed))
    for _ in range(int(settle_steps)):
        state = env.step(command_adapter(None, state))
    expert = expert_factory(int(seed), state)
    object_traj: list[np.ndarray] = []
    ee_traj: list[np.ndarray] = []
    contact_traj: list[np.ndarray] = []
    fallen_traj: list[bool] = []
    obs_rows: list[dict[str, np.ndarray]] = []
    actions_full: list[np.ndarray] = []
    cameras: list[np.ndarray] = []
    last_cmd = None
    result: EpisodeResult | None = None
    for _ in range(int(max_steps)):
        cmd = expert.step(state)
        action = command_adapter(cmd, state)
        _record(
            state, action, last_cmd, object_traj, ee_traj, contact_traj, fallen_traj,
            obs_rows, actions_full, cameras,
        )
        if cmd.done:
            result = _score(
                expert, cmd, object_traj, ee_traj, contact_traj, fallen_traj, control_dt_s,
                predicate, predicate_params, seed,
            )
            break
        state = env.step(action)
        last_cmd = cmd
    if result is None:
        result = EpisodeResult(
            seed=int(seed), success=False, failure_tag="reach", steps=len(object_traj),
            attempts=expert.attempts, expert_success=False, predicate_reason="episode timeout",
        )
    if result.success:
        full = np.asarray(actions_full, dtype=np.float32)
        actions7 = np.concatenate(
            [full[:, :3], np.zeros((full.shape[0], 3), dtype=np.float32), full[:, 7:8]], axis=1
        )
        payload = {
            "actions": actions7,
            "actions_full": full,
            "obs": {key: np.stack([row[key] for row in obs_rows], axis=0).astype(np.float32) for key in OBS_KEYS},
            "camera_obs": {"wrist_cam_rgb": np.stack(cameras, axis=0).astype(np.uint8)},
            "initial_state": state.get("initial_state", {}),
            "states": state.get("states", {}),
            "predicate_version": predicate_version,
            "skill": skill,
        }
        result.payload = payload
    return result


def _record(state, action, last_cmd, object_traj, ee_traj, contact_traj, fallen_traj, obs_rows, actions_full, cameras):
    object_traj.append(_to_np(state["object_pos"], float).copy())
    ee_traj.append(_to_np(state["ee_pos"], float).copy())
    contact_traj.append(_to_np(state["finger_contact"], bool).copy())
    fallen_traj.append(bool(state.get("robot_fallen", False)))
    obs_rows.append({key: _to_np(state[key], np.float32).copy() for key in OBS_KEYS})
    act = _to_np(action if action is not None else np.zeros(ACTION_FULL_DIM), np.float32).reshape(-1)
    if act.shape[0] < ACTION_FULL_DIM:
        act = np.concatenate([act, np.zeros(ACTION_FULL_DIM - act.shape[0], dtype=np.float32)])
    actions_full.append(act[:ACTION_FULL_DIM].copy())
    frame = state.get("wrist_cam_rgb")
    if frame is None:
        frame = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
    cameras.append(_to_np(frame, np.uint8).copy())


def _score(
    expert, cmd, object_traj, ee_traj, contact_traj, fallen_traj, dt, predicate, params, seed
) -> EpisodeResult:
    traj = {
        "object_pos": np.asarray(object_traj, dtype=float),
        "ee_pos": np.asarray(ee_traj, dtype=float),
        "finger_contact": np.asarray(contact_traj, dtype=bool),
        "fallen": np.asarray(fallen_traj, dtype=bool),
        "dt": float(dt),
    }
    pred = predicate(traj, params)
    success = bool(getattr(pred, "strict_success", False))
    tag = None
    if not success:
        tag = cmd.failure_tag
        if tag is None:
            if bool(np.any(fallen_traj)):
                tag = "fall"
            elif bool(pred.not_dropped) is False:
                tag = "drop"
            else:
                tag = "lift"
        if tag not in FAILURE_TAGS:
            tag = "lift"
    return EpisodeResult(
        seed=int(seed), success=success, failure_tag=tag, steps=len(object_traj),
        attempts=expert.attempts, expert_success=bool(cmd.success),
        predicate_reason=str(getattr(pred, "reason", "")),
    )


def _write_state_tree(parent: Any, name: str, tree: Mapping[str, Any]) -> None:
    if not tree:
        return
    top = parent.create_group(name) if name not in parent else parent[name]
    for container, assets in tree.items():
        if not isinstance(assets, Mapping):
            top.create_dataset(str(container), data=np.asarray(assets))
            continue
        cgroup = top.create_group(str(container)) if str(container) not in top else top[str(container)]
        for asset, fields in assets.items():
            if not isinstance(fields, Mapping):
                cgroup.create_dataset(str(asset), data=np.asarray(fields))
                continue
            agroup = cgroup.create_group(str(asset)) if str(asset) not in cgroup else cgroup[str(asset)]
            for field, value in fields.items():
                agroup.create_dataset(str(field), data=np.asarray(value))


def write_episode_group(
    file_obj: Any,
    episode_key: str,
    payload: Mapping[str, Any],
    *,
    seed: int,
    env_id: str,
    control_dt_s: float = 0.05,
) -> dict[str, Any]:
    """Write one episode in the pick_place HDF5 layout."""
    states = payload.get("states") or {}
    try:
        hand_pos = states["articulation"]["robot"]["hand_pos"]
        camera_pos = states["camera"]["wrist_cam"]["pos_w"]
    except (KeyError, TypeError):
        hand_pos = camera_pos = None
    if hand_pos is not None and camera_pos is not None and camera_pose_frozen(hand_pos, camera_pos):
        raise ValueError(
            "wrist_cam pos_w stayed still (< 1 mm) while the hand moved > 2 cm; "
            "likely CameraCfg.update_latest_camera_pose is False in the env config"
        )
    data = file_obj["data"] if "data" in file_obj else file_obj.create_group("data")
    if episode_key in data:
        del data[episode_key]
    ep = data.create_group(episode_key)
    actions = np.asarray(payload["actions"], dtype=np.float32)
    actions_full = np.asarray(payload["actions_full"], dtype=np.float32)
    T = int(actions.shape[0])
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or T < 1:
        raise ValueError(f"actions must be (T,{ACTION_DIM}), got {actions.shape}")
    if actions_full.shape != (T, ACTION_FULL_DIM):
        raise ValueError(f"actions_full must be (T,{ACTION_FULL_DIM}), got {actions_full.shape}")
    ep.attrs["data_source"] = "scripted"
    ep.attrs["label"] = LABEL
    ep.attrs["study_data"] = False
    ep.attrs["success"] = True
    ep.attrs["strict_success"] = True
    ep.attrs["skill"] = str(payload.get("skill", ""))
    ep.attrs["predicate_version"] = str(payload["predicate_version"])
    ep.attrs["env_id"] = str(env_id)
    ep.attrs["seed"] = int(seed)
    ep.attrs["control_rate_hz"] = float(1.0 / float(control_dt_s))
    ep.attrs["control_dt_s"] = float(control_dt_s)
    ep.attrs["camera_keys"] = list(CAMERA_KEYS)
    ep.create_dataset("actions", data=actions)
    ep.create_dataset("actions_full", data=actions_full)
    obs_group = ep.create_group("obs")
    for key in OBS_KEYS:
        arr = np.asarray(payload["obs"][key], dtype=np.float32)
        if arr.shape[0] != T:
            raise ValueError(f"obs/{key} has {arr.shape[0]} rows, expected {T}")
        obs_group.create_dataset(key, data=arr)
    frames = np.asarray(payload["camera_obs"]["wrist_cam_rgb"], dtype=np.uint8)
    if frames.ndim != 4 or frames.shape[0] != T or frames.shape[-1] != 3 or frames.shape[1] != frames.shape[2]:
        raise ValueError(f"wrist_cam_rgb must be ({T}, H, H, 3), got {frames.shape}")
    cam_group = ep.create_group("camera_obs")
    cam_group.create_dataset("wrist_cam_rgb", data=frames)
    _write_state_tree(ep, "initial_state", payload.get("initial_state", {}))
    _write_state_tree(ep, "states", payload.get("states", {}))
    return {"episode_key": episode_key, "num_samples": T}
