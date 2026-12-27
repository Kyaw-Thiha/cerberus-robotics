#!/usr/bin/env python3
"""Replay recorded body_test episodes for each body side by side (UNTESTED IN SIMULATOR)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_body_videos_common", Path(__file__).with_name("body_common.py"))
body_test_mod = _load("_body_videos_body_test", Path(__file__).with_name("body_test.py"))

SENSOR_SCRIPT = "body_videos"


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _body_scenarios(body_json: dict[str, Any] | None, body: str) -> dict[str, Any]:
    if body_json is None:
        return {}
    payload = (body_json.get("bodies") or {}).get(body) or {}
    return payload.get("scenarios") or payload.get("cells") or {}


def _scenario_filter(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    items = [raw] if isinstance(raw, str) else list(raw)
    names = [part.strip() for item in items for part in str(item).split(",") if part.strip()]
    if not names:
        raise ValueError("--scenarios needs at least one scenario name")
    return names


VIDEO_PRIORITY = (
    "standing_low_holdable",
    "standing_low",
    "standing_floor",
    "walking_look",
    "stairs_15_up",
    "box_20",
    "standing_normal",
    "walking_reach",
    "replay_path_true",
    "stairs_15_down",
)
FRAME_CHECK_COUNT = 3
FRAME_FLAT_STD = 1.0


def _frame_uint8(frame: Any) -> np.ndarray:
    """Normalise a captured frame to H x W x 3 uint8 RGB."""
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3 or arr.shape[-1] < 3:
        raise ValueError(f"viewport frame must be H x W x 3, got {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        values = arr.astype(np.float64)
        if values.size and float(np.nanmax(values)) <= 1.0 + 1e-6:
            values = values * 255.0
        arr = np.clip(np.nan_to_num(values), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _frame_stats(frame: Any) -> dict[str, Any]:
    """Mean and per-channel spatial std of a frame; flat means almost one colour."""
    arr = _frame_uint8(frame).astype(np.float64)
    channel_std = arr.std(axis=(0, 1))
    gray = arr.mean(axis=-1)
    return {
        "height": int(arr.shape[0]),
        "width": int(arr.shape[1]),
        "mean": float(gray.mean()),
        "std": float(channel_std.max()),
        "channel_std": [float(v) for v in channel_std],
        "min": int(arr.min()),
        "max": int(arr.max()),
    }


def _frame_is_flat(frame: Any, max_std: float = FRAME_FLAT_STD) -> bool:
    return bool(_frame_stats(frame)["std"] <= float(max_std))


def _order_video_clips(clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Priority order for a time limit: first passed + failed pair of each scenario, then the rest."""
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for clip in clips:
        by_scenario.setdefault(str(clip["scenario"]), []).append(clip)
    priority = [name for name in VIDEO_PRIORITY if name in by_scenario]
    other = [name for name in by_scenario if name not in priority]
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for name, items in by_scenario.items():
        bucket = {"pass": [], "fail": [], "other": []}
        for clip in items:
            label = str(clip["bodies"][0]["expected_label"]) if clip.get("bodies") else ""
            if label in ("reached", "success"):
                bucket["pass"].append(clip)
            elif label in ("not_reached", "fall", "timeout"):
                bucket["fail"].append(clip)
            else:
                bucket["other"].append(clip)
        groups[name] = bucket
    ordered: list[dict[str, Any]] = []
    if priority:
        round_index = 0
        while True:
            added = False
            for name in priority:
                for label in ("pass", "fail"):
                    bucket = groups[name][label]
                    if round_index < len(bucket):
                        ordered.append(bucket[round_index])
                        added = True
            if not added:
                break
            round_index += 1
        for name in priority:
            ordered.extend(groups[name]["other"])
    for name in other:
        ordered.extend(by_scenario[name])
    return ordered


CLIP_PASS_LABELS = frozenset({"success", "reached"})
CLIP_FAIL_LABELS = frozenset({"fall", "timeout", "not_reached"})
CLIP_LABELS = ("pass", "fail", "any")


def _clip_filter(raw: Any) -> list[tuple[str, str]] | None:
    """Parse --clips "scenario:label,..." (ordered list; label is pass, fail or any)."""
    if raw is None:
        return None
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[tuple[str, str]] = []
    for item in items:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                raise ValueError(f"--clips item {part!r} must be scenario:label")
            scenario, label = (piece.strip() for piece in part.rsplit(":", 1))
            if not scenario:
                raise ValueError(f"--clips item {part!r} needs a scenario")
            if label not in CLIP_LABELS:
                raise ValueError(f"--clips label {label!r} for {scenario!r} must be pass, fail or any")
            out.append((scenario, label))
    if not out:
        raise ValueError("--clips needs at least one scenario:label")
    return out


def _select_clips(
    clips: list[dict[str, Any]],
    wanted: list[tuple[str, str]] | None,
    notes: list[str],
) -> list[dict[str, Any]]:
    """Ordered selection for --clips; a missing wanted label falls back to the other label and says so."""
    if not wanted:
        return clips
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for clip in clips:
        by_scenario.setdefault(str(clip["scenario"]), []).append(clip)
    used: set[str] = set()
    selected: list[dict[str, Any]] = []

    def _label(clip: dict[str, Any]) -> str:
        return str(clip["bodies"][0]["expected_label"]) if clip.get("bodies") else ""

    for scenario, label in wanted:
        pool = [c for c in by_scenario.get(scenario, []) if c["name"] not in used]
        if not pool:
            notes.append(f"clips {scenario}:{label}: no clip available")
            continue
        if label == "any":
            choice = pool[0]
        else:
            group = CLIP_PASS_LABELS if label == "pass" else CLIP_FAIL_LABELS
            matching = [c for c in pool if _label(c) in group]
            if matching:
                choice = matching[0]
            else:
                choice = pool[0]
                other = "fail" if label == "pass" else "pass"
                choice["wanted_label"] = label
                choice["label_fallback"] = True
                notes.append(
                    f"clips {scenario}:{label}: wanted {label} label does not exist; "
                    f"taking {other} label {_label(choice)!r} instead ({choice['name']})"
                )
        used.add(choice["name"])
        selected.append(choice)
    return selected


def plan_videos(
    bodies: list[str],
    body_json_dir: str | Path,
    fall_json_dir: str | Path,
    out_dir: str | Path,
    *,
    stride: int = 2,
    fps: int = 25,
    standing_only: bool = False,
    scenarios: Any = None,
    max_clips: int | None = None,
    terrain_dir: str | Path | None = None,
    side_by_side: bool = False,
    clips_requested: Any = None,
) -> dict[str, Any]:
    """Plan one clip per recorded episode (one body per clip unless side_by_side)."""
    del fall_json_dir  # fall-test clips are not replayed here
    cfg = common.load_eval_config("body_test.yaml")
    scenario_cfg = {str(s["name"]): s for s in cfg["scenarios"]}
    video_scenarios = [str(v) for v in cfg.get("video_scenarios", [])]
    requested = _scenario_filter(scenarios)
    if requested is not None:
        unknown = [name for name in requested if name not in video_scenarios]
        if unknown:
            raise ValueError(f"unknown video scenario(s): {unknown}; known: {video_scenarios}")
        video_scenarios = [name for name in video_scenarios if name in set(requested)]
    if standing_only:
        video_scenarios = [
            name for name in video_scenarios if str(scenario_cfg.get(name, {}).get("command")) == "standing"
        ]
    if max_clips is not None and int(max_clips) <= 0:
        raise ValueError("--max-clips must be > 0")
    body_dir = Path(body_json_dir)
    out = Path(out_dir)
    json_by_body = {body: body_dir / f"body_test_{body}.json" for body in bodies}
    data_by_body = {body: _read_json(json_by_body[body]) for body in bodies}
    sources = {body: str(json_by_body[body]) for body in bodies if data_by_body[body] is not None}
    notes: list[str] = []
    clips: list[dict[str, Any]] = []
    for scenario_name in video_scenarios:
        ref_ids: list[int] | None = None
        for body in bodies:
            row = _body_scenarios(data_by_body[body], body).get(scenario_name)
            # body_test stores video_episode_ids, else the chosen episode_records.
            if row and row.get("video_episode_ids") is not None:
                ids = [int(v) for v in row["video_episode_ids"]]
            else:
                ids = [int(r["episode_id"]) for r in (row or {}).get("episode_records") or []]
            if ids:
                ref_ids = ids
                break
        if not ref_ids:
            notes.append(f"scenario {scenario_name!r}: no recorded episodes in any body JSON")
            continue
        for episode_id in ref_ids:
            entries = []
            for body in bodies:
                row = _body_scenarios(data_by_body[body], body).get(scenario_name)
                if row is None:
                    notes.append(f"{body} {scenario_name}: scenario missing from {json_by_body[body]}")
                    continue
                records = {int(r["episode_id"]): r for r in row.get("episode_records") or []}
                record = records.get(int(episode_id))
                if record is None:
                    notes.append(f"{body} {scenario_name}: no record for episode {episode_id}")
                    continue
                entries.append(
                    {
                        "body": body,
                        "body_json": str(json_by_body[body]),
                        "expected_label": str(record["label"]),
                        "expected_no_fall": bool(record.get("no_fall")),
                        "expected_reached": bool(record.get("reached")),
                    }
                )
            if not entries:
                continue
            if side_by_side:
                primary_label = entries[0]["expected_label"]
                name = f"{scenario_name}__ep{int(episode_id):04d}__{primary_label}"
                clips.append(
                    {
                        "name": name,
                        "scenario": scenario_name,
                        "episode_id": int(episode_id),
                        "env_slot": int(episode_id),
                        "label": primary_label,
                        "terrain": False,
                        "bodies": entries,
                        "out": str(out / f"{name}.mp4"),
                        "status": "NOT RUN",
                    }
                )
            else:
                for entry in entries:
                    primary_label = entry["expected_label"]
                    name = f"{entry['body']}__{scenario_name}__ep{int(episode_id):04d}__{primary_label}"
                    clips.append(
                        {
                            "name": name,
                            "scenario": scenario_name,
                            "episode_id": int(episode_id),
                            "env_slot": int(episode_id),
                            "label": primary_label,
                            "terrain": False,
                            "bodies": [entry],
                            "out": str(out / f"{name}.mp4"),
                            "status": "NOT RUN",
                        }
                    )
    if terrain_dir is not None:
        terrain_cfg = common.load_eval_config("terrain_test.yaml")
        for cell_name in terrain_cfg.get("video_cells", []):
            cell_name = str(cell_name)
            by_body: dict[str, list[dict[str, Any]]] = {}
            for body in bodies:
                path = Path(terrain_dir) / f"terrain_test_{body}.json"
                data = _read_json(path)
                if data is None:
                    notes.append(f"terrain JSON missing for {body}: {path}")
                    continue
                rows = _body_scenarios(data, body)
                row = rows.get(cell_name)
                if row is None:
                    notes.append(f"{body} terrain cell {cell_name}: missing from {path}")
                    continue
                records = {int(r["episode_id"]): r for r in row.get("episode_records") or []}
                ids = row.get("video_episode_ids") or sorted(records)
                by_body[body] = [
                    {
                        "body": body,
                        "body_json": str(path),
                        "expected_label": str(records[int(eid)]["label"]) if int(eid) in records else "unknown",
                        "expected_no_fall": bool(records[int(eid)].get("no_fall")) if int(eid) in records else None,
                        "expected_reached": bool(records[int(eid)].get("reached_finish")) if int(eid) in records else None,
                        "episode_id": int(eid),
                    }
                    for eid in ids
                ]
            if not by_body:
                continue
            count = max(len(v) for v in by_body.values())
            for idx in range(count):
                per_body = {body: entries[idx] for body, entries in by_body.items() if idx < len(entries)}
                if not per_body:
                    continue
                if side_by_side:
                    entries = list(per_body.values())
                    primary = entries[0]["expected_label"]
                    name = f"{cell_name}__ep{idx:02d}__{primary}"
                    clips.append(
                        {
                            "name": name,
                            "scenario": cell_name,
                            "episode_id": int(entries[0]["episode_id"]),
                            "env_slot": 0,
                            "label": primary,
                            "terrain": True,
                            "bodies": entries,
                            "out": str(out / f"{name}.mp4"),
                            "status": "NOT RUN",
                        }
                    )
                else:
                    for body, entry in per_body.items():
                        primary = entry["expected_label"]
                        name = f"{body}__{cell_name}__ep{int(entry['episode_id']):02d}__{primary}"
                        clips.append(
                            {
                                "name": name,
                                "scenario": cell_name,
                                "episode_id": int(entry["episode_id"]),
                                "env_slot": 0,
                                "label": primary,
                                "terrain": True,
                                "bodies": [entry],
                                "out": str(out / f"{name}.mp4"),
                                "status": "NOT RUN",
                            }
                        )
    clips = _order_video_clips(clips)
    wanted_clips = _clip_filter(clips_requested)
    clips = _select_clips(clips, wanted_clips, notes)
    if max_clips is not None:
        clips = clips[: int(max_clips)]
    return {
        "schema": 1,
        "script": SENSOR_SCRIPT,
        "status": "DRY_RUN",
        "label": "NOT RUN",
        "simulator_status": "UNTESTED IN SIMULATOR",
        "camera": "viewport camera via point_viewport_at_env/capture_viewport_frame, framed on feet, hand and target",
        "stride": int(stride),
        "fps": int(fps),
        "standing_only": bool(standing_only),
        "side_by_side": bool(side_by_side),
        "terrain_dir": None if terrain_dir is None else str(terrain_dir),
        "scenarios": _scenario_filter(scenarios),
        "max_clips": None if max_clips is None else int(max_clips),
        "clips_requested": None if wanted_clips is None else [f"{a}:{b}" for a, b in wanted_clips],
        "bodies": list(bodies),
        "sources": sources,
        "clips": clips,
        "notes": notes,
        "replay_differs": [],
        "restore_differs": [],
        "videos_ok": False,
        "wall_clock_s": None,
    }


def _load_record(path: str | Path, body: str, scenario: str, episode_id: int) -> dict[str, Any]:
    data = _read_json(Path(path))
    row = _body_scenarios(data, body).get(scenario)
    if row is None:
        raise KeyError(f"{path}: no scenario {scenario!r} for {body}")
    for record in row.get("episode_records") or []:
        if int(record["episode_id"]) == int(episode_id):
            return record
    raise KeyError(f"{path}: no record for episode {episode_id} in {body} {scenario}")


def _show_only(raw_env: Any, env_index: int) -> None:
    """Hide every other robot: many envs share one terrain tile, so their robots overlap on screen."""
    import isaaclab.sim as sim_utils

    for i in range(int(raw_env.num_envs)):
        prim = sim_utils.get_prim_at_path(f"/World/envs/env_{i}/Robot")
        sim_utils.set_prim_visibility(prim, i == int(env_index))


def _quat_mul(a: Any, b: Any) -> Any:
    import torch

    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dim=-1,
    )


def _quat_apply(quat: Any, vec: Any) -> Any:
    import torch

    q_vec = quat[..., :3]
    q_w = quat[..., 3:4]
    t = 2.0 * torch.linalg.cross(q_vec, vec, dim=-1)
    return vec + q_w * t + torch.linalg.cross(q_vec, t, dim=-1)


def _make_markers(video_cfg: dict[str, Any]) -> dict[str, Any]:
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    radius = float(video_cfg["marker_radius_m"])
    axis_length = float(video_cfg["axis_length_m"])
    axis_radius = float(video_cfg["axis_radius_m"])

    def marker(name: str, cfg_obj: Any) -> Any:
        return VisualizationMarkers(
            VisualizationMarkersCfg(prim_path=f"/Visuals/{name}", markers={"m": cfg_obj})
        )

    def surface(color: tuple[float, float, float]) -> Any:
        return sim_utils.PreviewSurfaceCfg(diffuse_color=color)

    out = {
        "ball": marker(
            "hand_target_ball",
            sim_utils.SphereCfg(radius=radius, visual_material=surface((1.0, 0.0, 0.0))),
        )
    }
    colors = {"x": (1.0, 0.2, 0.2), "y": (0.2, 1.0, 0.2), "z": (0.2, 0.4, 1.0)}
    for owner in ("target", "hand"):
        for axis, color in colors.items():
            out[f"{owner}_{axis}"] = marker(
                f"{owner}_axis_{axis}",
                sim_utils.CylinderCfg(
                    radius=axis_radius,
                    height=axis_length,
                    visual_material=surface(color),
                ),
            )
    return out


def _draw_axes(markers: dict[str, Any], owner: str, point: Any, quat: Any, video_cfg: dict[str, Any]) -> None:
    import torch

    length = float(video_cfg["axis_length_m"])
    device, dtype = point.device, point.dtype
    # Rotations taking cylinder local +z onto +x, +y, +z (xyzw).
    s = math.sqrt(0.5)
    align = torch.tensor(
        [[0.0, s, 0.0, s], [-s, 0.0, 0.0, s], [0.0, 0.0, 0.0, 1.0]], device=device, dtype=dtype
    )
    for idx, axis in enumerate(("x", "y", "z")):
        local = torch.zeros(1, 3, device=device, dtype=dtype)
        local[0, idx] = length * 0.5
        offset = _quat_apply(quat, local)
        orient = _quat_mul(quat, align[idx].reshape(1, 4).expand(1, 4))
        markers[f"{owner}_{axis}"].visualize(translations=point + offset, orientations=orient)


def _update_scene(raw_env: Any, env_index: int, markers: dict[str, Any], video_cfg: dict[str, Any]) -> None:
    """Put markers on target ball/axes and hand axes, and frame feet, hand and target."""
    import torch

    state = raw_env.body_state()
    i = slice(int(env_index), int(env_index) + 1)
    root_pos = state["root_pos_w"][i]
    root_quat = state["root_quat_w"][i]
    hand_pos_b = state["hand_pos_base"][i]
    hand_quat_b = state["hand_quat_base"][i]
    target_pos_b = state["target_pos_base"][i]
    target_quat_b = state["target_quat_base"][i]
    hand_w = root_pos + _quat_apply(root_quat, hand_pos_b)
    target_w = root_pos + _quat_apply(root_quat, target_pos_b)
    hand_q_w = _quat_mul(root_quat, hand_quat_b)
    target_q_w = _quat_mul(root_quat, target_quat_b)

    markers["ball"].visualize(translations=target_w)
    _draw_axes(markers, "target", target_w, target_q_w, video_cfg)
    _draw_axes(markers, "hand", hand_w, hand_q_w, video_cfg)

    # S22 framing: fixed offset from the robot root (it filmed correctly before).
    centre = root_pos + torch.tensor([0.0, 0.0, 0.10], device=root_pos.device, dtype=root_pos.dtype)
    offset = torch.tensor(video_cfg["camera_eye_offset_m"], device=root_pos.device, dtype=root_pos.dtype)
    eye = centre + offset.reshape(1, 3)
    lookat = centre
    for viz in raw_env.sim.visualizers:
        if hasattr(viz, "reapply_origin"):
            origin = viz.viewer_origin.to(root_pos.device)
            viz.cfg.eye = tuple((eye[0] - origin).tolist())
            viz.cfg.lookat = tuple((lookat[0] - origin).tolist())
            viz.reapply_origin()


def _annotate(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    import cv2

    out = np.ascontiguousarray(frame.copy())
    for row, text in enumerate(lines):
        y = 22 + 20 * row
        color = (255, 60, 60) if text == "REPLAY DIFFERS" else (255, 255, 255)
        cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return out


def _broadcast_path(values: Any, num_envs: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return np.tile(arr[:, None, :], (1, int(num_envs), 1))


def _broadcast_constant(values: Any, num_envs: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"recorded {name} must be (steps, dim), got {arr.shape}")
    if not np.allclose(arr, arr[0:1]):
        raise ValueError(f"recorded {name} varies within the episode; run_eval_loop needs a constant command")
    return np.tile(arr[0:1], (int(num_envs), 1)).astype(np.float32)


def _base_command(values: Any, steps: int, num_envs: int, name: str) -> np.ndarray:
    """Constant base command or a recorded per-step path (steps, dim)."""
    arr = np.asarray(values, dtype=np.float32)[:steps]
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"recorded {name} must be (steps, dim), got {arr.shape}")
    if np.allclose(arr, arr[0:1]):
        return _broadcast_constant(arr, num_envs, name)
    return np.tile(arr[:, None, :], (1, int(num_envs), 1)).astype(np.float32)


def _replay_body(
    env: Any,
    body: Any,
    card: dict[str, Any],
    clip: dict[str, Any],
    entry: dict[str, Any],
    record: dict[str, Any],
    cfg: dict[str, Any],
    markers: dict[str, Any],
    *,
    stride: int,
    on_started: Any = None,
    max_steps: int | None = None,
    probe_png: str | Path | None = None,
) -> dict[str, Any]:
    from policy.locomotion.core.script_utils import capture_viewport_frame, point_viewport_at_env, wait_for_viewport

    video_cfg = cfg["video"]
    num_envs = int(env.num_envs)
    env_id = int(clip.get("env_slot", clip["episode_id"]))
    if not 0 <= env_id < num_envs:
        raise ValueError(f"episode id {env_id} outside env num_envs {num_envs}")
    common.seed_env(env, int(record["seeds"]["env"]))
    point_viewport_at_env(env.unwrapped, env_id)
    _show_only(env.unwrapped, env_id)
    cmd = record["command"]
    steps = int(record["steps"])
    if max_steps is not None:
        steps = min(steps, int(max_steps))
    dt = float(record["dt"])
    start = record["start_state"]

    def _first_steps(values: Any) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim >= 1 and arr.shape[0] >= steps:
            return arr[:steps]
        return arr

    command = {
        "hand_pos": _broadcast_path(_first_steps(cmd["hand_pos"]), num_envs),
        "hand_quat": _broadcast_path(_first_steps(cmd["hand_quat"]), num_envs),
        "base_lin_vel": _base_command(cmd["base_lin_vel"], steps, num_envs, "base_lin_vel"),
        "base_yaw_rate": _base_command(cmd["base_yaw_rate"], steps, num_envs, "base_yaw_rate"),
        "arm_targets": None
        if cmd.get("arm_targets") is None
        else _broadcast_path(_first_steps(cmd["arm_targets"]), num_envs),
        "static_smooth": False,
        "move_duration_s": float(cmd["move_duration_s"]),
        "initial_arm_stowed": bool(cmd.get("initial_arm_stowed", False)),
        "payload_kg": float(start["payload_kg"]),
    }
    frames: list[np.ndarray] = []
    capture_steps: list[int] = []
    frame_checks: list[dict[str, Any]] = []
    black_state = {"black": False, "stats": None}

    def _capture(raw: Any, step: int) -> None:
        _update_scene(raw, env_id, markers, video_cfg)
        if not frames:
            wait_for_viewport(raw)  # textures load slowly; wait for a picture before the first capture
        frame = _frame_uint8(capture_viewport_frame(raw))
        frames.append(frame)
        capture_steps.append(int(step))
        check_count = 1 if probe_png is not None else FRAME_CHECK_COUNT
        if len(frame_checks) < check_count:
            frame_checks.append(_frame_stats(frame))
        if (
            not black_state["black"]
            and len(frame_checks) >= check_count
            and all(float(st["std"]) <= FRAME_FLAT_STD for st in frame_checks)
        ):
            black_state["black"] = True
            black_state["stats"] = frame_checks[-1]

    def on_step(step: int, raw: Any) -> None:
        if black_state["black"]:
            return
        if probe_png is not None:
            if step == steps - 1:
                _capture(raw, step)
            return
        if step % int(stride) == 0:
            _capture(raw, step)

    run = common.run_eval_loop(
        env,
        body,
        body_name=entry["body"],
        node_kind="video",
        node_id=clip["name"],
        steps=steps,
        n_score=num_envs,
        dt=dt,
        gains_spec=card["trained_leg_gains"],
        command=command,
        write_logs=False,
        capture_metrics=True,
        capture_record=False,
        tilt_deg=float(cfg["fall_thresholds"]["tilt_deg"]),
        drop_m=float(cfg["fall_thresholds"]["drop_m"]),
        drop_is_fall=False,
        restore=record,
        restore_env_id=env_id,
        restore_tolerance=cfg["restore_tolerance"],
        on_step=on_step,
        on_started=on_started,
    )
    metrics = run["metrics"]
    pos_err = metrics["pos_err"][:, env_id]
    ori_err = metrics["ori_err"][:, env_id]
    rolls = metrics["rolls"][:, env_id]
    pitches = metrics["pitches"][:, env_id]
    fall_step = int(run["fall_step_all"][env_id])
    no_fall = fall_step < 0
    reached_cfg = cfg["reached"]
    family = str(record.get("family", "static"))
    terrain_rc = family == "terrain"
    extra_lines: list[str] = []
    success = False
    if terrain_rc:
        geom = record["cell_geometry"]
        base_xy = np.asarray(metrics["base_xy"][:steps, env_id, :], dtype=np.float64)
        origin = np.asarray(geom["origin_xy_m"], dtype=np.float64)
        rel = base_xy - origin[None, :]
        limit = int(geom["limit_steps"])
        signed = (rel[:, 0] - float(geom["finish_x_m"])) * float(geom["finish_dir_x"]) + (
            rel[:, 1] - float(geom["finish_y_m"])
        ) * float(geom["finish_dir_y"])
        off_tile = (np.abs(rel[:, 0]) > float(geom["tile_half_size_m"])) | (
            np.abs(rel[:, 1]) > float(geom["tile_half_size_m"])
        )
        first_off = int(np.argmax(off_tile)) if bool(off_tile.any()) else -1
        first_fall = fall_step if fall_step >= 0 else first_off
        if fall_step >= 0 and first_off >= 0:
            first_fall = min(fall_step, first_off)
        if first_fall >= limit:
            first_fall = -1
        crossed = signed > 0.0
        first_cross = int(np.argmax(crossed)) if bool(crossed.any()) else -1
        within = first_cross >= 0 and first_cross < limit
        reached = bool(within and (first_fall < 0 or first_cross <= first_fall))
        lo_x = geom.get("lateral_x_min_m")
        hi_x = geom.get("lateral_x_max_m")
        half_w = geom.get("lateral_half_width_m")
        if lo_x is None or hi_x is None or half_w is None:
            lateral_ok = True
        else:
            in_x = (rel[:, 0] >= float(lo_x)) & (rel[:, 0] <= float(hi_x))
            active_steps = np.arange(steps) < limit
            if first_fall >= 0:
                active_steps &= np.arange(steps) < first_fall
            inside = in_x & active_steps
            lateral_ok = bool(
                bool(inside.any())
                and float(np.max(np.abs(rel[inside, 1]))) <= float(half_w) + 1e-9
            )
        success = bool(within and (first_fall < 0 or first_cross < first_fall) and lateral_ok)
        no_fall = first_fall < 0
        label = "success" if success else ("fall" if not no_fall else "timeout")
        extra_lines.append(f"tile: {record.get('tile')}   cell: {record.get('terrain_cell')}")
        extra_lines.append(
            f"start rel x={float(rel[0, 0]):.2f} y={float(rel[0, 1]):.2f}   "
            f"finish crossed={'yes' if reached else 'no'}"
        )
    else:
        start_step = 0 if family == "replay" else round(float(cmd["move_duration_s"]) / dt)
        reached = bool(
            body_test_mod._reached_mask(
                pos_err[:, None],
                ori_err[:, None],
                np.array([fall_step]),
                position_m=float(reached_cfg["position_m"]),
                orientation_rad=math.radians(float(reached_cfg["orientation_deg"])),
                hold_s=float(reached_cfg["hold_s"]),
                dt=dt,
                start_step=start_step,
            )[0]
        )
        label = body_test_mod._label(bool(no_fall), reached)
    expected = str(entry["expected_label"])
    label_differs = label != expected
    restore_mismatches = list(run.get("restore_mismatches") or [])
    restore_differs = bool(restore_mismatches)
    differs = label_differs or restore_differs
    scenario_name = str(record.get("scenario", clip["scenario"]))
    annotated = []
    for frame, step in zip(frames, capture_steps):
        lines = [
            f"test: {scenario_name}   body: {entry['body']}",
            f"hand err {float(pos_err[step]) * 100:.1f} cm   angle err {float(np.degrees(ori_err[step])):.1f} deg",
            f"roll {float(np.degrees(rolls[step])):.1f} deg   pitch {float(np.degrees(pitches[step])):.1f} deg",
            f"{body_test_mod.ROLL_SIGN_TEXT}; {body_test_mod.PITCH_SIGN_TEXT}",
            f"label: {label.replace('_', ' ')}",
            *extra_lines,
        ]
        if differs:
            lines.append("REPLAY DIFFERS")
        if restore_differs:
            first = restore_mismatches[0]
            lines.append(
                f"restore {first['field']}: {first['diff']:.4g} > {first['tolerance']:.4g}"
            )
        annotated.append(_annotate(frame, lines))
    result = {
        "body": entry["body"],
        "frames": annotated,
        "replay_label": label,
        "expected_label": expected,
        "replay_no_fall": bool(no_fall),
        "replay_reached": bool(reached),
        "replay_terrain_success": bool(success),
        "replay_differs": bool(differs),
        "replay_label_differs": bool(label_differs),
        "restore_differs": restore_differs,
        "restore_mismatches": restore_mismatches,
        "restore_diffs": run.get("restore_diffs"),
        "fall_step": fall_step,
        "steps": int(steps),
        "black": bool(black_state["black"]),
        "frame_stats": black_state["stats"] if black_state["black"] else (frame_checks[0] if frame_checks else None),
        "probe_png": None if probe_png is None else str(probe_png),
    }
    if probe_png is not None:
        png_path = Path(probe_png)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        import cv2

        image = annotated[-1] if annotated else np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(png_path), image)
        result["probe_png"] = str(png_path)
        print(
            f"[probe] {entry['body']} {scenario_name} ep{env_id}: steps={steps} "
            f"frames={len(frames)} black={result['black']} stats={result['frame_stats']} png={png_path}",
            flush=True,
        )
        if result["black"]:
            print(f"[probe] BLACK frame written to {png_path}", flush=True)
    return result


def _compose_side_by_side(panels: list[list[np.ndarray]]) -> list[np.ndarray]:
    if not panels:
        return []
    count = min(len(frames) for frames in panels)
    if count == 0:
        return []
    height = max(frames[0].shape[0] for frames in panels)
    fitted = []
    for frames in panels:
        rows = []
        for frame in frames[:count]:
            if frame.shape[0] != height:
                import cv2

                scale = height / float(frame.shape[0])
                frame = cv2.resize(frame, (max(1, int(round(frame.shape[1] * scale))), height))
            rows.append(frame)
        fitted.append(rows)
    return [np.concatenate([frames[i] for frames in fitted], axis=1) for i in range(count)]


def _record_clip(
    env: Any,
    bodies_loaded: dict[str, tuple[Any, Any]],
    clip: dict[str, Any],
    cfg: dict[str, Any],
    markers: dict[str, Any],
    *,
    stride: int,
    fps: int,
    on_started: Any = None,
) -> None:
    out_path = Path(clip["out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panels: list[list[np.ndarray]] = []
    differences = []
    for entry in clip["bodies"]:
        record = _load_record(entry["body_json"], entry["body"], clip["scenario"], clip["episode_id"])
        body, card = bodies_loaded[entry["body"]]
        result = _replay_body(
            env,
            body,
            card,
            clip,
            entry,
            record,
            cfg,
            markers,
            stride=stride,
            on_started=on_started,
        )
        entry["black"] = bool(result.get("black"))
        entry["frame_stats"] = result.get("frame_stats")
        if result.get("black"):
            entry["replay_differs"] = result.get("replay_differs")
            clip["status"] = "BLACK"
            clip["black"] = True
            clip["frame_stats"] = result.get("frame_stats")
            clip["frames"] = len(result.get("frames") or [])
            print(
                f"[video] {clip['name']}: BLACK frame stats={result.get('frame_stats')}",
                flush=True,
            )
            return
        entry["replay_label"] = result["replay_label"]
        entry["replay_no_fall"] = result["replay_no_fall"]
        entry["replay_reached"] = result["replay_reached"]
        entry["replay_differs"] = result["replay_differs"]
        entry["replay_label_differs"] = result["replay_label_differs"]
        entry["restore_differs"] = result["restore_differs"]
        entry["restore_mismatches"] = result["restore_mismatches"]
        entry["restore_diffs"] = result["restore_diffs"]
        entry["fall_step"] = result["fall_step"]
        if result["replay_label_differs"]:
            differences.append(
                {
                    "kind": "label",
                    "body": entry["body"],
                    "scenario": clip["scenario"],
                    "episode_id": clip["episode_id"],
                    "expected_label": result["expected_label"],
                    "replay_label": result["replay_label"],
                }
            )
        if result["restore_differs"]:
            differences.append(
                {
                    "kind": "restore",
                    "body": entry["body"],
                    "scenario": clip["scenario"],
                    "episode_id": clip["episode_id"],
                    "mismatches": result["restore_mismatches"],
                    "diffs": result["restore_diffs"],
                }
            )
        panels.append(result["frames"])
    import imageio

    combined = _compose_side_by_side(panels)
    writer = imageio.get_writer(str(out_path), fps=int(fps))
    try:
        for frame in combined:
            writer.append_data(frame)
    finally:
        writer.close()
    clip["status"] = "RECORDED"
    clip["frames"] = int(len(combined))
    clip["replay_differs"] = bool(differences)
    clip["replay_differences"] = differences


def video_identity(args: argparse.Namespace, plan: dict[str, Any], cfg: dict[str, Any], stride: int, fps: int) -> dict[str, Any]:
    return {
        "script": SENSOR_SCRIPT,
        "revision": 2,  # black-frame safety / S22 root camera framing; ignore pre-fix resume records
        "bodies": list(args.body),
        "clips": [
            {
                "name": c["name"],
                "scenario": c["scenario"],
                "episode_id": c["episode_id"],
                "bodies": [
                    {"body": e["body"], "expected_label": e["expected_label"]} for e in c["bodies"]
                ],
            }
            for c in plan["clips"]
        ],
        "restore_tolerance": cfg["restore_tolerance"],
        "checkpoints": {
            b: body_test_mod.checkpoint_for(args, b) or common.load_card(b)["checkpoint_path"] for b in args.body
        },
        "random_init": bool(args.random_init),
        "stride": int(stride),
        "fps": int(fps),
        "standing_only": bool(args.standing_only),
        "side_by_side": bool(getattr(args, "side_by_side", False)),
        "terrain_json_dir": getattr(args, "terrain_json_dir", None),
        "scenarios": _scenario_filter(getattr(args, "scenarios", None)),
        "max_clips": None if getattr(args, "max_clips", None) is None else int(args.max_clips),
    }


def build_parser(add_launcher: bool = False) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--body", nargs="+", required=True, help="body card name(s)")
    ap.add_argument("--body-json", default="outputs/s22_status/tests/body_test")
    ap.add_argument("--fall-json", default="outputs/s22_status/tests/body_fall")
    ap.add_argument("--terrain-json-dir", default=None, help="directory with terrain_test_*.json for terrain clips")
    ap.add_argument("--terrain", action="store_true", help="record the terrain cell clips (needs --terrain-json-dir)")
    ap.add_argument("--side-by-side", action="store_true", help="put bodies side by side; default one body per clip")
    ap.add_argument("--replay-arm", default="replay_arm.npz")
    ap.add_argument("--out-dir", default="outputs/s22_status/tests/videos")
    ap.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="PATH for all bodies, or NAME=PATH per body (repeatable)",
    )
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument(
        "--standing-only",
        action="store_true",
        help="only standing video scenarios (from body_test.yaml video_scenarios)",
    )
    ap.add_argument("--scenarios", default=None, help="comma-separated subset of video scenario names")
    ap.add_argument("--max-clips", type=int, default=None, help="record at most this many planned clips")
    ap.add_argument(
        "--clips",
        default=None,
        help="ordered scenario:label list (label pass, fail or any), e.g. box_20:any,stairs_15_up:pass",
    )
    ap.add_argument(
        "--time-limit-s",
        type=float,
        default=None,
        help="stop before a clip when time left is below the longest clip so far (first guess 180 s)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true", help="skip clips already recorded (same config hash)")
    ap.add_argument(
        "--probe",
        action="store_true",
        help="film 20 steps of the first record, write one PNG, exit",
    )
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    if add_launcher:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(ap)
        ap.set_defaults(enable_cameras=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cpu_only = any(a in ("--dry-run", "--dry_run", "-h", "--help") for a in argv)
    args = build_parser(add_launcher=not cpu_only).parse_args(argv)
    cfg = common.load_eval_config("body_test.yaml")
    stride = int(args.stride if args.stride is not None else cfg["video"]["stride"])
    fps = int(args.fps if args.fps is not None else cfg["video"]["fps"])
    plan = plan_videos(
        list(args.body),
        args.body_json,
        args.fall_json,
        args.out_dir,
        stride=stride,
        fps=fps,
        standing_only=bool(args.standing_only),
        scenarios=args.scenarios,
        max_clips=args.max_clips,
        terrain_dir=args.terrain_json_dir,
        side_by_side=bool(args.side_by_side),
        clips_requested=args.clips,
    )
    if args.dry_run:
        print(json.dumps(common.json_safe(plan), indent=2, sort_keys=True))
        return 0
    out_path = Path(args.out_dir) / "body_videos.json"
    if not plan["clips"]:
        common.write_json(out_path, {**plan, "status": "NO_CLIPS"})
        print(json.dumps(common.json_safe(plan), indent=2, sort_keys=True))
        return 0

    cfg_hash = common.config_hash(video_identity(args, plan, cfg, stride, fps))
    if args.resume:
        existing = common.load_resume(out_path, cfg_hash)
        if existing is not None:
            done = {
                c["name"]: c
                for c in existing.get("clips", [])
                if str(c.get("status", "")).startswith(("RECORDED", "SKIPPED"))
            }
            for clip in plan["clips"]:
                prev = done.get(clip["name"])
                if prev is None:
                    continue
                if str(prev.get("status", "")).startswith("SKIPPED"):
                    # Keep the skipped mark (and list it) if this pass does not own that clip again.
                    clip.update(prev)
                elif str(prev.get("status", "")).startswith("RECORDED") and Path(prev["out"]).is_file():
                    clip.update(prev)
    mode = bool(args.terrain)
    pending = [
        c
        for c in plan["clips"]
        if bool(c.get("terrain", False)) == mode and not str(c.get("status", "")).startswith("RECORDED")
    ]
    for note in plan.get("notes", []):
        if "taking " in str(note):
            print(f"[video] {note}", flush=True)

    started = time.monotonic()
    time_limit = None if args.time_limit_s is None else float(args.time_limit_s)
    longest_clip_s = 180.0  # first guess before any clip this run

    def _skipped_remaining(rest: list[dict[str, Any]]) -> None:
        for item in rest:
            if not str(item.get("status", "")).startswith("RECORDED"):
                item["status"] = "SKIPPED (time)"

    def _payload(now: float | None = None) -> dict[str, Any]:
        remaining = [c for c in plan["clips"] if not str(c.get("status", "")).startswith("RECORDED")]
        differences = [d for c in plan["clips"] for d in c.get("replay_differences", [])]
        restore_differences = [d for d in differences if d.get("kind") == "restore"]
        skipped = [
            c["name"]
            for c in plan["clips"]
            if str(c.get("status", "")).startswith("SKIPPED")
        ]
        return {
            **plan,
            "status": "MEASURED" if not remaining else "PARTIAL",
            "label": "MEASURED",
            "simulator_status": "RAN IN SIMULATOR",
            "config_hash": cfg_hash,
            "replay_differs": differences,
            "restore_differs": restore_differences,
            "videos_ok": bool(not remaining),
            "skipped_clips": skipped,
            "time_limit_s": time_limit,
            "time_limit_hit": bool(skipped),
            "wall_clock_s": time.monotonic() - started if now is None else now - started,
        }

    if pending and time_limit is not None and (time_limit - (time.monotonic() - started)) < longest_clip_s:
        _skipped_remaining(pending)
        payload = _payload()
        common.write_json(out_path, payload)
        print(
            f"[video] time limit {time_limit:.0f}s reached before launch; skipped={len(payload['skipped_clips'])}",
            flush=True,
        )
        return 0
    env = None
    app = None
    marker = {"printed": False}

    def _on_started() -> None:
        if not marker["printed"]:
            print("[body_videos] STARTED", flush=True)
            marker["printed"] = True

    try:
        if pending:
            app = common.launch_app(args, enable_cameras=True)
            cards = [common.load_card(name) for name in args.body]
            task_names = {common.card_env_config_name(card) for card in cards}
            if len(task_names) != 1:
                raise ValueError(f"body_videos needs one task_config per run, got {sorted(task_names)}")
            if any(bool(c.get("terrain", False)) for c in pending):
                terrain_test_mod = _load("_body_videos_terrain_test", Path(__file__).with_name("terrain_test.py"))
                configure = terrain_test_mod.scene_configurer(cards)
            else:
                configure = lambda env_cfg, card=cards[0]: common.apply_card_config(env_cfg, card)
            env, _raw_env = common.setup_whole_body_play(
                args, int(cfg["max_envs"]), capture=True, configure_cfg=configure
            )
            bodies_loaded: dict[str, tuple[Any, Any]] = {}
            for body_name in args.body:
                card = common.load_card(body_name)
                body = common.load_body_backend(
                    body_name,
                    checkpoint=body_test_mod.checkpoint_for(args, body_name),
                    device=str(env.device),
                    random_init=args.random_init,
                )
                bodies_loaded[body_name] = (body, card)
            markers = _make_markers(cfg["video"])
            if args.probe:
                clip = pending[0]
                entry = clip["bodies"][0]
                record = _load_record(entry["body_json"], entry["body"], clip["scenario"], clip["episode_id"])
                body, card = bodies_loaded[entry["body"]]
                probe_png = Path(args.out_dir) / "probe.png"
                result = _replay_body(
                    env,
                    body,
                    card,
                    clip,
                    entry,
                    record,
                    cfg,
                    markers,
                    stride=1,
                    on_started=_on_started,
                    max_steps=20,
                    probe_png=probe_png,
                )
                print(
                    f"[probe] wrote {result.get('probe_png')} black={result.get('black')} "
                    f"body={entry['body']} scenario={clip['scenario']} episode={clip['episode_id']}",
                    flush=True,
                )
                return 0
            for index, clip in enumerate(pending):
                if time_limit is not None and (time_limit - (time.monotonic() - started)) < longest_clip_s:
                    _skipped_remaining(pending[index:])
                    payload = _payload()
                    common.write_json(out_path, payload)
                    print(
                        f"[video] time limit {time_limit:.0f}s reached; "
                        f"skipped={len(payload['skipped_clips'])}",
                        flush=True,
                    )
                    break
                t0 = time.monotonic()
                _record_clip(
                    env,
                    bodies_loaded,
                    clip,
                    cfg,
                    markers,
                    stride=stride,
                    fps=fps,
                    on_started=_on_started,
                )
                clip["wall_clock_s"] = time.monotonic() - t0
                longest_clip_s = max(longest_clip_s, float(clip["wall_clock_s"]))
                common.write_json(out_path, _payload())
                print(
                    f"[video] {clip['name']}: {clip['status']} frames={clip.get('frames')} "
                    f"replay_differs={clip.get('replay_differs')} wall={clip['wall_clock_s']:.2f}s",
                    flush=True,
                )
    except BaseException:  # noqa: BLE001 - Kit close exits 0 and swallows the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        if env is not None:
            env.close()
        if app is not None:
            app.close()
    payload = _payload()
    common.write_json(out_path, payload)
    print(f"[video] wrote {out_path} videos_ok={payload['videos_ok']} wall={payload['wall_clock_s']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
