#!/usr/bin/env python3
"""Dataset check for pick_place HDF5 or converted LeRobot v3 datasets.

Outputs:
  - contact sheet PNG: 5 episodes x (0/25/50/75/100% x wrist, global RGB)
  - variation JSON: per-axis mean/std/min/max of initial cube pose, plate pose, robot start pose
  - camera checks: per-frame pixel std > 5, mean intensity in 10..245, identical-to-predecessor < 50%
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from policy.manipulation.datasets.obs_spec import (
    IMAGE_KEYS,
    STATE_KEY,
    build_state,
    load_observation_spec,
    resolve_variant,
)
from policy.manipulation.datasets.vision_dataset import (
    _attr,
    _contains_path,
    _dataset_array,
    _demo_sort_key,
    _leaf_terms,
    initial_pose_from_episode,
)

PERCENTAGES = (0.0, 0.25, 0.5, 0.75, 1.0)
STATE_AXIS_NAMES = (
    ["arm_joint1", "arm_joint2", "arm_joint3", "arm_joint4", "arm_joint5", "arm_joint6"]
    + ["gripper_pos_1", "gripper_pos_2"]
    + ["eef_pos_x", "eef_pos_y", "eef_pos_z"]
    + ["eef_quat_x", "eef_quat_y", "eef_quat_z", "eef_quat_w"]
)
POSE_AXIS_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]


def _ffmpeg_exe() -> str:
    """Host ffmpeg, else the static binary from imageio-ffmpeg (container images lack ffmpeg)."""
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _axis_stats(values: np.ndarray | None, names: list[str]) -> dict[str, Any]:
    if values is None or len(values) == 0:
        return {"axes": names, "n": 0, "mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "axes": names,
        "n": int(arr.shape[0]),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
    }


def _contact_sheet(tiles: list[list[np.ndarray]], labels: list[list[str]], path: Path) -> None:
    """Compose a labelled grid and write a PNG (PIL imported lazily)."""
    from PIL import Image, ImageDraw

    if not tiles:
        return
    h, w = tiles[0][0].shape[:2]
    label_h = 16
    cols = max(len(row) for row in tiles)
    rows = len(tiles)
    sheet = Image.new("RGB", (cols * w, rows * (h + label_h)), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for r, row in enumerate(tiles):
        for c, tile in enumerate(row):
            img = Image.fromarray(np.asarray(tile, dtype=np.uint8), mode="RGB")
            if img.size != (w, h):
                img = img.resize((w, h))
            y = r * (h + label_h)
            sheet.paste(img, (c * w, y + label_h))
            draw.text((c * w + 3, y + 2), labels[r][c], fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


class CameraStats:
    """Streaming per-frame camera statistics over uint8 RGB frames."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.frames = 0
        self.prev: np.ndarray | None = None
        self.identical = 0
        self.pairs = 0
        self.std_sum = 0.0
        self.mean_sum = 0.0
        self.min_val = 255
        self.max_val = 0
        self.per_frame_std_min: float | None = None

    def update(self, frame: np.ndarray, *, new_episode: bool = False) -> None:
        arr = np.asarray(frame)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        f = arr.astype(np.float32)
        std = float(f.std())
        mean = float(f.mean())
        self.frames += 1
        self.std_sum += std
        self.mean_sum += mean
        self.min_val = min(self.min_val, int(arr.min()))
        self.max_val = max(self.max_val, int(arr.max()))
        self.per_frame_std_min = std if self.per_frame_std_min is None else min(self.per_frame_std_min, std)
        if not new_episode and self.prev is not None:
            self.pairs += 1
            if arr.shape == self.prev.shape and np.array_equal(arr, self.prev):
                self.identical += 1
        self.prev = arr

    def result(self) -> dict[str, Any]:
        n = max(self.frames, 1)
        mean_std = self.std_sum / n
        mean_intensity = self.mean_sum / n
        identical_frac = self.identical / self.pairs if self.pairs else 0.0
        checks = {
            "pixel_std_gt_5": bool(mean_std > 5.0),
            "mean_in_10_245": bool(10.0 <= mean_intensity <= 245.0),
            "identical_fraction_lt_0.5": bool(identical_frac < 0.5),
        }
        return {
            "frames": self.frames,
            "mean_pixel_std": mean_std,
            "min_per_frame_pixel_std": self.per_frame_std_min,
            "mean_intensity": mean_intensity,
            "pixel_min": self.min_val if self.frames else None,
            "pixel_max": self.max_val if self.frames else None,
            "identical_to_predecessor_fraction": identical_frac,
            "checks": checks,
            "passed": all(checks.values()),
        }


def _sample_episode_positions(n: int, count: int = 5) -> list[int]:
    if n <= 0:
        return []
    if n <= count:
        return list(range(n))
    return sorted({round(float(x)) for x in np.linspace(0, n - 1, count)})


def check_hdf5(path: Path, obs_variant: str, contact_sheet: Path) -> dict[str, Any]:
    import h5py

    spec = load_observation_spec()
    variant = resolve_variant(spec, obs_variant)
    image_sources = {
        key: str(variant["features"][key]["source"])
        for key in IMAGE_KEYS.values()
        if key in variant["features"]
    }
    stats = {key: CameraStats(key) for key in image_sources}
    poses_cube: list[list[float]] = []
    poses_plate: list[list[float]] = []
    robot_starts: list[np.ndarray] = []
    missing_pose = 0
    demo_names: list[str] = []
    tiles: list[list[np.ndarray]] = []
    labels: list[list[str]] = []
    with h5py.File(path, "r") as f:
        data = f["data"]
        names = sorted((k for k in data if k.startswith("demo")), key=_demo_sort_key)
        selected_sheet = set(_sample_episode_positions(len(names), 5))
        for ep_pos, name in enumerate(names):
            episode = data[name]
            if not bool(_attr(episode, "success", True)):
                continue
            demo_names.append(name)
            n = len(episode["actions"]) if "actions" in episode else 0
            if n <= 0:
                continue
            # variation: initial poses + first-frame robot state
            init = initial_pose_from_episode(episode, spec)
            if init is None:
                missing_pose += 1
            else:
                poses_cube.append(init["cube_pos"] + init["cube_quat"])
                poses_plate.append(init["plate_pos"] + init["plate_quat"])
            terms = _leaf_terms(episode["obs"])
            needed = ("joint_pos", "gripper_pos", "eef_pos", "eef_quat")
            if all(k in terms for k in needed):
                row = build_state(
                    spec,
                    _dataset_array(terms["joint_pos"])[0:1],
                    _dataset_array(terms["gripper_pos"])[0:1],
                    _dataset_array(terms["eef_pos"])[0:1],
                    _dataset_array(terms["eef_quat"])[0:1],
                )
                robot_starts.append(row[0])
            for cam_key, source in image_sources.items():
                if not _contains_path(episode, source):
                    continue
                ds = episode[source]
                # stream in chunks to keep memory bounded
                chunk = 16
                for start in range(0, n, chunk):
                    block = _dataset_array(ds[start:min(start + chunk, n)])
                    for i in range(len(block)):
                        stats[cam_key].update(block[i], new_episode=(start == 0 and i == 0))
            if ep_pos in selected_sheet:
                row_tiles: list[np.ndarray] = []
                row_labels: list[str] = []
                for pct in PERCENTAGES:
                    frame_idx = round(pct * (n - 1))
                    for cam_key, source in image_sources.items():
                        frame = np.asarray(episode[source][frame_idx], dtype=np.uint8)
                        # stored (T, H, W, C) or depth-like (T,H,W,1); rgb expected C=3
                        row_tiles.append(frame)
                        row_labels.append(f"{name} {int(pct * 100)}% {cam_key.split('.')[-1]}")
                tiles.append(row_tiles)
                labels.append(row_labels)
    if tiles:
        _contact_sheet(tiles, labels, contact_sheet)
    cam_results = {key: stats[key].result() for key in image_sources}
    variation = {
        "cube_pose": _axis_stats(np.asarray(poses_cube) if poses_cube else None, POSE_AXIS_NAMES),
        "plate_pose": _axis_stats(np.asarray(poses_plate) if poses_plate else None, POSE_AXIS_NAMES),
        "robot_start_pose": _axis_stats(np.asarray(robot_starts) if robot_starts else None, STATE_AXIS_NAMES),
    }
    return {
        "source": "hdf5",
        "path": str(path),
        "obs_variant": obs_variant,
        "n_demos": len(demo_names),
        "missing_initial_pose": missing_pose,
        "pose_source": {
            "cube_plate": f"hdf5:{path} (initial_state cube/plate in robot base frame)",
            "robot_start": f"hdf5:{path} (first obs frame)",
            "explicit_pose_source": None,
        },
        "variation": variation,
        "cameras": cam_results,
        "contact_sheet": str(contact_sheet) if tiles else None,
        "checks": {
            "cameras_passed": all(v["passed"] for v in cam_results.values()) if cam_results else None,
            "camera_check_available": bool(cam_results),
        },
    }


def _decode_frames_stream(video_path: Path, width: int, height: int):
    """Yield RGB uint8 frames decoded from an mp4 via ffmpeg stdout."""
    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        [_ffmpeg_exe(), "-v", "error", "-i", str(video_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait()


def _decode_selected_frames(video_path: Path, width: int, height: int, indices: list[int]) -> dict[int, np.ndarray]:
    """Decode selected frame indices using ffmpeg's select filter.

    Uses ``-fps_mode passthrough`` (modern ffmpeg; ``-vsync`` was removed in ffmpeg 8/9 and made every
    decode fail silently, producing all-black contact-sheet tiles) with an old-ffmpeg fallback.
    """
    wanted = sorted({int(i) for i in indices if int(i) >= 0})
    if not wanted:
        return {}
    expr = "select=" + "+".join(f"eq(n\\,{i})" for i in wanted)
    frame_bytes = width * height * 3
    base = [_ffmpeg_exe(), "-v", "error", "-i", str(video_path), "-vf", expr]
    tail = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    try:
        proc = subprocess.run(
            base + ["-fps_mode", "passthrough"] + tail,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 and b"Unrecognized option 'fps_mode'" in (proc.stderr or b""):
            proc = subprocess.run(
                base + ["-vsync", "0"] + tail,
                capture_output=True,
                check=False,
            )
    except OSError as exc:
        raise RuntimeError(f"ffmpeg decode of {video_path} failed: {exc}") from exc
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace")[:500]
        raise RuntimeError(f"ffmpeg selected-frame decode of {video_path} failed (rc={proc.returncode}): {err}")
    data = proc.stdout or b""
    n_frames = len(data) // frame_bytes
    arr = np.frombuffer(data[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, height, width, 3)
    out: dict[int, np.ndarray] = {}
    for pos, idx in enumerate(wanted):
        if pos < n_frames:
            out[idx] = arr[pos]
    return out


def _hdf5_pose_rows(
    path: Path,
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Successful-episode cube/plate/robot-start rows from an HDF5 in converted-dataset order."""
    import h5py

    cube: list[list[float] | None] = []
    plate: list[list[float] | None] = []
    robot: list[np.ndarray | None] = []
    missing = 0
    with h5py.File(path, "r") as f:
        data = f["data"]
        names = sorted((k for k in data if k.startswith("demo")), key=_demo_sort_key)
        for name in names:
            episode = data[name]
            if not bool(_attr(episode, "success", True)):
                continue
            init = initial_pose_from_episode(episode, spec)
            if init is None:
                cube.append(None)
                plate.append(None)
                missing += 1
            else:
                cube.append(init["cube_pos"] + init["cube_quat"])
                plate.append(init["plate_pos"] + init["plate_quat"])
            terms = _leaf_terms(episode["obs"]) if "obs" in episode else {}
            needed = ("joint_pos", "gripper_pos", "eef_pos", "eef_quat")
            if all(k in terms for k in needed):
                row = build_state(
                    spec,
                    _dataset_array(terms["joint_pos"])[0:1],
                    _dataset_array(terms["gripper_pos"])[0:1],
                    _dataset_array(terms["eef_pos"])[0:1],
                    _dataset_array(terms["eef_quat"])[0:1],
                )
                robot.append(row[0])
            else:
                robot.append(None)
    return {"cube": cube, "plate": plate, "robot": robot, "missing": missing, "n": len(cube)}


def _lerobot_first_rows(root: Path, n_demos: int, spec: dict[str, Any]) -> dict[str, Any]:
    """First-frame state and environment_state per episode across a LeRobot dataset's data parquet files."""
    import pyarrow.parquet as pq

    data_files = sorted(root.glob("data/chunk-*/file-*.parquet"))
    states: dict[int, np.ndarray] = {}
    env_states: dict[int, np.ndarray] = {}
    if not data_files:
        return {"robot": [None] * n_demos, "env": [None] * n_demos}
    env_key = "observation.environment_state"
    for data_file in data_files:
        cols = set(pq.read_schema(data_file).names)
        want = ["episode_index"]
        if STATE_KEY in cols:
            want.append(STATE_KEY)
        if env_key in cols:
            want.append(env_key)
        if len(want) == 1:
            continue
        table = pq.read_table(data_file, columns=want)
        eps = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
        state_col = table.column(STATE_KEY).to_pylist() if STATE_KEY in cols else None
        env_col = table.column(env_key).to_pylist() if env_key in cols else None
        for i, ep in enumerate(eps):
            ep = int(ep)
            if 0 <= ep < n_demos:
                if state_col is not None and ep not in states:
                    states[ep] = np.asarray(state_col[i], dtype=np.float32)
                if env_col is not None and ep not in env_states:
                    env_states[ep] = np.asarray(env_col[i], dtype=np.float32)
    return {
        "robot": [states.get(ep) for ep in range(n_demos)],
        "env": [env_states.get(ep) for ep in range(n_demos)],
    }


def _lerobot_pose_rows(
    root: Path,
    n_demos: int,
    spec: dict[str, Any],
) -> dict[str, Any]:
    """Cube/plate/robot-start rows from a LeRobot dataset (metadata, else environment_state column)."""
    cube: list[list[float] | None] = [None] * n_demos
    plate: list[list[float] | None] = [None] * n_demos
    sources: set[str] = set()
    pose_path = root / "meta/initial_object_poses.json"
    if pose_path.is_file():
        per_ep = json.loads(pose_path.read_text()).get("per_episode", [])
        by_index = {int(row.get("episode_index", i)): row for i, row in enumerate(per_ep)}
        for ep in range(n_demos):
            row = by_index.get(ep, {})
            if "cube_pos" in row and "cube_quat" in row and "plate_pos" in row and "plate_quat" in row:
                cube[ep] = list(row["cube_pos"]) + list(row["cube_quat"])
                plate[ep] = list(row["plate_pos"]) + list(row["plate_quat"])
        if any(row is not None for row in cube):
            sources.add(f"lerobot_metadata:{pose_path}")
    rows = _lerobot_first_rows(root, n_demos, spec)
    env_source = f"lerobot_environment_state:{root}"
    for ep in range(n_demos):
        if cube[ep] is None and rows["env"][ep] is not None:
            env = np.asarray(rows["env"][ep], dtype=np.float64)
            if env.size >= 14:
                cube[ep] = env[0:7].astype(float).tolist()
                plate[ep] = env[7:14].astype(float).tolist()
                sources.add(env_source)
    robot = rows["robot"]
    robot_sources = {f"lerobot_state:{root}"} if any(r is not None for r in robot) else set()
    missing = sum(1 for ep in range(n_demos) if cube[ep] is None or plate[ep] is None)
    return {
        "cube": cube,
        "plate": plate,
        "robot": robot,
        "sources": sorted(sources),
        "robot_sources": sorted(robot_sources),
        "missing": missing,
    }


def check_lerobot(
    root: Path,
    obs_variant: str | None,
    contact_sheet: Path,
    *,
    pose_source: Path | None = None,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    spec = load_observation_spec()
    info = json.loads((root / "meta/info.json").read_text())
    features = info["features"]
    contract = {}
    contract_path = root / "meta/cerberus_contract.json"
    if contract_path.is_file():
        contract = json.loads(contract_path.read_text())
    if obs_variant is None:
        obs_variant = contract.get("obs_variant")
    if obs_variant is None:
        obs_variant = "vision" if any(ft.get("dtype") == "video" for ft in features.values()) else "privileged"
    variant = resolve_variant(spec, obs_variant)
    video_keys = [k for k, ft in features.items() if ft.get("dtype") == "video"]
    width, height = int(spec["env"]["image_resolution"][1]), int(spec["env"]["image_resolution"][0])
    ep_files = sorted(root.glob("meta/episodes/chunk-*/file-*.parquet"))
    ep_table = pq.read_table(ep_files[0]) if ep_files else None
    lengths = ep_table.column("length").to_pylist() if ep_table is not None else []
    from_indices = ep_table.column("dataset_from_index").to_pylist() if ep_table is not None else []
    n_demos = len(lengths)
    selected = _sample_episode_positions(n_demos, 5)

    # Variation audit: cube/plate/robot-start rows with their actual provenance.
    own = _lerobot_pose_rows(root, n_demos, spec)
    poses_cube: list[list[float] | None] = list(own["cube"])
    poses_plate: list[list[float] | None] = list(own["plate"])
    robot_rows: list[np.ndarray | None] = list(own["robot"])
    pose_sources: set[str] = set(own["sources"])
    robot_sources: set[str] = set(own["robot_sources"])
    if pose_source is not None:
        if pose_source.is_file():
            fallback = _hdf5_pose_rows(pose_source, spec)
            fallback_label = f"hdf5:{pose_source}"
            fallback_robot_label = f"hdf5:{pose_source} (robot_start_pose from first obs frame)"
        elif pose_source.is_dir():
            fallback = _lerobot_pose_rows(pose_source, n_demos, spec)
            fallback_label = "; ".join(fallback["sources"]) or f"lerobot:{pose_source} (no poses found)"
            fallback_robot_label = "; ".join(fallback["robot_sources"]) or f"lerobot:{pose_source} (no state found)"
        else:
            raise FileNotFoundError(f"pose source {pose_source} does not exist")
        for ep in range(n_demos):
            if poses_cube[ep] is None and ep < len(fallback["cube"]) and fallback["cube"][ep] is not None:
                poses_cube[ep] = fallback["cube"][ep]
                poses_plate[ep] = fallback["plate"][ep]
                pose_sources.add(fallback_label)
            if robot_rows[ep] is None and ep < len(fallback["robot"]) and fallback["robot"][ep] is not None:
                robot_rows[ep] = fallback["robot"][ep]
                robot_sources.add(fallback_robot_label)
    filled_cube = [row for row in poses_cube if row is not None]
    filled_plate = [row for row in poses_plate if row is not None]
    robot_starts = [np.asarray(row, dtype=np.float32) for row in robot_rows if row is not None]
    missing_pose = sum(1 for ep in range(n_demos) if poses_cube[ep] is None or poses_plate[ep] is None)
    pose_source_summary = "; ".join(sorted(pose_sources)) if pose_sources else "none"
    robot_source_summary = "; ".join(sorted(robot_sources)) if robot_sources else "none"
    # cameras: stream all video frames for checks, decode selected for contact sheet
    cam_results: dict[str, Any] = {}
    tiles: list[list[np.ndarray]] = []
    labels: list[list[str]] = []
    video_pattern = info.get("video_path")
    if video_keys and ep_table is not None:
        sheet_indices: dict[str, dict[int, list[tuple[int, int]]]] = {k: {} for k in video_keys}
        for ep in selected:
            n = int(lengths[ep])
            offset = int(from_indices[ep])
            for pct in PERCENTAGES:
                local = round(pct * (n - 1))
                out_frame = offset + local
                for vkey in video_keys:
                    sheet_indices[vkey].setdefault(out_frame, []).append((ep, int(pct * 100)))
        for vkey in video_keys:
            cs = CameraStats(vkey)
            file_keys: set[tuple[int, int]] = set()
            c_col = f"videos/{vkey}/chunk_index"
            f_col = f"videos/{vkey}/file_index"
            if ep_table is not None and c_col in ep_table.column_names and f_col in ep_table.column_names:
                for c, f in zip(ep_table.column(c_col).to_pylist(), ep_table.column(f_col).to_pylist(), strict=True):
                    file_keys.add((int(c), int(f)))
            if not file_keys:
                pattern = video_pattern.format(video_key=vkey, chunk_index=0, file_index=0) if video_pattern else ""
                paths = [root / pattern] if pattern else []
            else:
                paths = [root / video_pattern.format(video_key=vkey, chunk_index=c, file_index=f) for c, f in sorted(file_keys)]
            ep_starts = {int(v) for v in from_indices}
            global_idx = 0
            wanted = sorted(sheet_indices[vkey].keys())
            decoded: dict[int, np.ndarray] = {}
            for vid_path in paths:
                if not vid_path.is_file():
                    continue
                file_start = global_idx
                file_frames = 0
                for frame in _decode_frames_stream(vid_path, width, height):
                    cs.update(frame, new_episode=(global_idx in ep_starts))
                    global_idx += 1
                    file_frames += 1
                if wanted and file_frames:
                    local_indices = [
                        idx - file_start for idx in wanted if file_start <= idx < file_start + file_frames
                    ]
                    for local_idx, frame in _decode_selected_frames(
                        vid_path, width, height, local_indices
                    ).items():
                        decoded[file_start + local_idx] = frame
            cam_results[vkey] = cs.result()
            sheet_indices[vkey] = decoded  # type: ignore[assignment]
        if all(video_keys):
            for ep in selected:
                row_tiles: list[np.ndarray] = []
                row_labels: list[str] = []
                n = int(lengths[ep])
                offset = int(from_indices[ep])
                for pct in PERCENTAGES:
                    local = round(pct * (n - 1))
                    out_frame = offset + local
                    for vkey in video_keys:
                        frame = sheet_indices[vkey].get(out_frame)  # type: ignore[union-attr]
                        if frame is None:
                            frame = np.zeros((height, width, 3), dtype=np.uint8)
                        row_tiles.append(frame)
                        row_labels.append(f"ep{ep} {int(pct * 100)}% {vkey.split('.')[-1]}")
                tiles.append(row_tiles)
                labels.append(row_labels)
        if tiles:
            _contact_sheet(tiles, labels, contact_sheet)
    variation = {
        "cube_pose": _axis_stats(np.asarray(filled_cube) if filled_cube else None, POSE_AXIS_NAMES),
        "plate_pose": _axis_stats(np.asarray(filled_plate) if filled_plate else None, POSE_AXIS_NAMES),
        "robot_start_pose": _axis_stats(np.asarray(robot_starts) if robot_starts else None, STATE_AXIS_NAMES),
    }
    return {
        "source": "lerobot",
        "path": str(root),
        "obs_variant": obs_variant,
        "n_demos": n_demos,
        "missing_initial_pose": missing_pose,
        "pose_source": {
            "cube_plate": pose_source_summary,
            "robot_start": robot_source_summary,
            "explicit_pose_source": str(pose_source) if pose_source is not None else None,
        },
        "variation": variation,
        "cameras": cam_results,
        "contact_sheet": str(contact_sheet) if tiles else None,
        "checks": {
            "cameras_passed": all(v["passed"] for v in cam_results.values()) if cam_results else None,
            "camera_check_available": bool(cam_results),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdf5", help="source HDF5 (primary, or pose audit source with --lerobot)")
    ap.add_argument("--lerobot", help="converted LeRobot v3 dataset root")
    ap.add_argument(
        "--pose-source",
        default="",
        help="optional HDF5 file or privileged LeRobot root for cube/plate/robot-start variation audit",
    )
    ap.add_argument("--obs-variant", choices=("vision", "privileged"), default=None)
    ap.add_argument("--contact-sheet", default="outputs/s19_status/il/contact_sheet.png")
    ap.add_argument("--variation-json", default="outputs/s19_status/il/variation.json")
    ap.add_argument("--episodes", type=int, default=5, help="episodes shown in the contact sheet (default 5)")
    args = ap.parse_args(argv)
    contact_sheet = Path(args.contact_sheet)
    variation_path = Path(args.variation_json)
    try:
        if args.lerobot:
            pose_source: Path | None = Path(args.pose_source) if args.pose_source else None
            if args.hdf5:
                if pose_source is not None:
                    ap.error("pass either --hdf5 or --pose-source for pose audit, not both")
                pose_source = Path(args.hdf5)
            result = check_lerobot(Path(args.lerobot), args.obs_variant, contact_sheet, pose_source=pose_source)
        elif args.hdf5:
            if args.pose_source:
                ap.error("--pose-source is only used with --lerobot")
            result = check_hdf5(Path(args.hdf5), args.obs_variant or "vision", contact_sheet)
        else:
            ap.error("one of --hdf5 or --lerobot is required")
        result["contact_sheet_requested_episodes"] = int(args.episodes)
        variation_path.parent.mkdir(parents=True, exist_ok=True)
        variation_path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({
            k: result[k]
            for k in ("source", "obs_variant", "n_demos", "contact_sheet", "checks")
        }, indent=2))
        print("pose_source:", json.dumps(result.get("pose_source"), indent=2))
        return 0 if result["checks"].get("cameras_passed", True) is not False else 1
    except Exception as exc:  # noqa: BLE001 - report failure as JSON
        variation_path.parent.mkdir(parents=True, exist_ok=True)
        variation_path.write_text(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2) + "\n")
        print(f"dataset_check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
