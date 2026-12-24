"""Vision/privileged HDF5 -> LeRobot v3.0 dataset writer for pick_place demos (pure Python + lazy heavy deps).

Reads Isaac Lab recorder HDF5 (data/demo_N/{actions,obs,camera_obs,states,initial_state}) and writes the
LeRobot v3.0 layout with optional video-encoded camera columns. Arena's converter is v2.1 and carries no
camera keys, so this module is the minimum glue (direct pyarrow writer, ffmpeg video encoding).
"""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from policy.manipulation.datasets.obs_spec import (
    ACTION_KEY,
    DEFAULT_SKILL,
    ENV_STATE_KEY,
    IMAGE_KEYS,
    STATE_KEY,
    all_dataset_features,
    build_environment_state,
    build_state,
    load_observation_spec,
    resolve_variant,
)

V3 = "v3.0"
INFO_PATH = "meta/info.json"
STATS_PATH = "meta/stats.json"
TASKS_PATH = "meta/tasks.parquet"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
CHUNK_SIZE = 1000
DATA_FILES_SIZE_MB = 100
VIDEO_FILES_SIZE_MB = 500
DEFAULT_TASK = "pick up the cube and place it on the plate"
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    "frame_index": {"dtype": "int64", "shape": [1], "names": None},
    "episode_index": {"dtype": "int64", "shape": [1], "names": None},
    "index": {"dtype": "int64", "shape": [1], "names": None},
    "task_index": {"dtype": "int64", "shape": [1], "names": None},
}
VIDEO_CODEC_NAMES = {"libsvtav1": "av1", "libx264": "h264", "libx265": "hevc", "mpeg4": "mpeg4"}


class VisionDatasetError(ValueError):
    """Raised when the HDF5 layout/schema does not match the observation spec."""


def _demo_sort_key(name: str) -> tuple[int, Any]:
    tail = name.rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, name)


def _attr(group: Any, key: str, default: Any = None) -> Any:
    attrs = getattr(group, "attrs", {}) or {}
    try:
        return attrs.get(key, default)
    except TypeError:
        pass
    try:
        return attrs[key]
    except Exception:  # noqa: BLE001
        return default


def _leaf_terms(obs_group: Any) -> dict[str, Any]:
    terms = {
        key: obs_group[key]
        for key in obs_group
        if hasattr(obs_group[key], "shape") and key not in ("actions", "datagen_info")
    }
    if not terms and "policy" in obs_group:
        pol = obs_group["policy"]
        terms = {key: pol[key] for key in pol if hasattr(pol[key], "shape") and key != "actions"}
    return terms


def _dataset_array(node: Any) -> np.ndarray:
    return np.asarray(node[()])


def _contains_path(root: Any, path: str) -> bool:
    node = root
    for part in path.split("/"):
        if part not in node:
            return False
        node = node[part]
    return True


def _pose_prefix_candidates(episode: Any, asset: str, *, prefer_initial: bool) -> list[str]:
    """Group prefixes that may hold an asset's pose in either real nested or legacy flat layouts."""
    parent_order = ("initial_state", "states") if prefer_initial else ("states", "initial_state")
    prefixes: list[str] = []
    for parent in parent_order:
        for container in ("rigid_object", "articulation"):
            base = f"{parent}/{container}/{asset}"
            if _contains_path(episode, base):
                prefixes.append(base)
        legacy = f"{parent}/{asset}"
        if _contains_path(episode, legacy):
            prefixes.append(legacy)
    return prefixes


def _read_pose_at_prefix(
    episode: Any,
    prefix: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read (pos, quat) from <prefix>/root_pose (N,7) or root_pos + root_quat."""
    if _contains_path(episode, f"{prefix}/root_pose"):
        raw = _dataset_array(episode[f"{prefix}/root_pose"]).astype(np.float32)
        if raw.ndim == 1:
            raw = raw[None]
        if raw.ndim != 2 or raw.shape[1] < 7:
            return None
        return raw[:, :3], raw[:, 3:7]
    if _contains_path(episode, f"{prefix}/root_pos"):
        p = _dataset_array(episode[f"{prefix}/root_pos"]).astype(np.float32)
        if p.ndim == 1:
            p = p[None]
        if _contains_path(episode, f"{prefix}/root_quat"):
            q = _dataset_array(episode[f"{prefix}/root_quat"]).astype(np.float32)
            if q.ndim == 1:
                q = q[None]
        else:
            q = np.tile(np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(p), 1))
        if len(q) != len(p):
            return None
        return p, q
    return None


def _read_pose_series(
    episode: Any,
    state_path: str,
    n: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a (pos, quat) series for one asset, supporting the real nested HDF5 layout.

    Real layout prefixes: states/{rigid_object,articulation}/<asset>/root_pose (N,7) and
    initial_state/{rigid_object,articulation}/<asset>/root_pose (1,7); legacy flat
    {states,initial_state}/<asset>/root_{pos,quat} is also supported. For n>1 the full
    per-step states series is preferred (trimmed to n if one extra sample is recorded);
    initial_state is only a fallback / n<=1 choice.
    """
    prefer_initial = n is None or n <= 1
    candidates = _pose_prefix_candidates(episode, state_path, prefer_initial=prefer_initial)
    for base in candidates:
        read = _read_pose_at_prefix(episode, base)
        if read is None:
            continue
        p, q = read
        if n is not None:
            if len(p) == n:
                pass
            elif len(p) > n:
                p, q = p[:n], q[:n]
            elif len(p) == 1 and n > 1:
                p = np.repeat(p, n, axis=0)
                q = np.repeat(q, n, axis=0)
            else:
                continue
        return p.astype(np.float32), q.astype(np.float32)
    raise VisionDatasetError(
        f"episode lacks pose for asset {state_path!r} under states/ or initial_state/ "
        "(checked rigid_object/, articulation/ and legacy flat layouts)"
    )


def initial_pose_from_episode(episode: Any, spec: Mapping[str, Any]) -> dict[str, list[float]] | None:
    return _initial_pose(episode, spec)


def _initial_pose(episode: Any, spec: Mapping[str, Any]) -> dict[str, list[float]] | None:
    """Initial cube/plate pose in robot base frame from initial_state (else first states frame)."""
    frame = spec.get("base_frame")
    if not isinstance(frame, Mapping) or "cube_asset" not in frame or "plate_asset" not in frame:
        return None
    cube, plate = frame["cube_asset"], frame["plate_asset"]
    try:
        cp, cq = _read_pose_series(episode, cube, None)
        pp, pq = _read_pose_series(episode, plate, None)
    except VisionDatasetError:
        return None
    base_pos: np.ndarray | None = None
    base_quat: np.ndarray | None = None
    try:
        bp, bq = _read_pose_series(episode, "robot", None)
        base_pos, base_quat = bp[0], bq[0]
    except VisionDatasetError:
        pass
    env_state = build_environment_state(
        spec, cp[0], cq[0], pp[0], pq[0], base_pos=base_pos, base_quat=base_quat
    )
    return {
        "cube_pos": [float(v) for v in env_state[0, 0:3]],
        "cube_quat": [float(v) for v in env_state[0, 3:7]],
        "plate_pos": [float(v) for v in env_state[0, 7:10]],
        "plate_quat": [float(v) for v in env_state[0, 10:14]],
    }


def read_initial_state(group: Any) -> dict[str, Any]:
    """Recursively convert an HDF5 group into nested dicts of numpy arrays (for replay)."""
    out: dict[str, Any] = {}
    for key in group:
        node = group[key]
        if hasattr(node, "shape"):
            out[key] = _dataset_array(node)
        elif hasattr(node, "keys"):
            out[key] = read_initial_state(node)
    return out


def iter_hdf5_episodes(
    hdf5_path: str | Path,
    *,
    spec: Mapping[str, Any] | None = None,
    skill: str | None = None,
    obs_variant: str | None = None,
    default_task: str | None = None,
    include_failed: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield one episode dict per demo in the HDF5 (heavy h5py imported lazily)."""
    import h5py

    spec = spec or load_observation_spec(skill=skill or DEFAULT_SKILL)
    if default_task is None:
        default_task = str(spec.get("task", DEFAULT_TASK))
    variant = resolve_variant(spec, obs_variant)
    image_sources = {
        key: str(variant["features"][key]["source"])
        for key in IMAGE_KEYS.values()
        if key in variant["features"]
    }
    resolution = [int(v) for v in spec["env"]["image_resolution"]]
    path = Path(hdf5_path)
    with h5py.File(path, "r") as f:
        if "data" not in f:
            raise VisionDatasetError(f"{path} has no 'data' group")
        data = f["data"]
        names = sorted((k for k in data if k.startswith("demo")), key=_demo_sort_key)
        if not names:
            raise VisionDatasetError(f"{path} has no demos under data/")
        for name in names:
            episode = data[name]
            success = bool(_attr(episode, "success", True))
            if not include_failed and not success:
                continue
            if "camera_obs" in episode:
                legacy_global = [str(k) for k in episode["camera_obs"].keys() if "global" in str(k).lower()]
                if legacy_global:
                    raise VisionDatasetError(
                        f"{name}: legacy global/front camera keys {legacy_global} present; policy cameras are "
                        "ARM-mounted only now (wrist_cam_rgb), re-record the dataset with the selected arm camera"
                    )
            if "actions" not in episode:
                raise VisionDatasetError(f"{name}: missing actions")
            actions = _dataset_array(episode["actions"]).astype(np.float32)
            action_dim = int(spec["action"]["dim"])
            if actions.ndim != 2 or actions.shape[1] != action_dim:
                raise VisionDatasetError(
                    f"{name}: actions shape {actions.shape}, expected (T, {action_dim})"
                )
            n = actions.shape[0]
            if "obs" not in episode:
                raise VisionDatasetError(f"{name}: missing obs group")
            terms = _leaf_terms(episode["obs"])
            needed = ("joint_pos", "gripper_pos", "eef_pos", "eef_quat")
            missing = [k for k in needed if k not in terms]
            if missing:
                raise VisionDatasetError(f"{name}: obs missing terms {missing} (present {sorted(terms)})")
            for key in needed:
                if len(terms[key]) != n:
                    raise VisionDatasetError(
                        f"{name}: obs/{key} has {len(terms[key])} rows, actions has {n}"
                    )
            state = build_state(
                spec,
                _dataset_array(terms["joint_pos"]),
                _dataset_array(terms["gripper_pos"]),
                _dataset_array(terms["eef_pos"]),
                _dataset_array(terms["eef_quat"]),
            )
            env_state = None
            if ENV_STATE_KEY in variant["features"]:
                frame = spec["base_frame"]
                cp, cq = _read_pose_series(episode, frame["cube_asset"], n)
                pp, pq = _read_pose_series(episode, frame["plate_asset"], n)
                base_pos = base_quat = None
                try:
                    rp, rq = _read_pose_series(episode, "robot", n)
                    base_pos, base_quat = rp, rq
                except VisionDatasetError:
                    # legacy fixtures without robot root pose: spec's fixed base frame is the fallback
                    pass
                env_state = build_environment_state(
                    spec, cp, cq, pp, pq, base_pos=base_pos, base_quat=base_quat
                )
            images: dict[str, np.ndarray] = {}
            for key, source in image_sources.items():
                if not _contains_path(episode, source):
                    raise VisionDatasetError(f"{name}: missing camera key {source!r}")
                arr = _dataset_array(episode[source])
                if arr.ndim != 4 or arr.shape[0] != n:
                    raise VisionDatasetError(f"{name}: {source} shape {arr.shape}, expected ({n}, H, W, 3)")
                if [int(arr.shape[1]), int(arr.shape[2])] != resolution:
                    raise VisionDatasetError(
                        f"{name}: {source} resolution {arr.shape[1:3]} != {resolution}"
                    )
                if arr.shape[3] != 3:
                    raise VisionDatasetError(f"{name}: {source} channels {arr.shape[3]} != 3")
                if arr.dtype != np.uint8:
                    raise VisionDatasetError(f"{name}: {source} dtype {arr.dtype} != uint8")
                images[key] = arr
            initial_state = None
            if "initial_state" in episode:
                try:
                    initial_state = read_initial_state(episode["initial_state"])
                except Exception:  # noqa: BLE001 - replay metadata is optional
                    initial_state = None
            yield {
                "demo": name,
                "task": str(_attr(episode, "task", default_task)),
                "data_source": str(_attr(episode, "data_source", "")),
                "success": success,
                "length": int(n),
                "actions": actions,
                "state": state,
                "environment_state": env_state,
                "images": images,
                "initial_pose": _initial_pose(episode, spec),
                "initial_state": initial_state,
            }


def estimate_num_samples(n: int, min_num: int = 100, max_num: int = 10_000, power: float = 0.75) -> int:
    if n <= 0:
        return 0
    min_num = min(min_num, n)
    return max(1, min(max_num, max(min_num, int(n**power))))


def sample_indices(n: int) -> list[int]:
    k = estimate_num_samples(n)
    if k >= n:
        return list(range(n))
    return sorted({round(float(x)) for x in np.linspace(0, n - 1, k)})


def vector_feature_stats(array: np.ndarray) -> dict[str, np.ndarray]:
    a = np.asarray(array, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    stats = {
        "min": a.min(axis=0),
        "max": a.max(axis=0),
        "mean": a.mean(axis=0),
        "std": a.std(axis=0),
        "count": np.array([a.shape[0]], dtype=np.float64),
    }
    for q in QUANTILES:
        stats[f"q{round(q * 100):02d}"] = np.quantile(a, q, axis=0)
    return stats


def image_feature_stats(frames: np.ndarray, *, count: int | None = None) -> dict[str, np.ndarray]:
    """Per-channel RGB stats normalized to [0,1] with LeRobot v3 shapes: (3,1,1) + count (1,).

    ``count`` is the episode/frame count used for weighted aggregation (LeRobot uses the full episode
    frame count even when only a frame subsample is measured).
    """
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise VisionDatasetError(f"image sample tensor must be (S,H,W,3), got {arr.shape}")
    flat = arr.reshape(-1, 3).astype(np.float64) / 255.0
    stats = {
        "min": flat.min(axis=0).reshape(3, 1, 1),
        "max": flat.max(axis=0).reshape(3, 1, 1),
        "mean": flat.mean(axis=0).reshape(3, 1, 1),
        "std": flat.std(axis=0).reshape(3, 1, 1),
        "count": np.array([arr.shape[0] if count is None else int(count)], dtype=np.float64),
    }
    for q in QUANTILES:
        stats[f"q{round(q * 100):02d}"] = np.quantile(flat, q, axis=0).reshape(3, 1, 1)
    return stats


def aggregate_feature_stats(stats_list: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Combine per-episode feature stats (weighted mean/variance, min/max, mean quantiles)."""
    if not stats_list:
        raise VisionDatasetError("no per-episode stats to aggregate")
    keys = list(stats_list[0].keys())
    out: dict[str, np.ndarray] = {}
    counts = np.array([np.asarray(s["count"], dtype=np.float64).reshape(-1)[0] for s in stats_list])
    total = float(counts.sum())
    for name in keys:
        arrs = [np.asarray(s[name], dtype=np.float64) for s in stats_list]
        if name == "count":
            out[name] = np.array([total])
        elif name == "min":
            out[name] = np.min(np.stack(arrs), axis=0)
        elif name == "max":
            out[name] = np.max(np.stack(arrs), axis=0)
        elif name in ("mean", "std", *[f"q{round(q * 100):02d}" for q in QUANTILES]):
            w = counts.reshape((-1,) + (1,) * arrs[0].ndim)
            out[name] = (np.stack(arrs) * w).sum(axis=0) / total
        else:
            out[name] = arrs[0]
    # variance combination for std: Var = sum(w_i * (std_i^2 + mean_i^2))/W - mean^2
    # means has shape (n_episodes, *feature_shape); counts must broadcast as (n_episodes, 1, ...).
    if "std" in keys and "mean" in keys:
        means = np.stack([np.asarray(s["mean"], dtype=np.float64) for s in stats_list])
        stds = np.stack([np.asarray(s["std"], dtype=np.float64) for s in stats_list])
        w = counts.reshape((-1,) + (1,) * (means.ndim - 1))
        second = (stds**2 + means**2) * w
        var = second.sum(axis=0) / total - out["mean"] ** 2
        out["std"] = np.sqrt(np.maximum(var, 0.0))
    return out


def expected_stat_shape(feature: Mapping[str, Any], stat: str) -> tuple[int, ...]:
    """Expected loaded NumPy shape of a stats entry for a LeRobot feature."""
    if stat == "count":
        return (1,)
    dtype = str(feature.get("dtype", ""))
    shape = tuple(int(v) for v in feature.get("shape", []))
    if dtype in ("video", "image"):
        names = feature.get("names") or []
        if names == ["height", "width", "channels"] and len(shape) == 3:
            channels = shape[2]
        elif names and names[0] in ("channels", "channel") and shape:
            channels = shape[0]
        elif len(shape) == 3:
            channels = shape[-1] if shape[-1] in (1, 3, 4) else shape[0]
        else:
            channels = 3
        return (int(channels), 1, 1)
    return shape or (1,)


def image_wh_from_feature(feature: Mapping[str, Any]) -> tuple[int, int]:
    """Return (width, height) for a video/image feature stored as HWC or CHW."""
    shape = [int(v) for v in feature.get("shape", [])]
    names = feature.get("names") or []
    if len(shape) != 3:
        raise VisionDatasetError(f"image/video feature shape must have 3 dims, got {shape}")
    if names == ["height", "width", "channels"]:
        return shape[1], shape[0]
    if names and names[0] in ("channels", "channel"):
        return shape[2], shape[1]
    height, width, channels = shape
    return width, height


def validate_stats_shapes(stats: Mapping[str, Any], features: Mapping[str, Any]) -> list[str]:
    """Return problems when any stats entry has a shape that does not match its feature dim."""
    problems: list[str] = []
    for key, feature in features.items():
        dtype = str(feature.get("dtype", ""))
        if dtype in ("string", "language"):
            continue
        for stat in ("min", "max", "mean", "std", "count", *[f"q{round(q * 100):02d}" for q in QUANTILES]):
            stat_key = f"{key}/{stat}"
            if stat_key not in stats:
                problems.append(f"stats lacks {stat_key}")
                continue
            arr = np.asarray(stats[stat_key], dtype=np.float64)
            want = expected_stat_shape(feature, stat)
            if arr.shape != want:
                problems.append(f"{stat_key}: shape {arr.shape} != {want}")
    return problems


def _stats_json_ready(stats: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    """Flatten per-feature stats dicts to the meta/stats.json key form, preserving nested shapes."""
    return {
        f"{key}/{name}": np.asarray(value, dtype=np.float32).tolist()
        for key, per_stat in stats.items()
        for name, value in per_stat.items()
    }


def _ffmpeg_decode_exe() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_stride_video_frames(
    video_path: str | Path,
    width: int,
    height: int,
    stride: int = 1,
) -> list[np.ndarray]:
    """Decode every ``stride``-th frame from an mp4 using a short ffmpeg select expression.

    Uses ``select=not(mod(n,K))`` (K = stride) instead of a long sum of eq(n,idx) terms, which
    exceeds ffmpeg's expression/parser limit when sampling hundreds of frames. Returns RGB uint8
    frames (H, W, 3).
    """
    stride = max(1, int(stride))
    frame_bytes = int(width) * int(height) * 3
    cmd = [_ffmpeg_decode_exe(), "-v", "error", "-i", str(video_path)]
    if stride > 1:
        cmd += ["-vf", f"select=not(mod(n\\,{stride}))"]
    tail = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.run(cmd + ["-fps_mode", "passthrough"] + tail, capture_output=True, check=False)
    if proc.returncode != 0 and b"Unrecognized option 'fps_mode'" in (proc.stderr or b""):
        proc = subprocess.run(cmd + ["-vsync", "0"] + tail, capture_output=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace")[:500]
        raise VisionDatasetError(f"ffmpeg stride decode of {video_path} failed: {err}")
    data = proc.stdout or b""
    n_frames = len(data) // frame_bytes
    if n_frames == 0:
        raise VisionDatasetError(f"ffmpeg stride decode of {video_path} returned no frames")
    arr = np.frombuffer(data[: n_frames * frame_bytes], dtype=np.uint8).reshape(
        n_frames, int(height), int(width), 3
    )
    return [arr[i] for i in range(n_frames)]


def _video_sampled_frames(
    root: Path,
    info: Mapping[str, Any],
    episodes_table: Any,
    vkey: str,
    width: int,
    height: int,
    max_samples: int,
) -> list[np.ndarray]:
    """Decode an evenly spaced frame subsample of one video feature via short ffmpeg stride filters."""
    total_frames = int(info.get("total_frames", 0))
    if total_frames <= 0:
        raise VisionDatasetError("info.json total_frames must be > 0 for image stats")
    c_col = f"videos/{vkey}/chunk_index"
    f_col = f"videos/{vkey}/file_index"
    if episodes_table is None or c_col not in episodes_table.column_names:
        raise VisionDatasetError(f"episodes metadata lacks {c_col}")
    chunks = episodes_table.column(c_col).to_pylist()
    files = episodes_table.column(f_col).to_pylist()
    lengths = episodes_table.column("length").to_pylist()
    file_lengths: dict[tuple[int, int], int] = {}
    for c, f, length in zip(chunks, files, lengths, strict=True):
        key = (int(c), int(f))
        file_lengths[key] = file_lengths.get(key, 0) + int(length)
    video_path_pattern = info.get("video_path") or VIDEO_PATH
    frames: list[np.ndarray] = []
    for (c, f), file_frames in sorted(file_lengths.items()):
        if file_frames <= 0:
            continue
        path = root / video_path_pattern.format(video_key=vkey, chunk_index=c, file_index=f)
        if not path.is_file():
            raise VisionDatasetError(f"video file missing for {vkey}: {path}")
        target = max(1, round(max_samples * file_frames / total_frames))
        stride = max(1, file_frames // target)
        frames.extend(decode_stride_video_frames(path, width, height, stride))
    if not frames:
        raise VisionDatasetError(f"no decodable frames for {vkey}")
    if len(frames) > max_samples * 2 and max_samples > 0:
        # keep memory bounded if many short files each decoded at stride 1
        keep = sorted({round(float(x)) for x in np.linspace(0, len(frames) - 1, max_samples)})
        frames = [frames[i] for i in keep]
    return frames


def recompute_dataset_stats(
    root: str | Path,
    *,
    max_image_samples: int = 256,
    write: bool = True,
) -> dict[str, Any]:
    """Recompute meta/stats.json for an existing LeRobot v3 dataset (only that file is rewritten).

    Vector features are aggregated per episode from the data parquet exactly like the converter;
    video/image features are estimated from an evenly spaced frame subsample decoded via ffmpeg,
    weighted by total frame count, and stored with LeRobot shapes ((C,1,1) per channel).
    """
    import pyarrow.parquet as pq

    root = Path(root)
    info_path = root / INFO_PATH
    if not info_path.is_file():
        raise VisionDatasetError(f"{info_path} not found; not a LeRobot dataset root")
    info = json.loads(info_path.read_text())
    features = info.get("features", {})
    data_files = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if not data_files:
        raise VisionDatasetError("no data parquet files under data/chunk-*")
    vector_keys = [
        k for k, ft in features.items()
        if ft.get("dtype") not in ("string", "language", "video", "image")
    ]
    video_keys = [k for k, ft in features.items() if ft.get("dtype") in ("video", "image")]
    columns = sorted({"episode_index", *vector_keys})
    table = pq.read_table(data_files, columns=columns)
    episode_col = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
    global_stats: dict[str, dict[str, np.ndarray]] = {}
    for key in vector_keys:
        values = np.asarray(table.column(key).to_pylist(), dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        per_ep_stats: list[dict[str, np.ndarray]] = []
        for ep in sorted({int(v) for v in episode_col}):
            rows = values[episode_col == ep]
            if len(rows):
                per_ep_stats.append(vector_feature_stats(rows))
        if not per_ep_stats:
            raise VisionDatasetError(f"no rows for feature {key}")
        global_stats[key] = aggregate_feature_stats(per_ep_stats)
    if video_keys:
        ep_files = sorted(root.glob("meta/episodes/chunk-*/file-*.parquet"))
        ep_table = pq.read_table(ep_files[0]) if ep_files else None
        width, height = image_wh_from_feature(info["features"][video_keys[0]])
        total_frames = int(info.get("total_frames", 0))
        for vkey in video_keys:
            frames = _video_sampled_frames(root, info, ep_table, vkey, width, height, max_image_samples)
            global_stats[vkey] = image_feature_stats(
                np.stack(frames), count=total_frames
            )
    stats_json = _stats_json_ready(global_stats)
    problems = validate_stats_shapes(stats_json, features)
    if problems:
        raise VisionDatasetError("recomputed stats shape validation failed: " + "; ".join(problems))
    if write:
        (root / STATS_PATH).write_text(json.dumps(stats_json, indent=4) + "\n")
    return {
        "dataset_root": str(root),
        "written": str(root / STATS_PATH) if write else None,
        "features": {k: sorted(v.keys()) for k, v in global_stats.items()},
        "stats_shape_ok": True,
    }


class FfmpegVideoWriter:
    """Stream raw RGB uint8 frames into one mp4 via ffmpeg stdin."""

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: int,
        *,
        codec: str = "libsvtav1",
        crf: int = 30,
        gop: int = 2,
        ffmpeg: str = "ffmpeg",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.codec = codec
        self.frames_written = 0
        if shutil.which(ffmpeg) is None:
            # Container images may lack ffmpeg: fall back to the static binary shipped by imageio-ffmpeg.
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        opts = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}", "-r", str(self.fps), "-i", "-",
                "-c:v", codec, "-pix_fmt", "yuv420p"]
        if codec in ("libsvtav1", "libx264", "libx265"):
            opts.extend(["-g", str(gop), "-crf", str(crf)])
        if codec == "libx264":
            opts.extend(["-preset", "veryfast"])
        opts.append(str(self.path))
        self._proc = subprocess.Popen(opts, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        arr = np.asarray(frame)
        if arr.shape != (self.height, self.width, 3) or arr.dtype != np.uint8:
            raise VisionDatasetError(
                f"frame must be uint8 ({self.height},{self.width},3), got {arr.shape} {arr.dtype}"
            )
        assert self._proc.stdin is not None
        self._proc.stdin.write(arr.tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        if proc.stdin is not None:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise VisionDatasetError(f"ffmpeg failed for {self.path} (rc={rc}): {stderr[-500:]}")


def _write_tasks_parquet(path: Path, tasks: list[str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({
        "task_index": pa.array(list(range(len(tasks))), type=pa.int64()),
        "__index_level_0__": pa.array(tasks, type=pa.string()),
    })
    meta = {
        "index_columns": ["__index_level_0__"],
        "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode", "numpy_type": "str",
                            "metadata": {"encoding": "UTF-8"}}],
        "columns": [
            {"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64",
             "metadata": None},
            {"name": None, "field_name": "__index_level_0__", "pandas_type": "object", "numpy_type": "str",
             "metadata": None},
        ],
        "attributes": {},
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.2.0",
    }
    schema_meta = dict(table.schema.metadata or {})
    schema_meta[b"pandas"] = json.dumps(meta).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(schema_meta), path, compression="snappy")


def _vec_array(vectors: Iterable[np.ndarray], pa: Any) -> Any:
    vector = pa.list_(pa.float32())
    return pa.array([[float(x) for x in np.asarray(v).reshape(-1)] for v in vectors], type=vector)


def _video_info(width: int, height: int, codec: str, fps: int) -> dict[str, Any]:
    return {
        "video.height": int(height),
        "video.width": int(width),
        "video.codec": VIDEO_CODEC_NAMES.get(codec, codec),
        "video.pix_fmt": "yuv420p",
        "video.is_depth_map": False,
        "video.fps": int(fps),
        "video.channels": 3,
        "has_audio": False,
    }


def make_contract(
    spec: Mapping[str, Any],
    obs_variant: str,
    *,
    dataset_id: str,
    source_hdf5: str,
    fps: float,
    task: str,
    data_source: str = "",
) -> dict[str, Any]:
    env = dict(spec["env"])
    env.update(
        {
            "skill": str(spec.get("skill", DEFAULT_SKILL)),
            "fps": float(fps),
            "dataset_id": dataset_id,
            "obs_variant": obs_variant,
            "source_hdf5_name": Path(source_hdf5).name if source_hdf5 else "",
            "task": task,
            "feature_keys": list(all_dataset_features(spec, obs_variant).keys()),
            "action_dim": int(spec["action"]["dim"]),
            "state_dim": int(spec["variants"][obs_variant]["features"][STATE_KEY]["shape"][0]),
            "predicate_version": str(spec.get("predicate_version", "pick_place_strict_v1")),
            "predicate": dict(spec.get("predicate") or {}),
            "action": {
                "dim": int(spec["action"]["dim"]),
                "definition": str(spec["action"].get("definition", "")),
                "gripper": dict(spec["action"].get("gripper") or {}),
                "rate_hz": int(spec["action"].get("rate_hz", spec["env"].get("control_rate_hz", 20))),
            },
            "data_source": data_source,
            "depth_recorded_unused": ["wrist_cam_depth"] if obs_variant == "vision" else [],
        }
    )
    return env


def nested_episode_lists(counts: Sequence[int], total_episodes: int) -> dict[str, list[int]]:
    """Nested sorted episode lists (e.g. 25<50<100<200) from sorted episode ids 0..total-1."""
    vals = [int(c) for c in counts]
    if not vals or any(c < 1 for c in vals):
        raise VisionDatasetError(f"subset counts must be positive ints, got {vals}")
    if any(b <= a for a, b in itertools.pairwise(vals)):
        raise VisionDatasetError(f"subset counts must be strictly increasing, got {vals}")
    if vals[-1] > int(total_episodes):
        raise VisionDatasetError(f"subset count {vals[-1]} exceeds total_episodes {total_episodes}")
    return {str(c): list(range(c)) for c in vals}


def _dump_stats(stats: Mapping[str, np.ndarray]) -> dict[str, list[float]]:
    return {key: np.asarray(value, dtype=np.float64).reshape(-1).tolist() for key, value in stats.items()}


def write_vision_dataset(
    episodes: Iterable[Mapping[str, Any]],
    root: str | Path,
    *,
    repo_id: str,
    obs_variant: str | None = None,
    spec: Mapping[str, Any] | None = None,
    fps: float = 20.0,
    robot_type: str = "go2_arx5",
    video_codec: str = "libsvtav1",
    video_crf: int = 30,
    video_gop: int = 2,
    source_hdf5: str = "",
    subset_counts: Sequence[int] | None = None,
    task_fallback: str | None = None,
) -> dict[str, Any]:
    """Write a complete LeRobot v3.0 dataset (vision video columns or privileged env-state) with pyarrow."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    spec = spec or load_observation_spec()
    if task_fallback is None:
        task_fallback = str(spec.get("task", DEFAULT_TASK))
    action_dim = int(spec["action"]["dim"])
    state_dim = int(spec["variants"][resolve_variant(spec, obs_variant)["name"]]["features"][STATE_KEY]["shape"][0])
    variant = resolve_variant(spec, obs_variant)
    variant_name = variant["name"]
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} exists and is not empty")
    root.mkdir(parents=True, exist_ok=True)
    fps_i = round(float(fps))
    if abs(fps_i - float(fps)) > 1e-9 or fps_i <= 0:
        raise VisionDatasetError(f"fps must be a positive integer, got {fps!r}")
    feature_defs = all_dataset_features(spec, variant_name)
    feature_keys = [k for k in feature_defs if k not in DEFAULT_FEATURES]
    video_keys = [k for k, ft in feature_defs.items() if ft["dtype"] == "video"]
    writer_opts = _video_info(
        int(spec["env"]["image_resolution"][1]),
        int(spec["env"]["image_resolution"][0]),
        video_codec,
        fps_i,
    )
    tasks: list[str] = []
    task_index: dict[str, int] = {}
    data_sources: set[str] = set()
    # collect all episodes first only for tasks? stream: tasks discovered per episode -> task_index needs stable
    # order; use first-seen order (single task in practice).
    rows: dict[str, list[np.ndarray]] = {
        "index": [], "episode_index": [], "frame_index": [], "timestamp": [], "task_index": [],
        STATE_KEY: [], ACTION_KEY: [],
    }
    if ENV_STATE_KEY in feature_defs:
        rows[ENV_STATE_KEY] = []
    ep_meta: dict[str, list[Any]] = {
        "episode_index": [], "tasks": [], "length": [],
        "data/chunk_index": [], "data/file_index": [],
        "dataset_from_index": [], "dataset_to_index": [],
        "meta/episodes/chunk_index": [], "meta/episodes/file_index": [],
    }
    for vkey in video_keys:
        for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
            ep_meta[f"videos/{vkey}/{suffix}"] = []
    ep_stats_rows: list[dict[str, np.ndarray]] = []
    global_feature_stats: dict[str, list[dict[str, np.ndarray]]] = {}
    pose_rows: list[dict[str, Any]] = []
    video_writers: dict[str, FfmpegVideoWriter] = {}
    video_cum_frames: dict[str, int] = {k: 0 for k in video_keys}
    if video_keys:
        h = int(spec["env"]["image_resolution"][0])
        w = int(spec["env"]["image_resolution"][1])
        for vkey in video_keys:
            path = root / VIDEO_PATH.format(video_key=vkey, chunk_index=0, file_index=0)
            video_writers[vkey] = FfmpegVideoWriter(
                path, w, h, fps_i, codec=video_codec, crf=video_crf, gop=video_gop
            )
    offset = 0
    ep_index = 0
    try:
        for ep in episodes:
            n = int(ep["length"])
            if n < 1:
                continue
            actions = np.asarray(ep["actions"], dtype=np.float32)
            state = np.asarray(ep["state"], dtype=np.float32)
            if actions.shape != (n, action_dim) or state.shape != (n, state_dim):
                raise VisionDatasetError(
                    f"{ep.get('demo')}: actions {actions.shape}/state {state.shape} mismatch for "
                    f"T={n} (expected action dim {action_dim}, state dim {state_dim})"
                )
            if ep.get("data_source"):
                data_sources.add(str(ep["data_source"]))
            task = str(ep.get("task") or task_fallback)
            if task not in task_index:
                task_index[task] = len(tasks)
                tasks.append(task)
            frame_index = np.arange(n, dtype=np.int64)
            episode_index = np.full(n, ep_index, dtype=np.int64)
            global_index = np.arange(offset, offset + n, dtype=np.int64)
            timestamp = (frame_index / float(fps)).astype(np.float32)
            task_idx = np.full(n, task_index[task], dtype=np.int64)
            rows["index"].append(global_index)
            rows["episode_index"].append(episode_index)
            rows["frame_index"].append(frame_index)
            rows["timestamp"].append(timestamp)
            rows["task_index"].append(task_idx)
            rows[STATE_KEY].append(state)
            rows[ACTION_KEY].append(actions)
            per_feature: dict[str, np.ndarray] = {
                STATE_KEY: state,
                ACTION_KEY: actions,
                "timestamp": timestamp,
                "frame_index": frame_index,
                "episode_index": episode_index,
                "index": global_index,
                "task_index": task_idx,
            }
            if ENV_STATE_KEY in feature_defs:
                env_state = np.asarray(ep["environment_state"], dtype=np.float32)
                if env_state.shape != (n, 14):
                    raise VisionDatasetError(f"environment_state shape {env_state.shape}, expected ({n}, 14)")
                rows[ENV_STATE_KEY].append(env_state)
                per_feature[ENV_STATE_KEY] = env_state
            video_stats: dict[str, dict[str, np.ndarray]] = {}
            for vkey in video_keys:
                images = ep["images"].get(vkey)
                if images is None:
                    raise VisionDatasetError(f"episode {ep.get('demo')} missing images for {vkey}")
                images = np.asarray(images)
                if len(images) != n:
                    raise VisionDatasetError(f"{vkey}: {len(images)} frames vs T={n}")
                writer = video_writers[vkey]
                for frame in images:
                    writer.write(frame)
                video_stats[vkey] = image_feature_stats(images[sample_indices(n)], count=n)
                start_s = video_cum_frames[vkey] / float(fps)
                video_cum_frames[vkey] += n
                end_s = video_cum_frames[vkey] / float(fps)
                ep_meta[f"videos/{vkey}/chunk_index"].append(0)
                ep_meta[f"videos/{vkey}/file_index"].append(0)
                ep_meta[f"videos/{vkey}/from_timestamp"].append(float(start_s))
                ep_meta[f"videos/{vkey}/to_timestamp"].append(float(end_s))
            ep_feature_stats_all: dict[str, dict[str, np.ndarray]] = {
                key: vector_feature_stats(value) for key, value in per_feature.items()
            }
            ep_feature_stats_all.update(video_stats)
            ep_stats_rows.append(ep_feature_stats_all)
            for key, stats in ep_feature_stats_all.items():
                global_feature_stats.setdefault(key, []).append(stats)
            ep_meta["episode_index"].append(ep_index)
            ep_meta["tasks"].append([task])
            ep_meta["length"].append(n)
            ep_meta["data/chunk_index"].append(0)
            ep_meta["data/file_index"].append(0)
            ep_meta["dataset_from_index"].append(offset)
            ep_meta["dataset_to_index"].append(offset + n)
            ep_meta["meta/episodes/chunk_index"].append(0)
            ep_meta["meta/episodes/file_index"].append(0)
            init = ep.get("initial_pose")
            pose_rows.append(
                {
                    "episode_index": ep_index,
                    "source_demo": ep.get("demo"),
                    "length": n,
                    "task": task,
                    **(init or {}),
                }
            )
            offset += n
            ep_index += 1
    finally:
        for writer in video_writers.values():
            writer.close()
    if ep_index == 0:
        shutil.rmtree(root, ignore_errors=True)
        raise VisionDatasetError("no episodes to convert")
    # data parquet
    concatenated = {key: np.concatenate(value, axis=0) for key, value in rows.items()}
    data_cols = {
        "index": pa.array(concatenated["index"], type=pa.int64()),
        "episode_index": pa.array(concatenated["episode_index"], type=pa.int64()),
        "frame_index": pa.array(concatenated["frame_index"], type=pa.int64()),
        "timestamp": pa.array(concatenated["timestamp"], type=pa.float32()),
        "task_index": pa.array(concatenated["task_index"], type=pa.int64()),
        STATE_KEY: _vec_array(concatenated[STATE_KEY], pa),
        ACTION_KEY: _vec_array(concatenated[ACTION_KEY], pa),
    }
    if ENV_STATE_KEY in concatenated:
        data_cols[ENV_STATE_KEY] = _vec_array(concatenated[ENV_STATE_KEY], pa)
    data_file = root / DATA_PATH.format(chunk_index=0, file_index=0)
    data_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(data_cols), data_file, compression="snappy", use_dictionary=True)
    # episodes parquet
    flat_stats: dict[str, list[Any]] = {}
    for row in ep_stats_rows:
        for feature, stats in row.items():
            for name, value in stats.items():
                flat_stats.setdefault(f"stats/{feature}/{name}", []).append(
                    np.asarray(value, dtype=np.float32).reshape(-1)
                )
    ep_cols: dict[str, Any] = {}
    for key, value in ep_meta.items():
        if key == "tasks":
            ep_cols[key] = pa.array(value, type=pa.list_(pa.string()))
        elif "timestamp" in key:
            ep_cols[key] = pa.array(value, type=pa.float64())
        else:
            ep_cols[key] = pa.array(value, type=pa.int64())
    for key, values in flat_stats.items():
        ep_cols[key] = _vec_array(values, pa)
    ep_file = root / EPISODES_PATH.format(chunk_index=0, file_index=0)
    ep_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(ep_cols), ep_file, compression="snappy")
    # info.json
    features: dict[str, Any] = {k: dict(v) for k, v in DEFAULT_FEATURES.items()}
    for key, ft in feature_defs.items():
        entry = dict(ft)
        if entry["dtype"] == "video":
            entry["info"] = writer_opts
        features[key] = entry
    video_info = {
        "codebase_version": V3,
        "robot_type": robot_type,
        "total_episodes": ep_index,
        "total_frames": int(offset),
        "total_tasks": len(tasks),
        "chunks_size": CHUNK_SIZE,
        "data_files_size_in_mb": DATA_FILES_SIZE_MB,
        "video_files_size_in_mb": VIDEO_FILES_SIZE_MB,
        "fps": fps_i,
        "splits": {"train": f"0:{ep_index}"},
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH if video_keys else None,
        "features": features,
    }
    (root / INFO_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / INFO_PATH).write_text(json.dumps(video_info, indent=4) + "\n")
    _write_tasks_parquet(root / TASKS_PATH, tasks)
    # stats.json (validated per-feature shapes; never flatten image (C,1,1) or std across episodes)
    aggregated_stats = {
        key: aggregate_feature_stats(per_ep) for key, per_ep in global_feature_stats.items()
    }
    global_stats = _stats_json_ready(aggregated_stats)
    stats_problems = validate_stats_shapes(global_stats, features)
    if stats_problems:
        raise VisionDatasetError("stats shape validation failed: " + "; ".join(stats_problems))
    (root / STATS_PATH).write_text(json.dumps(global_stats, indent=4) + "\n")
    # custom metadata (ignored by LeRobot): env contract + initial poses + episode lists
    contract = make_contract(
        spec, variant_name, dataset_id=repo_id, source_hdf5=source_hdf5, fps=float(fps), task=tasks[0],
        data_source=min(data_sources) if len(data_sources) == 1 else ("mixed" if data_sources else ""),
    )
    contract["data_sources"] = sorted(data_sources)
    if source_hdf5:
        contract["source_hdf5_name"] = Path(source_hdf5).name
    (root / "meta" / "cerberus_contract.json").write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    (root / "meta" / "initial_object_poses.json").write_text(
        json.dumps({"per_episode": pose_rows, "obs_variant": variant_name}, indent=2) + "\n"
    )
    if subset_counts:
        lists = nested_episode_lists(subset_counts, ep_index)
        (root / "meta" / "episode_lists.json").write_text(json.dumps(lists, indent=2) + "\n")
    else:
        lists = {}
    return {
        "root": str(root),
        "repo_id": repo_id,
        "obs_variant": variant_name,
        "episodes": ep_index,
        "frames": int(offset),
        "tasks": tasks,
        "features": list(features.keys()),
        "video_keys": video_keys,
        "subset_lists": lists,
    }


def verify_root(root: str | Path, spec: Mapping[str, Any] | None = None, obs_variant: str | None = None) -> dict[str, Any]:
    """Structural verification of a written vision/privileged dataset (pyarrow imported lazily)."""
    import pyarrow.parquet as pq

    root = Path(root)
    checks: list[str] = []
    failures: list[str] = []
    try:
        info = json.loads((root / INFO_PATH).read_text())
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "checks": [], "failures": [f"meta/info.json unreadable: {exc}"]}
    contract_doc: dict[str, Any] = {}
    contract_path = root / "meta" / "cerberus_contract.json"
    if contract_path.is_file():
        try:
            contract_doc = json.loads(contract_path.read_text())
        except Exception:  # noqa: BLE001
            contract_doc = {}
    if spec is None:
        spec = load_observation_spec(skill=str(contract_doc.get("skill", DEFAULT_SKILL)))
    if obs_variant is None:
        obs_variant = contract_doc.get("obs_variant")
    if obs_variant is None:
        obs_variant = "vision" if any(ft.get("dtype") == "video" for ft in info.get("features", {}).values()) else "privileged"
    if info.get("codebase_version") != V3:
        failures.append(f"codebase_version {info.get('codebase_version')!r} != {V3!r}")
    for key in ("codebase_version", "robot_type", "total_episodes", "total_frames", "total_tasks",
                "chunks_size", "data_files_size_in_mb", "video_files_size_in_mb", "fps", "splits",
                "data_path", "video_path", "features"):
        if key not in info:
            failures.append(f"info.json lacks {key}")
    expected = all_dataset_features(spec, obs_variant)
    for key, want in expected.items():
        got = info.get("features", {}).get(key)
        if got is None:
            failures.append(f"features lacks {key!r}")
            continue
        if got.get("dtype") != want["dtype"]:
            failures.append(f"{key}: dtype {got.get('dtype')!r} != {want['dtype']!r}")
        if [int(v) for v in got.get("shape", [])] != want["shape"]:
            failures.append(f"{key}: shape {got.get('shape')!r} != {want['shape']!r}")
    video_keys = [k for k, ft in expected.items() if ft["dtype"] == "video"]
    if video_keys:
        if info.get("video_path") is None:
            failures.append("vision dataset has video_path=null")
        for vkey in video_keys:
            patterns = list(root.glob(f"videos/{vkey}/chunk-*/file-*.mp4"))
            if not patterns:
                failures.append(f"no video file for {vkey}")
            elif patterns[0].stat().st_size == 0:
                failures.append(f"empty video file for {vkey}")
    data_files = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if not data_files:
        failures.append("no data parquet")
    else:
        table = pq.read_table(data_files[0])
        required = {"index", "episode_index", "frame_index", "timestamp", "task_index", STATE_KEY, ACTION_KEY}
        if ENV_STATE_KEY in expected:
            required.add(ENV_STATE_KEY)
        missing = required - set(table.column_names)
        if missing:
            failures.append(f"data parquet lacks {sorted(missing)}")
        else:
            if table.num_rows != int(info.get("total_frames", -1)):
                failures.append(f"data rows {table.num_rows} != total_frames {info.get('total_frames')}")
            if table.column("index").to_pylist() != list(range(table.num_rows)):
                failures.append("index is not 0..N-1")
            for key in (STATE_KEY, ACTION_KEY) + ((ENV_STATE_KEY,) if ENV_STATE_KEY in expected else ()):
                width = expected[key]["shape"][0]
                observed = max((len(v) for v in table.column(key).to_pylist()), default=0)
                if observed != width:
                    failures.append(f"{key} width {observed} != features {width}")
    episodes = sorted(root.glob("meta/episodes/chunk-*/file-*.parquet"))
    if not episodes:
        failures.append("no meta/episodes parquet")
    else:
        table = pq.read_table(episodes[0])
        if table.num_rows != int(info.get("total_episodes", -1)):
            failures.append("episode rows != total_episodes")
        for key in ("episode_index", "tasks", "length", "data/chunk_index", "data/file_index",
                    "dataset_from_index", "dataset_to_index"):
            if key not in table.column_names:
                failures.append(f"episodes parquet lacks {key}")
        for vkey in video_keys:
            for suffix in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                if f"videos/{vkey}/{suffix}" not in table.column_names:
                    failures.append(f"episodes parquet lacks videos/{vkey}/{suffix}")
    if not (root / TASKS_PATH).is_file():
        failures.append("no meta/tasks.parquet")
    if not (root / STATS_PATH).is_file():
        failures.append("no meta/stats.json")
    else:
        try:
            stats = json.loads((root / STATS_PATH).read_text())
        except Exception as exc:  # noqa: BLE001
            failures.append(f"meta/stats.json unreadable: {exc}")
        else:
            failures.extend(validate_stats_shapes(stats, info.get("features", {})))
    checks.append(f"obs_variant={obs_variant}")
    return {"ok": not failures, "checks": checks, "failures": failures}
