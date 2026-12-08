#!/usr/bin/env python3
"""Isaac Lab Mimic HDF5 -> LeRobot dataset, for the version the trainer actually reads (PLAN Rung 4).

Layout read (the Mimic / ``generate_dataset.py`` output, verified against the two real fixtures in
``~/cerberus-q-scratch/arena-min/isaaclab_arena/tests/test_data/*.hdf5``):

    data/demo_N/actions            (T, A)          A = 7 for the Go2+ARX5 action space
    data/demo_N/obs/<term>         (T, D) flat terms (record/annotate set concatenate_terms=False)
    data/demo_N/obs/datagen_info/**                (ignored here)
    data/demo_N/processed_actions  (T, A'), optional
    data/demo_N.attrs: num_samples, success
    data.attrs["env_args"]: JSON with env_name / dt / decimation / num_envs

Layout written (LeRobot **v3.0**, the version both the available clone and the intended trainer use; see
``post/lerobot_version.py``): ``meta/info.json``, ``meta/tasks.parquet``, ``meta/stats.json``,
``meta/episodes/chunk-000/file-000.parquet``, ``data/chunk-000/file-000.parquet``.

Two writers:

* ``--backend lerobot`` -- the real ``LeRobotDataset.create/add_frame/save_episode/finalize`` writer. Needs
  ``lerobot`` importable (the Isaac image does NOT ship it, ``docs/arena_mimic_check.md:564``; a throw-away venv
  does). This is the writer to prefer when it is available.
* ``--backend direct`` (default) -- writes the same v3.0 layout with pyarrow alone. This is what runs on the laptop
  and in the Isaac image. It is verified against lerobot's own source constants and column contract by
  ``verify_root`` (and by a real ``LeRobotDataset`` load when ``--verify-load`` runs with lerobot importable).

The state vector defaults to the concatenation, in this fixed order, of the flat policy observation terms our
recorder writes: ``joint_pos, joint_vel, eef_pos, eef_quat, gripper_pos`` (3+4+2+9+9 = 27 for the ARX5 fixture).
``obs/actions`` is NOT folded into the state (it is the action, already a feature).

Usage:
    python docs/arena_spike/q4/post/hdf5_to_lerobot.py --hdf5 IN.hdf5 --out-dir DIR [--repo-id X] [--fps 20]
        [--backend auto|direct|lerobot] [--verify-load] [--report report.json] [--clone PATH]

Exit codes: 0 written (and verified); 1 a real failure; 2 bad arguments.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

V3 = "v3.0"
INFO_PATH = "meta/info.json"
STATS_PATH = "meta/stats.json"
TASKS_PATH = "meta/tasks.parquet"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
CHUNK_SIZE = 1000
DEFAULT_STATE_KEYS = ("joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper_pos")
DEFAULT_TASK = "pick up the cube and place it in the bowl"
# lerobot.datasets.utils.DEFAULT_FEATURES, verbatim (utils.py:74-80 in the clone at v0.4.1-3).
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
    "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
    "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
    "index": {"dtype": "int64", "shape": (1,), "names": None},
    "task_index": {"dtype": "int64", "shape": (1,), "names": None},
}
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)

_CONST_RE = re.compile(r'^[ \t]*(CODEBASE_VERSION|DEFAULT_DATA_PATH|DEFAULT_EPISODES_PATH|DEFAULT_TASKS_PATH|'
                       r'DEFAULT_CHUNK_SIZE|INFO_PATH|STATS_PATH|DATA_DIR|VIDEO_DIR|EPISODES_DIR|'
                       r'CHUNK_FILE_PATTERN)[ \t]*=[ \t]*(.+?)[ \t]*$', re.MULTILINE)


# ---------------------------------------------------------------------------------------------------------
# Reading the Mimic file
# ---------------------------------------------------------------------------------------------------------
def _demo_sort_key(name: str) -> tuple:
    tail = name.rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, name)


def _obs_terms(demo_group) -> dict:
    """Leaf datasets under ``obs/`` by name (``datagen_info`` is a nested group and is skipped).

    The recorder sets ``concatenate_terms=False``, so terms are flat. If a file was recorded with concatenation on,
    the terms live under ``obs/policy/``; that group is the fallback rather than a hard failure.
    """
    def leaves(group) -> dict:
        return {key: group[key] for key in group if hasattr(group[key], "shape") and key != "actions"}

    terms = leaves(demo_group["obs"])
    if not terms and "policy" in demo_group["obs"]:
        terms = leaves(demo_group["obs"]["policy"])
    return terms


def _flat_obs_keys(demo_group) -> list[str]:
    return sorted(_obs_terms(demo_group))


def read_mimic(path: str | Path, state_keys: tuple[str, ...] = DEFAULT_STATE_KEYS,
               task: str = DEFAULT_TASK, include_failed: bool = False) -> dict:
    """Read every demo into numpy arrays. Needs h5py; pure read, no Isaac."""
    import h5py
    import numpy as np

    path = Path(path)
    episodes: list[dict] = []
    with h5py.File(path, "r") as f:
        data = f["data"]
        env_args: dict = {}
        try:
            env_args = json.loads(data.attrs.get("env_args", "{}")) or {}
        except (TypeError, ValueError):
            env_args = {}
        names = sorted((k for k in data if k.startswith("demo")), key=_demo_sort_key)
        skipped: list[dict] = []
        for name in names:
            demo = data[name]
            success = bool(demo.attrs.get("success", False))
            if not include_failed and not success:
                skipped.append({"demo": name, "reason": "success attr false"})
                continue
            actions = np.asarray(demo["actions"], dtype=np.float32)
            terms = _obs_terms(demo)
            wanted = [k for k in state_keys if k in terms]
            if not wanted:  # a file whose terms are named differently: use every flat leaf
                wanted = sorted(terms)
            if not wanted:
                raise ValueError(f"{name}: no flat observation terms under obs/ (looked for {list(state_keys)})")
            parts = []
            for key in wanted:
                arr = np.asarray(terms[key], dtype=np.float32)
                parts.append(arr.reshape(len(arr), -1) if arr.ndim > 1 else arr.reshape(-1, 1))
            state = np.concatenate(parts, axis=1) if parts else np.zeros((len(actions), 0), dtype=np.float32)
            frames = min([len(actions), *(len(p) for p in parts)]) if parts else len(actions)
            if frames <= 0:
                skipped.append({"demo": name, "reason": "no frames"})
                continue
            episodes.append({
                "demo": name,
                "actions": actions[:frames].reshape(frames, -1),
                "state": state[:frames],
                "task": str(demo.attrs.get("task", task)),
                "success": success,
            })
    if not episodes:
        raise ValueError(f"{path} has no usable demos (read {len(skipped)} skipped)")
    state_dim = episodes[0]["state"].shape[1]
    action_dim = episodes[0]["actions"].shape[1]
    for ep in episodes:
        if ep["state"].shape[1] != state_dim or ep["actions"].shape[1] != action_dim:
            raise ValueError(f"{ep['demo']} has state {ep['state'].shape} / action {ep['actions'].shape}; "
                             f"expected (*, {state_dim}) and (*, {action_dim})")
    return {"path": str(path), "env_args": env_args, "episodes": episodes, "skipped": skipped,
            "state_keys": [k for k in state_keys if k in _first_obs_keys(path)] or "all-flat-leaves",
            "state_dim": int(state_dim), "action_dim": int(action_dim)}


def _first_obs_keys(path: Path) -> list[str]:
    import h5py

    with h5py.File(path, "r") as f:
        for key in f["data"]:
            if key.startswith("demo"):
                return _flat_obs_keys(f["data"][key])
    return []


# ---------------------------------------------------------------------------------------------------------
# Direct v3.0 writer (pyarrow only)
# ---------------------------------------------------------------------------------------------------------
def _feature_stats(array) -> dict:
    """lerobot.datasets.compute_stats.get_feature_stats over axis 0, keepdims=False (keys min,max,mean,std,
    count,q01,q10,q50,q90,q99 -- compute_stats.py:425-457)."""
    import numpy as np

    a = np.asarray(array, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    stats = {"min": a.min(axis=0), "max": a.max(axis=0), "mean": a.mean(axis=0), "std": a.std(axis=0),
             "count": np.array([a.shape[0]], dtype=np.float64)}
    for q in QUANTILES:
        stats[f"q{round(q * 100):02d}"] = np.quantile(a, q, axis=0)
    return stats


def _write_tasks_parquet(path: Path, tasks: list[str]) -> None:
    """``meta/tasks.parquet`` exactly as ``utils.write_tasks`` leaves it: index = task string, column task_index.

    pandas is not required: the pandas metadata that makes ``pd.read_parquet`` restore the index is written by
    hand (pyarrow's own layout for a DataFrame whose index has no name: column ``__index_level_0__``).
    """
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


def write_direct(mimic: dict, root: str | Path, repo_id: str, fps: int, robot_type: str) -> dict:
    """Write a LeRobot v3.0 dataset with pyarrow only. Returns the layout document."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} exists and is not empty")
    episodes = mimic["episodes"]
    state_dim, action_dim = mimic["state_dim"], mimic["action_dim"]
    tasks = sorted({ep["task"] for ep in episodes})
    task_index = {task: i for i, task in enumerate(tasks)}

    rows = {"index": [], "episode_index": [], "frame_index": [], "timestamp": [], "task_index": [],
            "observation.state": [], "action": []}
    ep_rows = {key: [] for key in ("episode_index", "tasks", "length", "data/chunk_index", "data/file_index",
                                   "dataset_from_index", "dataset_to_index", "meta/episodes/chunk_index",
                                   "meta/episodes/file_index")}
    per_feature = {"observation.state": [], "action": [], "timestamp": [], "frame_index": [],
                   "episode_index": [], "index": [], "task_index": []}
    ep_stats_rows: list[dict] = []
    offset = 0
    for ep_index, ep in enumerate(episodes):
        n = len(ep["actions"])
        frame_index = np.arange(n, dtype=np.int64)
        episode_index = np.full(n, ep_index, dtype=np.int64)
        global_index = np.arange(offset, offset + n, dtype=np.int64)
        timestamp = (frame_index / float(fps)).astype(np.float32)
        task_idx = np.full(n, task_index[ep["task"]], dtype=np.int64)
        rows["index"].append(global_index)
        rows["episode_index"].append(episode_index)
        rows["frame_index"].append(frame_index)
        rows["timestamp"].append(timestamp)
        rows["task_index"].append(task_idx)
        rows["observation.state"].append(ep["state"].astype(np.float32))
        rows["action"].append(ep["actions"].astype(np.float32))
        per_feature["observation.state"].append(ep["state"])
        per_feature["action"].append(ep["actions"])
        per_feature["timestamp"].append(timestamp)
        per_feature["frame_index"].append(frame_index)
        per_feature["episode_index"].append(episode_index)
        per_feature["index"].append(global_index)
        per_feature["task_index"].append(task_idx)
        ep_stats_rows.append({f"stats/{key}/{name}": value for key, frames in per_feature.items()
                              for name, value in _feature_stats(frames[-1]).items()})
        ep_rows["episode_index"].append(ep_index)
        ep_rows["tasks"].append([ep["task"]])
        ep_rows["length"].append(n)
        ep_rows["data/chunk_index"].append(0)
        ep_rows["data/file_index"].append(0)
        ep_rows["dataset_from_index"].append(offset)
        ep_rows["dataset_to_index"].append(offset + n)
        ep_rows["meta/episodes/chunk_index"].append(0)
        ep_rows["meta/episodes/file_index"].append(0)
        offset += n

    concatenated = {key: np.concatenate(value, axis=0) for key, value in rows.items()}
    vector = pa.list_(pa.float32())

    def vec_array(vectors):
        """A pyarrow list<float32> from 1-D numpy rows (pyarrow will not take numpy scalars in a list)."""
        return pa.array([[float(x) for x in np.asarray(v).reshape(-1)] for v in vectors], type=vector)
    data_table = pa.table({
        "index": pa.array(concatenated["index"], type=pa.int64()),
        "episode_index": pa.array(concatenated["episode_index"], type=pa.int64()),
        "frame_index": pa.array(concatenated["frame_index"], type=pa.int64()),
        "timestamp": pa.array(concatenated["timestamp"], type=pa.float32()),
        "task_index": pa.array(concatenated["task_index"], type=pa.int64()),
        "observation.state": vec_array(concatenated["observation.state"]),
        "action": vec_array(concatenated["action"]),
    })
    data_file = root / DATA_PATH.format(chunk_index=0, file_index=0)
    data_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(data_table, data_file, compression="snappy", use_dictionary=True)

    episode_stats = {column: [row[column] for row in ep_stats_rows] for column in ep_stats_rows[0]}
    ep_table = pa.table({**{k: pa.array(v, type=pa.int64()) for k, v in ep_rows.items()
                            if k not in ("tasks", "data/chunk_index", "data/file_index",
                                         "meta/episodes/chunk_index", "meta/episodes/file_index")},
                         "tasks": pa.array(ep_rows["tasks"], type=pa.list_(pa.string())),
                         "data/chunk_index": pa.array(ep_rows["data/chunk_index"], type=pa.int64()),
                         "data/file_index": pa.array(ep_rows["data/file_index"], type=pa.int64()),
                         "meta/episodes/chunk_index": pa.array(ep_rows["meta/episodes/chunk_index"],
                                                               type=pa.int64()),
                         "meta/episodes/file_index": pa.array(ep_rows["meta/episodes/file_index"],
                                                              type=pa.int64()),
                         **{k: vec_array(values) for k, values in episode_stats.items()}})
    ep_file = root / EPISODES_PATH.format(chunk_index=0, file_index=0)
    ep_file.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(ep_table, ep_file, compression="snappy")

    features = {**DEFAULT_FEATURES,
                "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": None},
                "action": {"dtype": "float32", "shape": (action_dim,), "names": None}}
    info = {
        "codebase_version": V3,
        "robot_type": robot_type,
        "total_episodes": len(episodes),
        "total_frames": int(offset),
        "total_tasks": len(tasks),
        "chunks_size": CHUNK_SIZE,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "fps": int(fps),
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": DATA_PATH,
        "video_path": None,
        "features": {k: {**v, "shape": list(v["shape"])} for k, v in features.items()},
    }
    (root / INFO_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / INFO_PATH).write_text(json.dumps(info, indent=4) + "\n")
    _write_tasks_parquet(root / TASKS_PATH, tasks)
    global_stats = {f"{key}/{name}": value.tolist() for key, chunks in per_feature.items()
                    for name, value in _feature_stats(np.concatenate(chunks, axis=0)).items()}
    (root / STATS_PATH).write_text(json.dumps(global_stats, indent=4) + "\n")
    return {"root": str(root), "repo_id": repo_id, "episodes": len(episodes), "frames": int(offset),
            "tasks": tasks, "state_dim": state_dim, "action_dim": action_dim, "fps": fps}


def write_lerobot(mimic: dict, root: str | Path, repo_id: str, fps: int, robot_type: str) -> dict:
    """The real LeRobot writer (v3.0 in both the clone and 0.7.x). Needs ``lerobot`` importable."""
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type=robot_type,
        root=root,
        features={
            "observation.state": {"dtype": "float32", "shape": (mimic["state_dim"],), "names": None},
            "action": {"dtype": "float32", "shape": (mimic["action_dim"],), "names": None},
        },
    )
    for ep in mimic["episodes"]:
        for i in range(len(ep["actions"])):
            dataset.add_frame({"observation.state": np.asarray(ep["state"][i], dtype=np.float32),
                               "action": np.asarray(ep["actions"][i], dtype=np.float32),
                               "task": ep["task"]})
        dataset.save_episode()
    dataset.finalize()
    codebase = getattr(getattr(dataset, "meta", None), "codebase_version", None)
    return {"root": str(root), "repo_id": repo_id, "episodes": len(mimic["episodes"]),
            "frames": int(sum(len(ep["actions"]) for ep in mimic["episodes"])),
            "state_dim": mimic["state_dim"], "action_dim": mimic["action_dim"], "fps": fps,
            "codebase_version": codebase}


# ---------------------------------------------------------------------------------------------------------
# Verification against lerobot's own source constants and column contract
# ---------------------------------------------------------------------------------------------------------
def clone_constants(clone: str | Path | None) -> dict:
    """Read the v3.0 constants straight out of a lerobot checkout (no import: torch is not on the laptop)."""
    out: dict = {"root": str(clone) if clone else None}
    if not clone:
        return out
    path = Path(clone) / "src/lerobot/datasets/lerobot_dataset.py"
    utils = Path(clone) / "src/lerobot/datasets/utils.py"
    for file in (path, utils):
        if not file.is_file():
            continue
        text = file.read_text(encoding="utf-8", errors="replace")
        for match in _CONST_RE.finditer(text):
            value = match.group(2).split("#", 1)[0].strip().strip('"').strip("'")
            out.setdefault(match.group(1), value)
    return out


def expected_from_clone(consts: dict) -> dict:
    """The info.json fields lerobot's own constants pin (only those that are literals in the source)."""
    expected: dict = {}
    if consts.get("CODEBASE_VERSION"):
        expected["codebase_version"] = consts["CODEBASE_VERSION"]
    if consts.get("DATA_DIR") and consts.get("CHUNK_FILE_PATTERN"):
        expected["data_path"] = f"{consts['DATA_DIR']}/{consts['CHUNK_FILE_PATTERN']}.parquet"
    if str(consts.get("DEFAULT_CHUNK_SIZE", "")).isdigit():
        expected["chunks_size"] = int(consts["DEFAULT_CHUNK_SIZE"])
    return expected


def verify_root(root: str | Path, expected: dict | None = None) -> dict:
    """Structural check of a written dataset. Returns {"ok", "checks", "failures"}."""
    import pyarrow.parquet as pq

    root = Path(root)
    checks: list[str] = []
    failures: list[str] = []
    try:
        info = json.loads((root / INFO_PATH).read_text())
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "checks": [], "failures": [f"meta/info.json unreadable: {exc}"]}
    checks.append(f"codebase_version={info.get('codebase_version')}")
    if info.get("codebase_version") != V3:
        failures.append(f"codebase_version {info.get('codebase_version')!r} != {V3!r}")
    for key in ("codebase_version", "robot_type", "total_episodes", "total_frames", "total_tasks", "chunks_size",
                "data_files_size_in_mb", "video_files_size_in_mb", "fps", "splits", "data_path", "video_path",
                "features"):
        if key not in info:
            failures.append(f"info.json lacks {key}")
    expected = expected or {}
    for key, value in expected.items():
        if value and str(info.get(key)) != str(value):
            failures.append(f"info.{key}={info.get(key)!r} but lerobot's source says {value!r}")
    features = info.get("features") or {}
    for key in ("observation.state", "action", *DEFAULT_FEATURES):
        if key not in features:
            failures.append(f"features lacks {key}")
    data_files = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if not data_files:
        failures.append("no data/chunk-*/file-*.parquet")
    else:
        table = pq.read_table(data_files[0])
        names = set(table.column_names)
        required = {"index", "episode_index", "frame_index", "timestamp", "task_index", "observation.state",
                    "action"}
        missing = required - names
        if missing:
            failures.append(f"data parquet lacks {sorted(missing)}")
        else:
            frame_count = table.num_rows
            if frame_count != int(info.get("total_frames", -1)):
                failures.append(f"data rows {frame_count} != total_frames {info.get('total_frames')}")
            if table.column("index").to_pylist() != list(range(frame_count)):
                failures.append("index is not 0..N-1")
            for key in ("observation.state", "action"):
                width = ((features.get(key) or {}).get("shape") or [None])[0]
                observed = max((len(v) for v in table.column(key).to_pylist()), default=0)
                if width is not None and observed != width:
                    failures.append(f"{key} width {observed} != features {width}")
    episodes = sorted(root.glob("meta/episodes/chunk-*/file-*.parquet"))
    if not episodes:
        failures.append("no meta/episodes parquet")
    else:
        table = pq.read_table(episodes[0])
        if table.num_rows != int(info.get("total_episodes", -1)):
            failures.append(f"episode rows {table.num_rows} != total_episodes {info.get('total_episodes')}")
        for key in ("episode_index", "tasks", "length", "data/chunk_index", "data/file_index",
                    "dataset_from_index", "dataset_to_index"):
            if key not in table.column_names:
                failures.append(f"episodes parquet lacks {key}")
        if "dataset_from_index" in table.column_names and "length" in table.column_names:
            starts = table.column("dataset_from_index").to_pylist()
            lengths = table.column("length").to_pylist()
            if starts != [sum(lengths[:i]) for i in range(len(lengths))]:
                failures.append("dataset_from_index is not the running sum of lengths")
    tasks_file = root / TASKS_PATH
    if not tasks_file.is_file():
        failures.append("no meta/tasks.parquet")
    else:
        table = pq.read_table(tasks_file)
        if "__index_level_0__" not in table.column_names or "task_index" not in table.column_names:
            failures.append("tasks.parquet is not in the write_tasks layout")
        elif table.num_rows != int(info.get("total_tasks", -1)):
            failures.append(f"tasks rows {table.num_rows} != total_tasks {info.get('total_tasks')}")
    if not (root / STATS_PATH).is_file():
        failures.append("no meta/stats.json")
    return {"ok": not failures, "checks": checks, "failures": failures}


def verify_load(root: str | Path, repo_id: str) -> dict:
    """The only complete proof: load the dataset with ``LeRobotDataset`` itself."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id, root=Path(root))
    item = dataset[0]
    return {"loaded": len(dataset), "episodes": int(getattr(dataset.meta, "total_episodes", 0)),
            "codebase_version": getattr(dataset.meta, "codebase_version", None),
            "first_item_keys": sorted(item.keys()) if hasattr(item, "keys") else None}


# ---------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--out-dir", required=True, help="parent of the dataset; the dataset goes to <out-dir>/<repo_id>")
    ap.add_argument("--repo-id", default="cerberus/post_kitchen_go2_arx5")
    ap.add_argument("--fps", type=int, default=20, help="control rate (our env: dt 0.01 x decimation 5 = 20 Hz)")
    ap.add_argument("--robot-type", default="go2_arx5")
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--state-keys", default=",".join(DEFAULT_STATE_KEYS))
    ap.add_argument("--include-failed", action="store_true", help="also convert demos whose success attr is false")
    ap.add_argument("--backend", choices=("auto", "direct", "lerobot"), default="auto")
    ap.add_argument("--clone", default="/home/kevin/Documents/Projects/lerobot",
                    help="lerobot checkout used to cross-check the layout constants ('' to skip)")
    ap.add_argument("--verify-load", action="store_true", help="also load with LeRobotDataset (needs lerobot)")
    ap.add_argument("--report", default="")
    args = ap.parse_args(argv)

    report: dict = {"status": "running", "hdf5": args.hdf5, "out_dir": args.out_dir, "backend": args.backend}
    report_path = Path(args.report) if args.report else Path(args.out_dir) / "lerobot_conversion.json"
    try:
        mimic = read_mimic(args.hdf5, tuple(k.strip() for k in args.state_keys.split(",") if k.strip()),
                           args.task, args.include_failed)
        report.update(demos=len(mimic["episodes"]), skipped=mimic["skipped"], state_keys=mimic["state_keys"],
                      state_dim=mimic["state_dim"], action_dim=mimic["action_dim"],
                      env_args=mimic.get("env_args"))
        backend = args.backend
        if backend == "auto":
            try:
                import lerobot  # noqa: F401

                backend = "lerobot"
            except ImportError:
                backend = "direct"
        report["backend_used"] = backend
        root = Path(args.out_dir) / args.repo_id.replace("/", "_")
        writer = write_lerobot if backend == "lerobot" else write_direct
        report["written"] = writer(mimic, root, args.repo_id, args.fps, args.robot_type)
        consts = clone_constants(args.clone or None)
        report["lerobot_clone_constants"] = consts
        report["verify"] = verify_root(root, expected_from_clone(consts))
        if args.verify_load:
            report["verify_load"] = verify_load(root, args.repo_id)
        if not report["verify"]["ok"]:
            raise RuntimeError("layout verification failed: " + "; ".join(report["verify"]["failures"]))
        report["status"] = "done"
        rc = 0
    except BaseException as exc:  # noqa: BLE001 - the report is the deliverable
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc()[-3000:])
        rc = 1
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "backend_used", "demos", "written", "verify")
                      if k in report}, indent=2, default=str))
    if report["status"] != "done":
        print(report.get("error"), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
