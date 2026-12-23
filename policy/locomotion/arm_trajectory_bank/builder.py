"""Builder CLI for the arm trajectory bank (HDF5 demos and LeRobot v3 parquet rollouts)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from . import bank
else:  # direct script execution (no policy.locomotion package import -> Isaac Lab not needed)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from arm_trajectory_bank import bank

SOURCE_INPUT_FLAGS: dict[str, str] = {
    "scripted_pick_place": "--scripted-hdf5",
    "dart_pick_place": "--dart-hdf5",
    "drawer_s19": "--drawer-s19",
    "drawer_it300": "--drawer-it300",
}


def _demo_sort_key(name: str) -> tuple[int, Any]:
    tail = name.rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, name)


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def _hdf5_dt(env_args: Any, default_dt: float) -> float:
    raw = _decode_attr(env_args)
    if raw is None:
        return float(default_dt)
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else dict(raw)
        sim = parsed.get("sim_args", {})
        dt = float(sim.get("dt", 0.0)) * float(sim.get("decimation", 1.0))
    except (TypeError, ValueError, json.JSONDecodeError):
        return float(default_dt)
    return dt if dt > 0.0 else float(default_dt)


def _runtime_joint_order(attrs: Any) -> list[str]:
    raw = None
    for key in ("runtime_joint_order", "joint_order"):
        if key in attrs:
            raw = attrs[key]
            break
    if raw is None:
        return list(bank.DEFAULT_RUNTIME_JOINT_ORDER)
    raw = _decode_attr(raw)
    if isinstance(raw, str):
        raw = json.loads(raw)
    order = [str(v) for v in raw]
    if len(order) != len(set(order)):
        raise bank.BankError("runtime_joint_order contains duplicate joint names")
    missing = [name for name in bank.JOINT_NAMES if name not in order]
    if missing:
        raise bank.BankError(f"runtime_joint_order missing arm joints: {missing}")
    return order


def _read_phases(episode: Any, n: int) -> np.ndarray:
    raw = None
    for key in ("phases", "phase_labels"):
        if key in episode:
            node = episode[key]
            raw = np.asarray(node[()]) if hasattr(node, "shape") else node
            break
        if key in getattr(episode, "attrs", {}):
            raw = episode.attrs[key]
            break
    if raw is None:
        return np.array([], dtype="<U1")
    if isinstance(raw, (bytes, str)):
        decoded = _decode_attr(raw)
        raw = json.loads(decoded) if isinstance(decoded, str) and decoded.strip().startswith("[") else [decoded]
    values = []
    for item in raw:
        item = _decode_attr(item)
        if isinstance(item, (list, tuple, np.ndarray)):
            item = item[0] if len(item) else ""
        values.append(str(item))
    if len(values) != n:
        raise bank.BankError(f"phases has {len(values)} labels, expected {n}")
    return np.asarray(values, dtype=str)


def _robot_root_pose(episode: Any, n: int) -> tuple[np.ndarray, np.ndarray] | None:
    candidates = (
        "states/articulation/robot/root_pose",
        "states/robot/root_pose",
        "initial_state/articulation/robot/root_pose",
        "initial_state/robot/root_pose",
    )
    for path in candidates:
        node: Any = episode
        found = True
        for part in path.split("/"):
            if not hasattr(node, "keys") or part not in node:
                found = False
                break
            node = node[part]
        if not found:
            continue
        raw = np.asarray(node[()], dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None]
        if raw.ndim != 2 or raw.shape[1] < 7:
            continue
        if raw.shape[0] == 1 and n > 1:
            raw = np.repeat(raw, n, axis=0)
        if raw.shape[0] < n:
            continue
        return raw[:n, :3], raw[:n, 3:7]
    return None


def _obs_terms(episode: Any) -> Any:
    if "obs" not in episode:
        raise bank.BankError("episode missing obs group")
    obs = episode["obs"]
    if "joint_pos" not in obs and "policy" in obs:
        obs = obs["policy"]
    return obs


def _gripper_state(obs: Any, actions: np.ndarray, n: int) -> np.ndarray:
    if "gripper_pos" in obs:
        gripper = np.asarray(obs["gripper_pos"][()], dtype=np.float32)
        if gripper.ndim != 2 or gripper.shape != (n, 2):
            raise bank.BankError(f"gripper_pos shape {gripper.shape}, expected ({n}, 2)")
        return gripper
    if actions.shape[1] < 7:
        raise bank.BankError(f"actions shape {actions.shape} lacks gripper command dim 6")
    opened = np.where(actions[:, 6] >= 0.0, 0.044, 0.0).astype(np.float32)
    return np.stack([opened, opened], axis=1)


def _ee_pose_hdf5(episode: Any, obs: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    if "eef_pos" not in obs or "eef_quat" not in obs:
        return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)
    pos = np.asarray(obs["eef_pos"][()], dtype=np.float32)
    quat = np.asarray(obs["eef_quat"][()], dtype=np.float32)
    if pos.shape != (n, 3) or quat.shape != (n, 4):
        raise bank.BankError(f"eef_pos/eef_quat shapes {pos.shape}/{quat.shape}, expected ({n},3)/({n},4)")
    root = _robot_root_pose(episode, n)
    if root is None:
        base_pos, base_quat = bank.DEFAULT_BASE_POS, bank.DEFAULT_BASE_QUAT
    else:
        base_pos, base_quat = root
    return bank.to_base_frame(pos, quat, base_pos, base_quat)


def _read_hdf5_episodes(
    path: Path, source: str, *, is_drawer: bool, default_dt: float
) -> Iterator[dict[str, Any]]:
    import h5py

    with h5py.File(path, "r") as fh:
        if "data" not in fh:
            raise bank.BankError(f"{path}: missing data group")
        data = fh["data"]
        dt = _hdf5_dt(data.attrs.get("env_args"), default_dt)
        order = _runtime_joint_order(data.attrs)
        arm_idx = [order.index(name) for name in bank.JOINT_NAMES]
        names = sorted((k for k in data if k.startswith("demo")), key=_demo_sort_key)
        if not names:
            raise bank.BankError(f"{path}: no data/demo_* groups")
        for name in names:
            episode = data[name]
            if "actions" not in episode:
                raise bank.BankError(f"{path}:{name}: missing actions")
            actions = np.asarray(episode["actions"][()], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[0] < 1:
                raise bank.BankError(f"{path}:{name}: actions shape {actions.shape}, expected (T, 7)")
            n = int(actions.shape[0])
            obs = _obs_terms(episode)
            if "joint_pos" not in obs:
                raise bank.BankError(f"{path}:{name}: missing obs/joint_pos")
            joint_pos = np.asarray(obs["joint_pos"][()], dtype=np.float32)
            if joint_pos.ndim != 2 or joint_pos.shape[0] != n or joint_pos.shape[1] <= max(arm_idx):
                raise bank.BankError(
                    f"{path}:{name}: joint_pos shape {joint_pos.shape}, expected ({n}, > {max(arm_idx)})"
                )
            states = joint_pos[:, arm_idx]
            if is_drawer:
                interface, target_kind = "joint_target", "joint_position"
                if actions.shape[1] < 6:
                    raise bank.BankError(f"{path}:{name}: actions shape {actions.shape} lacks arm dims")
                targets = actions[:, :6]
            else:
                interface, target_kind = "velocity", "joint_velocity"
                if "joint_vel" in obs:
                    joint_vel = np.asarray(obs["joint_vel"][()], dtype=np.float32)
                    if joint_vel.ndim != 2 or joint_vel.shape[0] != n or joint_vel.shape[1] <= max(arm_idx):
                        raise bank.BankError(
                            f"{path}:{name}: joint_vel shape {joint_vel.shape}, "
                            f"expected ({n}, > {max(arm_idx)})"
                        )
                    targets = joint_vel[:, arm_idx]
                else:
                    targets = (
                        np.gradient(states.astype(np.float64), dt, axis=0).astype(np.float32)
                        if n > 1
                        else np.zeros_like(states)
                    )
            gripper = _gripper_state(obs, actions, n)
            ee_pos, ee_quat = _ee_pose_hdf5(episode, obs, n)
            phases = _read_phases(episode, n)
            yield {
                "id": f"{source}:{name}",
                "source": source,
                "interface": interface,
                "target_kind": target_kind,
                "dt": dt,
                "states": states,
                "targets": targets,
                "gripper_state": gripper,
                "ee_pos": ee_pos,
                "ee_quat": ee_quat,
                "phases": phases,
            }


def _read_lerobot_episodes(
    root: Path, source: str, *, default_dt: float
) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    fps = info.get("fps")
    dt_info = 1.0 / float(fps) if isinstance(fps, (int, float)) and float(fps) > 0 else None
    files = sorted(root.glob("data/chunk-*/file-*.parquet"))
    if not files:
        raise bank.BankError(f"{root}: no data/chunk-*/file-*.parquet files")
    required = {"episode_index", "frame_index", "observation.state", "action"}
    schemas = []
    for path in files:
        names = set(pq.read_schema(path).names)
        missing = sorted(required - names)
        if missing:
            raise bank.BankError(f"{path}: missing columns {missing}")
        schemas.append(names)
    columns = ["episode_index", "frame_index", "observation.state", "action"]
    if all("timestamp" in names for names in schemas):
        columns.append("timestamp")
    import pyarrow as pa

    table = pa.concat_tables([pq.read_table(path, columns=columns) for path in files])
    episode_col = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
    frame_col = np.asarray(table.column("frame_index").to_pylist(), dtype=np.int64)
    state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32)
    action = np.asarray(table.column("action").to_pylist(), dtype=np.float32)
    if state.ndim != 2 or state.shape[1] < 15:
        raise bank.BankError(f"{root}: observation.state shape {state.shape}, expected (N, >= 15)")
    if action.ndim != 2 or action.shape[1] < 7:
        raise bank.BankError(f"{root}: action shape {action.shape}, expected (N, >= 7)")
    timestamps = (
        np.asarray(table.column("timestamp").to_pylist(), dtype=np.float64)
        if "timestamp" in table.column_names
        else None
    )
    for ep in sorted(int(v) for v in np.unique(episode_col)):
        rows = np.flatnonzero(episode_col == ep)
        if len(rows) == 0:
            continue
        rows = rows[np.argsort(frame_col[rows], kind="stable")]
        st = state[rows]
        ac = action[rows]
        n = len(rows)
        dt = dt_info
        if dt is None and timestamps is not None and n > 1:
            diffs = np.diff(timestamps[rows])
            diffs = diffs[diffs > 0]
            dt = float(np.median(diffs)) if diffs.size else None
        if dt is None:
            dt = float(default_dt)
        states = st[:, 0:6]
        targets = ac[:, 0:6]
        gripper = st[:, 6:8]
        ee_pos, ee_quat = bank.to_base_frame(st[:, 8:11], st[:, 11:15])
        yield {
            "id": f"{source}:ep_{ep:06d}",
            "source": source,
            "interface": "joint_target",
            "target_kind": "joint_position",
            "dt": dt,
            "states": states,
            "targets": targets,
            "gripper_state": gripper,
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "phases": np.array([], dtype="<U1"),
        }


def _validate_episode(ep: Mapping[str, Any]) -> None:
    n = int(np.asarray(ep["states"]).shape[0])
    for key in ("states", "targets"):
        arr = bank.require_finite(key, ep[key])
        if arr.shape != (n, 6):
            raise bank.BankError(f"{ep['id']}: {key} shape {arr.shape}, expected ({n}, 6)")
    gripper = bank.require_finite("gripper_state", ep["gripper_state"])
    if gripper.shape != (n, 2):
        raise bank.BankError(f"{ep['id']}: gripper_state shape {gripper.shape}, expected ({n}, 2)")
    ee_pos = np.asarray(ep["ee_pos"], dtype=np.float32)
    ee_quat = np.asarray(ep["ee_quat"], dtype=np.float32)
    if ee_pos.size == 0 and ee_quat.size == 0:
        pass
    elif ee_pos.shape != (n, 3) or ee_quat.shape != (n, 4):
        raise bank.BankError(
            f"{ep['id']}: ee_pos/ee_quat shapes {ee_pos.shape}/{ee_quat.shape}, expected ({n},3)/({n},4)"
        )
    else:
        bank.require_finite("ee_pos", ee_pos)
        bank.require_finite("ee_quat", ee_quat)
    phases = np.asarray(ep["phases"])
    if phases.size not in (0, n):
        raise bank.BankError(f"{ep['id']}: phases length {phases.size}, expected 0 or {n}")
    if not np.isfinite(ep["dt"]) or ep["dt"] <= 0.0:
        raise bank.BankError(f"{ep['id']}: invalid dt {ep['dt']!r}")


def build_bank(
    inputs: Mapping[str, str | Path | None],
    out_dir: str | Path,
    *,
    default_dt: float = bank.DEFAULT_DT,
) -> dict[str, Any]:
    """Build trajectory_bank.npz + bank_manifest.json from source paths (missing/None skipped)."""
    unknown = set(inputs) - set(bank.SOURCE_ORDER)
    if unknown:
        raise bank.BankError(f"unknown source(s): {sorted(unknown)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []
    source_info: dict[str, Any] = {}
    for source in bank.SOURCE_ORDER:
        spec = inputs.get(source)
        if spec is None:
            continue
        path = Path(spec)
        if not path.exists():
            raise bank.BankError(f"{source}: input path not found: {path}")
        if source in ("scripted_pick_place", "dart_pick_place"):
            if not path.is_file():
                raise bank.BankError(f"{source}: expected an HDF5 file, got {path}")
            episodes = _read_hdf5_episodes(path, source, is_drawer=False, default_dt=default_dt)
            kind = "hdf5"
        elif path.is_dir():
            episodes = _read_lerobot_episodes(path, source, default_dt=default_dt)
            kind = "lerobot_parquet"
        else:
            episodes = _read_hdf5_episodes(path, source, is_drawer=True, default_dt=default_dt)
            kind = "hdf5"
        count = 0
        for ep in episodes:
            _validate_episode(ep)
            collected.append(ep)
            count += 1
        if count == 0:
            raise bank.BankError(f"{source}: no trajectories found in {path}")
        source_info[source] = {"input": str(path), "kind": kind, "count": count}
    if not collected:
        raise bank.BankError("no input sources supplied")

    seen: set[str] = set()
    for ep in collected:
        if ep["id"] in seen:
            raise bank.BankError(f"duplicate trajectory id {ep['id']!r}")
        seen.add(ep["id"])
    collected.sort(key=lambda ep: (bank.SOURCE_ORDER.index(ep["source"]), ep["id"]))

    arrays: dict[str, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    split_ids: dict[str, list[str]] = {"train": [], "validation": []}
    for index, ep in enumerate(collected):
        prefix = f"traj_{index:04d}"
        split = bank.trajectory_split(ep["id"])
        split_ids[split].append(ep["id"])
        states = bank.require_finite("states", ep["states"])
        targets = bank.require_finite("targets", ep["targets"])
        gripper = bank.require_finite("gripper_state", ep["gripper_state"])
        ee_pos = np.asarray(ep["ee_pos"], dtype=np.float32)
        ee_quat = np.asarray(ep["ee_quat"], dtype=np.float32)
        phases = np.asarray(ep["phases"])
        arrays[f"{prefix}__states"] = states
        arrays[f"{prefix}__targets"] = targets
        arrays[f"{prefix}__gripper_state"] = gripper
        arrays[f"{prefix}__ee_pos"] = ee_pos
        arrays[f"{prefix}__ee_quat"] = ee_quat
        arrays[f"{prefix}__phases"] = phases
        records.append(
            {
                "id": ep["id"],
                "source": ep["source"],
                "interface": ep["interface"],
                "target_kind": ep["target_kind"],
                "dt": float(ep["dt"]),
                "length": int(states.shape[0]),
                "joint_names": list(bank.JOINT_NAMES),
                "split": split,
                "speed_stats": bank.speed_stats(states, float(ep["dt"])),
                "ee_pose_available": bool(ee_pos.size > 0),
                "phases_available": bool(phases.size > 0),
                "npz_prefix": prefix,
            }
        )

    npz_path = out / bank.BANK_FILE
    bank.write_npz(npz_path, arrays)
    manifest: dict[str, Any] = {
        "format_version": bank.FORMAT_VERSION,
        "bank_file": bank.BANK_FILE,
        "joint_names": list(bank.JOINT_NAMES),
        "split_rule": "sha256(id)[:8] big-endian mod 5 == 0 -> validation else train",
        "sources": source_info,
        "split": split_ids,
        "trajectories": records,
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(npz_path.read_bytes() + b"\0" + canonical).hexdigest()
    manifest["content_hash"] = f"sha256:{digest}"
    (out / bank.MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the arm trajectory bank (NPZ + manifest).")
    for source, flag in SOURCE_INPUT_FLAGS.items():
        parser.add_argument(flag, dest=source, type=Path, default=None, help=f"input for {source}")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dt", type=float, default=bank.DEFAULT_DT, help="fallback dt (s)")
    args = parser.parse_args(argv)
    inputs = {source: getattr(args, source) for source in bank.SOURCE_ORDER}
    try:
        manifest = build_bank(inputs, args.out_dir, default_dt=args.dt)
    except bank.BankError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary = {
        "out_dir": str(args.out_dir),
        "content_hash": manifest["content_hash"],
        "counts": {k: v["count"] for k, v in manifest["sources"].items()},
        "splits": {k: len(v) for k, v in manifest["split"].items()},
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
