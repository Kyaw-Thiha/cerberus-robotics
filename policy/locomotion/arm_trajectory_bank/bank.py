"""Arm trajectory bank format, deterministic split, deterministic NPZ writer, and loader.

Pure numpy at import time (h5py/pyarrow imported lazily by the builder). The bank is a pair of
files, ``trajectory_bank.npz`` + ``bank_manifest.json``; see ``outputs/s21_status/bank/status.md``.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = "1.0"
BANK_FILE = "trajectory_bank.npz"
MANIFEST_FILE = "bank_manifest.json"
JOINT_NAMES: tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 7))
GRIPPER_JOINT_NAMES: tuple[str, ...] = ("joint7", "joint8")
# Runtime joint order of the fused Go2+ARX5 robot (observation.yaml); arm joints are selected by name.
DEFAULT_RUNTIME_JOINT_ORDER: tuple[str, ...] = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "joint1",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
    "joint8",
)
DEFAULT_BASE_POS: tuple[float, ...] = (1.5, -2.6, 0.335)
DEFAULT_BASE_QUAT: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0)
DEFAULT_DT = 0.05
SPLITS = ("train", "validation")
SOURCE_ORDER: tuple[str, ...] = (
    "scripted_pick_place",
    "dart_pick_place",
    "drawer_s19",
    "drawer_it300",
)


class BankError(ValueError):
    """Raised when bank inputs or a bank directory do not match the format."""


@dataclass(frozen=True)
class Trajectory:
    """One arm trajectory loaded from a bank."""

    id: str
    source: str
    interface: str
    target_kind: str
    dt: float
    joint_names: tuple[str, ...]
    split: str
    states: np.ndarray
    targets: np.ndarray
    gripper_state: np.ndarray
    ee_pos: np.ndarray | None
    ee_quat: np.ndarray | None
    phases: np.ndarray | None
    speed_stats: dict[str, list[float]]


def trajectory_split(trajectory_id: str) -> str:
    """Deterministic 80/20 split: sha256(id)[:8] big-endian mod 5 == 0 is validation."""
    if not isinstance(trajectory_id, str) or not trajectory_id:
        raise BankError("trajectory id must be a non-empty string")
    digest = hashlib.sha256(trajectory_id.encode("utf-8")).digest()
    return "validation" if int.from_bytes(digest[:8], "big") % 5 == 0 else "train"


def speed_stats(states: np.ndarray, dt: float) -> dict[str, list[float]]:
    """Per-joint |dq/dt| median, p95 and max (rad/s) from an arm joint-position trajectory."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(JOINT_NAMES) or arr.shape[0] < 1:
        raise BankError(f"states must be (T, {len(JOINT_NAMES)}) with T >= 1, got {arr.shape}")
    if not np.isfinite(dt) or dt <= 0.0:
        raise BankError(f"dt must be finite and > 0, got {dt!r}")
    if arr.shape[0] == 1:
        speeds = np.zeros((1, arr.shape[1]), dtype=np.float64)
    else:
        speeds = np.abs(np.diff(arr, axis=0) / float(dt))
    return {
        "median": [float(v) for v in np.median(speeds, axis=0)],
        "p95": [float(v) for v in np.percentile(speeds, 95, axis=0)],
        "max": [float(v) for v in np.max(speeds, axis=0)],
    }


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]], axis=-1)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of xyzw quaternions (broadcast)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    qv = np.stack([v[..., 0], v[..., 1], v[..., 2], np.zeros_like(v[..., 0])], axis=-1)
    return quat_mul(quat_mul(q, qv), quat_conjugate(q))[..., :3]


def to_base_frame(
    pos: np.ndarray,
    quat: np.ndarray,
    base_pos: Sequence[float] | np.ndarray = DEFAULT_BASE_POS,
    base_quat: Sequence[float] | np.ndarray = DEFAULT_BASE_QUAT,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform env-frame positions/orientations (xyzw) into the robot base frame."""
    bp = np.asarray(base_pos, dtype=np.float64)
    bq = np.asarray(base_quat, dtype=np.float64)
    p = np.asarray(pos, dtype=np.float64)
    q = np.asarray(quat, dtype=np.float64)
    inv = quat_conjugate(bq)
    p_out = quat_rotate(inv, p - bp)
    q_out = quat_mul(inv, q)
    norm = np.linalg.norm(q_out, axis=-1, keepdims=True)
    q_out = q_out / np.where(norm == 0.0, 1.0, norm)
    return p_out.astype(np.float32), q_out.astype(np.float32)


def require_finite(name: str, arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise BankError(f"{name} contains NaN/Inf")
    return out


def write_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write an NPZ with fixed zip timestamps so identical arrays give identical bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key in sorted(arrays):
            info = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arrays[key]), allow_pickle=False)
            zf.writestr(info, buf.getvalue())


def manifest_path_for(path: str | Path) -> Path:
    p = Path(path)
    if p.is_dir():
        return p / MANIFEST_FILE
    if p.suffix == ".npz":
        return p.with_name(MANIFEST_FILE)
    return p


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load the bank manifest from a bank dir, npz path or manifest path."""
    mpath = manifest_path_for(path)
    if not mpath.is_file():
        raise BankError(f"bank manifest not found: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise BankError(f"unsupported bank format_version {manifest.get('format_version')!r}")
    return manifest


def load_bank(path: str | Path, split: str = "train") -> Iterator[Trajectory]:
    """Yield trajectories for ``split`` ("train", "validation" or "all") from a bank dir or npz."""
    if split not in ("train", "validation", "all"):
        raise BankError(f"split must be 'train', 'validation' or 'all', got {split!r}")
    manifest = load_manifest(path)
    p = Path(path)
    if p.is_dir():
        npz_path = p / str(manifest.get("bank_file", BANK_FILE))
    elif p.suffix == ".npz":
        npz_path = p
    else:
        npz_path = p.with_name(str(manifest.get("bank_file", BANK_FILE)))
    if not npz_path.is_file():
        raise BankError(f"bank arrays not found: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        for record in manifest.get("trajectories", []):
            if split != "all" and record.get("split") != split:
                continue
            prefix = str(record["npz_prefix"])
            states = np.asarray(data[f"{prefix}__states"], dtype=np.float32)
            targets = np.asarray(data[f"{prefix}__targets"], dtype=np.float32)
            gripper = np.asarray(data[f"{prefix}__gripper_state"], dtype=np.float32)
            ee_pos = np.asarray(data[f"{prefix}__ee_pos"], dtype=np.float32)
            ee_quat = np.asarray(data[f"{prefix}__ee_quat"], dtype=np.float32)
            phases = np.asarray(data[f"{prefix}__phases"])
            yield Trajectory(
                id=str(record["id"]),
                source=str(record["source"]),
                interface=str(record["interface"]),
                target_kind=str(record.get("target_kind", "")),
                dt=float(record["dt"]),
                joint_names=tuple(str(v) for v in record["joint_names"]),
                split=str(record["split"]),
                states=states,
                targets=targets,
                gripper_state=gripper,
                ee_pos=ee_pos if ee_pos.size else None,
                ee_quat=ee_quat if ee_quat.size else None,
                phases=phases if phases.size else None,
                speed_stats=dict(record["speed_stats"]),
            )
