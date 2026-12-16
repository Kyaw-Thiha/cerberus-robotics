# This file is part of JEPLO-derived code (GPL-3.0); see plugin README.md.
# Copyright (c) 2026 Qihao Yuan (JEPLO); CPU-split glue (c) 2026 Cerberus.
"""Pure-numpy Livox scan-mode data loading and ray sampling math (no torch).

Same algorithm as JEPLO `sensor/livox_scan_generator.py`:
- scan pattern table `<name>.npy` has columns (azimuth, elevation) in radians (N, 2);
- keep rays inside the configured horizontal/vertical FOV;
- per step sample `n_samples` consecutive angles from the (per-env) circular cursor;
- direction = (cos(el) cos(az), cos(el) sin(az), sin(el)).

Data location: the `.npy` tables are JEPLO's local checkout data (e.g. 6.4 MB `mid360.npy`) and are
NOT committed to git. Resolution order:
1. ``JEPLO_SCAN_MODE_DIR`` environment variable (directory containing ``<name>.npy``);
2. ``<plugin>/env/sensor/scan_mode/<name>.npy`` (if the file was copied there by the box setup);
3. ``<repo>/third_party/jeplo/training/go2_parkour/go2_parkour/sensor/scan_mode/<name>.npy``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

LIVOX_LIDAR_PARAMS = {
    "avia": {"laser_min_range": 0.1, "laser_max_range": 200.0, "horizontal_fov": 70.4, "vertical_fov": 77.2, "samples": 24000},
    "HAP": {"laser_min_range": 0.1, "laser_max_range": 200.0, "samples": 45300, "downsample": 1},
    "horizon": {"laser_min_range": 0.1, "laser_max_range": 200.0, "horizontal_fov": 81.7, "vertical_fov": 25.1, "samples": 24000},
    "mid40": {"laser_min_range": 0.1, "laser_max_range": 200.0, "horizontal_fov": 81.7, "vertical_fov": 25.1, "samples": 24000},
    "mid70": {"laser_min_range": 0.1, "laser_max_range": 200.0, "horizontal_fov": 70.4, "vertical_fov": 70.4, "samples": 10000},
    "mid360": {"laser_min_range": 0.1, "laser_max_range": 200.0, "samples": 3000},
    "tele": {"laser_min_range": 0.1, "laser_max_range": 200.0, "horizontal_fov": 14.5, "vertical_fov": 16.1, "samples": 24000},
}


def scan_mode_candidates(name: str) -> list[Path]:
    """Candidate paths for ``<name>.npy`` in documented resolution order."""
    candidates: list[Path] = []
    env_dir = os.environ.get("JEPLO_SCAN_MODE_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / f"{name}.npy")
    plugin_dir = Path(__file__).resolve().parent / "scan_mode"
    candidates.append(plugin_dir / f"{name}.npy")
    repo_root = Path(__file__).resolve().parents[6]
    candidates.append(
        repo_root
        / "third_party"
        / "jeplo"
        / "training"
        / "go2_parkour"
        / "go2_parkour"
        / "sensor"
        / "scan_mode"
        / f"{name}.npy"
    )
    return candidates


def resolve_scan_mode_file(name: str) -> Path:
    """Return the first existing scan-mode file, else raise FileNotFoundError with searched paths."""
    if name not in LIVOX_LIDAR_PARAMS:
        raise ValueError(f"Invalid LiDAR name: {name}")
    candidates = scan_mode_candidates(name)
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Scan mode file for '{name}' not found. Searched: {searched}. "
        "Set JEPLO_SCAN_MODE_DIR to the directory holding the JEPLO scan_mode/*.npy tables."
    )


def load_fov_filtered_scan_angles(
    name: str,
    horizontal_fov_deg: tuple[float, float],
    vertical_fov_deg: tuple[float, float],
    path: str | Path | None = None,
) -> tuple[np.ndarray, int]:
    """Load ``name.npy`` and filter to the FOV.

    Returns ``(ray_angles (n_rays, 2) float32, n_samples)`` where ``n_samples`` is JEPLO's
    ``round(3000 * fov_mask.mean())``. Exact match with ``LivoxScanGenerator.__init__``.
    """
    params = LIVOX_LIDAR_PARAMS[name]
    n_samples_base = int(params["samples"])
    file_path = Path(path) if path is not None else resolve_scan_mode_file(name)
    ray_angles = np.load(file_path)
    if ray_angles.ndim != 2 or ray_angles.shape[1] != 2:
        raise ValueError(f"{file_path}: expected (N, 2) angles, got {ray_angles.shape}")
    azimuth = (ray_angles[:, 0] + np.pi) % (2.0 * np.pi) - np.pi
    elevation = ray_angles[:, 1]
    fov_mask = (
        (azimuth >= np.deg2rad(horizontal_fov_deg[0]))
        & (azimuth <= np.deg2rad(horizontal_fov_deg[1]))
        & (elevation >= np.deg2rad(vertical_fov_deg[0]))
        & (elevation <= np.deg2rad(vertical_fov_deg[1]))
    )
    n_samples = round(n_samples_base * float(fov_mask.mean()))
    filtered = np.asarray(ray_angles[fov_mask], dtype=np.float32)
    return filtered, n_samples


def sample_ray_angles_numpy(
    ray_angles: np.ndarray,
    curr_start_index: np.ndarray,
    n_samples: int,
    env_ids: np.ndarray | None = None,
    downsample: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n_samples`` consecutive angles per env, advancing the cursor in place.

    Returns ``(angles (len(env_ids), n_samples, 2), new_cursor (len(env_ids),))``.
    """
    n_rays = ray_angles.shape[0]
    if env_ids is None:
        env_ids = np.arange(curr_start_index.shape[0])
    env_ids = np.asarray(env_ids, dtype=np.int64)
    if downsample > 1 and n_samples % downsample != 0:
        raise ValueError("Downsampling factor must divide the number of samples evenly.")
    sample_offsets = np.arange(n_samples, dtype=np.int64)
    indices = curr_start_index[env_ids][:, None] + sample_offsets[None, :]
    wrapped = indices % n_rays
    ray_out = ray_angles[wrapped]
    new_cursor = (curr_start_index[env_ids] + n_samples) % n_rays
    if downsample > 1:
        ray_out = ray_out[:, ::downsample, :]
    return ray_out, new_cursor


def angles_to_directions_numpy(ray_angles: np.ndarray) -> np.ndarray:
    """(N, n_samples, 2) (az, el) radians -> (N, n_samples, 3) unit directions."""
    cos_phi = np.cos(ray_angles[..., 1])
    sin_phi = np.sin(ray_angles[..., 1])
    cos_theta = np.cos(ray_angles[..., 0])
    sin_theta = np.sin(ray_angles[..., 0])
    out = np.empty(ray_angles.shape[:-1] + (3,), dtype=np.float32)
    out[..., 0] = cos_phi * cos_theta
    out[..., 1] = cos_phi * sin_theta
    out[..., 2] = sin_phi
    return out


__all__ = [
    "LIVOX_LIDAR_PARAMS",
    "angles_to_directions_numpy",
    "load_fov_filtered_scan_angles",
    "resolve_scan_mode_file",
    "sample_ray_angles_numpy",
    "scan_mode_candidates",
]
