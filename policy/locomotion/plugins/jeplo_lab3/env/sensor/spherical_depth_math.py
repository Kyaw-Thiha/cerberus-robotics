# This file is part of JEPLO-derived code (GPL-3.0); see plugin README.md.
# Copyright (c) 2026 Qihao Yuan (JEPLO); CPU-split glue (c) 2026 Cerberus.
"""Pure-numpy spherical depth-image binning and scan normalisation (no torch).

Matches JEPLO `sensor/spherical_depth_generator.py`:
- bin points in the sensor frame by spherical angles into a (V, H) grid, keeping the minimum
  range per bin (``scatter_reduce reduce="amin"``), unfilled bins = ``max_distance``;
- valid hit mask requires finite range and ``r > 0.1``;
- theta = asin(z/r), phi = atan2(y, x); bin = round((angle - fov_low) / resolution);
- normalisation: add Gaussian noise, clamp [0, max_distance], divide by max_distance, and blank the
  bottom ``bottom_dropout_fraction`` rows with an exponential per-row dropout probability.
"""

from __future__ import annotations

import math

import numpy as np


def bin_points_to_spherical_grid(
    points_b: np.ndarray,
    vertical_fov_deg: tuple[float, float],
    horizontal_fov_deg: tuple[float, float],
    vertical_num_rays: int,
    horizontal_num_rays: int,
    max_distance: float,
    min_range: float = 0.1,
) -> np.ndarray:
    """Project sensor-frame hit points ``(N, num_rays, 3)`` into ``(N, V, H)`` ranges in metres."""
    points_b = np.asarray(points_b, dtype=np.float64)
    if points_b.ndim != 3 or points_b.shape[-1] != 3:
        raise ValueError(f"points_b must be (N, rays, 3), got {points_b.shape}")
    n_envs = points_b.shape[0]
    v_low = math.radians(float(vertical_fov_deg[0]))
    v_high = math.radians(float(vertical_fov_deg[1]))
    h_low = math.radians(float(horizontal_fov_deg[0]))
    h_high = math.radians(float(horizontal_fov_deg[1]))
    theta_res = (v_high - v_low) / vertical_num_rays
    phi_res = (h_high - h_low) / horizontal_num_rays

    # JEPLO adds 1e-6 before the range test so exact zero points stay finite and fail r > 0.1
    r = np.linalg.norm(points_b, axis=-1) + 1e-6
    valid = np.isfinite(r) & (r > min_range)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_over_r = np.clip(points_b[..., 2] / r, -1.0, 1.0)
        theta = np.arcsin(z_over_r)
        phi = np.arctan2(points_b[..., 1], points_b[..., 0])
    theta = np.where(valid, theta, v_low)
    phi = np.where(valid, phi, h_low)
    theta_bins = np.round((theta - v_low) / theta_res).astype(np.int64)
    phi_bins = np.round((phi - h_low) / phi_res).astype(np.int64)
    valid &= (theta_bins >= 0) & (theta_bins < vertical_num_rays)
    valid &= (phi_bins >= 0) & (phi_bins < horizontal_num_rays)
    theta_bins = np.clip(theta_bins, 0, vertical_num_rays - 1)
    phi_bins = np.clip(phi_bins, 0, horizontal_num_rays - 1)

    grid = np.full((n_envs, vertical_num_rays, horizontal_num_rays), float(max_distance), dtype=np.float64)
    batch_idx = np.broadcast_to(np.arange(n_envs)[:, None], valid.shape)
    flat_idx = (
        batch_idx[valid] * (vertical_num_rays * horizontal_num_rays)
        + theta_bins[valid] * horizontal_num_rays
        + phi_bins[valid]
    )
    flat_r = r[valid]
    np.minimum.at(grid.reshape(-1), flat_idx, flat_r)
    return grid


def normalize_depth_scan(
    scan: np.ndarray,
    max_distance: float,
    noise_std: float = 0.0,
    bottom_dropout_fraction: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add noise, clip and normalise a metric depth scan ``(N, V, H)`` to [0, 1]."""
    scan = np.asarray(scan, dtype=np.float64)
    rng = rng if rng is not None else np.random.default_rng()
    if noise_std > 0.0:
        scan = scan + rng.standard_normal(scan.shape) * float(noise_std)
    scan = np.clip(scan, 0.0, float(max_distance)) / float(max_distance)
    if bottom_dropout_fraction > 0.0:
        v = scan.shape[1]
        start_row = int(v * (1.0 - float(bottom_dropout_fraction)))
        num_dropout_rows = v - start_row
        if num_dropout_rows > 0:
            t = np.arange(num_dropout_rows, dtype=np.float64) / max(num_dropout_rows - 1, 1)
            dropout_prob = 0.5 * np.exp(math.log(2.0) * t)
            full_prob = np.zeros(v, dtype=np.float64)
            full_prob[start_row:] = dropout_prob
            dropout_mask = rng.random(scan.shape) < full_prob[None, :, None]
            scan = np.where(dropout_mask, np.ones_like(scan), scan)
    return scan


__all__ = ["bin_points_to_spherical_grid", "normalize_depth_scan"]
