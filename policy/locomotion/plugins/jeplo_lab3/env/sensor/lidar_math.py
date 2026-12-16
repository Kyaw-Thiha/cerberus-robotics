# This file is part of JEPLO-derived code (GPL-3.0); see plugin README.md.
# Copyright (c) 2026 Qihao Yuan (JEPLO); CPU-split glue (c) 2026 Cerberus.
"""Pure-numpy spherical-slice ray pattern math (no torch / no isaaclab).

Same geometry as JEPLO `sensor/lidar_pattern.py:ray_spherical_slice_pattern`: vertical FOV and
horizontal FOV are divided into rays; rays are ordered row-major (vertical row outer, horizontal
column inner), direction = (cos v cos h, cos v sin h, sin v).
"""

from __future__ import annotations

import numpy as np


def spherical_slice_ray_directions(
    horizontal_fov_deg: tuple[float, float],
    horizontal_num_rays: int,
    vertical_fov_deg: tuple[float, float],
    vertical_num_rays: int,
) -> np.ndarray:
    """Return ray unit directions shape ``(vertical_num_rays * horizontal_num_rays, 3)`` float32."""
    h_low, h_high = float(horizontal_fov_deg[0]), float(horizontal_fov_deg[1])
    v_low, v_high = float(vertical_fov_deg[0]), float(vertical_fov_deg[1])
    if horizontal_num_rays <= 0 or vertical_num_rays <= 0:
        raise ValueError("vertical_num_rays and horizontal_num_rays must be > 0")
    h_res = (h_high - h_low) / horizontal_num_rays
    v_res = (v_high - v_low) / vertical_num_rays
    h_low_deg = h_low + h_res / 2.0
    v_low_deg = v_low + v_res / 2.0
    h_high_deg = h_high - h_res / 2.0
    v_high_deg = v_high - v_res / 2.0

    h_angles_row = np.deg2rad(np.linspace(h_low_deg, h_high_deg, horizontal_num_rays))
    v_angles_rows = np.deg2rad(np.linspace(v_low_deg, v_high_deg, vertical_num_rays))

    v_angles = np.repeat(v_angles_rows, horizontal_num_rays)
    h_angles = np.tile(h_angles_row, vertical_num_rays)

    x = np.cos(v_angles) * np.cos(h_angles)
    y = np.cos(v_angles) * np.sin(h_angles)
    z = np.sin(v_angles)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def ray_starts_zeros(num_rays: int) -> np.ndarray:
    """Zero ray starts matching the direction array shape."""
    return np.zeros((num_rays, 3), dtype=np.float32)


__all__ = ["ray_starts_zeros", "spherical_slice_ray_directions"]
