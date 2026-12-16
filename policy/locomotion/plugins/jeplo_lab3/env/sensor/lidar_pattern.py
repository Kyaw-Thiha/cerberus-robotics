# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0 (xyzw, torch pattern API unchanged).
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Isaac Lab 3.0 ray pattern config: spherical slice (same geometry as JEPLO lidar_pattern.py).

SIMULATOR-ONLY module (imports torch/isaaclab). The pure numpy geometry is in ``lidar_math.py``.
UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from isaaclab.sensors.ray_caster.patterns import PatternBaseCfg
from isaaclab.utils import configclass

from .lidar_math import spherical_slice_ray_directions


def ray_spherical_slice_pattern(cfg: RaySphericalSlicePatternCfg, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Spherical slice ray pattern (torch tensors) matching JEPLO's ``ray_spherical_slice_pattern``."""
    dirs_np = spherical_slice_ray_directions(
        tuple(cfg.horizontal_fov_deg),
        int(cfg.horizontal_num_rays),
        tuple(cfg.vertical_fov_deg),
        int(cfg.vertical_num_rays),
    )
    ray_directions = torch.from_numpy(dirs_np).to(device=device, dtype=torch.float32)
    ray_starts = torch.zeros_like(ray_directions)
    return ray_starts, ray_directions


@configclass
class RaySphericalSlicePatternCfg(PatternBaseCfg):
    """Configuration for a spherical slice ray pattern (JEPLO Mid360 front-facing scan)."""

    func: Callable = ray_spherical_slice_pattern
    vertical_fov_deg: tuple[float, float] = (-4.5, 45.5)
    vertical_num_rays: int = 25
    horizontal_fov_deg: tuple[float, float] = (-60.0, 60.0)
    horizontal_num_rays: int = 60


__all__ = ["RaySphericalSlicePatternCfg", "ray_spherical_slice_pattern"]
