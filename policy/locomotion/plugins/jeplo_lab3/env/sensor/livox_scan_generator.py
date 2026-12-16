# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md).
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Time-varying Livox Mid360 scan generator (port of JEPLO livox_scan_generator.py).

Differences from JEPLO: scan-mode file resolution is handled by ``livox_scan_math`` (env var /
plugin dir / third_party checkout; the 6.4 MB ``mid360.npy`` is not committed), and the FOV filtering
math is shared with the pure-numpy module. The torch interface (same class/method names) is unchanged.

SIMULATOR-ONLY module (imports torch). UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import numpy as np
import torch

from .livox_scan_math import LIVOX_LIDAR_PARAMS, load_fov_filtered_scan_angles


class LivoxScanGenerator:
    """Parallel Livox LiDAR scan pattern generator (JEPLO semantics)."""

    livox_lidar_params = LIVOX_LIDAR_PARAMS

    def __init__(self, name, num_envs, device, horizontal_fov_deg, vertical_fov_deg):
        if name not in self.livox_lidar_params:
            raise ValueError(f"Invalid LiDAR name: {name}")
        params = self.livox_lidar_params[name]
        self.device = device
        self.num_envs = num_envs
        self.laser_min_range = params["laser_min_range"]
        self.laser_max_range = params["laser_max_range"]
        self.n_samples = params["samples"]
        self.mode = 0
        angles_np, n_samples = load_fov_filtered_scan_angles(
            name, tuple(horizontal_fov_deg), tuple(vertical_fov_deg)
        )
        self.n_samples = int(n_samples)
        self.ray_angles = torch.from_numpy(np.ascontiguousarray(angles_np)).to(device=device, dtype=torch.float32)
        self.n_rays = self.ray_angles.shape[0]
        self.curr_start_index = torch.zeros(self.num_envs, dtype=torch.long, device=device)

    @property
    def num_rays(self):
        return self.n_samples

    def reset_index(self, env_ids=None):
        if env_ids is None:
            self.curr_start_index[:] = 0
        else:
            self.curr_start_index[env_ids] = 0

    def sample_ray_angles(self, env_ids=None, downsample=1):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        sample_offsets = torch.arange(self.n_samples, device=self.device)
        indices = self.curr_start_index[env_ids].unsqueeze(1) + sample_offsets.unsqueeze(0)
        wrapped_indices = indices % self.n_rays
        ray_out = self.ray_angles[wrapped_indices]
        self.curr_start_index[env_ids] = (self.curr_start_index[env_ids] + self.n_samples) % self.n_rays
        if downsample > 1:
            if self.n_samples % downsample != 0:
                raise ValueError("Downsampling factor must divide the number of samples evenly.")
            ray_out = ray_out[:, ::downsample, :]
        return ray_out

    def sample_rays(self, env_ids=None):
        downsample = 1
        ray_out = self.sample_ray_angles(env_ids=env_ids, downsample=downsample)
        cos_phi = torch.cos(ray_out[:, :, 1])
        sin_phi = torch.sin(ray_out[:, :, 1])
        cos_theta = torch.cos(ray_out[:, :, 0])
        sin_theta = torch.sin(ray_out[:, :, 0])
        ray_dirs = torch.zeros(ray_out.shape[0], self.n_samples // downsample, 3, device=self.device)
        ray_dirs[:, :, 0] = cos_phi * cos_theta
        ray_dirs[:, :, 1] = cos_phi * sin_theta
        ray_dirs[:, :, 2] = sin_phi
        ray_starts = torch.zeros_like(ray_dirs, device=self.device)
        return ray_starts, ray_dirs


__all__ = ["LivoxScanGenerator"]
