# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0 (xyzw, ProxyArray data accessors).
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Spherical depth image generator from accumulated Mid360 LiDAR frames (Lab 3.0 port).

UNTESTED IN SIMULATOR.  Pure-numpy binning/normalisation is in ``spherical_depth_math.py`` and
unit-tested on CPU; this class keeps the JEPLO torch/GPU pipeline and only adapts Lab 3.0 data
access (``ProxyArray`` -> ``.torch`` via ``as_tensor``) and the xyzw sensor offset literal.
"""

from __future__ import annotations

import math

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation

from common.cerberus_compat.isaac_data import as_tensor

from .depth_noise import perlin_2d_batch


class SphericalDepthGenerator:
    """Accumulates temporal LiDAR frames and projects them into a spherical depth image."""

    def __init__(
        self,
        scanner,
        robot: Articulation,
        num_envs: int,
        device: str,
        num_stacked: int = 5,
        update_freq: int = 5,
        noise_std: float = 0.005,
        bottom_dropout_fraction: float = 0.05,
        occlusion_level: torch.Tensor | None = None,
        occlusion_perlin_scale: float = 8.0,
        occlusion_perlin_time_scale: float = 0.01,
    ):
        self.scanner = scanner
        self.robot = robot
        self.num_envs = num_envs
        self.device = device

        pcfg = scanner.cfg.pattern_cfg
        self.vertical_fov_deg = pcfg.vertical_fov_deg
        self.horizontal_fov_deg = pcfg.horizontal_fov_deg
        self.vertical_num_rays = pcfg.vertical_num_rays
        self.horizontal_num_rays = pcfg.horizontal_num_rays
        self.max_distance = scanner.cfg.max_distance

        self.num_stacked = num_stacked
        self.update_freq = update_freq
        self.noise_std = noise_std
        self.bottom_dropout_fraction = bottom_dropout_fraction

        self._theta_low = math.radians(self.vertical_fov_deg[0])
        self._theta_high = math.radians(self.vertical_fov_deg[1])
        self._phi_low = math.radians(self.horizontal_fov_deg[0])
        self._phi_high = math.radians(self.horizontal_fov_deg[1])
        self._theta_res = (self._theta_high - self._theta_low) / self.vertical_num_rays
        self._phi_res = (self._phi_high - self._phi_low) / self.horizontal_num_rays
        self._phi_res_deg = (self.horizontal_fov_deg[1] - self.horizontal_fov_deg[0]) / self.horizontal_num_rays

        # Lab 3.0 cfg.offset.rot is xyzw (see breakage_env.md §3)
        self._offset_pos = torch.tensor(list(scanner.cfg.offset.pos), device=device, dtype=torch.float32)
        self._offset_rot = torch.tensor(list(scanner.cfg.offset.rot), device=device, dtype=torch.float32)

        V, H = self.vertical_num_rays, self.horizontal_num_rays
        self.hist_scans = torch.ones(num_envs, num_stacked, V, H, device=device)
        self._aggregated = torch.ones(num_envs, V, H, device=device)

        rows = torch.arange(V, device=device, dtype=torch.float32)
        cols = torch.arange(H, device=device, dtype=torch.float32)
        self._grid_r, self._grid_c = torch.meshgrid(rows, cols, indexing="ij")
        self._cage_mask = torch.zeros(num_envs, V, H, dtype=torch.bool, device=device)

        if occlusion_level is not None:
            self._occlusion_level = occlusion_level.clone()
        else:
            self._occlusion_level = torch.zeros(num_envs, device=device)
        self._occlusion_perlin_scale = occlusion_perlin_scale
        self._occlusion_perlin_time_scale = occlusion_perlin_time_scale
        P = 256
        self._occlusion_perm = self._sample_batched_permutations(num_envs, P)
        self._occlusion_perlin_z = torch.zeros(num_envs, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.hist_scans[env_ids] = 1.0
        self._aggregated[env_ids] = 1.0

    def set_occlusion_level(self, env_ids: torch.Tensor, levels: torch.Tensor) -> None:
        self._occlusion_level[env_ids] = levels

    def update(self, step_counter: int) -> None:
        scan = self._project_to_spherical_grid()
        scan = self._process_scan(scan)
        self.hist_scans = torch.cat([self.hist_scans[:, 1:], scan.unsqueeze(1)], dim=1)
        if step_counter % self.update_freq == 0:
            self._aggregated = torch.min(self.hist_scans, dim=1).values

    def get_depth_image(self) -> torch.Tensor:
        self._build_cage_mask(torch.arange(self.num_envs, device=self.device))
        out = torch.where(self._cage_mask, torch.ones_like(self._aggregated), self._aggregated)
        occ = self._occlusion_level
        if (occ > 0.0).any():
            V, H = out.shape[1], out.shape[2]
            fill_values = torch.rand_like(out) * 0.1 + 0.9
            self._occlusion_perlin_z = torch.rand(self.num_envs, device=self.device) * 1.0e4
            P = self._occlusion_perm.shape[-1]
            self._occlusion_perm = self._sample_batched_permutations(self.num_envs, P)
            noise = perlin_2d_batch(
                num_envs=self.num_envs,
                height=V,
                width=H,
                scale=self._occlusion_perlin_scale,
                z_offsets=self._occlusion_perlin_z,
                perm=self._occlusion_perm,
                device=self.device,
            )
            noise_01 = (noise + 1.0) * 0.5
            full_mask = (occ == 1.0).unsqueeze(-1).unsqueeze(-1)
            partial = ((occ > 0.0) & (occ < 1.0)).unsqueeze(-1).unsqueeze(-1)
            threshold = (1.0 - occ).unsqueeze(-1).unsqueeze(-1)
            hole_mask = (noise_01 > threshold) & partial
            out = torch.where(full_mask | hole_mask, fill_values, out)
        return out

    def _sample_batched_permutations(self, batch_size: int, permutation_size: int) -> torch.Tensor:
        return torch.rand(batch_size, permutation_size, device=self.device).argsort(dim=-1)

    def _get_sensor_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        offset_pos = self._offset_pos.unsqueeze(0).expand(self.num_envs, -1)
        offset_rot = self._offset_rot.unsqueeze(0).expand(self.num_envs, -1)
        root_pos_w = as_tensor(self.robot.data.root_pos_w)
        root_quat_w = as_tensor(self.robot.data.root_quat_w)
        pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, offset_pos)
        quat_w = math_utils.quat_mul(root_quat_w, offset_rot)
        return pos_w, quat_w

    def _project_to_spherical_grid(self) -> torch.Tensor:
        pos_w, quat_w = self._get_sensor_pose_w()
        points_w = as_tensor(self.scanner.data.ray_hits_w)
        points_b = math_utils.quat_apply_inverse(
            quat_w.unsqueeze(1).expand(-1, points_w.shape[1], -1),
            points_w - pos_w.unsqueeze(1),
        )
        r = torch.norm(points_b, dim=-1) + 1e-6
        valid_mask = torch.isfinite(r) & (r > 0.1)
        theta = torch.asin((points_b[:, :, 2] / r).clamp(-1.0, 1.0))
        phi = torch.atan2(points_b[:, :, 1], points_b[:, :, 0])
        theta_bins = torch.round((theta - self._theta_low) / self._theta_res).long()
        phi_bins = torch.round((phi - self._phi_low) / self._phi_res).long()
        valid_mask &= (theta_bins >= 0) & (theta_bins < self.vertical_num_rays)
        valid_mask &= (phi_bins >= 0) & (phi_bins < self.horizontal_num_rays)
        theta_bins.clamp_(0, self.vertical_num_rays - 1)
        phi_bins.clamp_(0, self.horizontal_num_rays - 1)
        V, H = self.vertical_num_rays, self.horizontal_num_rays
        batch_idx = torch.arange(self.num_envs, device=self.device).unsqueeze(-1).expand(-1, points_w.shape[1])
        flat_idx = batch_idx * (V * H) + theta_bins * H + phi_bins
        grid = torch.full((self.num_envs * V * H,), self.max_distance, device=self.device)
        grid.scatter_reduce_(0, flat_idx[valid_mask], r[valid_mask], reduce="amin", include_self=True)
        return grid.view(self.num_envs, V, H)

    def _build_cage_mask(self, env_ids: torch.Tensor) -> None:
        V, H = self.vertical_num_rays, self.horizontal_num_rays
        n = env_ids.numel()
        max_shapes = 2
        param_shape = (n, max_shapes, 1, 1)
        num_shapes = torch.randint(0, max_shapes + 1, (n, 1), device=self.device)
        active_shapes = torch.arange(max_shapes, device=self.device).unsqueeze(0) < num_shapes
        shape_type = torch.randint(0, 4, (n, max_shapes), device=self.device)
        cr = torch.rand(param_shape, device=self.device) * V
        cc = torch.rand(param_shape, device=self.device) * H
        theta = torch.rand(param_shape, device=self.device) * (2.0 * math.pi)
        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        dr = self._grid_r[None, None] - cr
        dc = self._grid_c[None, None] - cc
        u = cos_t * dc + sin_t * dr
        v = -sin_t * dc + cos_t * dr
        radius = torch.rand(param_shape, device=self.device) * 2.0 + 3.0
        sphere_mask = (u * u + v * v) <= radius * radius
        length = torch.rand(param_shape, device=self.device) * 20.0 + 10.0
        width = torch.rand(param_shape, device=self.device) * 5.0 + 5.0
        rectangle_mask = (u.abs() <= length * 0.5) & (v.abs() <= width * 0.5)
        size = torch.rand(param_shape, device=self.device) * 5.0 + 5.0
        square_mask = (u.abs() <= size * 0.5) & (v.abs() <= size * 0.5)
        top_w = torch.rand(param_shape, device=self.device) * 5.0 + 5.0
        bot_w = torch.rand(param_shape, device=self.device) * 6.0 + 8.0
        height = torch.rand(param_shape, device=self.device) * 5.0 + 5.0
        t = (v + height * 0.5) / height
        half_w = (top_w * 0.5) * (1.0 - t) + (bot_w * 0.5) * t
        trapezoid_mask = (v.abs() <= height * 0.5) & (u.abs() <= half_w)
        type_masks = shape_type[..., None, None]
        shape_mask = torch.where(
            type_masks == 0,
            sphere_mask,
            torch.where(type_masks == 1, rectangle_mask, torch.where(type_masks == 2, square_mask, trapezoid_mask)),
        )
        self._cage_mask[env_ids] = (shape_mask & active_shapes[..., None, None]).any(dim=1)

    def _process_scan(self, scan: torch.Tensor) -> torch.Tensor:
        scan = scan + torch.randn_like(scan) * self.noise_std
        scan = scan.clamp(0.0, self.max_distance) / self.max_distance
        V = scan.shape[1]
        dropout_start_row = int(V * (1.0 - self.bottom_dropout_fraction))
        num_dropout_rows = V - dropout_start_row
        if num_dropout_rows > 0:
            t = torch.arange(num_dropout_rows, device=self.device, dtype=torch.float32) / max(num_dropout_rows - 1, 1)
            dropout_prob = 0.5 * torch.exp(math.log(2.0) * t)
            full_prob = torch.zeros(V, device=self.device)
            full_prob[dropout_start_row:] = dropout_prob
            dropout_mask = torch.rand(scan.shape, device=self.device) < full_prob[None, :, None]
            scan = torch.where(dropout_mask, torch.ones_like(scan), scan)
        return scan


__all__ = ["SphericalDepthGenerator"]
