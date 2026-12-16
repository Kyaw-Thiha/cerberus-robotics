# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Ported to Isaac Lab 3.0.
#
# Copyright (c) 2026 Qihao Yuan (JEPLO); port glue (c) 2026 Cerberus.
"""Isaac Lab 3.0 ray caster driven by the time-varying Livox Mid360 scan pattern.

UNTESTED IN SIMULATOR.

Isaac Lab 3.0 turns ``isaaclab.sensors.RayCaster`` into a ``FactoryBase``
(``isaaclab/utils/backend_utils.py:51-58`` rejects subclasses outside the ``isaaclab`` package:
"Factory class Mid360RayCaster must be defined within the 'isaaclab' package").  We therefore
subclass the concrete PhysX implementation class ``isaaclab_physx.sensors.ray_caster.RayCaster``
(no ``FactoryBase`` in its MRO) instead of ``isaaclab.sensors.RayCaster``.  The port pins PhysX
everywhere (``common.cerberus_compat.physics.pin_physx``).

3.0 ray buffers are Warp-first ``ProxyArray``s (``BaseRayCaster._initialize_rays_impl``); this class
rewrites the *local* per-env ``ray_starts``/``ray_directions`` buffers for the masked envs and then
delegates to the PhysX implementation's ``_update_buffers_impl`` (which applies the tracked body
pose/offset and raycasts).  All quaternion math uses Lab 3.0's native xyzw convention.
"""

from __future__ import annotations

import torch
from isaaclab.utils import math as math_utils
from isaaclab_physx.sensors.ray_caster import RayCaster as _PhysxRayCaster

from .livox_scan_generator import LivoxScanGenerator

try:  # isaaclab.utils.warp ProxyArray lives here; fall back to duck typing if manifest changes
    from isaaclab.utils.warp import ProxyArray
except Exception:  # noqa: BLE001 # pragma: no cover - simulator only
    ProxyArray = None  # type: ignore[assignment]


class Mid360RayCaster(_PhysxRayCaster):
    """PhysX ray caster driven by the time-varying Livox Mid360 scan pattern."""

    def _initialize_rays_impl(self):
        pattern_cfg = self.cfg.pattern_cfg
        self._scan_generator = LivoxScanGenerator(
            name="mid360",
            num_envs=self._view_count,
            device=self._device,
            horizontal_fov_deg=tuple(pattern_cfg.horizontal_fov_deg),
            vertical_fov_deg=tuple(pattern_cfg.vertical_fov_deg),
        )
        # Lab 3.0 cfg.offset.rot is xyzw (see breakage_env.md §3)
        self._offset_pos = torch.tensor(self.cfg.offset.pos, device=self._device, dtype=torch.float32)
        self._offset_quat = torch.tensor(self.cfg.offset.rot, device=self._device, dtype=torch.float32)

        ray_starts, ray_directions = self._scan_generator.sample_rays()
        self.num_rays = ray_directions.shape[1]
        self._apply_offset(ray_starts, ray_directions)

        import warp as wp

        self.ray_starts = ProxyArray(wp.from_torch(ray_starts.contiguous(), dtype=wp.vec3f))
        self.ray_directions = ProxyArray(wp.from_torch(ray_directions.contiguous(), dtype=wp.vec3f))
        self.drift = ProxyArray(wp.zeros(self._view_count, dtype=wp.vec3f, device=self._device))
        self.ray_cast_drift = ProxyArray(wp.zeros(self._view_count, dtype=wp.vec3f, device=self._device))
        self._ray_starts_w = wp.empty((self._view_count, self.num_rays), dtype=wp.vec3f, device=self._device)
        self._ray_directions_w = wp.empty((self._view_count, self.num_rays), dtype=wp.vec3f, device=self._device)
        self._data.create_buffers(self._view_count, self.num_rays, self._device)
        self._dummy_ray_distance = wp.empty((1, 1), dtype=wp.float32, device=self._device)
        self._dummy_ray_normal = wp.empty((1, 1), dtype=wp.vec3f, device=self._device)

        print(f"Mid360 rays per frame: {self.num_rays}")

    def _update_buffers_impl(self, env_mask):
        # env_mask is a wp.bool array (num_envs,)
        import warp as wp

        mask_t = wp.to_torch(env_mask).to(dtype=torch.bool)
        env_ids = mask_t.nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() > 0:
            ray_starts, ray_directions = self._scan_generator.sample_rays(env_ids=env_ids)
            self._apply_offset(ray_starts, ray_directions)
            # Zero-copy torch views of the warp ray buffers (same storage read by the kernels)
            self.ray_starts.torch[env_ids] = ray_starts
            self.ray_directions.torch[env_ids] = ray_directions
        super()._update_buffers_impl(env_mask)

    def _apply_offset(self, ray_starts: torch.Tensor, ray_directions: torch.Tensor):
        num_envs, num_rays = ray_directions.shape[:2]
        ray_starts += self._offset_pos
        # xyzw quaternion convention in Lab 3.0
        ray_directions[:] = math_utils.quat_apply(
            self._offset_quat.repeat(num_envs, num_rays, 1),
            ray_directions,
        )


__all__ = ["Mid360RayCaster"]
