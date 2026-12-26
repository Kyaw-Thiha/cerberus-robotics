# This file is part of JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion
# (GPL-3.0, see plugin README.md). Port glue (c) 2026 Cerberus.
"""Multi-mesh Mid360 ray caster: the training Mid360 scan pattern over several tracked targets.

Same ray pattern, offset, range and update path as ``Mid360RayCaster`` (shared ``LivoxScanGenerator``);
only the mesh list differs. A target whose prims are absent (e.g. a check scene without the cabinet)
is skipped and recorded in ``skipped_targets`` instead of aborting environment creation.
UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import torch

from isaaclab.utils.warp import ProxyArray
from isaaclab_physx.sensors.ray_caster.multi_mesh_ray_caster import MultiMeshRayCaster as _PhysxMultiMeshRayCaster

from .livox_scan_generator import LivoxScanGenerator
from .mid360_raycaster import Mid360RayCaster


class Mid360MultiMeshRayCaster(_PhysxMultiMeshRayCaster):
    """PhysX multi-mesh ray caster driven by the time-varying Livox Mid360 scan pattern."""

    def _initialize_rays_impl(self):
        pattern_cfg = self.cfg.pattern_cfg
        self._scan_generator = LivoxScanGenerator(
            name="mid360",
            num_envs=self._view_count,
            device=self._device,
            horizontal_fov_deg=tuple(pattern_cfg.horizontal_fov_deg),
            vertical_fov_deg=tuple(pattern_cfg.vertical_fov_deg),
        )
        self._offset_pos = torch.tensor(self.cfg.offset.pos, device=self._device, dtype=torch.float32)
        self._offset_quat = torch.tensor(self.cfg.offset.rot, device=self._device, dtype=torch.float32)

        ray_starts, ray_directions = self._scan_generator.sample_rays()
        self.num_rays = ray_directions.shape[1]
        Mid360RayCaster._apply_offset(self, ray_starts, ray_directions)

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

        self._ray_distance_wp = wp.empty((self._view_count, self.num_rays), dtype=wp.float32, device=self._device)
        if self.cfg.update_mesh_ids:
            self._data.ray_mesh_ids = ProxyArray(
                wp.zeros((self._view_count, self.num_rays), dtype=wp.int16, device=self._device)
            )
        else:
            self._ray_mesh_id_wp = wp.empty((1, 1), dtype=wp.int16, device=self._device)
        self._dummy_normal_wp = wp.empty((1, 1), dtype=wp.vec3, device=self._device)
        self._dummy_face_id_wp = wp.empty((1, 1), dtype=wp.int32, device=self._device)

    def _update_buffers_impl(self, env_mask):
        import warp as wp

        mask_t = wp.to_torch(env_mask).to(dtype=torch.bool)
        env_ids = mask_t.nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel() > 0:
            ray_starts, ray_directions = self._scan_generator.sample_rays(env_ids=env_ids)
            Mid360RayCaster._apply_offset(self, ray_starts, ray_directions)
            self.ray_starts.torch[env_ids] = ray_starts
            self.ray_directions.torch[env_ids] = ray_directions
        super()._update_buffers_impl(env_mask)

    def _build_mesh_records(self, target_cfg, plan, dummy_mesh_id):
        try:
            return super()._build_mesh_records(target_cfg, plan, dummy_mesh_id)
        except RuntimeError as exc:
            skipped = getattr(self, "_skipped_targets", None)
            if skipped is None:
                self._skipped_targets = skipped = []
            skipped.append({"prim_expr": str(target_cfg.prim_expr), "reason": str(exc)})
            target_cfg.track_mesh_transforms = False
            return [[] for _ in range(self._num_envs)], dummy_mesh_id, []

    @property
    def skipped_targets(self) -> list[dict[str, str]]:
        return list(getattr(self, "_skipped_targets", []))


__all__ = ["Mid360MultiMeshRayCaster"]
