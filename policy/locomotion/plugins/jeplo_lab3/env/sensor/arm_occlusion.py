# Copyright (c) 2026 Cerberus (glue; plugin GPL-3.0, see README.md).
"""Env-side wrapper for the dynamic per-step arm occlusion mask (INFERRED geometry).

UNTESTED IN SIMULATOR (numpy + CPU-torch paths tested).  The Lab 3.0 RayCaster only hits terrain,
so the arm never occludes the LiDAR in training; a deployed physical LiDAR does see the arm.  This
wrapper reuses the non-GPL ``policy/locomotion/analysis/arm_lidar_blocking`` capsule geometry
(``dynamic_mask`` numpy / ``torch_mask`` torch twin) to mark the 25x60 depth pixels the arm blocks
and replace them with the JEPLO no-hit value (normalised ``1.0`` = max range 2.0 m).

The pixel grid is the configured JEPLO spherical-slice pattern (bin-centre directions, row-major
vertical x horizontal); the sensor pose is the env's Mid360 offset in the Go2 base frame, with Lab
3.0's xyzw quaternion converted to the analysis module's wxyz convention.  The arm joint positions
are mapped BY NAME (never by position).  The config flag lives in the env cfg (``arm_occlusion_mask``)
and the env only calls :meth:`ArmOcclusionMasker.apply` when it is true.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .lidar_math import spherical_slice_ray_directions
except Exception:  # noqa: BLE001 - file-path load when imported standalone
    _lm_spec = importlib.util.spec_from_file_location(
        "_jenv_lidar_math_for_arm_occlusion", Path(__file__).resolve().parent / "lidar_math.py"
    )
    _lm = importlib.util.module_from_spec(_lm_spec)
    sys.modules[_lm_spec.name] = _lm
    _lm_spec.loader.exec_module(_lm)
    spherical_slice_ray_directions = _lm.spherical_slice_ray_directions

_REPO_ROOT = Path(__file__).resolve().parents[6]
_ANALYSIS_DIR = _REPO_ROOT / "policy" / "locomotion" / "analysis" / "arm_lidar_blocking"
JEPLO_NO_HIT_VALUE = 1.0


def _load_analysis_module(name: str, filename: str):
    """Import the non-GPL analysis module by package path, falling back to file-path loading."""
    try:
        module = __import__(f"policy.locomotion.analysis.arm_lidar_blocking.{name}", fromlist=[name])
        return module
    except ModuleNotFoundError as exc:
        if exc.name not in ("isaaclab_tasks", "gymnasium", "isaaclab", "policy", "policy.locomotion"):
            raise
    spec = importlib.util.spec_from_file_location(
        f"_jenv_al_{name}", _ANALYSIS_DIR / filename
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def xyzw_to_wxyz(quat_xyzw) -> tuple[float, float, float, float]:
    """Convert a Lab 3.0 (x, y, z, w) quaternion to the analysis module's (w, x, y, z)."""
    q = tuple(float(v) for v in quat_xyzw)
    if len(q) != 4:
        raise ValueError(f"expected 4 quaternion components, got {len(q)}")
    return (q[3], q[0], q[1], q[2])


class ArmOcclusionMasker:
    """Dynamic arm-occlusion masker for the 25x60 JEPLO depth image (flag-gated)."""

    def __init__(
        self,
        *,
        enabled: bool,
        vertical_fov_deg: tuple[float, float],
        horizontal_fov_deg: tuple[float, float],
        vertical_num_rays: int,
        horizontal_num_rays: int,
        sensor_origin_base_m: tuple[float, float, float],
        sensor_quat_base_xyzw: tuple[float, float, float, float],
        max_range_m: float | None = None,
        capsules_cfg: list[dict[str, Any]] | None = None,
        config_path: str | Path | None = None,
    ):
        self.enabled = bool(enabled)
        self.vertical_num_rays = int(vertical_num_rays)
        self.horizontal_num_rays = int(horizontal_num_rays)
        dirs = spherical_slice_ray_directions(
            tuple(horizontal_fov_deg),
            self.horizontal_num_rays,
            tuple(vertical_fov_deg),
            self.vertical_num_rays,
        )
        self.ray_dirs_sensor = dirs.reshape(self.vertical_num_rays, self.horizontal_num_rays, 3)
        self.sensor_pose_in_base = (
            tuple(float(v) for v in sensor_origin_base_m),
            xyzw_to_wxyz(sensor_quat_base_xyzw),
        )
        self.max_range_m = None if max_range_m is None else float(max_range_m)
        self._capsules_cfg = capsules_cfg
        self._config_path = None if config_path is None else str(config_path)
        self._config = None

    @classmethod
    def from_pattern_cfg(cls, *, enabled: bool, pattern_cfg: Any, offset_pos, offset_rot_xyzw, max_range_m, capsules_cfg=None, config_path=None):
        return cls(
            enabled=enabled,
            vertical_fov_deg=tuple(pattern_cfg.vertical_fov_deg),
            horizontal_fov_deg=tuple(pattern_cfg.horizontal_fov_deg),
            vertical_num_rays=int(pattern_cfg.vertical_num_rays),
            horizontal_num_rays=int(pattern_cfg.horizontal_num_rays),
            sensor_origin_base_m=tuple(float(v) for v in offset_pos),
            sensor_quat_base_xyzw=tuple(float(v) for v in offset_rot_xyzw),
            max_range_m=max_range_m,
            capsules_cfg=capsules_cfg,
            config_path=config_path,
        )

    def _config_and_capsules(self):
        if self._config is None:
            dm = _load_analysis_module("dynamic_mask", "dynamic_mask.py")
            self._config = dm.load_config(self._config_path)
        capsules = self._capsules_cfg if self._capsules_cfg is not None else self._config["capsules"]
        return self._config, capsules

    def mask_numpy(self, arm_joint_pos_by_name) -> np.ndarray | None:
        """Numpy implementation (synthetic/unit-test path); None when the flag is false."""
        if not self.enabled:
            return None
        _config, capsules = self._config_and_capsules()
        dm = _load_analysis_module("dynamic_mask", "dynamic_mask.py")
        return dm.arm_occlusion_pixel_mask(
            arm_joint_pos_by_name,
            self.ray_dirs_sensor,
            capsules,
            self.sensor_pose_in_base,
            max_range_m=self.max_range_m,
            config_path=self._config_path,
        )

    def apply_numpy(self, depth_image: np.ndarray, arm_joint_pos_by_name) -> np.ndarray:
        """Replace numpy depth pixels where the arm blocks with JEPLO's no-hit value (1.0)."""
        mask = self.mask_numpy(arm_joint_pos_by_name)
        if mask is None:
            return depth_image
        out = np.array(depth_image, copy=True)
        out[mask] = JEPLO_NO_HIT_VALUE
        return out

    def mask_torch(self, arm_joint_pos_by_name):
        """Torch implementation for the env depth path; None when the flag is false."""
        if not self.enabled:
            return None
        _config, capsules = self._config_and_capsules()
        tm = _load_analysis_module("torch_mask", "torch_mask.py")
        return tm.arm_occlusion_pixel_mask(
            arm_joint_pos_by_name,
            self.ray_dirs_sensor,
            capsules,
            self.sensor_pose_in_base,
            max_range_m=self.max_range_m,
            config_path=self._config_path,
        )


    def apply(self, depth_image, arm_joint_pos_by_name):
        """Torch env path: occluded pixels take the JEPLO no-hit value (identity when disabled)."""
        mask = self.mask_torch(arm_joint_pos_by_name)
        if mask is None:
            return depth_image
        import torch

        if not isinstance(depth_image, torch.Tensor):
            raise TypeError("apply expects a torch depth tensor; use apply_numpy for numpy QA")
        mask = mask.to(device=depth_image.device)
        if tuple(mask.shape) != tuple(depth_image.shape[-3:]):
            raise ValueError(
                f"arm occlusion mask shape {tuple(mask.shape)} incompatible with depth {tuple(depth_image.shape)}"
            )
        return torch.where(mask, torch.ones_like(depth_image), depth_image)


__all__ = ["JEPLO_NO_HIT_VALUE", "ArmOcclusionMasker", "xyzw_to_wxyz"]
