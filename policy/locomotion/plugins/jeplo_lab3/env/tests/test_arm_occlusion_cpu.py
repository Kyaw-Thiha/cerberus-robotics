"""CPU tests for the env arm-occlusion wrapper (numpy always; torch via importorskip)."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ENV = Path(__file__).resolve().parent.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ao = _load("_jenv_arm_occlusion_for_test", _ENV / "sensor/arm_occlusion.py")

_CAPSULE = [{"link": "base_link", "p0": [0.5, 0.0, 0.0], "p1": [1.0, 0.0, 0.0], "radius_m": 0.05}]


def _masker(enabled: bool, capsules=_CAPSULE):
    return ao.ArmOcclusionMasker(
        enabled=enabled,
        vertical_fov_deg=(-4.5, 45.5),
        horizontal_fov_deg=(-60.0, 60.0),
        vertical_num_rays=25,
        horizontal_num_rays=60,
        sensor_origin_base_m=(0.0, 0.0, 0.07),
        sensor_quat_base_xyzw=(0.0, 0.0, 0.0, 1.0),  # identity wxyz=(1,0,0,0)
        max_range_m=2.0,
        capsules_cfg=capsules,
    )


def _joints_np(num_envs: int):
    return {f"joint{i}": np.full((num_envs,), 0.0) for i in range(1, 7)}


def test_xyzw_to_wxyz_known_rotation():
    # Lab 3.0 Mid360 offset literal xyzw (1,0,0,0) = 180 deg about x = analysis wxyz (0,1,0,0)
    assert ao.xyzw_to_wxyz((1.0, 0.0, 0.0, 0.0)) == (0.0, 1.0, 0.0, 0.0)
    assert ao.xyzw_to_wxyz((0.0, 0.0, 0.0, 1.0)) == (1.0, 0.0, 0.0, 0.0)


def test_wrapper_numpy_synthetic_arm_pose_and_no_hit_value():
    masker = _masker(True)
    # Synthetic pose batch (2 envs), zero joints; known capsule in front of the sensor blocks some pixels.
    joints = _joints_np(2)
    mask = masker.mask_numpy(joints)
    assert mask.shape == (2, 25, 60)
    assert mask.dtype == bool
    assert 0 < int(mask.sum()) < 2 * 25 * 60
    assert np.array_equal(mask[0], mask[1])
    depth = np.full((2, 25, 60), 0.4, dtype=np.float32)
    out = masker.apply_numpy(depth, joints)
    np.testing.assert_array_equal(out[mask], np.float32(ao.JEPLO_NO_HIT_VALUE))
    np.testing.assert_array_equal(out[~mask], depth[~mask])
    # Original input not mutated
    np.testing.assert_array_equal(depth, np.full((2, 25, 60), 0.4, dtype=np.float32))

    # Same answer as the analysis dynamic_mask implementation directly
    dm = ao._load_analysis_module("dynamic_mask", "dynamic_mask.py")
    direct = dm.arm_occlusion_pixel_mask(
        joints, masker.ray_dirs_sensor, _CAPSULE, masker.sensor_pose_in_base, max_range_m=2.0
    )
    np.testing.assert_array_equal(mask, direct)


def test_wrapper_numpy_respects_flag():
    masker = _masker(False)
    joints = _joints_np(2)
    depth = np.full((2, 25, 60), 0.4, dtype=np.float32)
    assert masker.mask_numpy(joints) is None
    out = masker.apply_numpy(depth, joints)
    assert out is depth
    assert not (out == ao.JEPLO_NO_HIT_VALUE).any()
    # Flag can be flipped and then masks exactly as before
    masker.enabled = True
    out_enabled = masker.apply_numpy(depth, joints)
    assert (out_enabled == ao.JEPLO_NO_HIT_VALUE).any()


def test_wrapper_torch_shape_dtype_and_flag():
    torch = pytest.importorskip("torch")
    masker = _masker(True)
    joints = {f"joint{i}": torch.zeros(3) for i in range(1, 7)}
    depth = torch.full((3, 25, 60), 0.4)
    mask = masker.mask_torch(joints)
    assert isinstance(mask, torch.Tensor)
    assert tuple(mask.shape) == (3, 25, 60)
    assert mask.dtype == torch.bool
    assert int(mask.sum()) > 0
    out = masker.apply(depth, joints)
    assert tuple(out.shape) == tuple(depth.shape)
    assert bool((out[mask] == 1.0).all())
    assert bool((out[~mask] == 0.4).all())
    # no-hit pixels equal the numpy implementation for the same pose
    mask_np = masker.mask_numpy({k: np.zeros(3) for k in joints})
    np.testing.assert_array_equal(mask.cpu().numpy(), mask_np)

    disabled = _masker(False)
    assert disabled.mask_torch(joints) is None
    same = disabled.apply(depth, joints)
    assert same is depth


def test_env_cfg_flags_and_depth_wiring_static():
    cfg_src = (_ENV / "tasks/go2_loco_env_cfg.py").read_text(encoding="utf-8")
    arm_src = (_ENV / "tasks/go2_loco_arm_aware.py").read_text(encoding="utf-8")
    env_src = (_ENV / "tasks/go2_loco_env.py").read_text(encoding="utf-8")
    tree = ast.parse(cfg_src)
    defaults = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Go2LocoEnvCfg":
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and getattr(item.target, "id", None) == "arm_occlusion_mask":
                    defaults["v1"] = ast.literal_eval(item.value)
    assert defaults.get("v1") is False
    arm_tree = ast.parse(arm_src)
    arm_defaults = {}
    for node in arm_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ArmAwareEnvCfg":
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and getattr(item.target, "id", None) == "arm_occlusion_mask":
                    arm_defaults["v2"] = ast.literal_eval(item.value)
    assert arm_defaults.get("v2") is True
    # env builds the masker from the scanner cfg, logs the flag, masks BY NAME in the depth path
    assert "ArmOcclusionMasker.from_pattern_cfg(" in env_src
    assert 'print(f"[jenv] arm_occlusion_mask={self._arm_occlusion_masker.enabled}")' in env_src
    assert "depth_image = self._apply_arm_occlusion_mask(depth_image)" in env_src
    assert "arm_by_name = {name: arm_pos[:, i] for i, name in enumerate(self._arm_joint_names)}" in env_src
    assert "self._arm_joint_names = list(arm_names)" in env_src
