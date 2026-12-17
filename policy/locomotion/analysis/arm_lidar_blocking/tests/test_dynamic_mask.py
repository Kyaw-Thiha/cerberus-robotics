"""CPU tests for the dynamic arm-occlusion mask (numpy; optional torch twin)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_DIR = Path(__file__).resolve().parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _DIR / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dm = _load("_dynamic_mask_under_test", "dynamic_mask.py")
_kin = dm._load_kin()
_NAMES = _kin.JOINT_NAMES
_CONFIG = dm.load_config()


def _zeros_by_name():
    return {name: 0.0 for name in _NAMES}


def _sensor_pose_from_config(cfg=_CONFIG):
    return {
        "origin_base_m": cfg["sensor"]["origin_base_m"],
        "orientation_quat_wxyz": cfg["sensor"]["orientation_quat_wxyz"],
    }


def _rays_sensor(cfg=_CONFIG):
    bl = dm._load_blocking()
    return bl.spherical_slice_directions(cfg["pattern"])


def test_known_single_capsule_geometry():
    # Sensor at the base_link origin height (0, 0, 0.07), identity rotation. In the base frame the
    # base_link frame is translated by the arm mount (0, 0, 0.07), so a capsule from (0.5,0,0) to
    # (1.0,0,0) in base_link coords lies at x=0.5..1.0, y=0, z=0.07.
    capsule = [{"link": "base_link", "p0": [0.5, 0.0, 0.0], "p1": [1.0, 0.0, 0.0], "radius_m": 0.05}]
    pose = ((0.0, 0.0, 0.07), (1.0, 0.0, 0.0, 0.0))
    dirs = np.tile(np.array([1.0, 0.0, 0.0]), (25, 60, 1))
    dirs[:, 15, :] = np.array([0.0, 1.0, 0.0])  # one column aimed sideways, misses the capsule
    mask = dm.arm_occlusion_pixel_mask(_zeros_by_name(), dirs, capsule, pose)
    assert mask.shape == (25, 60)
    assert mask.dtype == bool
    expected = np.ones((25, 60), dtype=bool)
    expected[:, 15] = False
    np.testing.assert_array_equal(mask, expected)

    # Same geometry but max_range 0.4 m stops before the capsule (0.5 - radius 0.05 = 0.45 m).
    mask_short = dm.arm_occlusion_pixel_mask(_zeros_by_name(), dirs, capsule, pose, max_range_m=0.4)
    assert not mask_short.any()

    # Capsule moved 0.2 m sideways: the +x rays now miss (0.2 > radius 0.05).
    capsule_far = [{"link": "base_link", "p0": [0.5, 0.2, 0.0], "p1": [1.0, 0.2, 0.0], "radius_m": 0.05}]
    assert not dm.arm_occlusion_pixel_mask(_zeros_by_name(), dirs, capsule_far, pose).any()


def test_arm_stowed_blocks_almost_nothing():
    dirs = _rays_sensor()
    mask = dm.arm_occlusion_pixel_mask(
        _zeros_by_name(), dirs, _CONFIG["capsules"], _sensor_pose_from_config()
    )
    assert mask.shape == (25, 60)
    assert mask.dtype == bool
    # Measured by the static analysis: 0 of 1500 rays blocked at the stowed pose (INFERRED geometry).
    assert int(mask.sum()) <= 5


def test_mask_shape_single_and_batch():
    dirs = _rays_sensor()
    rng = np.random.default_rng(7)
    base = _kin.JOINT_LOWER + rng.random(6) * (_kin.JOINT_UPPER - _kin.JOINT_LOWER)
    base = np.clip(base, -0.5, 0.5)
    single = {name: float(base[i]) for i, name in enumerate(_NAMES)}
    mask_single = dm.arm_occlusion_pixel_mask(
        single, dirs, _CONFIG["capsules"], _sensor_pose_from_config()
    )
    assert mask_single.shape == (25, 60)

    batch = {name: np.stack([single[name], 0.0, 0.1 * (i + 1)]) for i, name in enumerate(_NAMES)}
    mask_batch = dm.arm_occlusion_pixel_mask(
        batch, dirs, _CONFIG["capsules"], _sensor_pose_from_config()
    )
    assert mask_batch.shape == (3, 25, 60)

    # A 2-D leading shape is preserved as well.
    batch2 = {name: np.zeros((2, 2)) for name in _NAMES}
    mask2 = dm.arm_occlusion_pixel_mask(batch2, dirs, _CONFIG["capsules"], _sensor_pose_from_config())
    assert mask2.shape == (2, 2, 25, 60)


def test_batch_matches_individual_calls():
    dirs = _rays_sensor()
    rng = np.random.default_rng(11)
    poses = rng.uniform(-0.6, 0.6, size=(4, 6))
    poses[0] = 0.0
    batch = {name: poses[:, i] for i, name in enumerate(_NAMES)}
    mask_batch = dm.arm_occlusion_pixel_mask(
        batch, dirs, _CONFIG["capsules"], _sensor_pose_from_config()
    )
    for i in range(poses.shape[0]):
        single = {name: float(poses[i, k]) for k, name in enumerate(_NAMES)}
        mask_single = dm.arm_occlusion_pixel_mask(
            single, dirs, _CONFIG["capsules"], _sensor_pose_from_config()
        )
        np.testing.assert_array_equal(mask_batch[i], mask_single)


def test_input_validation():
    dirs = _rays_sensor()
    with pytest.raises(ValueError, match="keys mismatch"):
        dm.arm_occlusion_pixel_mask({"joint1": 0.0}, dirs, _CONFIG["capsules"], _sensor_pose_from_config())
    with pytest.raises(ValueError, match="ray_dirs_sensor must have shape"):
        dm.arm_occlusion_pixel_mask(
            _zeros_by_name(), np.zeros((3, 3)), _CONFIG["capsules"], _sensor_pose_from_config()
        )
    bad_dirs = dirs.copy()
    bad_dirs[0] = 0.0
    with pytest.raises(ValueError, match="zero-length"):
        dm.arm_occlusion_pixel_mask(
            _zeros_by_name(), bad_dirs, _CONFIG["capsules"], _sensor_pose_from_config()
        )


def test_torch_mask_module_imports_without_torch():
    tm = _load("_torch_mask_import_test", "torch_mask.py")
    assert callable(tm.arm_occlusion_pixel_mask)


def test_torch_twin_matches_numpy():
    torch = pytest.importorskip("torch")
    tm = _load("_torch_mask_under_test", "torch_mask.py")
    dirs = _rays_sensor()
    rng = np.random.default_rng(3)
    poses = rng.uniform(-0.5, 0.5, size=(3, 6))
    poses[0] = 0.0
    np_joints = {name: poses[:, i] for i, name in enumerate(_NAMES)}
    torch_joints = {name: torch.as_tensor(values) for name, values in np_joints.items()}
    sensor = _sensor_pose_from_config()
    mask_np = dm.arm_occlusion_pixel_mask(np_joints, dirs, _CONFIG["capsules"], sensor)
    mask_pt = tm.arm_occlusion_pixel_mask(torch_joints, dirs, _CONFIG["capsules"], sensor)
    assert tuple(mask_pt.shape) == mask_np.shape
    np.testing.assert_array_equal(mask_pt.cpu().numpy(), mask_np)


def test_torch_twin_batched_multi_env_regression():
    """Regression for the batched (num_envs > 1) broadcast bug in torch_mask: line 151."""
    torch = pytest.importorskip("torch")
    tm = _load("_torch_mask_batched_regression", "torch_mask.py")
    dirs = _rays_sensor()
    rng = np.random.default_rng(42)
    poses = rng.uniform(-0.5, 0.5, size=(4, 6))
    poses[0] = 0.0
    np_joints = {name: poses[:, i] for i, name in enumerate(_NAMES)}
    torch_joints = {name: torch.as_tensor(values) for name, values in np_joints.items()}
    sensor = _sensor_pose_from_config()
    mask_np = dm.arm_occlusion_pixel_mask(np_joints, dirs, _CONFIG["capsules"], sensor)
    mask_pt = tm.arm_occlusion_pixel_mask(torch_joints, dirs, _CONFIG["capsules"], sensor)
    assert tuple(mask_pt.shape) == (4, 25, 60) == mask_np.shape
    assert mask_pt.dtype == torch.bool
    np.testing.assert_array_equal(mask_pt.cpu().numpy(), mask_np)
    for i in range(4):
        single = {name: float(poses[i, k]) for k, name in enumerate(_NAMES)}
        single_pt = tm.arm_occlusion_pixel_mask(
            {name: torch.tensor(value) for name, value in single.items()},
            dirs,
            _CONFIG["capsules"],
            sensor,
        )
        assert tuple(single_pt.shape) == (25, 60)
        np.testing.assert_array_equal(single_pt.cpu().numpy(), mask_np[i])


def test_torch_twin_follows_non_default_input_device():
    """Regression for the env step-3b bug: default gripper tensors stay on the joint input device."""
    torch = pytest.importorskip("torch")
    tm = _load("_torch_mask_meta_device_regression", "torch_mask.py")
    dirs = _rays_sensor()
    meta = torch.device("meta")
    joints = {name: torch.zeros(2, device=meta) for name in _NAMES}
    mask = tm.arm_occlusion_pixel_mask(
        joints, dirs, _CONFIG["capsules"], _sensor_pose_from_config()
    )
    assert mask.device.type == "meta"
    assert tuple(mask.shape) == (2, 25, 60)
