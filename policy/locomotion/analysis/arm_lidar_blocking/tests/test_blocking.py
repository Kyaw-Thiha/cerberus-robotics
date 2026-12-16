"""CPU tests for arm LiDAR blocking geometry (pure numpy; no simulator)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parents[1]
_PATH = _HERE / "blocking.py"
_spec = importlib.util.spec_from_file_location("_arm_lidar_blocking_under_test", _PATH)
bl = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bl
_spec.loader.exec_module(bl)

CONFIG = bl.load_config()


def test_ray_capsule_hit_hand_computed_cases():
    origin = np.array([0.0, 0.0, 0.0])
    directions = np.array([
        [1.0, 0.0, 0.0],   # straight along the capsule axis
        [1.0, 0.0, 0.0],   # same, but tested with offsets below
    ])
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([2.0, 0.0, 0.0])
    radius = 0.1

    # Ray along +x passes through the capsule segment: distance 0 <= 0.1.
    hit = bl.ray_capsule_hits(origin, directions[:1], 3.0, a, b, radius)
    assert hit.tolist() == [True]

    # Ray parallel to the axis, offset +0.05 in y: distance 0.05 <= 0.1 -> hit.
    o2 = np.array([0.0, 0.05, 0.0])
    assert bl.ray_capsule_hits(o2, directions[:1], 3.0, a, b, radius).tolist() == [True]

    # Offset +0.2 in y: distance 0.2 > 0.1 -> miss.
    o3 = np.array([0.0, 0.2, 0.0])
    assert bl.ray_capsule_hits(o3, directions[:1], 3.0, a, b, radius).tolist() == [False]

    # Ray stops at x=0.5, short of the capsule's hemispherical end at x=0.9: distance 0.5 > 0.1.
    assert bl.ray_capsule_hits(origin, directions[:1], 0.5, a, b, radius).tolist() == [False]
    # Stopping at x=0.95 is inside the capsule end cap (distance 0.05 <= 0.1).
    assert bl.ray_capsule_hits(origin, directions[:1], 0.95, a, b, radius).tolist() == [True]
    # Stopping at x=0.89 is 0.11 from the end point -> miss (radius 0.1).
    assert bl.ray_capsule_hits(origin, directions[:1], 0.89, a, b, radius).tolist() == [False]

    # Direction (0, 1, 0) from the origin passes perpendicular at x=1? It does not: closest point is
    # (0, 0, 0) to (1, 0, 0), distance 1.0 -> miss.
    perp = np.array([[0.0, 1.0, 0.0]])
    assert bl.ray_capsule_hits(origin, perp, 3.0, a, b, radius).tolist() == [False]

    # Diagonal hand case: ray direction (1, 0, 0) from (0, 0, 0) with capsule a=(1, 0.05, 0), b=(2, 0.05, 0)
    # radius 0.04: closest distance is 0.05 > 0.04 -> miss; radius 0.05 -> hit exactly.
    a2 = np.array([1.0, 0.05, 0.0])
    b2 = np.array([2.0, 0.05, 0.0])
    assert bl.ray_capsule_hits(origin, directions[:1], 3.0, a2, b2, 0.04).tolist() == [False]
    assert bl.ray_capsule_hits(origin, directions[:1], 3.0, a2, b2, 0.05).tolist() == [True]


def test_ray_capsule_degenerate_zero_length_capsule_is_a_sphere():
    origin = np.array([0.0, 0.0, 0.0])
    d = np.array([[1.0, 0.0, 0.0]])
    centre = np.array([1.0, 0.0, 0.0])
    assert bl.ray_capsule_hits(origin, d, 2.0, centre, centre, 0.05).tolist() == [True]
    assert bl.ray_capsule_hits(origin, d, 0.5, centre, centre, 0.05).tolist() == [False]


def test_blocked_pixel_mask_threshold_and_validation():
    freq = np.array([[0.0, 0.04, 0.05], [0.20, 0.049, 1.0]])
    mask = bl.blocked_pixel_mask(freq, 0.05)
    assert mask.dtype == bool
    assert mask.shape == freq.shape
    np.testing.assert_array_equal(mask, np.array([[False, False, True], [True, False, True]]))
    # Threshold from the YAML config is valid and inclusive (>=).
    cfg_thr = float(CONFIG["mask"]["threshold"])
    assert 0.0 <= cfg_thr <= 1.0
    np.testing.assert_array_equal(bl.blocked_pixel_mask(np.zeros((2, 3)), cfg_thr), np.zeros((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="2-D"):
        bl.blocked_pixel_mask(np.zeros(4), 0.1)
    with pytest.raises(ValueError, match="threshold"):
        bl.blocked_pixel_mask(freq, -0.1)
    with pytest.raises(ValueError, match="threshold"):
        bl.blocked_pixel_mask(freq, 1.5)


def test_sensor_ray_pattern_shape_and_orientation():
    origin, dirs = bl.sensor_rays(CONFIG)
    np.testing.assert_allclose(origin, [0.275, 0.0, 0.148])
    assert dirs.shape == (25 * 60, 3)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)
    # 180-degree x sensor rotation: world z = -sin(v). Row 0 is v=-4.5 deg => world z > 0;
    # last row is v=+45.5 deg => world z < 0 (downward).
    assert dirs[0, 2] > 0.0
    assert dirs[-1, 2] < 0.0
    np.testing.assert_allclose(dirs[0, 2], np.sin(np.deg2rad(4.5)), atol=1e-9)
    np.testing.assert_allclose(dirs[-1, 2], -np.sin(np.deg2rad(45.5)), atol=1e-9)
    # Row-major (25 vertical, 60 horizontal): column h=-60 deg is stride 60.
    v_angles = np.deg2rad(np.linspace(-4.5, 45.5, 25))
    # sensor y = cos(v) sin(-60), flipped by the 180-deg x rotation -> +cos(v) sin(60).
    assert np.allclose(dirs[::60, 1], np.cos(v_angles) * np.sin(np.deg2rad(60.0)))


def test_link_transforms_match_forward_kinematics_tcp():
    kin, _ = bl.load_reused_modules()
    gripper = {"joint7": 0.044, "joint8": 0.0}
    qs = [np.zeros(6), np.array([0.3, 0.8, 1.2, -0.4, 0.5, -0.6])]
    for q in qs:
        transforms = bl.link_transforms(q, kin, gripper)
        pos, rot = kin.forward_kinematics(q)
        np.testing.assert_allclose(transforms["eef_link"][:3, 3], pos, atol=1e-12)
        np.testing.assert_allclose(transforms["eef_link"][:3, :3], rot, atol=1e-12)
        assert "link7" in transforms and "link8" in transforms


def test_pose_capsule_segments_are_finite_and_follow_base():
    kin, _ = bl.load_reused_modules()
    q = np.zeros(6)
    starts, ends, radii = bl.pose_capsule_segments(
        q, CONFIG["capsules"], kin, {"joint7": 0.044, "joint8": 0.044}
    )
    assert starts.shape == (len(CONFIG["capsules"]), 3)
    assert ends.shape == starts.shape
    assert radii.shape == (len(CONFIG["capsules"]),)
    assert np.all(np.isfinite(starts)) and np.all(np.isfinite(ends))
    # base_link sits at the arm mount (0, 0, 0.07) in the Go2 base frame.
    base_idx = next(i for i, c in enumerate(CONFIG["capsules"]) if c["link"] == "base_link")
    np.testing.assert_allclose(starts[base_idx], [0.0, 0.0, 0.07], atol=1e-12)


def test_summarize_blocking():
    hits = np.array([[True, False, False, False], [True, True, False, False], [True, True, True, True]])
    summary = bl.summarize_blocking(hits)
    assert summary["n_poses"] == 3
    assert summary["n_rays"] == 4
    assert summary["rays_blocked_fraction_mean"] == pytest.approx((0.25 + 0.5 + 1.0) / 3.0)
    assert summary["rays_blocked_fraction_max"] == pytest.approx(1.0)
    assert summary["pose_fraction_any_blocked"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="non-empty"):
        bl.summarize_blocking(np.zeros((0, 4), dtype=bool))
