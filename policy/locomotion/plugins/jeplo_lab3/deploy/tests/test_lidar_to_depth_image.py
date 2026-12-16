"""CPU tests for the pure-numpy port of JEPLO's spherical depth generator (task jdeploy item 2)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]  # policy/locomotion/plugins/jeplo_lab3
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from deploy import lidar_to_depth_image as l2d


def _bin_centre_directions() -> np.ndarray:
    """Directions at the generator's bin centres: theta = low + i*res, phi = low + j*res (row-major (V, H))."""
    v_res = (l2d.VERTICAL_FOV_DEG[1] - l2d.VERTICAL_FOV_DEG[0]) / l2d.V
    h_res = (l2d.HORIZONTAL_FOV_DEG[1] - l2d.HORIZONTAL_FOV_DEG[0]) / l2d.H
    v = np.radians(l2d.VERTICAL_FOV_DEG[0] + v_res * np.arange(l2d.V))
    h = np.radians(l2d.HORIZONTAL_FOV_DEG[0] + h_res * np.arange(l2d.H))
    vert, horiz = np.meshgrid(v, h, indexing="ij")
    x = np.cos(vert) * np.cos(horiz)
    y = np.cos(vert) * np.sin(horiz)
    z = np.sin(vert)
    return np.stack([x, y, z], axis=-1)  # (V, H, 3)


def test_flat_wall_at_known_distance_gives_expected_pixels():
    d = 1.5
    dirs = _bin_centre_directions()
    # points on the plane x = d, perpendicular to the sensor x axis
    pts = dirs * (d / dirs[..., 0])[..., None]
    grid = l2d.project_to_spherical_grid(pts)
    assert grid.shape == (l2d.V, l2d.H)
    # generator scatters into a grid pre-filled with max_distance using include_self: far hits stay 2.0
    expected = np.minimum(d / (dirs[..., 0]) + l2d.RANGE_EPS_M, l2d.MAX_DISTANCE_M)
    np.testing.assert_allclose(grid, expected, rtol=0.0, atol=1e-9)
    # known centre column pixel: row 10 (theta=-4.5+20=15.5 deg), col 30 (phi=0), range d/cos(theta)
    v10 = math.radians(-4.5 + 2.0 * 10)
    assert grid[10, 30] == pytest.approx(d / math.cos(v10) + 1e-6, abs=1e-9)
    assert grid[10, 30] < l2d.MAX_DISTANCE_M
    # a flat wall perpendicular to x at x=d is farther at the FOV edges than at the centre column
    assert grid[10, 0] == l2d.MAX_DISTANCE_M
    assert grid[10, 30] < grid[10, 0]


def test_empty_scene_gives_no_hit_value_one_normalised():
    empty = np.full((l2d.V, l2d.H, 3), np.nan, dtype=np.float64)
    grid = l2d.project_to_spherical_grid(empty)
    assert np.all(grid == l2d.MAX_DISTANCE_M)
    img = l2d.process_scan(grid, rng=np.random.default_rng(0), noise_std_m=0.0)
    assert img.shape == (l2d.V, l2d.H) and img.dtype == np.float32
    assert np.all(img == 1.0)
    # fewer than 4 points / zero points also stays at no-hit
    assert np.all(l2d.project_to_spherical_grid(np.zeros((0, 3))) == l2d.MAX_DISTANCE_M)


def test_multiple_hits_in_one_bin_keep_minimum_range():
    dirs = _bin_centre_directions()
    d1 = dirs[10, 20]
    d2 = dirs[10, 20]
    pts = np.stack([d1 * 1.8, d2 * 0.7])
    grid = l2d.project_to_spherical_grid(pts)
    assert grid[10, 20] == pytest.approx(0.7 + 1e-6, abs=1e-9)
    filled = grid < l2d.MAX_DISTANCE_M
    assert int(filled.sum()) == 1
    # order must not matter (scatter-min)
    grid2 = l2d.project_to_spherical_grid(pts[::-1])
    assert grid2[10, 20] == pytest.approx(grid[10, 20], abs=1e-12)


def test_out_of_fov_and_too_close_hits_are_ignored():
    # theta 60 deg is above the 45.5 deg FOV; phi 90 deg is outside +/-60 deg; r 0.05 is below the 0.1 m floor
    pts = np.array([
        [math.cos(math.radians(60)), 0.0, math.sin(math.radians(60))],
        [math.cos(math.radians(90)), math.sin(math.radians(90)), 0.0],
        [0.05, 0.0, 0.0],
        [np.nan, 0.0, 0.0],
        [np.inf, 0.0, 0.0],
    ])
    grid = l2d.project_to_spherical_grid(pts)
    assert np.all(grid == l2d.MAX_DISTANCE_M)


def test_sensor_yaw_shifts_columns_by_known_bin_count():
    # world point at 1.2 m, elevation +10 deg, azimuth 0 deg relative to world x
    theta = math.radians(10.0)
    world_dir = np.array([math.cos(theta), 0.0, math.sin(theta)])
    hit_w = (world_dir * 1.2)[None, :]
    sensor_pos = np.zeros(3)

    # identity sensor rotation (xyzw)
    img_id = l2d.project_hits_to_depth_image(
        hit_w, sensor_pos, (0.0, 0.0, 0.0, 1.0), apply_noise=False
    )
    # bin centres: theta_low=-4.5, res=2 -> row=round((10+4.5)/2)=7; phi_low=-60, res=2 -> col=30
    assert int(np.argmax(img_id < 1.0)) == 7 * l2d.H + 30
    assert img_id[7, 30] == pytest.approx(1.2 / 2.0, abs=1e-6)
    assert (img_id < 1.0).sum() == 1

    # sensor yawed +30 deg about z: local azimuth becomes -30 deg -> col=round((-30+60)/2)=15
    half = math.radians(30.0) / 2.0
    q_yaw_xyzw = (0.0, 0.0, math.sin(half), math.cos(half))
    local = l2d.points_in_sensor_frame_xyzw(hit_w, sensor_pos, q_yaw_xyzw)[0]
    phi_local = math.degrees(math.atan2(local[1], local[0]))
    assert phi_local == pytest.approx(-30.0, abs=1e-9)
    img_yaw = l2d.project_hits_to_depth_image(
        hit_w, sensor_pos, q_yaw_xyzw, apply_noise=False
    )
    assert int(np.argmax(img_yaw < 1.0)) == 7 * l2d.H + 15
    assert img_yaw[7, 15] == pytest.approx(1.2 / 2.0, abs=1e-6)
    assert (img_yaw < 1.0).sum() == 1


def test_process_scan_clips_normalises_and_drops_bottom_rows():
    scan = np.zeros((l2d.V, l2d.H), dtype=np.float64)
    scan[5, 7] = 1.0      # -> 0.5
    scan[6, 8] = 2.5      # clamp to 2.0 -> 1.0
    scan[7, 9] = -0.5     # clamp to 0 -> 0.0
    out = l2d.process_scan(scan, rng=np.random.default_rng(1), noise_std_m=0.0)
    assert out.dtype == np.float32
    assert out[5, 7] == pytest.approx(0.5)
    assert out[6, 8] == pytest.approx(1.0)
    assert out[7, 9] == pytest.approx(0.0)
    # generator: int(25*(1-0.05)) = 23; row 23 drops with prob 0.5, row 24 with prob 1.0 (set to 1.0)
    assert out[23:].shape == (2, l2d.H)
    assert np.all(out[24] == 1.0)
    # rows 0..22 have no dropout: only the three injected pixels are non-zero
    assert float(out[:23].sum()) == pytest.approx(1.5, abs=1e-6)
    assert float(out[0, 0]) == 0.0
    # row 23 is Bernoulli(0.5) across the 60 columns: between 10 and 50 ones with overwhelming probability
    ones_row23 = int((out[23] == 1.0).sum())
    assert 10 < ones_row23 < 50


def test_process_scan_noise_is_added_before_clamp_and_normalise():
    base = np.full((l2d.V, l2d.H), 1.0, dtype=np.float64)
    rng_a = np.random.default_rng(7)
    out_a = l2d.process_scan(base, rng=rng_a, noise_std_m=0.005)
    rng_b = np.random.default_rng(7)
    out_b = l2d.process_scan(base, rng=rng_b, noise_std_m=0.005)
    np.testing.assert_array_equal(out_a, out_b)
    # middle rows (no dropout) differ from 0.5 by the added noise / 2.0
    diff = (out_a[0:23] - 0.5).astype(np.float64)
    assert np.abs(diff).max() < 0.01
    assert np.abs(diff).max() > 0.0


def test_accumulator_publishes_every_five_steps_with_temporal_minimum():
    acc = l2d.SphericalDepthAccumulator(noise_std_m=0.0, bottom_dropout_fraction=0.0, seed=0)
    assert np.all(acc.depth_image == 1.0)
    d_near = _bin_centre_directions()[10, 20] * 0.8
    d_far = _bin_centre_directions()[10, 20] * 1.6
    d_dir = _bin_centre_directions()[10, 20]
    # step 0: near hit, publishes (0 % 5 == 0) -> 0.8/2.0
    pub0 = acc.update(d_near[None, :], 0)
    assert pub0 is not None
    assert pub0[10, 20] == pytest.approx(0.8 / 2.0, abs=1e-6)
    # steps 1..4 with a far hit: no publication, the near hit stays in the 10-frame window
    for step in range(1, 5):
        assert acc.update(d_far[None, :], step) is None
    # step 5 publishes the minimum over the window = near 0.8
    pub5 = acc.update(d_far[None, :], 5)
    assert pub5 is not None
    assert pub5[10, 20] == pytest.approx(0.8 / 2.0, abs=1e-6)
    # after 10 more frames the old near hit leaves the ring buffer; only far hits remain
    for step in range(6, 21):
        pub = acc.update(d_far[None, :], step)
        if pub is not None:
            last = pub
    assert last[10, 20] == pytest.approx(1.6 / 2.0, abs=1e-6)
    acc.reset()
    assert np.all(acc.depth_image == 1.0)
    assert np.all(acc.hist_scans == 1.0)
    assert d_dir.shape == (3,)


def test_accumulator_update_grid_matches_shape_and_cadence():
    acc = l2d.SphericalDepthAccumulator(noise_std_m=0.0, bottom_dropout_fraction=0.0, seed=0)
    grid = np.full((l2d.V, l2d.H), 1.6, dtype=np.float64)
    grid[5, 6] = 0.8
    assert acc.update_grid(grid, 1) is None
    pub = acc.update_grid(grid, 5)
    assert pub is not None and pub.shape == (l2d.V, l2d.H)
    assert pub[5, 6] == pytest.approx(0.8 / 2.0, abs=1e-6)
    assert pub[0, 0] == pytest.approx(1.6 / 2.0, abs=1e-6)
    with pytest.raises(ValueError):
        acc.update_grid(np.zeros((2, 2)), 0)


def test_ranges_from_raycaster_hits_and_points_from_ranges():
    hits = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0], [np.inf, 0.0, 0.0]])
    sensor_pos = np.array([0.0, 0.0, 0.0])
    with np.errstate(invalid="ignore"):
        ranges = l2d.ranges_from_raycaster_hits(hits, sensor_pos, (0.0, 0.0, 0.0, 1.0))
    assert ranges[0] == pytest.approx(5.0)
    assert ranges[1] == pytest.approx(2.0)
    assert not np.isfinite(ranges[2])
    with pytest.raises(ValueError):
        l2d.ranges_from_raycaster_hits(hits, sensor_pos, (0.0, 0.0, 1.0))

    dirs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pts = l2d.points_from_ranges_and_directions(np.array([1.5, 2.5]), dirs)
    np.testing.assert_allclose(pts, np.array([[1.5, 0.0, 0.0], [0.0, 2.5, 0.0]]))
