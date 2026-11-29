import math

import numpy as np

from safety_filter.core.lidar_limiter import (
    LidarLimiter,
    SafetyLimiterConfig,
    scan_clearance,
)

ANGLES = np.linspace(-math.pi, math.pi, 361)


def wall_ahead(dist):
    """A flat wall perpendicular to +x at ``dist`` metres."""
    r = np.full_like(ANGLES, np.inf)
    ahead = np.abs(ANGLES) < math.radians(80)
    r[ahead] = dist / np.cos(ANGLES[ahead])
    return r


def make(enabled=True, min_nz=0.5):
    cfg = SafetyLimiterConfig(alpha=1.2, d_min=0.2, max_vx_m_s=0.9, enabled=enabled)
    return LidarLimiter(cfg, extents_m=(0.30, 0.30, 0.20), min_nonzero_speed=min_nz)


def test_scan_clearance_subtracts_body_extent():
    d = scan_clearance(wall_ahead(1.0), ANGLES, 0.0, half_width_m=0.2, body_extent_m=0.3)
    assert abs(d - 0.7) < 0.02


def test_empty_corridor_returns_max_range_and_ignores_bad_ranges():
    r = np.full_like(ANGLES, np.inf)
    r[0] = np.nan
    r[1] = -1.0
    assert scan_clearance(r, ANGLES, 0.0, half_width_m=0.2, body_extent_m=0.3, max_range_m=5.0) == 5.0


def test_far_wall_does_not_limit():
    lim = make()
    vx, vy, wz, res = lim.limit(0.8, 0.0, 0.3, wall_ahead(3.0), ANGLES)
    assert (vx, vy, wz) == (0.8, 0.0, 0.3) and not res.active


def test_near_wall_zeroes_instead_of_entering_the_forbidden_gap():
    lim = make()
    vx, vy, wz, res = lim.limit(0.8, 0.0, 0.3, wall_ahead(0.62), ANGLES)  # clearance 0.32 -> cap 0.14 < 0.5
    assert res.active and vx == 0.0 and vy == 0.0 and wz == 0.3
    assert lim.activations == 1


def test_reduced_speed_stays_above_minimum_when_possible():
    lim = make(min_nz=0.5)
    vx, *_ = lim.limit(0.9, 0.0, 0.0, wall_ahead(1.1), ANGLES)  # clearance 0.8 -> cap 0.72
    assert 0.5 <= vx <= 0.72 + 1e-9


def test_switch_off_passes_everything():
    lim = make(enabled=False)
    assert lim.limit(0.9, 0.0, 0.0, wall_ahead(0.4), ANGLES)[:3] == (0.9, 0.0, 0.0)


def test_backward_motion_uses_rear_corridor():
    lim = make()
    vx, *_ = lim.limit(-0.6, 0.0, 0.0, wall_ahead(0.5), ANGLES)  # wall is in FRONT; moving backward is free
    assert vx == -0.6
