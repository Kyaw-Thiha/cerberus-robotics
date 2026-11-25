"""Tests for the clearance/curvature speed caps and the safety limiter."""

from __future__ import annotations

import math

import pytest

from common.cerberus_policies.safety_limiter import (
    SafetyLimiterConfig,
    heading_clearance,
    limit_command,
    speed_cap,
)
from planning.local_planner.core.speed_cap import (
    SpeedCapConfig,
    clearance_cap,
    combined_cap,
    curvature_cap,
    path_curvature,
)


def test_clearance_cap_ramps_between_the_two_distances():
    cfg = SpeedCapConfig(max_vx=0.8, min_vx=0.05, d_stop_m=0.3, d_slow_m=0.9)
    assert clearance_cap(0.1, cfg) == 0.05
    assert clearance_cap(0.9, cfg) == 0.8
    assert clearance_cap(2.0, cfg) == 0.8
    assert 0.05 < clearance_cap(0.6, cfg) < 0.8


def test_straight_path_has_zero_curvature():
    path = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
    assert path_curvature(path, 0) == 0.0
    assert curvature_cap(0.0, SpeedCapConfig()) == SpeedCapConfig().max_vx


def test_right_angle_turn_caps_speed():
    path = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.5, 1.0)]
    kappa = path_curvature(path, 0)
    assert kappa > 0.5
    assert curvature_cap(kappa, SpeedCapConfig(max_lateral_accel_m_s2=0.4)) < 0.8


def test_combined_cap_takes_the_minimum():
    path = [(0.0, 0.0), (1.0, 0.0)]
    out = combined_cap(path, (0.0, 0.0), 0.35, SpeedCapConfig())
    assert out["cap"] == min(out["clearance_cap"], out["curvature_cap"])


def test_barrier_cap_form():
    cfg = SafetyLimiterConfig(alpha=1.2, d_min=0.2, max_vx_m_s=0.8)
    assert speed_cap(0.2, cfg) == 0.0
    assert speed_cap(0.1, cfg) == 0.0
    assert speed_cap(0.5, cfg) == pytest.approx(1.2 * 0.3)
    assert speed_cap(0.87, cfg) == 0.8          # 0.804 clamped by max_vx
    assert speed_cap(3.0, cfg) == 0.8


def test_limiter_scales_direction_and_reports_activation():
    cfg = SafetyLimiterConfig(alpha=1.0, d_min=0.1, max_vx_m_s=0.8)
    out = limit_command({"vx": 0.6, "vy": 0.0, "wz": 0.4}, 0.4, cfg)
    assert out.active
    assert out.command["vx"] == pytest.approx(0.3)
    assert out.command["wz"] == 0.4          # yaw untouched
    assert out.requested_m_s == pytest.approx(0.6)


def test_limiter_does_nothing_when_clear():
    cfg = SafetyLimiterConfig(alpha=1.0, d_min=0.1, max_vx_m_s=0.8)
    out = limit_command({"vx": 0.3, "vy": 0.1, "wz": 0.0}, 2.0, cfg)
    assert not out.active
    assert out.command["vx"] == 0.3


def test_heading_clearance_stops_at_the_first_blocked_cell():
    import numpy as np

    clear = np.ones((40, 40))
    clear[:, 20:] = 0.0
    d = heading_clearance(clear, (0.0, 0.0), 0.5, 0.5, 0.0, resolution_m=0.1, max_range_m=3.0)
    assert d == pytest.approx(1.5, abs=0.11)   # x=0.5 -> the wall starts at 2.0
    d_left = heading_clearance(clear, (0.0, 0.0), 0.5, 0.5, math.pi, resolution_m=0.1, max_range_m=3.0)
    assert d_left == pytest.approx(0.6, abs=0.11)
