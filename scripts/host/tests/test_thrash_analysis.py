"""Thrash analysis on synthetic joint signals."""

from __future__ import annotations

import numpy as np

from scripts.host.thrash_analysis import (
    FRONT_JOINTS,
    REAR_JOINTS,
    band_power,
    euler_from_quat_xyzw,
    summarise,
)


def _tour(vel, t, cmd, quat):
    return {"joint_vel": vel, "t": t, "cmd": cmd, "root_quat_xyzw": quat}


def test_band_power_separates_a_1hz_sine_from_20hz_noise():
    fs = 50.0
    t = np.arange(0, 4, 1 / fs)
    low = np.sin(2 * np.pi * 1.0 * t)
    rng = np.random.default_rng(0)
    high = rng.normal(0, 1, len(t))
    assert band_power(high, fs, 8.0) > 50 * band_power(low, fs, 8.0)


def test_quiet_gait_has_low_front_rear_ratio():
    fs = 50.0
    t = np.arange(0, 10, 1 / fs)
    vel = np.zeros((len(t), 12))
    for j in range(12):
        vel[:, j] = np.sin(2 * np.pi * 2.0 * t + j)
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
    cmd = np.tile([0.5, 0.0, 0.0], (len(t), 1))
    report = summarise(_tour(vel, t, cmd, quat))
    assert report["front_rear_ratio"] < 1.5
    assert report["front_rear_ratio_ok"]


def test_front_thrash_is_flagged():
    fs = 50.0
    t = np.arange(0, 10, 1 / fs)
    rng = np.random.default_rng(1)
    vel = np.zeros((len(t), 12))
    for j in range(12):
        vel[:, j] = np.sin(2 * np.pi * 2.0 * t + j)
    for j in FRONT_JOINTS:
        vel[:, j] += 3.0 * rng.normal(0, 1, len(t))
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
    cmd = np.tile([0.8, 0.0, 0.0], (len(t), 1))
    report = summarise(_tour(vel, t, cmd, quat))
    assert report["front_rear_ratio"] > 1.5
    assert not report["front_rear_ratio_ok"]
    assert report["flagged_share"] > 0.5


def test_euler_identity_and_roll():
    roll, pitch = euler_from_quat_xyzw(np.array([[0.0, 0.0, 0.0, 1.0]]))
    assert abs(roll[0]) < 1e-9 and abs(pitch[0]) < 1e-9
    s = np.sin(0.2 / 2)
    roll2, _ = euler_from_quat_xyzw(np.array([[s, 0.0, 0.0, np.cos(0.1)]]))
    assert abs(roll2[0] - 0.2) < 1e-6


def test_rear_joint_index_set_is_disjoint_from_front():
    assert not set(FRONT_JOINTS) & set(REAR_JOINTS)
    assert len(FRONT_JOINTS) == 6 and len(REAR_JOINTS) == 6
