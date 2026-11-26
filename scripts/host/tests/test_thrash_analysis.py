"""Thrash analysis on synthetic joint signals, grouped by joint NAME.

Session 10: the runtime joint order of the fused body is four hips, four thighs, joint1, four calves,
joint2..joint6, fingers. A positional "first six are the front legs" slice mixes front and rear hips/thighs, pulls
joint1 and three calves into the rear set, and made every front/rear number in the session-9 report meaningless.
These tests pin the name-based grouping on that exact order.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.host.thrash_analysis import (
    band_power,
    euler_from_quat_xyzw,
    front_rear_columns,
    summarise,
)

RUNTIME_ORDER = [
    "FR_hip_joint", "FL_hip_joint", "RR_hip_joint", "RL_hip_joint",
    "FR_thigh_joint", "FL_thigh_joint", "RR_thigh_joint", "RL_thigh_joint",
    "joint1",
    "FR_calf_joint", "FL_calf_joint", "RR_calf_joint", "RL_calf_joint",
    "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "joint8",
]


def _tour(vel, t, cmd, quat, names=None):
    tour = {"joint_vel": vel, "t": t, "cmd": cmd, "root_quat_xyzw": quat}
    if names is not None:
        tour["joint_names"] = np.asarray(names, dtype="U32")
    return tour


def _quiet_velocity(n: int, columns: int = 20) -> np.ndarray:
    t = np.arange(n) / 50.0
    vel = np.zeros((n, columns))
    for j in range(columns):
        vel[:, j] = np.sin(2 * np.pi * 2.0 * t + j * 0.1)
    return vel


def test_band_power_separates_a_1hz_sine_from_20hz_noise():
    fs = 50.0
    t = np.arange(0, 4, 1 / fs)
    low = np.sin(2 * np.pi * 1.0 * t)
    rng = np.random.default_rng(0)
    high = rng.normal(0, 1, len(t))
    assert band_power(high, fs, 8.0) > 50 * band_power(low, fs, 8.0)


def test_leg_columns_follow_the_runtime_order_not_a_slice():
    front, rear = front_rear_columns(RUNTIME_ORDER)
    assert [RUNTIME_ORDER[i] for i in front] == [
        "FR_hip_joint", "FL_hip_joint", "FR_thigh_joint", "FL_thigh_joint", "FR_calf_joint", "FL_calf_joint"]
    assert [RUNTIME_ORDER[i] for i in rear] == [
        "RR_hip_joint", "RL_hip_joint", "RR_thigh_joint", "RL_thigh_joint", "RR_calf_joint", "RL_calf_joint"]
    assert front != tuple(range(6)), "the first six columns are not the front legs"


def test_quiet_gait_has_low_front_rear_ratio():
    n = 500
    t = np.arange(n) / 50.0
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    cmd = np.tile([0.5, 0.0, 0.0], (n, 1))
    report = summarise(_tour(_quiet_velocity(n), t, cmd, quat, RUNTIME_ORDER))
    assert report["front_rear_ratio"] < 1.5
    assert report["front_rear_ratio_ok"]


def test_front_thrash_is_flagged_on_the_real_order():
    n = 500
    t = np.arange(n) / 50.0
    vel = _quiet_velocity(n)
    rng = np.random.default_rng(1)
    front, _rear = front_rear_columns(RUNTIME_ORDER)
    for j in front:
        vel[:, j] += 3.0 * rng.normal(0, 1, n)
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    cmd = np.tile([0.8, 0.0, 0.0], (n, 1))
    report = summarise(_tour(vel, t, cmd, quat, RUNTIME_ORDER))
    assert report["front_rear_ratio"] > 1.5
    assert not report["front_rear_ratio_ok"]
    assert report["flagged_share"] > 0.5


def test_a_log_without_joint_names_is_refused():
    n = 200
    t = np.arange(n) / 50.0
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    cmd = np.tile([0.5, 0.0, 0.0], (n, 1))
    with pytest.raises(SystemExit) as excinfo:
        summarise(_tour(_quiet_velocity(n), t, cmd, quat))
    assert "joint_names" in str(excinfo.value)


def test_euler_identity_and_roll():
    roll, pitch = euler_from_quat_xyzw(np.array([[0.0, 0.0, 0.0, 1.0]]))
    assert abs(roll[0]) < 1e-9 and abs(pitch[0]) < 1e-9
    s = np.sin(0.2 / 2)
    roll2, _ = euler_from_quat_xyzw(np.array([[s, 0.0, 0.0, np.cos(0.1)]]))
    assert abs(roll2[0] - 0.2) < 1e-6
