"""CPU tests for replay_eval_core (coverage metrics, tiling, sampling, rate limiter, carry helpers)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_EVAL = Path(__file__).resolve().parents[1]
_REPO = _EVAL.parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core = _load("_replay_eval_core_under_test", _EVAL / "replay_eval_core.py")


def test_tile_trajectories_and_ik_actions_cycle_and_hold_last():
    t0 = np.arange(12, dtype=float).reshape(2, 6)
    t1 = np.arange(100, 112, dtype=float).reshape(2, 6)
    out = core.tile_trajectories([t0, t1], num_envs=4, steps=3)
    assert out.shape == (3, 4, 6)
    np.testing.assert_allclose(out[0, 0], t0[0])
    np.testing.assert_allclose(out[0, 1], t1[0])
    np.testing.assert_allclose(out[0, 2], t0[0])
    np.testing.assert_allclose(out[2, 1], t1[1])  # held at last frame
    with pytest.raises(ValueError):
        core.tile_trajectories([], 2, 3)
    with pytest.raises(ValueError):
        core.tile_trajectories([np.zeros((3, 5))], 1, 3)

    a0 = np.arange(14, dtype=float).reshape(2, 7)
    a1 = np.arange(70, 84, dtype=float).reshape(2, 7)
    ik = core.tile_ik_actions([a0, a1], num_envs=3, steps=4)
    assert ik.shape == (4, 3, 7)
    np.testing.assert_allclose(ik[0, 2], a0[0])
    np.testing.assert_allclose(ik[3, 1], a1[1])
    with pytest.raises(ValueError):
        core.tile_ik_actions([np.zeros((2, 6))], 1, 2)


def test_gaussian_sampling_matches_p3_draw_and_is_deterministic():
    a = core.sample_gaussian_arm_targets(42, envs := 5, steps := 7, std=1.0)
    rng = np.random.default_rng(42)
    expected = rng.normal(0.0, 1.0, size=(7, 5, 6)).astype(np.float32)
    np.testing.assert_array_equal(a, expected)
    b = core.sample_gaussian_arm_targets(42, envs, steps, std=1.0)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (7, 5, 6)


def test_rate_limit_arm_targets_bounds_each_50hz_step_and_respects_initial():
    limits = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    raw = np.full((4, 2, 6), 5.0)
    init = np.zeros((2, 6))
    init[1] = 0.5
    limited = core.rate_limit_arm_targets(raw, initial_q=init, step_limits_rad=limits)
    assert limited.shape == raw.shape
    np.testing.assert_allclose(limited[0, 0], 0.1)
    np.testing.assert_allclose(limited[0, 1], 0.6)
    for t in range(1, raw.shape[0]):
        assert np.all(np.abs(limited[t] - limited[t - 1]) <= limits + 1e-12)
    np.testing.assert_allclose(limited[-1, 0], 0.4)
    with pytest.raises(ValueError):
        core.rate_limit_arm_targets(np.zeros((2, 2, 5)), initial_q=np.zeros(6))


def test_carry_speeds_and_object_retained():
    speeds = core.carry_speeds_from_capability(core.CAPABILITY_CARRY_CONFIG)
    assert speeds == pytest.approx({"min": 0.5, "midpoint": 0.75, "max": 1.0})
    assert list(speeds) == list(core.CARRY_SPEED_NAMES)
    with pytest.raises(FileNotFoundError):
        core.carry_speeds_from_capability("configs/capabilities/absent.yaml")
    dist, retained = core.carry_object_retained(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        np.array([[0.03, 0.0, 0.0], [0.06, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    )
    np.testing.assert_allclose(dist, [0.03, 0.06, 0.1])
    np.testing.assert_array_equal(retained, [True, False, False])
    with pytest.raises(ValueError):
        core.carry_object_retained(np.zeros((2, 3)), np.zeros((3, 3)))


def test_coverage_metrics_joint_range_pose_set_ee_and_velocity():
    rng = np.random.default_rng(0)
    poses = np.array([[0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.5, 1.0, 1.0, 0.0, 0.0, 0.0]])
    ee = np.array([[0.3, 0.0, 0.1], [0.4, 0.0, 0.2]])
    narrow_low = np.array([-1.0, 0.1, 0.1, -1.0, -1.0, -1.0])
    narrow_high = np.array([1.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    arm_pos = np.array([
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],   # in range, near pose 0
        [0.0, 0.05, 1.0, 0.0, 0.0, 0.0],  # joint2 below range
        [1.5, 1.0, 1.0, 0.0, 0.0, 0.0],   # joint1 above range, far pose
    ])
    arm_vel = np.array([
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [12.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, -11.0],
    ])
    eef = np.array([
        [0.3, 0.0, 0.1],   # in bbox and at sample
        [0.45, 0.0, 0.25], # outside z bbox, 0.07 m from sample 1
        [0.3, 0.0, 0.1],
    ])
    m = core.coverage_metrics(
        arm_pos, arm_vel, eef,
        poses=poses, ee_positions=ee,
        narrow_low=narrow_low, narrow_high=narrow_high,
        velocity_limit_rad_s=10.0,
        training_step_limits_rad=[0.2] * 6,
        control_dt_s=0.02,
        joint_nn_threshold_rad=0.1,
        ee_nn_threshold_m=0.05,
    )
    assert m["n_frames"] == 3
    jr = m["joint_ranges"]
    assert jr["outside_any_frame_count"] == 2
    assert jr["outside_any_frame_fraction"] == pytest.approx(2 / 3)
    assert jr["outside_joint_value_fraction"] == pytest.approx(2 / 18)
    assert jr["per_joint_outside_fraction"][0] == pytest.approx(1 / 3)
    assert jr["per_joint_outside_fraction"][1] == pytest.approx(1 / 3)
    ps = m["pose_set"]
    assert ps["nearest_joint_distance_rad"]["outside_fraction"] == pytest.approx(2 / 3)
    assert ps["ee_outside_bbox_fraction"] == pytest.approx(1 / 3)
    assert ps["ee_outside_axes_fraction"][2] == pytest.approx(1 / 3)
    assert ps["ee_nearest_distance_m"]["outside_fraction"] == pytest.approx(1 / 3)
    vel = m["velocity"]
    assert vel["outside_spec_fraction"] == pytest.approx(2 / 3)
    # training step 0.2 rad / 0.02 s = 10 rad/s; velocity 12 rad/s is outside
    assert vel["training_rate_limit_rad_s"] == pytest.approx([10.0] * 6)
    assert vel["outside_training_rate_fraction"] == pytest.approx(2 / 3)


def test_wilson_and_carry_report_row():
    rep = core.wilson_report(3, 4)
    assert rep["n"] == 4 and rep["successes"] == 3 and rep["rate"] == pytest.approx(0.75)
    assert 0.0 <= rep["wilson_lo"] < 0.75 < rep["wilson_hi"] <= 1.0
    row = core.carry_report_row(
        speed_name="min", speed_mps=0.5, no_fall=60, retained=64,
        tilt_max_deg=[1.0, 2.0, 3.0, 4.0], n=64, source="attached_cube",
    )
    assert row["speed_name"] == "min" and row["speed_mps"] == 0.5
    assert row["carry_source"] == "attached_cube"
    assert row["no_fall"]["rate"] == pytest.approx(60 / 64)
    assert row["object_retained"]["successes"] == 64
    assert row["base_tilt_percentiles_deg"]["p50"] == pytest.approx(2.5)
    assert row["n"] == 64


def test_hdf5_loaders_with_fake_h5py(monkeypatch, tmp_path):
    class _Dataset:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def __array__(self, dtype=None, copy=None):
            a = np.asarray(self._arr, dtype=dtype)
            return a.copy() if copy else a

        def __getitem__(self, key):
            if key == ():
                return self._arr
            raise KeyError(key)

    class _Group(dict):
        def __getitem__(self, key):
            node = self
            for part in str(key).split("/"):
                node = dict.__getitem__(node, part)
            return node

        def __contains__(self, key):
            try:
                self[key]
            except KeyError:
                return False
            return True

        def get(self, key, default=None):
            try:
                return self[key]
            except KeyError:
                return default

    def make_file(path, groups):
        class _File(_Group):
            def __init__(self, p, mode):
                super().__init__(groups)
                self._p = p

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return _File

    joint_pos = np.zeros((3, 20))
    joint_pos[:, [8, 13, 14, 15, 16, 17]] = np.arange(18).reshape(3, 6)
    actions = np.arange(21, dtype=float).reshape(3, 7)
    data = _Group({
        "demo_2": _Group({"obs": _Group({"joint_pos": _Dataset(joint_pos)}), "actions": _Dataset(actions)}),
        "demo_10": _Group({"obs": _Group({"joint_pos": _Dataset(joint_pos)}), "actions": _Dataset(actions)}),
    })
    fake_file = make_file(str(tmp_path / "d.hdf5"), _Group({"data": data}))
    import types

    monkeypatch.setitem(sys.modules, "h5py", types.SimpleNamespace(File=fake_file))
    path = tmp_path / "d.hdf5"
    path.write_bytes(b"x")
    trajs = core.load_hdf5_arm_trajectories(path)
    assert len(trajs) == 2
    np.testing.assert_array_equal(trajs[0], np.arange(18).reshape(3, 6))
    acts = core.load_hdf5_ik_actions(path)
    assert len(acts) == 2 and acts[0].shape == (3, 7)
    with pytest.raises(FileNotFoundError):
        core.load_hdf5_arm_trajectories(tmp_path / "missing.hdf5")
