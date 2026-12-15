"""Tests for the reachable pose set sampler (pure numpy)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parents[1]
_PATH = _HERE / "reachable_pose_set.py"
_spec = importlib.util.spec_from_file_location("_reachable_pose_set_under_test", _PATH)
rps = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rps
_spec.loader.exec_module(rps)

CONFIG = rps.load_config()
kin = rps._load_arm_kinematics()


def _small_config(**overrides):
    import copy

    cfg = copy.deepcopy(CONFIG)
    r = cfg["reachable_pose_set"]
    r["num_candidates"] = 256
    r["num_target"] = 64
    r["perturbation_std_rad"] = 0.03
    r.update(overrides)
    return cfg


def test_halton_and_low_discrepancy_deterministic():
    a = rps.halton_sequence(16, 6)
    b = rps.halton_sequence(16, 6)
    np.testing.assert_array_equal(a, b)
    assert np.all((a >= 0.0) & (a < 1.0))
    # 1-D van der Corput first values: 0.5, 0.25, 0.75, 0.125...
    np.testing.assert_allclose(rps.halton_sequence(4, 1)[:, 0], [0.5, 0.25, 0.75, 0.125])
    x1 = rps.low_discrepancy_samples(32, 6, seed=5)
    x2 = rps.low_discrepancy_samples(32, 6, seed=5)
    x3 = rps.low_discrepancy_samples(32, 6, seed=6)
    np.testing.assert_array_equal(x1, x2)
    assert not np.array_equal(x1, x3)


def test_deterministic_given_seed():
    cfg = _small_config()
    r1 = rps.build_reachable_pose_set(cfg, seed=11)
    r2 = rps.build_reachable_pose_set(cfg, seed=11)
    r3 = rps.build_reachable_pose_set(cfg, seed=12)
    np.testing.assert_array_equal(r1["poses"], r2["poses"])
    np.testing.assert_array_equal(r1["ee_positions"], r2["ee_positions"])
    np.testing.assert_array_equal(r1["resample_intervals_s"], r2["resample_intervals_s"])
    assert r1["manifest"] == r2["manifest"]
    assert not np.array_equal(r1["poses"], r3["poses"])


def test_all_samples_inside_spec_and_narrowed_limits():
    cfg = _small_config()
    res = rps.build_reachable_pose_set(cfg, seed=3)
    poses = res["poses"]
    assert poses.shape[1] == 6
    assert poses.shape[0] > 0
    lo, hi, by_name = rps.narrowed_ranges_from_config(cfg, kin)
    assert np.all(poses >= lo - 1e-12) and np.all(poses <= hi + 1e-12)
    spec_lo = np.array([kin.JOINT_LIMITS[n][0] for n in kin.JOINT_NAMES])
    spec_hi = np.array([kin.JOINT_LIMITS[n][1] for n in kin.JOINT_NAMES])
    assert np.all(poses >= spec_lo) and np.all(poses <= spec_hi)


def test_all_samples_inside_workspace_box():
    cfg = _small_config()
    res = rps.build_reachable_pose_set(cfg, seed=4)
    box = cfg["reachable_pose_set"]["workspace_box"]
    ee = res["ee_positions"]
    for axis_idx, axis in enumerate(("x", "y", "z")):
        lo, hi = box[axis]
        assert np.all(ee[:, axis_idx] >= lo - 1e-12)
        assert np.all(ee[:, axis_idx] <= hi + 1e-12)


def test_density_cap_respected():
    cfg = _small_config(max_per_cell=2, num_target=256, num_candidates=512)
    res = rps.build_reachable_pose_set(cfg, seed=6)
    poses = res["poses"]
    ee = res["ee_positions"]
    assert poses.shape[0] > 0
    cell = np.asarray(cfg["reachable_pose_set"]["density_cell_size_m"], dtype=float)
    counts: dict[tuple[int, int, int], int] = {}
    for p in ee:
        key = tuple(int(v) for v in np.floor(p / cell))
        counts[key] = counts.get(key, 0) + 1
    assert max(counts.values()) <= 2


def test_contact_check_hook_and_manifest_status():
    cfg = _small_config()
    skipped = rps.build_reachable_pose_set(cfg, contact_check=None, seed=2)
    assert skipped["manifest"]["contact_check"] == "NOT RUN"

    def keep_positive(q):
        return q[:, 0] >= 0.0

    checked = rps.build_reachable_pose_set(cfg, contact_check=keep_positive, seed=2)
    assert checked["manifest"]["contact_check"] == "RUN"
    assert checked["manifest"]["counts"]["after_contact"] <= checked["manifest"]["counts"]["after_workspace"]
    if checked["poses"].size:
        assert np.all(checked["poses"][:, 0] >= 0.0)


def test_contact_check_bad_shape_raises():
    cfg = _small_config()
    with pytest.raises(ValueError, match="contact_check must return"):
        rps.build_reachable_pose_set(cfg, contact_check=lambda q: np.ones(1, dtype=bool), seed=1)


def test_resample_interval_sampler_in_range():
    rng = np.random.default_rng(0)
    v = rps.sample_resample_interval(rng, 3.0, 6.0)
    assert 3.0 <= v <= 6.0
    arr = rps.sample_resample_intervals(100, 3.0, 6.0, seed=9)
    assert arr.shape == (100,)
    assert np.all(arr >= 3.0) and np.all(arr <= 6.0)
    np.testing.assert_array_equal(arr, rps.sample_resample_intervals(100, 3.0, 6.0, seed=9))
    with pytest.raises(ValueError):
        rps.sample_resample_interval(rng, 6.0, 3.0)


def test_narrowed_ranges_cannot_exceed_spec_limits():
    import copy

    cfg = copy.deepcopy(CONFIG)
    cfg["reachable_pose_set"]["narrowed_joint_ranges"]["joint4"] = [-2.0, 2.0]  # spec is +-1.5708
    with pytest.raises(ValueError, match="outside ARX5 spec limits"):
        rps.narrowed_ranges_from_config(cfg, kin)
    cfg2 = copy.deepcopy(CONFIG)
    del cfg2["reachable_pose_set"]["narrowed_joint_ranges"]["joint6"]
    with pytest.raises(ValueError, match="missing"):
        rps.narrowed_ranges_from_config(cfg2, kin)


def test_save_outputs_npz_and_json_manifest(tmp_path):
    cfg = _small_config()
    res = rps.build_reachable_pose_set(cfg, seed=8)
    npz_path, json_path = rps.save_reachable_pose_set(tmp_path, res)
    assert npz_path.is_file() and json_path.is_file()
    data = np.load(npz_path)
    assert set(data.files) == {"poses", "ee_positions", "resample_intervals_s"}
    np.testing.assert_array_equal(data["poses"], res["poses"])
    manifest = json.loads(json_path.read_text())
    assert manifest["seed"] == 8
    assert manifest["sampler_implemented"] == "halton_randomized"
    assert manifest["contact_check"] == "NOT RUN"
    assert set(manifest["spec_limits_rad_by_name"]) == set(kin.JOINT_NAMES)
    assert set(manifest["narrowed_ranges_rad_by_name"]) == set(kin.JOINT_NAMES)
    assert manifest["resample_interval_s_range"] == [3.0, 6.0]


def test_full_config_build_runs_and_writes():
    # the committed config's real sizes (4096 candidates / 1024 target) must complete quickly on CPU
    res = rps.build_reachable_pose_set(CONFIG)
    assert res["poses"].shape[0] > 0
    assert res["poses"].shape[0] <= CONFIG["reachable_pose_set"]["num_target"]
    assert res["manifest"]["counts"]["final"] == res["poses"].shape[0]
