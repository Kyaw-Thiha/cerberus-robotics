"""trajectory_ape: association, Umeyama alignment and the APE/RPE numbers on synthetic trajectories."""

from __future__ import annotations

import numpy as np
import trajectory_ape as ape_mod


def _curve(n=200):
    t = np.linspace(0.0, 10.0, n)
    xyz = np.stack([2.0 * np.cos(t), 2.0 * np.sin(t), 0.3 * np.sin(2 * t)], axis=1)
    return t, xyz


def _rot_z(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def test_alignment_removes_a_rigid_transform_and_reports_residual_noise(tmp_path):
    t, truth = _curve()
    r, trans = _rot_z(37.0), np.array([1.5, -2.0, 0.4])
    rng = np.random.default_rng(0)
    estimate = (r.T @ (truth - trans).T).T + rng.normal(scale=0.01, size=truth.shape)
    est_npz = tmp_path / "est.npz"
    np.savez(est_npz, t=t, pos=estimate)
    truth_npz = tmp_path / "truth.npz"
    np.savez(truth_npz, t=t, pose_xyzw=np.hstack([truth, np.tile([0, 0, 0, 1], (len(truth), 1))]))

    out = tmp_path / "ape.json"
    assert ape_mod.main(["--estimate", str(est_npz), "--truth", str(truth_npz), "--out", str(out)]) == 0
    import json

    report = json.loads(out.read_text())
    assert report["pairs"] == len(t)
    assert report["ape"]["rmse_m"] < 0.05
    assert report["ape"]["max_m"] < 0.2
    assert np.allclose(np.asarray(report["ape"]["rotation"]), r, atol=0.02)
    assert report["rpe"]["segments"] >= 2


def test_association_respects_the_stamp_tolerance():
    t_est = np.array([0.0, 0.1, 0.2])
    t_truth = np.array([0.0, 0.11, 0.5])
    pairs = ape_mod.associate(t_est, t_truth, max_dt=0.02)
    assert pairs.tolist() == [[0, 0], [1, 1]]


def test_too_few_pairs_is_an_error(tmp_path, capsys):
    est = tmp_path / "e.npz"
    truth = tmp_path / "t.npz"
    np.savez(est, t=[0.0, 1.0], pos=[[0, 0, 0], [1, 0, 0]])
    np.savez(truth, t=[0.0, 1.0], pos=[[0, 0, 0], [1, 0, 0]])
    assert ape_mod.main(["--estimate", str(est), "--truth", str(truth)]) == 2
    assert "associated poses" in capsys.readouterr().err


def test_zero_drift_for_an_exact_trajectory():
    _, truth = _curve()
    a = ape_mod.ape(truth, truth)
    assert a["rmse_m"] == 0.0
    r = ape_mod.rpe(truth, truth, segment_m=2.0)
    assert r["segments"] > 0 and r["drift_max_m"] == 0.0
