"""CPU tests for precise-body dataset checks, zero-phase smoothing, episode split and sampler."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from policy.locomotion.tasks.precise_body_v1 import dataset, recorder

RATE = 50.0


def _episode_arrays(
    steps: int,
    *,
    env_id: int = 0,
    num_envs: int = 1,
    fall: bool = False,
    episode_id: int = 0,
) -> dict[str, np.ndarray]:
    t = np.arange(steps, dtype=np.float64)[:, None]
    arm = 0.3 * np.sin(2.0 * np.pi * 0.2 * t / RATE + np.arange(6)[None, :] * 0.1)
    arm = np.broadcast_to(arm[:, None, :], (steps, num_envs, 6)).copy()
    ramp = 0.1 + 0.02 * np.arange(steps, dtype=np.float64)
    cmd = np.zeros((steps, num_envs, 10), dtype=np.float64)
    cmd[:, :, 7] = ramp[:, None]
    cmd[:, :, 3] = 1.0
    out = {
        "arm_joint_pos": arm.astype(np.float32),
        "body_roll": np.full((steps, num_envs), 0.05, dtype=np.float32),
        "body_pitch": np.full((steps, num_envs), -0.03, dtype=np.float32),
        "body_height": (0.33 + 0.01 * np.sin(2.0 * np.pi * 0.2 * t / RATE)).astype(np.float32).reshape(steps, 1).repeat(num_envs, 1),
        "base_lin_vel": np.zeros((steps, num_envs, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((steps, num_envs), dtype=np.float32),
        "command": cmd.astype(np.float32),
        "fall": np.zeros((steps, num_envs), dtype=bool),
        "episode_id": np.full((steps, num_envs), episode_id, dtype=np.int32),
        "done": np.zeros((steps, num_envs), dtype=bool),
    }
    if fall:
        out["fall"][-1, env_id] = True
    return out


def _write(tmp_path: Path, stem: str, arrays: dict[str, np.ndarray], meta: dict | None = None) -> Path:
    base_meta = {
        "body": "go2_arx5_joint_body_v3",
        "checkpoint_sha256": "0" * 64,
        "config_hash": "h",
        "rate_hz": RATE,
        "joint_names": list(recorder.ARM_JOINT_NAMES),
        "units": dict(recorder.UNITS),
    }
    if meta:
        base_meta.update(meta)
    npz, _ = recorder.write_shard(tmp_path, stem, {"arrays": arrays, "metadata": base_meta})
    return npz


def test_dataset_config_states_filter_and_raised_cutoffs():
    # Paper cutoffs x4 after the hand-path shift measurement (s25_status/next/next.md).
    cfg = dataset.load_dataset_config("dataset_v1")
    smoothing = cfg["smoothing"]
    assert smoothing["filter"] == "butterworth"
    assert smoothing["order"] == 2
    assert smoothing["zero_phase"] is True
    assert smoothing["cutoffs_hz"]["body_roll"] == pytest.approx(0.68)
    assert smoothing["cutoffs_hz"]["body_pitch"] == pytest.approx(0.44)
    assert smoothing["cutoffs_hz"]["arm_joint_pos"]["joint1"] == pytest.approx(1.08)
    assert cfg["rate_hz"] == 50
    assert cfg["sampler"]["window_steps"] == 50


def test_zero_phase_butterworth_preserves_dc_phase_and_attenuates_high_freq():
    n = 1000
    t = np.arange(n, dtype=np.float64) / RATE
    slow = np.sin(2.0 * np.pi * 0.2 * t)
    fast = np.sin(2.0 * np.pi * 3.0 * t)
    dc = dataset.zero_phase_butterworth(np.full(n, 0.4), cutoff_hz=0.17, rate_hz=RATE, order=2)
    np.testing.assert_allclose(dc, 0.4, atol=1e-12)
    filtered_slow = dataset.zero_phase_butterworth(slow, cutoff_hz=0.5, rate_hz=RATE, order=2)
    interior = slice(200, 800)
    # Zero phase: same sign and peak position as the input (no lag).
    assert np.max(np.abs(filtered_slow[interior] - slow[interior])) < 0.03
    corr = np.correlate(filtered_slow[interior], slow[interior], mode="full")
    assert int(np.argmax(corr)) == len(slow[interior]) - 1  # zero lag
    assert np.corrcoef(filtered_slow[interior], slow[interior])[0, 1] > 0.999
    filtered_fast = dataset.zero_phase_butterworth(slow + fast, cutoff_hz=0.5, rate_hz=RATE, order=2)
    high_resid = np.std(filtered_fast[interior] - filtered_slow[interior])
    assert high_resid < 0.05 * np.std(fast)
    # Short signals cannot carry the padding transient and are returned unchanged.
    short = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(dataset.zero_phase_butterworth(short, 0.5, RATE, 2), short)
    with pytest.raises(ValueError):
        dataset.zero_phase_butterworth(slow, cutoff_hz=25.0, rate_hz=RATE, order=2)


def test_loader_drops_falls_splits_by_episode_and_checks_arrays(tmp_path):
    eps = []
    # Two envs, two episodes each (reset after a done boundary), one fallen and one too short.
    for i in range(4):
        arr = _episode_arrays(120, env_id=0, fall=(i == 1), episode_id=i)
        eps.append(_write(tmp_path, f"shard_{i}", arr))
    cfg = copy.deepcopy(dataset.load_dataset_config())
    cfg["sampler"]["window_steps"] = 20
    loaded = dataset.load_dataset(eps, cfg)
    assert loaded["dropped_falls"] == 1 and loaded["n_episodes"] == 3
    split = dataset.split_by_episode(loaded["episodes"], val_fraction=0.34, seed=7)
    assert len(split["train"]) == 2 and len(split["val"]) == 1
    train_ids = {ep["source_episode_id"] for ep in split["train"]}
    val_ids = {ep["source_episode_id"] for ep in split["val"]}
    assert train_ids.isdisjoint(val_ids) and len(train_ids | val_ids) == 3
    # Same seed -> same split; different seed can change which episode is held out.
    again = dataset.split_by_episode(loaded["episodes"], val_fraction=0.34, seed=7)
    assert [ep["source_episode_id"] for ep in again["val"]] == [ep["source_episode_id"] for ep in split["val"]]

    bad = _episode_arrays(30)
    bad["body_roll"][2, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _write(tmp_path, "bad", bad)


def test_loader_rejects_rate_and_joint_name_mismatch(tmp_path):
    cfg = copy.deepcopy(dataset.load_dataset_config())
    cfg["sampler"]["val_fraction"] = 0.0
    arr = _episode_arrays(80)
    path = _write(tmp_path, "rate", arr, meta={"rate_hz": 100.0})
    with pytest.raises(ValueError, match="rate_hz"):
        dataset.load_dataset([path], cfg)
    path = _write(
        tmp_path,
        "names",
        arr,
        meta={"joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "wrong"]},
    )
    with pytest.raises(ValueError, match="joint_names"):
        dataset.load_dataset([path], cfg)


def test_smoothing_reduces_oscillation_and_sampler_returns_full_transition_windows(tmp_path):
    steps = 200
    arr = _episode_arrays(steps)
    t = np.arange(steps, dtype=np.float64) / RATE
    # Add a 5 Hz oscillation to the arm joints and roll; the filter must remove most of it.
    arr["arm_joint_pos"] += (0.05 * np.sin(2.0 * np.pi * 5.0 * t))[:, None, None].astype(np.float32)
    arr["body_roll"] += (0.05 * np.sin(2.0 * np.pi * 5.0 * t)).astype(np.float32).reshape(steps, 1)
    arr["fall"][0, 0] = False
    path = _write(tmp_path, "smooth", arr)
    cfg = copy.deepcopy(dataset.load_dataset_config())
    cfg["sampler"]["window_steps"] = 40
    cfg["sampler"]["val_fraction"] = 0.0
    loaded = dataset.load_dataset([path], cfg)
    ep = loaded["episodes"][0]

    def jitter(x):
        return float(np.mean(np.abs(np.diff(x, n=2))))

    assert jitter(ep["body_roll"]) < 0.25 * jitter(arr["body_roll"][:, 0])
    assert jitter(ep["arm_joint_pos"][:, 0]) < 0.35 * jitter(arr["arm_joint_pos"][:, 0, 0])

    sampler_a = dataset.WindowSampler(loaded["episodes"], window_steps=40, seed=11)
    sampler_b = dataset.WindowSampler(loaded["episodes"], window_steps=40, seed=11)
    w = sampler_a.sample()
    w2 = sampler_b.sample()
    assert w["arm_joint_pos"].shape == (40, 6)
    assert w["body_roll"].shape == (40,)
    assert w["body_pitch"].shape == (40,)
    assert w["body_height"].shape == (40,)
    assert w["base_lin_vel"].shape == (40, 2)
    assert w["base_yaw_rate"].shape == (40,)
    assert w["command"].shape == (40, 10)
    for name in dataset.WINDOW_FIELDS:
        np.testing.assert_array_equal(w[name], w2[name])
    assert w["start"] == w2["start"] and w["episode_index"] == w2["episode_index"]
    # The window is a contiguous slice of transitions, not just the endpoint pose.
    sl = slice(w["start"], w["start"] + 40)
    np.testing.assert_allclose(w["body_height"], ep["body_height"][sl], atol=1e-6)
    np.testing.assert_allclose(w["command"], ep["command"][sl], atol=1e-6)
    assert float(np.ptp(w["command"][:, 7])) > 0.1
    assert float(np.ptp(w["arm_joint_pos"][:, 0])) > 0.05
    batch = sampler_a.sample_batch(5)
    assert batch["arm_joint_pos"].shape == (5, 40, 6)
    assert batch["command"].shape == (5, 40, 10)
    with pytest.raises(ValueError):
        dataset.WindowSampler(loaded["episodes"], window_steps=10_000, seed=1).sample()
