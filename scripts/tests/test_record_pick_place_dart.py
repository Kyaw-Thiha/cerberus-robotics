"""CPU tests for scripts/record_pick_place_dart.py (fake env, metadata, dry-run, check summary)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import collect_scripted_demos as csd
import numpy as np
import pytest
import record_pick_place_dart as rpd
import yaml

from policy.manipulation.datasets.schema import load_manifest, validate_manifest
from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "record_pick_place_dart.py"
CONFIG = ROOT / "configs" / "pick_place_demos.yaml"


# ---------------------------------------------------------------------------------------------------------
# Pure noise / layout helpers
# ---------------------------------------------------------------------------------------------------------
def test_add_action_noise_only_pose_dims_deterministic_and_gripper_clean():
    clean = np.zeros((2, 7), dtype=np.float32)
    clean[0, 6] = -1.0
    clean[1, 6] = 1.0
    noisy_a = rpd.add_action_noise(clean, 0.1, np.random.default_rng(7))
    noisy_b = rpd.add_action_noise(clean, 0.1, np.random.default_rng(7))
    np.testing.assert_allclose(noisy_a, noisy_b)
    np.testing.assert_array_equal(noisy_a[:, 6], clean[:, 6])
    assert np.any(noisy_a[:, :6] != clean[:, :6])
    assert noisy_a.dtype == np.float32
    np.testing.assert_array_equal(rpd.add_action_noise(clean, 0.0, np.random.default_rng(1)), clean)
    with pytest.raises(ValueError, match="noise_std"):
        rpd.add_action_noise(clean, -0.1, np.random.default_rng(1))
    with pytest.raises(ValueError, match="last dim"):
        rpd.add_action_noise(np.zeros((2, 6)), 0.1, np.random.default_rng(1))


def test_jittered_layout_ranges_expand_default_cube_and_plate_ranges():
    assert rpd.jittered_layout_ranges(0.0, 0.0) == rpd.DEFAULT_LAYOUT_RANGES
    ranges = rpd.jittered_layout_ranges(0.05, 0.02)
    assert ranges["PICK_X_RANGE"] == pytest.approx((0.32 - 0.05, 0.36 + 0.05))
    assert ranges["PICK_Y_RANGE"] == pytest.approx((0.06 - 0.05, 0.12 + 0.05))
    assert ranges["PLATE_X_RANGE"] == pytest.approx((0.32 - 0.02, 0.36 + 0.02))
    assert ranges["PLATE_Y_RANGE"] == pytest.approx((-0.12 - 0.02, -0.08 + 0.02))
    for bad in (-0.01, float("nan")):
        with pytest.raises(ValueError):
            rpd.jittered_layout_ranges(bad, 0.0)
        with pytest.raises(ValueError):
            rpd.jittered_layout_ranges(0.0, bad)


# ---------------------------------------------------------------------------------------------------------
# Fake env: clean label stored, noisy action executed, observations track noisy trajectory
# ---------------------------------------------------------------------------------------------------------
class _FakeActionManager:
    def __init__(self) -> None:
        self._action = np.zeros((1, 7), dtype=np.float32)

    @property
    def action(self):
        return self._action


class _FakeRecorderManager:
    def __init__(self, env) -> None:
        self.env = env
        self.recorded_actions: list[np.ndarray] = []
        self.recorded_obs: list[np.ndarray] = []

    def record_pre_step(self) -> None:
        self.recorded_actions.append(np.array(self.env.action_manager.action, copy=True))
        self.recorded_obs.append(np.array(self.env.obs_buf["policy"]["obs"], copy=True))


class _FakeEnv:
    def __init__(self) -> None:
        self.action_manager = _FakeActionManager()
        self.recorder_manager = _FakeRecorderManager(self)
        self.obs_buf = {"policy": {"obs": np.zeros((1, 1), dtype=np.float32)}}
        self.executed_actions: list[np.ndarray] = []
        self.state = np.zeros((1, 1), dtype=np.float32)

    def step(self, action):
        self.action_manager._action[...] = action  # Lab process_action first
        self.recorder_manager.record_pre_step()  # then pre-step recorder sees action_manager.action
        self.executed_actions.append(np.array(action, copy=True))
        self.state = self.state + 0.01 * np.asarray(action, dtype=np.float32)[..., :1]
        self.obs_buf["policy"]["obs"] = self.state.copy()
        return self.obs_buf, 0.0, False, False, {}


def test_fake_env_proxy_executes_noisy_but_records_clean_label_and_noisy_obs():
    env = _FakeEnv()
    proxy = rpd.DartEnvProxy(env, noise_std=0.05, rng=np.random.default_rng(11))
    assert proxy.unwrapped is proxy
    clean = np.array(
        [
            [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0]],
            [[2.0, 2.0, 2.0, 2.0, 2.0, 2.0, -1.0]],
            [[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 1.0]],
        ],
        dtype=np.float32,
    )
    for action in clean:
        proxy.step(action)

    recorded = np.stack(env.recorder_manager.recorded_actions)
    np.testing.assert_array_equal(recorded, clean)  # stored label is clean expert action
    executed = np.stack(env.executed_actions)
    rng = np.random.default_rng(11)
    expected = np.stack([rpd.add_action_noise(a, 0.05, rng) for a in clean])
    np.testing.assert_allclose(executed, expected)
    assert not np.allclose(executed, clean)  # executed action is noisy
    np.testing.assert_array_equal(executed[..., 6], clean[..., 6])
    # action_manager.action is restored to the executed (noisy) action after the recorder call
    np.testing.assert_array_equal(env.action_manager._action, executed[-1])

    # Recorded obs at step t is the noisy-trajectory state after t executed actions, not clean trajectory.
    clean_state = np.zeros(3, dtype=np.float64)
    noisy_state = np.zeros(3, dtype=np.float64)
    for t in range(3):
        if t > 0:
            clean_state += 0.01 * clean[t - 1, 0, 0]
            noisy_state += 0.01 * executed[t - 1, 0, 0]
        if t == 0:
            assert env.recorder_manager.recorded_obs[t][0, 0] == pytest.approx(0.0)
        else:
            assert env.recorder_manager.recorded_obs[t][0, 0] == pytest.approx(noisy_state[0])
            assert env.recorder_manager.recorded_obs[t][0, 0] != pytest.approx(clean_state[0])


# ---------------------------------------------------------------------------------------------------------
# Metadata writing
# ---------------------------------------------------------------------------------------------------------
def _manifest_doc(n=2):
    return {
        "data_source": "scripted",
        "skill": "pick_place",
        "task": "Cerberus-Go2Arx5-Stack-Cube-IK-Rel-v0",
        "n_episodes": n,
        "camera_keys": ["wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb"],
        "image_shape": [224, 224, 3],
        "fps": 20,
        "action_dim": 7,
        "obs_dim": 70,
        "success_only": True,
        "predicate_version": "pick_place_strict_v1",
        "created_with": "test",
    }


def test_stamp_dart_metadata_writes_episode_root_attrs_and_manifest(tmp_path):
    open_h5 = make_open_h5()
    dataset = tmp_path / "pick_place_dart.hdf5"
    dataset.write_bytes(b"")
    root = open_h5(dataset, "a")
    data = root.create_group("data")
    for key in ("demo_0", "demo_1"):
        ep = data.create_group(key)
        ep.attrs["data_source"] = "scripted"
        ep.create_dataset("actions", data=np.zeros((3, 7), dtype=np.float32))
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump(_manifest_doc(2), sort_keys=True), encoding="utf-8")
    meta = rpd.dart_metadata(
        noise_std=0.02,
        layout_jitter_cube_m=0.04,
        layout_jitter_plate_m=0.02,
        seed=7,
        n_demos=200,
    )
    stamped = rpd.stamp_dart_metadata(dataset, manifest, meta, open_h5=open_h5)
    assert stamped == {"episodes_stamped": 2, "root_stamped": True, "manifest_updated": True}
    stored = open_h5.store[str(dataset)]
    assert stored.attrs["data_source"] == "scripted"
    assert stored.attrs["noise_std"] == pytest.approx(0.02)
    assert stored.attrs["layout_jitter_cube_m"] == pytest.approx(0.04)
    assert stored.attrs["layout_jitter_plate_m"] == pytest.approx(0.02)
    assert json.loads(stored.attrs["dart_metadata"])["variant"] == "dart_noise"
    for key in ("demo_0", "demo_1"):
        ep = stored["data"][key]
        assert ep.attrs["noise_std"] == pytest.approx(0.02)
        assert ep.attrs["layout_jitter_cube_m"] == pytest.approx(0.04)
        assert ep.attrs["layout_jitter_plate_m"] == pytest.approx(0.02)
        assert ep.attrs["data_source"] == "scripted"
    doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    validate_manifest(doc)
    assert doc["noise_std"] == pytest.approx(0.02)
    assert doc["layout_jitter_cube_m"] == pytest.approx(0.04)
    assert doc["layout_jitter_plate_m"] == pytest.approx(0.02)
    assert doc["data_source_metadata"] == meta
    assert load_manifest(manifest).data_source == "scripted"


# ---------------------------------------------------------------------------------------------------------
# Dry-run argument construction (record + check) and check summary
# ---------------------------------------------------------------------------------------------------------
def test_dry_run_record_flags_and_spec(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--mode",
            "record",
            "--dry-run",
            "--n_demos",
            "5",
            "--noise_std",
            "0.02",
            "--layout_jitter_cube_m",
            "0.04",
            "--layout_jitter_plate_m",
            "0.03",
            "--seed",
            "7",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["schema"] == "cerberus.pick_place_dart.record_plan/1"
    assert plan["status"] == "DRY_RUN" and plan["mode"] == "record"
    assert plan["n_demos"] == 5
    assert plan["noise_std"] == pytest.approx(0.02)
    assert plan["layout_jitter_cube_m"] == pytest.approx(0.04)
    assert plan["layout_jitter_plate_m"] == pytest.approx(0.03)
    assert plan["seed"] == 7
    assert plan["hdf5_path"] == str(tmp_path / "pick_place_dart.hdf5")
    assert plan["layout_ranges"]["PICK_X_RANGE"] == pytest.approx([0.28, 0.40])
    assert plan["layout_ranges"]["PLATE_Y_RANGE"] == pytest.approx([-0.15, -0.05])
    collection = plan["collection_plan"]
    spec = collection["spec"]
    assert spec["dart_noise_std"] == pytest.approx(0.02)
    assert spec["layout_jitter_cube_m"] == pytest.approx(0.04)
    assert spec["layout_jitter_plate_m"] == pytest.approx(0.03)
    assert spec["seed"] == 7
    assert spec["enable_cameras"] is True and spec["camera_resolution"] == 224
    q4_cmd = collection["q4_command"]
    assert str(SCRIPT) in q4_cmd
    assert q4_cmd[q4_cmd.index("--attempts") + 1] == "10"
    launch = collection["launch_command"]
    assert "kit_retry.py" in launch[1]
    assert "--" in launch and launch[launch.index("--") + 1 :] == q4_cmd


def test_dry_run_check_flags_and_spec(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--mode",
            "check",
            "--dry-run",
            "--n_episodes",
            "50",
            "--noise_std",
            "0.015",
            "--layout_jitter_cube_m",
            "0.03",
            "--layout_jitter_plate_m",
            "0.02",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["schema"] == "cerberus.pick_place_dart.check_plan/1"
    assert plan["mode"] == "check"
    assert plan["n_episodes"] == 50
    assert plan["noise_std"] == pytest.approx(0.015)
    assert plan["check_dir"].endswith("checks/noise_0.015_seed_1")
    spec = plan["spec"]
    assert spec["dart_noise_std"] == pytest.approx(0.015)
    assert spec["layout_jitter_cube_m"] == pytest.approx(0.03)
    assert spec["layout_jitter_plate_m"] == pytest.approx(0.02)
    q4_cmd = plan["q4_command"]
    assert q4_cmd[q4_cmd.index("--attempts") + 1] == "50"
    assert str(SCRIPT) in q4_cmd

    bad = subprocess.run(
        [sys.executable, str(SCRIPT), "--dry-run", "--noise_std", "-0.1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "noise_std must be finite and >= 0" in bad.stderr


def test_summarize_check_strict_counts_wilson_and_threshold(monkeypatch):
    cfg = csd.load_demos_config(CONFIG)
    report = {
        "progress": {
            "attempts": [
                {"index": 0, "status": "success"},
                {"index": 1, "status": "max_episode_steps"},
                {"index": 2, "status": "success"},
                {"index": 3, "status": "script_failed"},
            ]
        }
    }

    def _eval(report, trace, cfg):
        return {
            "success_attempts": [0, 2],
            "accepted_positions": [0],
            "rejected": [{"export_position": 1, "reason": "strict false"}],
            "scores": [],
        }

    monkeypatch.setattr(csd, "evaluate_shard_report", _eval)
    out = rpd.summarize_check(
        report,
        [],
        cfg,
        n_episodes=4,
        noise_std=0.01,
        layout_jitter_cube_m=0.03,
        layout_jitter_plate_m=0.02,
        seed=7,
    )
    assert out["attempts_run"] == 4 and out["complete"] is True
    assert out["recorder_successes"] == 2
    assert out["strict_successes"] == 1
    assert out["strict_success_rate"] == pytest.approx(0.25)
    assert out["meets_threshold"] is False
    assert out["threshold"] == pytest.approx(0.9)
    lo, hi = out["wilson95_strict"]
    assert 0.0 <= lo < out["strict_success_rate"] < hi <= 1.0

    monkeypatch.setattr(
        csd,
        "evaluate_shard_report",
        lambda report, trace, cfg: {
            "success_attempts": list(range(46)),
            "accepted_positions": list(range(46)),
            "rejected": [],
            "scores": [],
        },
    )
    ok_report = {"progress": {"attempts": [{"index": i, "status": "success"} for i in range(50)]}}
    ok = rpd.summarize_check(
        ok_report,
        [],
        cfg,
        n_episodes=50,
        noise_std=0.02,
        layout_jitter_cube_m=0.04,
        layout_jitter_plate_m=0.02,
        seed=7,
    )
    assert ok["attempts_run"] == 50 and ok["strict_successes"] == 46
    assert ok["strict_success_rate"] == pytest.approx(0.92)
    assert ok["meets_threshold"] is True
