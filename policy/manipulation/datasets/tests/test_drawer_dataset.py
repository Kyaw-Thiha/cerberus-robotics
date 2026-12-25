"""CPU tests for the drawer (articulated_open) vision dataset spec and conversion."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.datasets import obs_spec, vision_dataset
from policy.manipulation.datasets.obs_spec import selected_camera_resolution
from policy.manipulation.datasets.tests.synthetic_hdf5 import (
    write_synthetic_drawer_hdf5,
)

ROOT = Path(__file__).resolve().parents[4]


def _need_h5_pyarrow_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    for mod in ("h5py", "pyarrow"):
        if __import__("importlib").util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed in this env")


def test_drawer_obs_spec_vision_only_and_action_semantics():
    spec = obs_spec.load_observation_spec(skill="articulated_open")
    assert spec["skill"] == "articulated_open"
    assert spec["task"] == "drawer"
    assert spec["predicate_version"] == "articulated_open_strict_v1"
    assert spec["predicate"]["open_threshold"] == 0.33
    assert spec["predicate"]["hold_time_s"] == 1.0
    assert spec["predicate"]["secondary_open_threshold"] == 0.75
    assert spec["action"]["dim"] == 7
    assert "absolute arm joint" in spec["action"]["definition"]
    assert spec["action"]["gripper"] == {"open_value": 1.0, "close_value": -1.0, "closed_if_below": 0.0}
    assert set(spec["variants"]) == {"vision"}
    assert obs_spec.feature_keys(spec, "vision") == (
        "observation.images.wrist",
        "observation.state",
    )
    with pytest.raises(obs_spec.ObsSpecError):
        obs_spec.resolve_variant(spec, "privileged")
    features = obs_spec.all_dataset_features(spec, "vision")
    assert features["observation.images.wrist"]["dtype"] == "video"
    assert features["observation.images.wrist"]["shape"] == [selected_camera_resolution()] * 2 + [3]
    assert features["observation.state"]["shape"] == [15]
    assert features["action"]["shape"] == [7]
    assert "observation.environment_state" not in features
    # Same 15-d state selection as pick_place (arm joints by name + gripper + EE pose).
    jp = np.arange(20, dtype=np.float32)[None].repeat(2, axis=0)
    state = obs_spec.build_state(
        spec, jp, np.zeros((2, 2), np.float32), np.zeros((2, 3), np.float32), np.zeros((2, 4), np.float32)
    )
    assert state.shape == (2, 15)
    assert state[0, :6].tolist() == [8.0, 13.0, 14.0, 15.0, 16.0, 17.0]


def test_drawer_nested_episode_lists_25_50_100_200_500():
    lists = vision_dataset.nested_episode_lists([25, 50, 100, 200, 500], 500)
    assert list(lists) == ["25", "50", "100", "200", "500"]
    assert [len(v) for v in lists.values()] == [25, 50, 100, 200, 500]
    assert lists["25"] == list(range(25))
    assert lists["500"] == list(range(500))
    with pytest.raises(vision_dataset.VisionDatasetError):
        vision_dataset.nested_episode_lists([25, 50, 100, 200, 500], 499)


def test_synthetic_drawer_hdf5_conversion_contract_stats_and_lists(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    hdf5 = write_synthetic_drawer_hdf5(tmp_path / "drawer.hdf5", counts=(4, 5, 6))
    root = tmp_path / "out" / "drawer_rl_teacher"
    spec = obs_spec.load_observation_spec(skill="articulated_open")
    episodes = list(vision_dataset.iter_hdf5_episodes(hdf5, spec=spec, obs_variant="vision"))
    assert [e["data_source"] for e in episodes] == ["rl_teacher"] * 3
    written = vision_dataset.write_vision_dataset(
        episodes, root, repo_id="drawer_rl_teacher", obs_variant="vision", spec=spec,
        fps=20.0, video_codec="mpeg4", source_hdf5=str(hdf5), subset_counts=[1, 2, 3],
    )
    assert written["episodes"] == 3
    assert written["frames"] == 15
    assert written["video_keys"] == ["observation.images.wrist"]
    verify = vision_dataset.verify_root(root)
    assert verify["ok"], verify["failures"]
    info = json.loads((root / "meta/info.json").read_text())
    assert info["features"]["action"]["shape"] == [7]
    assert info["features"]["observation.state"]["shape"] == [15]
    contract = json.loads((root / "meta/cerberus_contract.json").read_text())
    assert contract["skill"] == "articulated_open"
    assert contract["env_id"] == "Cerberus-Go2Arx5-ArticulatedOpen-v0"
    assert contract["obs_variant"] == "vision"
    assert contract["predicate_version"] == "articulated_open_strict_v1"
    assert contract["predicate"]["open_threshold"] == 0.33
    assert contract["predicate"]["hold_time_s"] == 1.0
    assert contract["predicate"]["secondary_open_threshold"] == 0.75
    assert contract["action"]["dim"] == 7
    assert "BinaryJointPositionActionCfg" in contract["action"]["definition"]
    assert contract["data_source"] == "rl_teacher"
    assert contract["task"] == "drawer"
    stats = json.loads((root / "meta/stats.json").read_text())
    assert vision_dataset.validate_stats_shapes(stats, info["features"]) == []
    assert np.asarray(stats["observation.state/std"]).shape == (15,)
    assert np.asarray(stats["action/std"]).shape == (7,)
    assert np.asarray(stats["observation.images.wrist/std"]).shape == (3, 1, 1)
    assert "observation.images.global/mean" not in stats
    lists = json.loads((root / "meta/episode_lists.json").read_text())
    assert lists == {"1": [0], "2": [0, 1], "3": [0, 1, 2]}
    # Nothing drawer-specific leaks into pick_place contract resolution.
    assert obs_spec.load_observation_spec()["skill"] == "pick_place"


def test_drawer_conversion_rejects_10d_teacher_actions(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    import h5py

    hdf5 = write_synthetic_drawer_hdf5(tmp_path / "drawer.hdf5", counts=(3,))
    with h5py.File(hdf5, "a") as f:
        ep = f["data/demo_0"]
        old = ep["actions"][:]
        del ep["actions"]
        ep.create_dataset("actions", data=np.concatenate([old, np.zeros((len(old), 3), np.float32)], axis=1))
    spec = obs_spec.load_observation_spec(skill="articulated_open")
    with pytest.raises(vision_dataset.VisionDatasetError, match="expected \\(T, 7\\)"):
        list(vision_dataset.iter_hdf5_episodes(hdf5, spec=spec, obs_variant="vision"))


def test_convert_drawer_vision_cli_and_recompute_stats(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    hdf5 = write_synthetic_drawer_hdf5(tmp_path / "drawer.hdf5", counts=(3, 4, 2))
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "scripts/convert_drawer_vision.py",
         "--hdf5", str(hdf5), "--out-dir", str(out), "--repo-id", "drawer_rl_teacher",
         "--video-codec", "mpeg4", "--subset-counts", "1,2,3"],
        capture_output=True, text=True, check=False, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    root = out / "drawer_rl_teacher"
    report = json.loads((out / "conversion_report_drawer_rl_teacher_vision.json").read_text())
    assert report["status"] == "done"
    assert report["skill"] == "articulated_open"
    assert report["written"]["episodes"] == 3
    assert report["verify"]["ok"] is True
    assert report["episode_lists"] == {"1": 1, "2": 2, "3": 3}
    info = json.loads((root / "meta/info.json").read_text())
    good_stats = json.loads((root / "meta/stats.json").read_text())
    assert vision_dataset.validate_stats_shapes(good_stats, info["features"]) == []
    # Corrupt std lengths like the earlier box bug and recompute only stats.json.
    bad = {k: ([0.0] * (len(v) * 3) if k.endswith("/std") else v) for k, v in good_stats.items()}
    (root / "meta/stats.json").write_text(json.dumps(bad))
    proc2 = subprocess.run(
        [sys.executable, "scripts/convert_drawer_vision.py", "--recompute-stats", str(root),
         "--image-samples", "8"],
        capture_output=True, text=True, check=False, cwd=ROOT,
    )
    assert proc2.returncode == 0, proc2.stderr + proc2.stdout
    recomputed = json.loads((root / "meta/stats.json").read_text())
    assert vision_dataset.validate_stats_shapes(recomputed, info["features"]) == []
    assert np.asarray(recomputed["observation.state/std"]).shape == (15,)
    assert np.asarray(recomputed["action/std"]).shape == (7,)
    for vkey in ("observation.images.wrist",):
        assert np.asarray(recomputed[f"{vkey}/std"]).shape == (3, 1, 1)
        assert float(np.asarray(recomputed[f"{vkey}/std"]).min()) > 0.0
    # Default subset-counts (through 500) requires at least 500 episodes: tiny dataset fails clearly.
    proc3 = subprocess.run(
        [sys.executable, "scripts/convert_drawer_vision.py",
         "--hdf5", str(hdf5), "--out-dir", str(tmp_path / "out_bad"), "--repo-id", "bad",
         "--video-codec", "mpeg4"],
        capture_output=True, text=True, check=False, cwd=ROOT,
    )
    assert proc3.returncode == 1
    assert "subset count 500 exceeds total_episodes 3" in (proc3.stderr + proc3.stdout)


def _need_lerobot():
    for mod in ("torch", "lerobot", "h5py", "pyarrow"):
        if __import__("importlib").util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed in this env")


def test_drawer_dataset_loads_in_lerobot_071(tmp_path):
    _need_lerobot()
    _need_h5_pyarrow_ffmpeg()
    from lerobot.datasets.io_utils import load_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    hdf5 = write_synthetic_drawer_hdf5(tmp_path / "drawer.hdf5", counts=(4, 5))
    root = tmp_path / "out" / "drawer_rl_teacher"
    spec = obs_spec.load_observation_spec(skill="articulated_open")
    vision_dataset.write_vision_dataset(
        vision_dataset.iter_hdf5_episodes(hdf5, spec=spec, obs_variant="vision"),
        root, repo_id="drawer_rl_teacher", obs_variant="vision", spec=spec, fps=20.0,
        video_codec="mpeg4", source_hdf5=str(hdf5), subset_counts=[1, 2],
    )
    ds = LeRobotDataset("local/drawer", root=root)
    assert len(ds) == 9
    item = ds[0]
    assert tuple(item["observation.images.wrist"].shape) == (3, selected_camera_resolution(), selected_camera_resolution())
    assert tuple(item["observation.state"].shape) == (15,)
    assert tuple(item["action"].shape) == (7,)
    stats = load_stats(root)
    assert stats["observation.state"]["std"].shape == (15,)
    assert stats["action"]["std"].shape == (7,)
    assert stats["observation.images.wrist"]["std"].shape == (3, 1, 1)
