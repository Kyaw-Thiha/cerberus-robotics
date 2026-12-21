"""CPU tests for the observation spec and vision/privileged LeRobot v3 conversion."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from policy.manipulation.datasets import obs_spec, vision_dataset
from policy.manipulation.datasets.tests.synthetic_hdf5 import write_synthetic_hdf5


def test_obs_spec_variants_and_dims():
    spec = obs_spec.load_observation_spec()
    vision = obs_spec.resolve_variant(spec, "vision")
    assert "observation.images.wrist" in vision["features"]
    assert "observation.images.global" in vision["features"]
    assert "observation.environment_state" not in vision["features"]
    priv = obs_spec.resolve_variant(spec, "privileged")
    assert "observation.environment_state" in priv["features"]
    assert priv["features"]["observation.environment_state"]["shape"] == [14]
    assert obs_spec.feature_keys(spec, "vision") == (
        "observation.images.wrist",
        "observation.images.global",
        "observation.state",
    )
    assert obs_spec.feature_keys(spec, "privileged") == (
        "observation.state",
        "observation.environment_state",
    )
    assert spec["action"]["dim"] == 7
    with pytest.raises(obs_spec.ObsSpecError):
        obs_spec.resolve_variant(spec, "bogus")


def test_joint_indices_resolved_by_name_only():
    spec = obs_spec.load_observation_spec()
    # runtime order interleaves joint1 after the thighs (index 8), gripper at 18/19
    assert obs_spec.arm_joint_indices(spec) == [8, 13, 14, 15, 16, 17]
    assert obs_spec.joint_indices(spec, ["joint7", "joint8"]) == [18, 19]
    with pytest.raises(obs_spec.ObsSpecError):
        obs_spec.joint_indices(spec, ["not_a_joint"])


def test_build_state_selects_arm_and_keeps_order():
    spec = obs_spec.load_observation_spec()
    jp = np.arange(20, dtype=np.float32)[None].repeat(2, axis=0)
    gp = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    ep = np.zeros((2, 3), dtype=np.float32)
    eq = np.zeros((2, 4), dtype=np.float32)
    state = obs_spec.build_state(spec, jp, gp, ep, eq)
    assert state.shape == (2, 15)
    assert state[0, :6].tolist() == [8.0, 13.0, 14.0, 15.0, 16.0, 17.0]
    assert state[0, 6:8].tolist() == [1.0, 2.0]


def test_environment_state_in_robot_base_frame():
    spec = obs_spec.load_observation_spec()
    cube_pos = np.asarray([[1.84, -2.50, 0.32]])
    cube_quat = np.asarray([[0.0, 0.0, 0.0, 1.0]])
    plate_pos = np.asarray([[1.82, -2.68, 0.306]])
    plate_quat = np.asarray([[0.0, 0.0, 1.0, 0.0]])
    env_state = obs_spec.build_environment_state(spec, cube_pos, cube_quat, plate_pos, plate_quat)
    assert env_state.shape == (1, 14)
    assert np.allclose(env_state[0, 0:3], [0.34, 0.10, -0.015], atol=1e-5)
    assert np.allclose(env_state[0, 3:7], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
    assert np.allclose(env_state[0, 7:10], [0.32, -0.08, -0.029], atol=1e-5)
    assert np.allclose(env_state[0, 10:14], [0.0, 0.0, 1.0, 0.0], atol=1e-5)


def test_nested_episode_lists():
    lists = vision_dataset.nested_episode_lists([25, 50, 100, 200], 200)
    assert [len(v) for v in lists.values()] == [25, 50, 100, 200]
    assert set(lists["25"]) < set(lists["50"]) < set(lists["100"]) < set(lists["200"])
    assert list(lists["25"]) == list(range(25))
    with pytest.raises(vision_dataset.VisionDatasetError):
        vision_dataset.nested_episode_lists([50, 25], 100)
    with pytest.raises(vision_dataset.VisionDatasetError):
        vision_dataset.nested_episode_lists([25, 101], 100)


def _need_h5_pyarrow_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    for mod in ("h5py", "pyarrow"):
        if __import__("importlib").util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed in this env")


def test_synthetic_hdf5_vision_conversion(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    hdf5 = write_synthetic_hdf5(tmp_path / "demos.hdf5")
    root = tmp_path / "out" / "pick_place_scripted"
    episodes = vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="vision")
    written = vision_dataset.write_vision_dataset(
        episodes, root, repo_id="pick_place_scripted", obs_variant="vision",
        fps=20.0, video_codec="mpeg4", source_hdf5=str(hdf5), subset_counts=[1, 2, 3],
    )
    assert written["episodes"] == 3
    assert written["frames"] == 15
    assert written["video_keys"] == ["observation.images.wrist", "observation.images.global"]
    verify = vision_dataset.verify_root(root, obs_variant="vision")
    assert verify["ok"], verify["failures"]
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert info["features"]["observation.images.wrist"]["dtype"] == "video"
    assert info["features"]["observation.state"]["shape"] == [15]
    assert info["features"]["action"]["shape"] == [7]
    assert info["video_path"] == "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    assert (root / "videos/observation.images.wrist/chunk-000/file-000.mp4").stat().st_size > 0
    assert (root / "videos/observation.images.global/chunk-000/file-000.mp4").stat().st_size > 0
    import pyarrow.parquet as pq

    data = pq.read_table(root / "data/chunk-000/file-000.parquet")
    assert data.num_rows == 15
    first_states = data.column("observation.state").to_pylist()
    assert first_states[0][0] == pytest.approx(0.0, abs=1e-6)
    assert first_states[1][0] == pytest.approx(0.01, abs=1e-6)
    ep = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet")
    assert ep.num_rows == 3
    assert ep.column("videos/observation.images.wrist/from_timestamp").to_pylist() == pytest.approx(
        [0.0, 4 / 20, 9 / 20]
    )
    assert ep.column("videos/observation.images.wrist/to_timestamp").to_pylist() == pytest.approx(
        [4 / 20, 9 / 20, 15 / 20]
    )
    contract = json.loads((root / "meta/cerberus_contract.json").read_text())
    assert contract["env_id"] == "go2_arx5_kitchen_pick_place" or contract["env_id"] == "go2_arx5_kitchen_pick_and_place"
    assert contract["obs_variant"] == "vision"
    poses = json.loads((root / "meta/initial_object_poses.json").read_text())
    assert len(poses["per_episode"]) == 3
    assert poses["per_episode"][0]["cube_pos"] == pytest.approx([0.34, 0.10, -0.015], abs=1e-5)
    lists = json.loads((root / "meta/episode_lists.json").read_text())
    assert lists == {"1": [0], "2": [0, 1], "3": [0, 1, 2]}


def test_synthetic_hdf5_privileged_conversion(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    hdf5 = write_synthetic_hdf5(tmp_path / "demos.hdf5")
    root = tmp_path / "out" / "pick_place_privileged"
    episodes = vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="privileged")
    first = next(episodes)
    assert first["environment_state"].shape == (4, 14)
    episodes = vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="privileged")
    written = vision_dataset.write_vision_dataset(
        episodes, root, repo_id="pick_place_privileged", obs_variant="privileged",
        fps=20.0, video_codec="mpeg4", source_hdf5=str(hdf5),
    )
    assert written["video_keys"] == []
    verify = vision_dataset.verify_root(root, obs_variant="privileged")
    assert verify["ok"], verify["failures"]
    import pyarrow.parquet as pq

    data = pq.read_table(root / "data/chunk-000/file-000.parquet")
    assert "observation.environment_state" in data.column_names
    assert len(data.column("observation.environment_state").to_pylist()[0]) == 14
    info = json.loads((root / "meta/info.json").read_text())
    assert info["video_path"] is None
    assert not (root / "videos").exists()


def test_cli_convert_runs(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    import sys

    hdf5 = write_synthetic_hdf5(tmp_path / "demos.hdf5")
    out = tmp_path / "out"
    cmd = [
        sys.executable, "scripts/convert_pick_place_vision.py",
        "--hdf5", str(hdf5), "--out-dir", str(out), "--repo-id", "pick_place_scripted",
        "--obs-variant", "vision", "--video-codec", "mpeg4", "--subset-counts", "1,2,3",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    report = json.loads((out / "conversion_report_pick_place_scripted_vision.json").read_text())
    assert report["status"] == "done"
    assert report["verify"]["ok"] is True
    assert (out / "pick_place_scripted/meta/episode_lists.json").is_file()


def test_converter_rejects_wrong_camera_dtype(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    import h5py

    hdf5 = write_synthetic_hdf5(tmp_path / "demos.hdf5")
    with h5py.File(hdf5, "a") as f:
        del f["data/demo_0/camera_obs/wrist_cam_rgb"]
        f["data/demo_0/camera_obs"].create_dataset("wrist_cam_rgb", data=np.zeros((4, 224, 224, 3), np.float32))
    with pytest.raises(vision_dataset.VisionDatasetError, match="dtype"):
        next(vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="vision"))


def test_dataset_check_hdf5_and_lerobot_outputs(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    from scripts import dataset_check

    hdf5 = write_synthetic_hdf5(tmp_path / "demos.hdf5")
    root = tmp_path / "out" / "pick_place_scripted"
    episodes = vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="vision")
    vision_dataset.write_vision_dataset(
        episodes, root, repo_id="pick_place_scripted", obs_variant="vision",
        fps=20.0, video_codec="mpeg4", source_hdf5=str(hdf5),
    )
    sheet = tmp_path / "sheet_hdf5.png"
    var_json = tmp_path / "var_hdf5.json"
    rc = dataset_check.main([
        "--hdf5", str(hdf5), "--obs-variant", "vision",
        "--contact-sheet", str(sheet), "--variation-json", str(var_json),
    ])
    assert rc == 0 and sheet.is_file() and sheet.stat().st_size > 0
    doc = json.loads(var_json.read_text())
    assert doc["n_demos"] == 3
    assert doc["checks"]["cameras_passed"] is True
    assert set(doc["variation"]) == {"cube_pose", "plate_pose", "robot_start_pose"}
    assert doc["variation"]["cube_pose"]["n"] == 3
    assert doc["variation"]["robot_start_pose"]["n"] == 3
    sheet_lr = tmp_path / "sheet_lr.png"
    var_lr = tmp_path / "var_lr.json"
    rc = dataset_check.main([
        "--lerobot", str(root), "--contact-sheet", str(sheet_lr), "--variation-json", str(var_lr),
    ])
    assert rc == 0 and sheet_lr.is_file() and sheet_lr.stat().st_size > 0
    doc_lr = json.loads(var_lr.read_text())
    assert doc_lr["n_demos"] == 3
    assert doc_lr["checks"]["cameras_passed"] is True
    assert doc_lr["variation"]["cube_pose"]["n"] == 3
