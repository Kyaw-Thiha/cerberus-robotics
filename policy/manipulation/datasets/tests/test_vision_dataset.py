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
    stats = json.loads((root / "meta/stats.json").read_text())
    assert vision_dataset.validate_stats_shapes(stats, info["features"]) == []
    assert np.asarray(stats["observation.state/std"]).shape == (15,)
    assert np.asarray(stats["action/std"]).shape == (7,)
    assert np.asarray(stats["observation.images.wrist/std"]).shape == (3, 1, 1)
    assert np.asarray(stats["observation.images.global/mean"]).shape == (3, 1, 1)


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


def _ffmpeg_for_tests():
    from scripts import dataset_check

    try:
        return dataset_check._ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ffmpeg unavailable (host and imageio_ffmpeg): {exc}")


def test_contact_sheet_from_synthetic_mp4_is_not_black(tmp_path):
    """Regression: ffmpeg 8/9 removed -vsync; selected-frame decode failed silently -> black sheet."""
    _need_h5_pyarrow_ffmpeg()
    from PIL import Image

    from scripts import dataset_check

    ffmpeg = _ffmpeg_for_tests()
    height = width = 48
    colors = [(220, 30, 30), (30, 200, 40), (40, 60, 220), (220, 200, 30), (180, 40, 200)]
    raw = b"".join(np.full((height, width, 3), c, dtype=np.uint8).tobytes() for c in colors)
    mp4 = tmp_path / "tiny.mp4"
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", "5", "-i", "-", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-g", "1", str(mp4),
        ],
        input=raw, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[:500]
    decoded = dataset_check._decode_selected_frames(mp4, width, height, [0, 2, 4])
    assert sorted(decoded) == [0, 2, 4]
    for idx, frame in decoded.items():
        assert frame.shape == (height, width, 3)
        assert float(frame.mean()) > 40.0, (idx, float(frame.mean()))
    sheet_path = tmp_path / "sheet.png"
    dataset_check._contact_sheet(
        [[decoded[0], decoded[2], decoded[4]], [decoded[0], decoded[2], decoded[4]]],
        [["a", "b", "c"], ["d", "e", "f"]],
        sheet_path,
    )
    sheet = np.asarray(Image.open(sheet_path).convert("RGB"))
    # Ignore the 16px label band at the top of each row; tile pixels must not be all black.
    tile_rows = np.concatenate([sheet[16:64], sheet[80:128]], axis=0)
    assert float(tile_rows.mean()) > 40.0
    assert float((tile_rows.max(axis=2) > 20).mean()) > 0.9


def test_vision_pose_variation_audit_with_hdf5_or_privileged_source(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    from PIL import Image

    from scripts import dataset_check

    hdf5 = write_synthetic_hdf5(tmp_path / "demos.hdf5")
    vision_root = tmp_path / "out" / "pick_place_scripted"
    privileged_root = tmp_path / "out" / "pick_place_privileged"
    episodes = vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="vision")
    vision_dataset.write_vision_dataset(
        episodes, vision_root, repo_id="pick_place_scripted", obs_variant="vision",
        fps=20.0, video_codec="mpeg4", source_hdf5=str(hdf5),
    )
    episodes = vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="privileged")
    vision_dataset.write_vision_dataset(
        episodes, privileged_root, repo_id="pick_place_privileged", obs_variant="privileged",
        fps=20.0, source_hdf5=str(hdf5),
    )
    # Simulate the box vision dataset that lacks initial_object_poses.json.
    pose_meta = vision_root / "meta/initial_object_poses.json"
    if pose_meta.is_file():
        pose_meta.unlink()
    sheet = tmp_path / "sheet_lr.png"
    var = tmp_path / "var_lr.json"
    rc = dataset_check.main([
        "--lerobot", str(vision_root), "--hdf5", str(hdf5),
        "--contact-sheet", str(sheet), "--variation-json", str(var),
    ])
    assert rc == 0
    doc = json.loads(var.read_text())
    assert doc["missing_initial_pose"] == 0
    assert doc["variation"]["cube_pose"]["n"] == 3
    assert doc["variation"]["plate_pose"]["n"] == 3
    assert doc["variation"]["robot_start_pose"]["n"] == 3
    assert f"hdf5:{hdf5}" in doc["pose_source"]["cube_plate"]
    assert doc["pose_source"]["explicit_pose_source"] == str(hdf5)
    img = np.asarray(Image.open(sheet).convert("RGB"))
    tiles = np.concatenate([img[(16 + k * 80):(64 + k * 80)] for k in range(3)], axis=0)
    assert float(tiles.mean()) > 20.0  # decoded mp4 frames, not black placeholders

    var_priv = tmp_path / "var_priv.json"
    rc = dataset_check.main([
        "--lerobot", str(vision_root), "--pose-source", str(privileged_root),
        "--contact-sheet", str(tmp_path / "sheet_priv.png"), "--variation-json", str(var_priv),
    ])
    assert rc == 0
    doc_priv = json.loads(var_priv.read_text())
    assert doc_priv["missing_initial_pose"] == 0
    assert doc_priv["variation"]["cube_pose"]["n"] == 3
    assert doc_priv["variation"]["plate_pose"]["n"] == 3
    assert "lerobot" in doc_priv["pose_source"]["cube_plate"]
    assert doc_priv["pose_source"]["explicit_pose_source"] == str(privileged_root)

    # Variation audit from the privileged dataset itself (environment_state fallback if metadata absent).
    priv_meta = privileged_root / "meta/initial_object_poses.json"
    if priv_meta.is_file():
        priv_meta.unlink()
    var_priv_self = tmp_path / "var_priv_self.json"
    rc = dataset_check.main([
        "--lerobot", str(privileged_root),
        "--contact-sheet", str(tmp_path / "sheet_priv_self.png"), "--variation-json", str(var_priv_self),
    ])
    assert rc == 0
    doc_priv_self = json.loads(var_priv_self.read_text())
    assert doc_priv_self["missing_initial_pose"] == 0
    assert doc_priv_self["variation"]["cube_pose"]["n"] == 3
    assert doc_priv_self["variation"]["plate_pose"]["n"] == 3
    assert "environment_state" in doc_priv_self["pose_source"]["cube_plate"]



def test_aggregate_feature_stats_std_matches_feature_dim_not_episodes():
    # Regression: std weight broadcast used means.ndim instead of means.ndim-1, yielding (n_ep, D).
    episodes = [
        np.asarray([[0.0, 10.0], [2.0, 20.0]], dtype=np.float64),
        np.asarray([[4.0, 30.0], [6.0, 40.0], [8.0, 50.0]], dtype=np.float64),
    ]
    per_ep = [vision_dataset.vector_feature_stats(ep) for ep in episodes]
    agg = vision_dataset.aggregate_feature_stats(per_ep)
    all_rows = np.concatenate(episodes, axis=0)
    for name in ("min", "max", "mean", "std"):
        arr = np.asarray(agg[name])
        assert arr.shape == (2,), (name, arr.shape)
        expected = getattr(all_rows, name)(axis=0) if name != "mean" else all_rows.mean(axis=0)
        assert np.allclose(arr, expected, atol=1e-10), name
    assert np.asarray(agg["count"]).shape == (1,)
    # Image stats keep LeRobot shape (C,1,1) through aggregation too.
    img_a = vision_dataset.image_feature_stats(np.full((2, 8, 8, 3), 100, dtype=np.uint8), count=2)
    img_b = vision_dataset.image_feature_stats(
        np.stack([np.full((8, 8, 3), 200, dtype=np.uint8), np.full((8, 8, 3), 0, dtype=np.uint8)]), count=2
    )
    agg_img = vision_dataset.aggregate_feature_stats([img_a, img_b])
    assert np.asarray(agg_img["mean"]).shape == (3, 1, 1)
    assert np.asarray(agg_img["std"]).shape == (3, 1, 1)
    assert np.asarray(agg_img["count"]).shape == (1,)
    assert float(agg_img["count"].reshape(-1)[0]) == 4.0


def test_recompute_stats_cli_rewrites_only_stats_json(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    import hashlib
    import sys

    hdf5 = write_synthetic_hdf5(tmp_path / "demos.hdf5")
    root = tmp_path / "out" / "pick_place_scripted"
    vision_dataset.write_vision_dataset(
        vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="vision"),
        root, repo_id="pick_place_scripted", obs_variant="vision",
        fps=20.0, video_codec="mpeg4", source_hdf5=str(hdf5),
    )
    good_stats = json.loads((root / "meta/stats.json").read_text())
    info = json.loads((root / "meta/info.json").read_text())

    def snapshot():
        out = {}
        for f in sorted(root.rglob("*")):
            if f.is_file() and f != root / "meta/stats.json":
                out[str(f.relative_to(root))] = hashlib.sha256(f.read_bytes()).hexdigest()
        return out

    before = snapshot()
    # Simulate the box's corrupt stats.json (wrong std lengths and image shapes).
    bad = {k: ([0.0] * (len(v) * 3) if k.endswith("/std") else v) for k, v in good_stats.items()}
    (root / "meta/stats.json").write_text(json.dumps(bad))
    proc = subprocess.run(
        [sys.executable, "scripts/convert_pick_place_vision.py", "--recompute-stats", str(root),
         "--image-samples", "16"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads(proc.stdout)
    assert summary["status"] == "done" and summary["stats_shape_ok"] is True
    assert snapshot() == before
    recomputed = json.loads((root / "meta/stats.json").read_text())
    assert vision_dataset.validate_stats_shapes(recomputed, info["features"]) == []
    assert np.asarray(recomputed["observation.state/std"]).shape == (15,)
    assert np.asarray(recomputed["action/std"]).shape == (7,)
    for key in ("observation.state", "action"):
        for stat in ("min", "max", "mean", "std"):
            assert np.allclose(
                np.asarray(recomputed[f"{key}/{stat}"], dtype=np.float64),
                np.asarray(good_stats[f"{key}/{stat}"], dtype=np.float64),
                atol=1e-5,
            ), f"{key}/{stat}"
    for vkey in ("observation.images.wrist", "observation.images.global"):
        assert np.asarray(recomputed[f"{vkey}/mean"]).shape == (3, 1, 1)
        assert np.asarray(recomputed[f"{vkey}/std"]).shape == (3, 1, 1)
        assert np.allclose(
            np.asarray(recomputed[f"{vkey}/mean"], dtype=np.float64),
            np.asarray(good_stats[f"{vkey}/mean"], dtype=np.float64),
            atol=0.05,
        )
        assert float(np.asarray(recomputed[f"{vkey}/std"]).min()) > 0.01
    assert int(np.asarray(recomputed["observation.state/count"]).reshape(-1)[0]) == 15
    assert int(np.asarray(recomputed["observation.images.wrist/count"]).reshape(-1)[0]) == 15



def test_real_hdf5_layout_pose_reading_robot_base_transform_and_legacy(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    import h5py

    spec = obs_spec.load_observation_spec()
    hdf5 = write_synthetic_hdf5(tmp_path / "real.hdf5", counts=(4,))
    with h5py.File(hdf5, "r") as f:
        ep = f["data/demo_0"]
        assert ep["initial_state/rigid_object/dex_cube/root_pose"].shape == (1, 7)
        assert ep["initial_state/rigid_object/go2_arx5_plate/root_pose"].shape == (1, 7)
        assert ep["states/rigid_object/dex_cube/root_pose"].shape == (4, 7)
        assert ep["states/articulation/robot/root_pose"].shape == (4, 7)
        assert ep["initial_state/articulation/robot/root_pose"].shape == (1, 7)
        assert ep["obs/actions"].shape == (4, 7)
    episode = next(vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="privileged"))
    env_state = episode["environment_state"]
    assert env_state.shape == (4, 14)
    # world cube [1.840, -2.50, 0.32] relative to robot base [1.5, -2.6, 0.335]
    assert np.allclose(env_state[0, 0:3], [0.34, 0.10, -0.015], atol=1e-4)
    # per-step state series is used (not the constant initial_state fallback)
    assert np.allclose(env_state[1, 0:3] - env_state[0, 0:3], [0.0, 0.0, 0.001], atol=1e-5)
    assert episode["initial_pose"]["cube_pos"] == pytest.approx([0.34, 0.10, -0.015], abs=1e-4)

    # Move the robot root_pose in HDF5: privileged env_state must transform from that robot base.
    new_base = np.asarray([2.0, -2.0, 0.3, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    with h5py.File(hdf5, "a") as f:
        ep = f["data/demo_0"]
        del ep["states/articulation/robot/root_pose"]
        del ep["initial_state/articulation/robot/root_pose"]
        ep["states/articulation/robot"].create_dataset("root_pose", data=np.tile(new_base, (4, 1)))
        ep["initial_state/articulation/robot"].create_dataset("root_pose", data=new_base[None])
    episode2 = next(vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="privileged"))
    assert np.allclose(episode2["environment_state"][0, 0:3], [-0.16, -0.50, 0.02], atol=1e-4)

    # T+1 states series (one extra post-step sample) is trimmed to the action/obs length T.
    with h5py.File(hdf5, "a") as f:
        ep = f["data/demo_0"]
        old = ep["states/rigid_object/dex_cube/root_pose"][:]
        del ep["states/rigid_object/dex_cube/root_pose"]
        ep["states/rigid_object/dex_cube"].create_dataset("root_pose", data=np.concatenate([old, old[-1:]], axis=0))
    episode3 = next(vision_dataset.iter_hdf5_episodes(hdf5, obs_variant="privileged"))
    assert episode3["environment_state"].shape == (4, 14)

    # Legacy flat root_pos/root_quat layout remains supported.
    legacy = write_synthetic_hdf5(tmp_path / "legacy.hdf5", counts=(3,), layout="legacy")
    episode_legacy = next(vision_dataset.iter_hdf5_episodes(legacy, obs_variant="privileged"))
    assert episode_legacy["environment_state"].shape == (3, 14)
    assert episode_legacy["initial_pose"] is not None
    with h5py.File(legacy, "r") as f:
        assert "initial_state/rigid_object/dex_cube/root_pose" not in f["data/demo_0"]


def test_recompute_stats_short_ffmpeg_filter_with_many_frames(tmp_path):
    _need_h5_pyarrow_ffmpeg()
    import pyarrow as pa
    import pyarrow.parquet as pq

    ffmpeg = _ffmpeg_for_tests()
    root = tmp_path / "mini"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "videos/observation.images.wrist/chunk-000").mkdir(parents=True)
    height = width = 32
    n_frames = 400
    # 400 frames at 32x32; old eq(n,idx)+... expression for 256 samples was too long for ffmpeg.
    frames = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for t in range(n_frames):
        frames[t, ..., 0] = (20 + t // 4) % 256
        frames[t, ..., 1] = 80
        frames[t, ..., 2] = (150 + t // 8) % 256
    mp4 = root / "videos/observation.images.wrist/chunk-000/file-000.mp4"
    proc = subprocess.run(
        [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "20",
         "-i", "-", "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-g", "2", str(mp4)],
        input=frames.tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")[:500]
    info = {
        "total_frames": n_frames,
        "total_episodes": 1,
        "fps": 20.0,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.images.wrist": {
                "dtype": "video", "shape": [height, width, 3], "names": ["height", "width", "channels"],
            }
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    vkey = "observation.images.wrist"
    ep_table = pa.table({
        "episode_index": [0],
        "length": [n_frames],
        "dataset_from_index": [0],
        "dataset_to_index": [n_frames],
        f"videos/{vkey}/chunk_index": [0],
        f"videos/{vkey}/file_index": [0],
    })
    pq.write_table(ep_table, root / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"episode_index": np.zeros(n_frames, dtype=np.int64)}),
                   root / "data/chunk-000/file-000.parquet")
    summary = vision_dataset.recompute_dataset_stats(root, max_image_samples=256)
    assert summary["stats_shape_ok"] is True
    stats = json.loads((root / "meta/stats.json").read_text())
    assert np.asarray(stats[f"{vkey}/mean"]).shape == (3, 1, 1)
    assert np.asarray(stats[f"{vkey}/std"]).shape == (3, 1, 1)
    assert float(np.asarray(stats[f"{vkey}/std"]).min()) > 0.0
    assert int(np.asarray(stats[f"{vkey}/count"]).reshape(-1)[0]) == n_frames
    # Small sample count exercises stride > 1 (select=not(mod(n,K))).
    summary2 = vision_dataset.recompute_dataset_stats(root, max_image_samples=16)
    assert summary2["stats_shape_ok"] is True
    stats2 = json.loads((root / "meta/stats.json").read_text())
    assert np.asarray(stats2[f"{vkey}/mean"]).shape == (3, 1, 1)
    assert np.all(np.isfinite(np.asarray(stats2[f"{vkey}/mean"], dtype=np.float64)))
