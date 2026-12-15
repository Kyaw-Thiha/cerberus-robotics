"""Tests for the success-path camera recorder (synthetic frames, fake HDF5 backend, no h5py)."""

from __future__ import annotations

import numpy as np
import pytest

from policy.manipulation.demo_collection.sources import camera_recorder as cr
from policy.manipulation.demo_collection.sources.base import write_episode_hdf5
from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)


def make_frame(resolution=224, rng=None, depth_fill=0.5):
    rng = rng or np.random.default_rng(0)
    shape3 = (resolution, resolution, 3)
    shape1 = (resolution, resolution, 1)
    return {
        "wrist_cam_rgb": rng.integers(0, 255, size=shape3, dtype=np.uint8),
        "wrist_cam_depth": np.full(shape1, depth_fill, dtype=np.float32),
        "global_cam_rgb": rng.integers(0, 255, size=shape3, dtype=np.uint8),
        "global_cam_depth": np.full(shape1, depth_fill + 0.1, dtype=np.float32),
    }


def test_specs_default_224_rgbd_wrist_and_global():
    specs = cr.load_camera_specs()
    assert set(specs) == {"wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb", "global_cam_depth"}
    assert specs["wrist_cam_rgb"].shape == (224, 224, 3)
    assert specs["wrist_cam_rgb"].dtype == "uint8"
    assert specs["wrist_cam_depth"].shape == (224, 224, 1)
    assert specs["wrist_cam_depth"].dtype == "float32"
    assert specs["global_cam_rgb"].shape == (224, 224, 3)
    assert specs["global_cam_depth"].shape == (224, 224, 1)


def test_resolution_is_configurable():
    specs = cr.load_camera_specs(resolution=64)
    assert specs["wrist_cam_rgb"].shape == (64, 64, 3)
    assert specs["global_cam_depth"].shape == (64, 64, 1)
    with pytest.raises(ValueError, match="resolution"):
        cr.load_camera_specs(resolution=0)


def test_successful_episode_buffers_and_stacks_frames():
    rec = cr.SuccessPathCameraRecorder(resolution=8)
    rec.begin_episode()
    assert rec.active and rec.buffered_frames == 0
    frames = [make_frame(8, np.random.default_rng(i), depth_fill=i + 0.1) for i in range(3)]
    for frame in frames:
        rec.add_frame(frame)
    assert rec.buffered_frames == 3
    rec.mark_success(True)
    result = rec.finalize()
    assert result is not None
    assert result["wrist_cam_rgb"].shape == (3, 8, 8, 3)
    assert result["wrist_cam_depth"].shape == (3, 8, 8, 1)
    assert result["global_cam_rgb"].shape == (3, 8, 8, 3)
    assert result["global_cam_depth"].shape == (3, 8, 8, 1)
    assert np.array_equal(result["wrist_cam_rgb"][1], frames[1]["wrist_cam_rgb"])
    assert rec.buffered_frames == 0 and not rec.active


def test_unsuccessful_episode_is_discarded_by_success_gate():
    rec = cr.SuccessPathCameraRecorder(resolution=8)
    rec.begin_episode()
    rec.add_frame(make_frame(8))
    rec.mark_success(False)
    assert rec.finalize() is None
    assert rec.buffered_frames == 0
    # next episode is clean
    rec.begin_episode()
    rec.add_frame(make_frame(8))
    rec.mark_success(True)
    assert rec.finalize()["wrist_cam_rgb"].shape[0] == 1


def test_success_gate_defaults_unsuccessful_until_marked():
    rec = cr.SuccessPathCameraRecorder(resolution=8)
    rec.begin_episode()
    rec.add_frame(make_frame(8))
    assert rec.finalize() is None


def test_shape_dtype_key_and_finite_validation():
    rec = cr.SuccessPathCameraRecorder(resolution=8)
    rec.begin_episode()

    bad_shape = make_frame(8)
    bad_shape["wrist_cam_rgb"] = np.zeros((8, 9, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        rec.add_frame(bad_shape)

    bad_dtype = make_frame(8)
    bad_dtype["wrist_cam_depth"] = np.zeros((8, 8, 1), dtype=np.float32)
    bad_dtype["wrist_cam_rgb"] = bad_dtype["wrist_cam_rgb"].astype(np.float32)
    with pytest.raises(ValueError, match="dtype"):
        rec.add_frame(bad_dtype)

    missing = make_frame(8)
    del missing["global_cam_rgb"]
    with pytest.raises(ValueError, match="missing"):
        rec.add_frame(missing)

    extra = make_frame(8)
    extra["extra_cam"] = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="extra"):
        rec.add_frame(extra)

    nonfinite = make_frame(8)
    nonfinite["wrist_cam_depth"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        rec.add_frame(nonfinite)

    assert rec.buffered_frames == 0


def test_begin_finalize_state_errors():
    rec = cr.SuccessPathCameraRecorder(resolution=8)
    with pytest.raises(RuntimeError, match="no active episode"):
        rec.add_frame(make_frame(8))
    with pytest.raises(RuntimeError, match="no active episode"):
        rec.mark_success(True)
    with pytest.raises(RuntimeError, match="no active episode"):
        rec.finalize()
    rec.begin_episode()
    rec.finalize()
    with pytest.raises(RuntimeError, match="no active episode"):
        rec.finalize()


def test_buffer_limit_is_enforced():
    rec = cr.SuccessPathCameraRecorder(resolution=8, max_buffer_frames=2)
    rec.begin_episode()
    rec.add_frame(make_frame(8))
    rec.add_frame(make_frame(8))
    with pytest.raises(ValueError, match="buffer overflow"):
        rec.add_frame(make_frame(8))
    rec.discard()
    assert rec.buffered_frames == 0


def test_finalize_with_no_frames_returns_none():
    rec = cr.SuccessPathCameraRecorder(resolution=8)
    rec.begin_episode()
    rec.mark_success(True)
    assert rec.finalize() is None


def test_write_camera_frames_to_hdf5_creates_camera_obs_under_episode(tmp_path):
    open_h5 = make_open_h5()
    path = tmp_path / "demo.hdf5"
    write_episode_hdf5(
        path,
        {"joint_pos": np.zeros((2, 3))},
        np.zeros((2, 7)),
        data_source="scripted",
        success=True,
        predicate_version="pick_place_strict_v1",
        camera_keys=[],
        open_h5=open_h5,
    )
    frames = {
        "wrist_cam_rgb": np.zeros((2, 8, 8, 3), dtype=np.uint8),
        "wrist_cam_depth": np.ones((2, 8, 8, 1), dtype=np.float32),
        "global_cam_rgb": np.zeros((2, 8, 8, 3), dtype=np.uint8),
        "global_cam_depth": np.ones((2, 8, 8, 1), dtype=np.float32),
    }
    summary = cr.write_camera_frames_to_hdf5(
        path, "demo_0", frames, open_h5=open_h5, resolution=8
    )
    episode = open_h5.store[str(path)]["data"]["demo_0"]
    assert episode["obs"]["joint_pos"].shape == (2, 3)
    assert episode["actions"].shape == (2, 7)
    assert episode["camera_obs"]["wrist_cam_rgb"].shape == (2, 8, 8, 3)
    assert episode["camera_obs"]["global_cam_depth"].shape == (2, 8, 8, 1)
    assert episode.attrs["camera_keys"] == list(frames.keys())
    assert summary["camera_shapes"]["wrist_cam_rgb"] == [2, 8, 8, 3]


def test_write_camera_frames_validates_keys_shapes_dtypes_lengths(tmp_path):
    open_h5 = make_open_h5()
    path = tmp_path / "demo.hdf5"
    good = np.zeros((2, 8, 8, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="non-empty"):
        cr.write_camera_frames_to_hdf5(path, "demo_0", {}, open_h5=open_h5, resolution=8)
    with pytest.raises(ValueError, match="unknown camera"):
        cr.write_camera_frames_to_hdf5(
            path, "demo_0", {"bogus": good}, open_h5=open_h5, resolution=8
        )
    with pytest.raises(ValueError, match="tail shape"):
        cr.write_camera_frames_to_hdf5(
            path, "demo_0", {"wrist_cam_rgb": np.zeros((2, 9, 9, 3), dtype=np.uint8)},
            open_h5=open_h5, resolution=8,
        )
    with pytest.raises(ValueError, match="dtype"):
        cr.write_camera_frames_to_hdf5(
            path, "demo_0", {"wrist_cam_rgb": good.astype(np.float32)},
            open_h5=open_h5, resolution=8,
        )
    with pytest.raises(ValueError, match="lengths differ"):
        cr.write_camera_frames_to_hdf5(
            path,
            "demo_0",
            {
                "wrist_cam_rgb": good,
                "wrist_cam_depth": np.zeros((3, 8, 8, 1), dtype=np.float32),
            },
            open_h5=open_h5,
            resolution=8,
        )
