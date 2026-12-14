"""CPU tests for the pure camera-proof helpers (numpy fakes, no isaaclab/imageio)."""

import numpy as np
import pytest

from common.cerberus_description.sensors import camera_proof as cp

RES = 224


def test_first_env_frame_strips_the_tiled_axis_only():
    tiled = np.zeros((2, 4, 5, 3), dtype=np.uint8)
    assert cp.first_env_frame(tiled).shape == (4, 5, 3)
    plain = np.zeros((4, 5, 3), dtype=np.uint8)
    assert cp.first_env_frame(plain).shape == (4, 5, 3)
    assert cp.first_env_frame(np.zeros((4, 5), dtype=np.uint8)).shape == (4, 5)
    with pytest.raises(ValueError):
        cp.first_env_frame(np.zeros((4,), dtype=np.uint8))


def test_rgb_to_uint8_handles_float_rgba_tiled_and_uint8():
    f = np.random.default_rng(0).random((1, RES, RES, 4), dtype=np.float32)
    out = cp.rgb_to_uint8(f)
    assert out.shape == (RES, RES, 3) and out.dtype == np.uint8
    assert 0 <= int(out.min()) and int(out.max()) <= 255
    assert np.all(out[..., 0] == np.clip(f[0, ..., 0] * 255.0, 0, 255).astype(np.uint8))
    # a uint8 frame passes through untouched (alpha dropped)
    u8 = np.full((RES, RES, 4), 7, dtype=np.uint8)
    assert cp.rgb_to_uint8(u8).shape == (RES, RES, 3)
    assert np.all(cp.rgb_to_uint8(u8) == 7)


def test_rgb_to_uint8_accepts_grayscale_and_0_255_float():
    gray = np.linspace(0, 1, RES * RES, dtype=np.float32).reshape(RES, RES)
    assert cp.rgb_to_uint8(gray).shape == (RES, RES, 3)
    f = np.full((4, 4, 3), 200.0)
    assert int(cp.rgb_to_uint8(f).max()) == 200


def test_depth_to_uint8_keeps_background_zero_and_reports_bounds():
    depth = np.zeros((RES, RES), dtype=np.float32)
    depth[50:100, 50:100] = np.linspace(0.2, 0.8, 50 * 50, dtype=np.float32).reshape(50, 50)
    img, stats = cp.depth_to_uint8(depth)
    assert img.shape == (RES, RES) and img.dtype == np.uint8
    assert int(img[0, 0]) == 0  # invalid/background stays 0
    assert stats["valid_fraction"] == pytest.approx(2500 / (RES * RES), abs=1e-6)
    assert stats["min_m"] == pytest.approx(0.2) and stats["max_m"] == pytest.approx(0.8)
    assert "near_m" in stats and "far_m" in stats
    assert int(img[depth > 0].max()) > 200


def test_depth_to_uint8_all_invalid_is_a_zero_image():
    img, stats = cp.depth_to_uint8(np.zeros((8, 8), dtype=np.float32))
    assert int(img.max()) == 0 and stats["valid_fraction"] == 0.0 and stats["min_m"] is None


def test_frame_stats_flags_black_frames():
    black = np.zeros((16, 16, 3), dtype=np.uint8)
    stats = cp.frame_stats(black)
    assert stats["blank"] is True and stats["mean"] == 0.0 and stats["std"] == 0.0
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
    stats = cp.frame_stats(noise)
    assert stats["blank"] is False and stats["std"] > 1.0
    assert 0.0 < stats["nonblack_fraction"] <= 1.0


def test_side_by_side_resizes_global_to_wrist_height_with_a_gap():
    wrist = np.zeros((RES, RES, 3), dtype=np.uint8)
    glob = np.full((720, 1280, 3), 9, dtype=np.uint8)
    out = cp.side_by_side(wrist, glob, gap=4)
    assert out.shape[0] == RES and out.shape[2] == 3
    assert out.shape[1] > RES
    assert np.all(out[:, RES : RES + 4] == 255)  # separator
    assert cp.side_by_side(wrist, None).shape == wrist.shape


def test_mp4_schedule_caps_frames_and_fps():
    indices, fps = cp.mp4_schedule(600, 0.05)
    assert len(indices) <= cp.MAX_MP4_FRAMES
    assert indices[:3] == [0, 2, 4] and 1 <= fps <= cp.MAX_MP4_FPS
    assert fps == 10  # 0.05 s per step, stride 2
    indices, fps = cp.mp4_schedule(100, 0.05)
    assert len(indices) == 100 and fps == 15  # 20 fps requested is capped to 15
    assert cp.mp4_schedule(0, 0.05) == ([], 1)
    indices, _ = cp.mp4_schedule(1000, 0.05)
    assert len(indices) <= cp.MAX_MP4_FRAMES


def test_boundary_labels_cover_start_approach_grasp_lift():
    assert cp.boundary_label(1, None, "above_pick") == "start"
    assert cp.boundary_label(2, "above_pick", "above_pick") is None
    assert cp.boundary_label(40, "above_pick", "descend_pick") == "approach"
    assert cp.boundary_label(41, "descend_pick", "descend_pick") is None
    assert cp.boundary_label(60, "close", "lift") == "grasp"
    # lift only once half the hover height is reached
    assert cp.boundary_label(70, "lift", "lift", eef_z=0.35, grasp_z=0.30, hover_height=0.10) is None
    assert cp.boundary_label(75, "lift", "lift", eef_z=0.355, grasp_z=0.30, hover_height=0.10) == "lift"


def test_boundary_labels_do_not_fire_for_done_or_failed():
    assert cp.boundary_label(1, None, "done") is None
    assert cp.boundary_label(1, None, "failed") is None


def test_proof_document_has_null_cube_estimate_and_names():
    doc = cp.proof_document(["wrist_cam", "global_cam"], 224, {"0": {"captures": {}}}, camera_mode="fixed")
    assert doc["camera_names"] == ["wrist_cam", "global_cam"]
    assert doc["resolution"] == [224, 224]
    assert doc["cube_visible_wrist_px"] is None
    assert "no segmentation-free" in doc["cube_visible_note"]
    assert cp.proof_document(["wrist_cam"], 128, {})["cube_visible_wrist_px"] is None


def test_checked_labels_rejects_unknown_labels():
    assert cp.checked_labels(["start", "grasp"]) == ["start", "grasp"]
    with pytest.raises(ValueError):
        cp.checked_labels(["midway"])


def test_capture_schedule_covers_the_whole_episode():
    assert cp.capture_schedule(600, 300, 0.05) == (2, 10)   # 600 steps -> every 2nd at 10 fps
    assert cp.capture_schedule(600, 300, 0.02) == (2, 15)   # 25 fps would be capped
    assert cp.capture_schedule(1200, 300, 0.05) == (4, 5)
    assert cp.capture_schedule(100, 300, 0.05) == (1, 15)
    assert cp.capture_schedule(0, 300, 0.05) == (1, 15)     # never a zero stride
    assert cp.capture_schedule(600, 0, 0.05) == (600, 1)    # clamped ring
