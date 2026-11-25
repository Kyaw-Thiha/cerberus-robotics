"""The window picker must refuse the white corridor and choose a furnished stretch that passes MOTION."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pick_clip_window as picker


def furnished_frame(rng: np.random.Generator, width: int = 320, height: int = 240) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    colours = [(200, 150, 80), (70, 140, 70), (80, 90, 210), (210, 90, 90), (190, 190, 120)]
    for i, colour in enumerate(colours):
        x0 = (i * width) // len(colours)
        x1 = ((i + 1) * width) // len(colours)
        frame[:, x0:x1] = colour
    noise = rng.integers(-25, 26, frame.shape, dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def white_frame(rng: np.random.Generator, width: int = 320, height: int = 240) -> np.ndarray:
    base = np.full((height, width, 3), 226, dtype=np.int16)
    noise = rng.integers(-4, 5, base.shape, dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def walking_log(seconds: float = 24.0, fps: float = 5.0, speed: float = 0.9) -> dict:
    n = int(seconds * fps)
    t = np.arange(n) / fps
    pose = np.zeros((n, 7), dtype=np.float32)
    pose[:, 0] = 1.0 + speed * t
    pose[:, 1] = 1.0
    pose[:, 6] = 1.0
    return {"t": t.astype(np.float32), "pose_xyzw": pose}


def write_clip(path: Path, frames: list[np.ndarray], fps: int = 1) -> Path:
    import cv2

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return path


def test_picker_skips_the_white_corridor_and_picks_furnished_frames(tmp_path):
    rng = np.random.default_rng(0)
    frames = [white_frame(rng) if i < 8 else furnished_frame(rng) for i in range(25)]
    clip = write_clip(tmp_path / "probe.mp4", frames)
    log = walking_log()
    decoded, fps = picker.decode_frames(clip)
    report = picker.pick(decoded, fps, 0.0, log, min_duration=8.0, max_duration=12.0)
    assert report["chosen"], report["rejected"]
    assert report["chosen"]["start_s"] >= 8.0
    assert report["chosen"]["last_hue_bins"] >= 3
    assert report["candidates"][0]["net_displacement_m"] >= 6.0


def test_picker_refuses_a_tour_with_no_furnished_window(tmp_path):
    rng = np.random.default_rng(1)
    frames = [white_frame(rng) for _ in range(25)]
    clip = write_clip(tmp_path / "probe.mp4", frames)
    decoded, fps = picker.decode_frames(clip)
    report = picker.pick(decoded, fps, 0.0, walking_log(), min_duration=8.0, max_duration=12.0)
    assert report["chosen"] is None
    assert report["rejected"]


def test_picker_slices_masks_and_poses_to_the_chosen_window(tmp_path):
    import json

    from common.cerberus_eval import robot_mask as rm

    rng = np.random.default_rng(2)
    frames = [white_frame(rng) if i < 8 else furnished_frame(rng) for i in range(25)]
    clip = write_clip(tmp_path / "probe.mp4", frames)
    # sidecars with one row per probe frame
    masks = []
    for i in range(len(frames)):
        mask = np.zeros((240, 320), dtype=bool)
        mask[100:140, 100 + 3 * i: 140 + 3 * i] = True
        masks.append(mask)
    rm.save_masks(tmp_path / "probe.robot_mask.npz", masks, (320, 240))
    (tmp_path / "probe.poses.json").write_text(json.dumps({
        "schema": "cerberus.poses.v1", "hfov_deg": 70.0,
        "frames": [{"t": float(i), "base_pos": [1.0 + 0.9 * i, 1.0, 0.4]} for i in range(len(frames))]}))
    out_mask = tmp_path / "window.robot_mask.npz"
    out_poses = tmp_path / "window.poses.json"
    np.savez_compressed(tmp_path / "tour.npz", **walking_log())
    assert picker.main(["--clip", str(clip), "--log", str(tmp_path / "tour.npz"),
                        "--out-masks", str(out_mask), "--out-poses", str(out_poses),
                        "--min-duration", "8", "--max-duration", "12"]) == 0
    picked_masks, meta = rm.load_masks(out_mask)
    poses = json.loads(out_poses.read_text())["frames"]
    assert len(picked_masks) == len(poses) >= 8
    assert poses[0]["t"] >= 8.0
