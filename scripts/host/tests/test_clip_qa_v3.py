"""Gate v3 tests: the checks that would have caught the session-4 clips must pass a real walk and FAIL a fake one.

Every failing case here is synthetic and deliberately bad (a standing robot with a shaking camera, a plan drawn
through a wall, black frames, identical ego frames, a jittery camera track). If one of them ever passes, the gate is
broken -- that is the whole point of these tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import clip_qa
import cv2
import numpy as np

from planning.occupancy import BLOCKED, FREE, OccupancyConfig, OccupancyGrid, inflate

FPS = 10
WIDTH, HEIGHT = 480, 360
PIXELS_PER_M = 20.0


# ---- fixtures ---------------------------------------------------------------------------------------------------


def occupancy_grid(rows: int = 40, cols: int = 300, res: float = 0.1) -> OccupancyGrid:
    grid = np.full((rows, cols), FREE, dtype=np.int8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = BLOCKED
    grid[:, cols // 2] = BLOCKED            # a wall across the middle, with a gap at the top
    grid[4:8, cols // 2] = FREE             # the door
    config = OccupancyConfig(resolution_m=res, robot_radius_m=0.15)
    return OccupancyGrid(grid=grid, origin_xy=(0.0, 0.0), resolution_m=res, floor_z=0.0, config=config,
                         scene_id="synthetic", inflated=inflate(grid, config.robot_radius_m, res))


def walk_log(grid: OccupancyGrid, *, seconds: float = 16.0, speed: float = 0.8, fps: float = 5.0,
             stationary_seconds: float = 0.0, vary: bool = False) -> dict:
    """A straight walk along the free band; ``vary`` adds a 3 s stop and a slower finish (so flow can be scored)."""
    n = int(seconds * fps)
    t = np.arange(n) / fps
    speed_profile = np.full(n, speed)
    if stationary_seconds:
        speed_profile[t < stationary_seconds] = 0.0
    if vary and speed > 0:
        speed_profile[t >= 10.0] = 0.0
        speed_profile[t >= 13.0] = 0.6 * speed
    x = np.concatenate([[0.0], np.cumsum(speed_profile[:-1] * np.diff(t))])
    pose = np.zeros((n, 7), dtype=np.float32)
    pose[:, 0] = 1.0 + x                 # inside the free band
    pose[:, 1] = 1.0
    pose[:, 6] = 1.0
    path = np.stack([1.0 + x[:: max(1, n // 20)], np.full(len(x[:: max(1, n // 20)]), 1.0)], axis=1)
    return {
        "grid": np.asarray(grid.grid, dtype=np.int8),
        "grid_origin_xy": np.asarray(grid.origin_xy, dtype=np.float64),
        "grid_resolution_m": np.array([grid.resolution_m]),
        "pose_xyzw": pose,
        "t": t.astype(np.float32),
        "cmd": np.stack([speed_profile, np.zeros(n), np.zeros(n)], axis=1).astype(np.float32),
        "goal_index": np.zeros(n, dtype=np.int16),
        "goals_xy": np.array([[1.0 + x[-1], 1.0]], dtype=np.float32),
        "path_xy": path.astype(np.float32),
        "path_leg": np.zeros(len(path), dtype=np.int16),
        "grid_scene_id": np.array(["synthetic"]),
    }


def write_clip(path: Path, frames: list[np.ndarray], fps: int = FPS) -> Path:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def texture(size: tuple[int, int], seed: int = 0) -> np.ndarray:
    """Big high-contrast blobs (trackable by Farneback) on a canvas wide enough that a pan never wraps."""
    rng = np.random.default_rng(seed)
    canvas = np.full((size[1] + 400, size[0] + 1800), 60, dtype=np.uint8)
    for _ in range(900):
        centre = (int(rng.integers(0, canvas.shape[1])), int(rng.integers(0, canvas.shape[0])))
        cv2.circle(canvas, centre, int(rng.integers(6, 22)), int(rng.integers(90, 235)), -1)
    return cv2.GaussianBlur(canvas, (7, 7), 0)


def panning_frames(speed_profile: np.ndarray, *, fps: int = FPS, black_every: int = 0,
                   frozen: bool = False) -> list[np.ndarray]:
    """Frames of a texture panning with the given speed (px/s), so optical flow tracks the logged motion."""
    big = texture((WIDTH, HEIGHT))
    offset = 0.0
    frames = []
    for i, speed in enumerate(speed_profile):
        if not frozen:
            offset += speed / fps * PIXELS_PER_M
        x0 = int(offset) % (big.shape[1] - WIDTH - 1)
        y0 = 30
        frame = cv2.cvtColor(big[y0:y0 + HEIGHT, x0:x0 + WIDTH], cv2.COLOR_GRAY2BGR).copy()
        cv2.putText(frame, f"{i:03d}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        if black_every and i % black_every == 0:
            frame[:] = 0
        frames.append(frame)
    return frames


def video_speed(log: dict, speed: float = 0.8, *, fps: int = FPS) -> np.ndarray:
    """Per-video-frame speed that matches the log's speed profile (the log runs at 5 Hz)."""
    t = np.asarray(log["t"], dtype=float)
    v = np.asarray(log["cmd"], dtype=float)[:, 0]
    times = np.arange(0.0, float(t[-1]), 1.0 / fps)
    return np.interp(times, t, v)


def poses_json(path: Path, *, frames: int = 60, fps: float = 30.0, noise_m: float = 0.0,
               yaw_noise_deg: float = 0.0) -> Path:
    entries = []
    for i in range(frames):
        t = i / fps
        wobble = math.sin(2 * math.pi * 8.0 * t)
        pos = [1.0 * math.cos(t) + noise_m * wobble, 1.0 + noise_m * wobble, 0.9]
        yaw = 0.3 * t + math.radians(yaw_noise_deg) * wobble
        quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        entries.append({"t": t, "base_pos": [0.0, 0.0, 0.0], "base_quat_xyzw": [0, 0, 0, 1],
                        "cam_pos": pos, "cam_quat_xyzw": list(quat)})
    path.write_text(json.dumps({"schema": "cerberus.poses.v1", "hfov_deg": 70.0, "frames": entries}))
    return path


# ---- robot in world ---------------------------------------------------------------------------------------------


def chase_poses(path: Path, *, frames: int = 80, fps: float = 5.0, distance: float = 1.6,
                height: float = 0.9) -> Path:
    """A base walking 1 m/s along +x with a chase camera rigidly behind it (hfov 70)."""
    from common.cerberus_eval import camera_rig as cr

    entries = []
    for i in range(frames):
        t = i / fps
        base = np.array([1.0 + t, 1.0, 0.4])
        cam = base + np.array([-distance, 0.0, height])
        R = cr.rotation_from_forward(base - cam)
        w, x, y, z = cr.quat_from_matrix(R)
        entries.append({"t": t, "base_pos": base.tolist(), "base_quat_xyzw": [0, 0, 0, 1],
                        "cam_pos": cam.tolist(), "cam_quat_xyzw": [x, y, z, w]})
    path.write_text(json.dumps({"schema": "cerberus.poses.v1", "hfov_deg": 70.0, "frames": entries}))
    return path


def robot_masks(path: Path, poses_path: Path, *, static_world_point: np.ndarray | None = None,
                radius: int = 28, width: int = WIDTH, height: int = HEIGHT) -> Path:
    """Blobs where the renderer would draw the robot: at the logged base, or at one fixed world point."""
    from common.cerberus_eval import robot_mask as rm

    poses = json.loads(Path(poses_path).read_text())
    masks = []
    for entry in poses["frames"]:
        point = (np.asarray(entry["base_pos"], dtype=float) if static_world_point is None
                 else np.asarray(static_world_point, dtype=float))
        u, v, inside = clip_qa.project_point(point, np.array(entry["cam_pos"]),
                                             np.array(entry["cam_quat_xyzw"]), 70.0, width, height)
        mask = np.zeros((height, width), dtype=bool)
        if inside:
            yy, xx = np.ogrid[:height, :width]
            mask[(xx - u) ** 2 + (yy - v) ** 2 <= radius * radius] = True
        masks.append(mask)
    return rm.save_masks(path, masks, (width, height))


def test_robot_in_world_passes_when_the_masks_follow_the_logged_base(tmp_path):
    poses = chase_poses(tmp_path / "poses.json")
    masks = robot_masks(tmp_path / "m.npz", poses)
    report = clip_qa.robot_in_world_check(json.loads(poses.read_text()), masks, width=WIDTH, height=HEIGHT)
    assert report["passed"], report
    assert report["median_error_px"] <= clip_qa.ROBOT_IN_WORLD_MAX_MEDIAN_PX
    assert report["implied_world_travel_m"] >= clip_qa.ROBOT_IN_WORLD_MIN_TRAVEL_M


def test_robot_in_world_fails_a_static_robot_while_the_camera_moves(tmp_path):
    """The session-6 failure: the camera walks off with the logged pose, the rendered robot stays at the spawn."""
    poses = chase_poses(tmp_path / "poses.json")
    frames = json.loads(poses.read_text())["frames"]
    spawn = np.array(frames[0]["base_pos"], dtype=float)
    masks = robot_masks(tmp_path / "static.npz", poses, static_world_point=spawn)
    report = clip_qa.robot_in_world_check(json.loads(poses.read_text()), masks, width=WIDTH, height=HEIGHT)
    assert not report["passed"], report
    assert not report["checks"]["centroid_matches_logged_base"] or \
        not report["checks"]["robot_rendered_in_most_sampled_frames"]


def test_robot_in_world_fails_without_masks(tmp_path):
    poses = chase_poses(tmp_path / "poses.json")
    report = clip_qa.robot_in_world_check(json.loads(poses.read_text()), None, width=WIDTH, height=HEIGHT)
    assert not report["passed"]
    assert "no robot mask" in report["reason"]


def test_robot_in_world_fails_a_robot_that_never_leaves_its_start(tmp_path):
    """Masks always at one world point AND a camera that barely moves: error is small, travel must fail."""
    poses_path = tmp_path / "poses.json"
    entries = []
    for i in range(40):
        t = i / 5.0
        base = np.array([1.0 + 0.02 * t, 1.0, 0.4])
        cam = base + np.array([-1.6, 0.0, 0.9])
        from common.cerberus_eval import camera_rig as cr

        R = cr.rotation_from_forward(np.array([1.6, 0.0, -0.9]))
        w, x, y, z = cr.quat_from_matrix(R)
        entries.append({"t": t, "base_pos": base.tolist(), "base_quat_xyzw": [0, 0, 0, 1],
                        "cam_pos": cam.tolist(), "cam_quat_xyzw": [x, y, z, w]})
    poses_path.write_text(json.dumps({"schema": "cerberus.poses.v1", "hfov_deg": 70.0, "frames": entries}))
    masks = robot_masks(tmp_path / "m.npz", poses_path, static_world_point=np.array([1.0, 1.0, 0.4]))
    report = clip_qa.robot_in_world_check(json.loads(poses_path.read_text()), masks, width=WIDTH, height=HEIGHT)
    assert not report["checks"]["robot_moves_in_world"]
    assert not report["passed"]


# ---- MOTION -----------------------------------------------------------------------------------------------------


def test_motion_checks_fail_a_standing_robot_and_pass_a_walk():
    grid = occupancy_grid()
    standing = walk_log(grid, speed=0.0, seconds=10.0)
    report = clip_qa.log_motion_checks(standing)
    assert not report["passed"]
    assert report["net_displacement_m"] < 0.1
    assert not report["checks"][f"net_displacement_ge_{clip_qa.MOTION_MIN_NET_M:g}m"]

    walk = walk_log(grid, seconds=20.0, speed=0.8)
    report = clip_qa.log_motion_checks(walk)
    assert report["passed"], report
    assert report["net_displacement_m"] >= clip_qa.MOTION_MIN_NET_M


def test_motion_checks_fail_a_robot_that_dwells_too_long():
    grid = occupancy_grid()
    # 10 m of walking but 12 s of standing still first: one third of the clip without progress
    log = walk_log(grid, seconds=30.0, speed=1.0, stationary_seconds=12.0)
    report = clip_qa.log_motion_checks(log)
    assert report["stationary_fraction"] > clip_qa.MOTION_MAX_STATIONARY_FRACTION
    assert not report["passed"]


# ---- PATH -------------------------------------------------------------------------------------------------------


def test_path_checks_reject_a_plan_through_a_wall():
    grid = occupancy_grid()
    log = walk_log(grid)
    wall_x = (grid.grid.shape[1] // 2) * grid.resolution_m
    # a plan straight through the middle wall and the poses that go with it
    log["path_xy"] = np.array([[wall_x - 1.0, 1.0], [wall_x, 1.0], [wall_x + 1.0, 1.0]], dtype=np.float32)
    log["path_leg"] = np.zeros(3, dtype=np.int16)
    n = len(log["pose_xyzw"])
    log["pose_xyzw"][:, 0] = np.linspace(wall_x - 1.0, wall_x + 1.0, n)
    report = clip_qa.path_checks(log)
    assert not report["passed"]
    assert report["drawn_path"]["free_fraction"] < 0.95
    assert report["pose_marker"]["free_fraction"] < 0.99


def test_path_checks_pass_a_free_plan():
    grid = occupancy_grid()
    log = walk_log(grid)
    report = clip_qa.path_checks(log)
    assert report["passed"], report


# ---- JITTER -----------------------------------------------------------------------------------------------------


def test_jitter_checks_reject_a_shaky_track_and_pass_a_smooth_one(tmp_path):
    shaky = json.loads(poses_json(tmp_path / "shaky.json", noise_m=0.05, yaw_noise_deg=4.0).read_text())
    report = clip_qa.jitter_checks(shaky)
    assert not report["passed"], report
    assert report["position_residual_std_m"] > clip_qa.JITTER_MAX_POS_STD_M

    smooth = json.loads(poses_json(tmp_path / "smooth.json", noise_m=0.0, yaw_noise_deg=0.0).read_text())
    report = clip_qa.jitter_checks(smooth)
    assert report["passed"], report
    assert report["position_residual_std_m"] <= clip_qa.JITTER_MAX_POS_STD_M


# ---- EGO frames -------------------------------------------------------------------------------------------------


def test_ego_frame_checks_fail_black_frames_and_identical_frames(tmp_path):
    grid = occupancy_grid()
    log = walk_log(grid, seconds=16.0, vary=True)
    speed = video_speed(log)

    good = write_clip(tmp_path / "good.mp4", panning_frames(speed))
    report = clip_qa.ego_frame_checks(good, log)
    assert report["black_frames"] == 0
    assert report["ssim_max"] < clip_qa.EGO_MAX_SSIM
    assert report["passed"], report

    black = write_clip(tmp_path / "black.mp4", panning_frames(speed, black_every=20))
    report = clip_qa.ego_frame_checks(black, log)
    assert report["black_frames"] > 0
    assert not report["passed"]

    frozen = write_clip(tmp_path / "frozen.mp4", panning_frames(speed, frozen=True))
    report = clip_qa.ego_frame_checks(frozen, log)
    assert report["walking_pairs"] > 0
    assert report["ssim_max"] >= clip_qa.EGO_MAX_SSIM
    assert not report["passed"]


def test_image_motion_consistency_fails_a_static_clip_and_passes_a_panning_one(tmp_path):
    grid = occupancy_grid()
    log = walk_log(grid, seconds=16.0, vary=True)
    speed = video_speed(log)

    static_clip = write_clip(tmp_path / "static.mp4", panning_frames(speed, frozen=True))
    report = clip_qa.image_motion_consistency(static_clip, log)
    assert not report["passed"]
    assert not report["checks"]["image_moves_when_log_says_moving"]

    panning = write_clip(tmp_path / "pan.mp4", panning_frames(speed))
    report = clip_qa.image_motion_consistency(panning, log)
    assert report["flow_when_moving_median"] >= 1.0
    assert report["passed"], report


# ---- end to end ------------------------------------------------------------------------------------------------


def test_gate_v3_bundle_fails_a_standing_robot_clip(tmp_path):
    grid = occupancy_grid()
    standing = walk_log(grid, speed=0.0, seconds=10.0)
    log_path = tmp_path / "standing.npz"
    np.savez_compressed(log_path, **standing)
    frames = panning_frames(video_speed(standing, 0.0), black_every=0)
    # shake the standing camera so the image is NOT static: motion in the picture, none in the log
    shaken = []
    for i, frame in enumerate(frames):
        dx = int(9 * math.sin(i * 0.9))
        shaken.append(np.roll(frame, dx, axis=1))
    clip = write_clip(tmp_path / "standing.mp4", shaken)
    poses = poses_json(tmp_path / "poses.json", noise_m=0.03, yaw_noise_deg=3.0)
    masks = robot_masks(tmp_path / "standing_masks.npz", poses)
    report = clip_qa.gate_v3(clip, log_path=log_path, poses_path=poses, robot_mask_path=masks)
    assert not report["passed"]
    assert not report["motion"]["passed"]
    assert not report["jitter"]["passed"]
    assert not report["robot_in_world"]["passed"]
    assert report["problems"]


def test_gate_v3_bundle_passes_a_walk(tmp_path):
    grid = occupancy_grid()
    log = walk_log(grid, seconds=16.0, vary=True)
    log_path = tmp_path / "walk.npz"
    np.savez_compressed(log_path, **log)
    speed = video_speed(log)
    clip = write_clip(tmp_path / "walk.mp4", panning_frames(speed))
    poses = chase_poses(tmp_path / "poses.json")
    masks = robot_masks(tmp_path / "walk_masks.npz", poses)
    report = clip_qa.gate_v3(clip, log_path=log_path, poses_path=poses, robot_mask_path=masks)
    assert report["passed"], report["problems"]
    assert report["robot_in_world"]["passed"]
