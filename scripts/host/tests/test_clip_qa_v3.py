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


def test_a_dwell_is_a_soft_note_and_not_a_scratch():
    grid = occupancy_grid()
    # 9 m of walking but 21 s of standing still first (the 3 s window discounts the first three)
    log = walk_log(grid, seconds=30.0, speed=1.0, stationary_seconds=21.0)
    report = clip_qa.log_motion_checks(log)
    assert report["net_displacement_m"] >= clip_qa.MOTION_MIN_NET_M
    assert report["stationary_fraction"] > clip_qa.STATIONARY_FRACTION_SOFT
    assert report["passed"], "the robot did walk, so the HARD motion check (net displacement) passes"
    assert not report["soft_passed"], "the dwell must still be flagged as a soft note"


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


def test_image_motion_judges_a_slow_tour_on_more_than_one_pair(tmp_path):
    """Session 10: at 0.5 m per 2 s pair a 0.2 m/s tour had ONE qualifying pair in 25, so one pair's flow decided a
    50 s clip and the verdict flipped between frame rates. At 0.25 m there is a real sample, and a frozen render
    still fails."""
    grid = occupancy_grid()
    slow = walk_log(grid, seconds=30.0, speed=0.2)
    import clip_qa as qa

    panning = write_clip(tmp_path / "slow_pan.mp4", panning_frames(video_speed(slow, 0.2)))
    report = qa.image_motion_consistency(panning, slow, long_mode=True)
    assert report["moving_pairs"] >= qa.MIN_IMAGE_PAIRS, report
    assert report["passed"], report

    frozen = write_clip(tmp_path / "slow_frozen.mp4", panning_frames(video_speed(slow, 0.2), frozen=True))
    report = qa.image_motion_consistency(frozen, slow, long_mode=True)
    assert report["moving_pairs"] >= qa.MIN_IMAGE_PAIRS, report
    assert report["share_moving_pairs_ok"] < qa.LONG_MIN_PASS_SHARE
    assert not report["passed"]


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


# ---- session 8: ASSEMBLY and robot identity ---------------------------------------------------------------------

ARM_CHAIN = ["base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "eef_link"]
REST_OFFSETS = {"base_link": 0.07, "link1": 0.0605, "link2": 0.20, "link3": 0.20,
                "link4": 0.10, "link5": 0.10, "link6": 0.10, "link7": 0.09, "eef_link": 0.15}


PARENTS = {"base_link": "base", "link1": "base_link", "link2": "link1", "link3": "link2",
           "link4": "link3", "link5": "link4", "link6": "link5", "link7": "link6", "eef_link": "link6"}


def _chain_positions(base_xyz, mount_error: float = 0.0) -> dict:
    positions = {"base": np.asarray(base_xyz, dtype=float)}
    for child, offset in REST_OFFSETS.items():
        parent = PARENTS[child]
        if child == "base_link":
            positions[child] = positions["base"] + np.array([0.0, 0.0, offset + mount_error])
        elif child == "eef_link":
            positions[child] = positions["link6"] + np.array([offset, 0.0, 0.0])
        elif child == "link7":
            positions[child] = positions["link6"] + np.array([0.0, offset, 0.0])
        else:
            positions[child] = positions[parent] + np.array([0.0, 0.0, offset])
    return positions


def assembly_sidecar(*, detach: str | None = None, mount_error: float = 0.0, samples: int = 12) -> dict:
    """A canonical assembled robot moving forward, optionally with one link detached from its parent."""
    pairs = [[PARENTS[child], child, offset] for child, offset in REST_OFFSETS.items()]
    out_samples = []
    for i in range(samples):
        t = i * 0.5
        positions = _chain_positions((t * 0.8, 0.0, 0.4), mount_error)
        stage = [{"body": name, "xyz": [float(v) for v in xyz], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
                 for name, xyz in positions.items()]
        physics = [dict(item) for item in stage]
        if detach is not None and i == samples // 2:
            # the stage prim comes apart from its parent while physics keeps it attached
            detached = _chain_positions((t * 0.8, 0.0, 0.4))
            detached[detach] = positions[detach] + np.array([0.0, 0.25, 0.0])
            for item, name in zip(stage, positions, strict=True):
                if name == detach:
                    item["xyz"] = [float(v) for v in detached[name]]
        out_samples.append({"t": t, "stage": stage, "physics": physics})
    return {
        "schema": "cerberus.assembly.v1",
        "robot": "go2_arx5",
        "rest": {"adjacent_pairs": pairs, "arm_links": ARM_CHAIN, "mount_local_xyz": [0.0, 0.0, 0.07]},
        "samples": out_samples,
        "silhouette": {"iou": 0.95},
    }


def test_assembly_passes_for_a_connected_robot(tmp_path):
    path = tmp_path / "assembled.assembly.json"
    path.write_text(json.dumps(assembly_sidecar()))
    report = clip_qa.assembly_checks(path)
    assert report["passed"], report
    assert report["samples"] == 12
    assert report["silhouette_iou"] == 0.95


def test_assembly_fails_when_one_link_is_detached(tmp_path):
    path = tmp_path / "detached.assembly.json"
    path.write_text(json.dumps(assembly_sidecar(detach="link3")))
    report = clip_qa.assembly_checks(path)
    assert not report["passed"]
    # a USD-authored replay that places one link wrong is caught by the stage-vs-physics comparison
    assert report["worst_position_error_m"] > 0.01


def test_assembly_fails_when_the_arm_is_off_its_mount(tmp_path):
    path = tmp_path / "off_mount.assembly.json"
    path.write_text(json.dumps(assembly_sidecar(mount_error=0.02)))
    report = clip_qa.assembly_checks(path)
    assert not report["passed"]
    assert report["worst_mount_error_m"] > 0.005


def test_assembly_fails_without_enough_samples(tmp_path):
    path = tmp_path / "few.assembly.json"
    path.write_text(json.dumps(assembly_sidecar(samples=4)))
    report = clip_qa.assembly_checks(path)
    assert not report["passed"]


def test_assembly_fails_without_a_sidecar(tmp_path):
    report = clip_qa.assembly_checks(tmp_path / "missing.assembly.json")
    assert not report["passed"]
    assert "no assembly sidecar" in report["reason"]


def _canonical_run_identity() -> dict:
    from common.cerberus_description import go2_arx5_spec as spec
    from common.cerberus_description import identity as ident

    contract = ident.canonical_runtime_contract()
    joints = list(contract["joints"]["names"])
    limits = [[-10.0, 10.0] for _ in joints]
    for name, (lo, hi) in spec.ARX5_JOINT_LIMITS_RAD.items():
        limits[joints.index(name)] = [lo, hi]
    for name, finger in spec.ARX5_FINGER_SPECS.items():
        limits[joints.index(name)] = [finger.lower_m, finger.upper_m]
    return ident.build_identity(
        body_names=ident.ASSET_BODY_ORDER, joint_names=joints, joint_pos_limits=limits,
        total_mass_kg=contract["total_mass_kg"], spawn_xyz=[0.0, 0.0, 0.4],
        mount_local_xyz=[0.0, 0.0, 0.07], mount_local_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        gains={k: {"stiffness": g.stiffness, "damping": g.damping, "effort_limit": g.effort_limit}
               for k, g in spec.ARX5_ACTUATOR_GAINS.items()},
        usd_sha256=contract["usd_sha256"],
    )


def test_gate_refuses_a_run_without_identity(tmp_path):
    run_json = tmp_path / "clip.json"
    run_json.write_text(json.dumps({"clip": "clip.mp4"}))
    report = clip_qa.identity_checks(run_json)
    assert not report["passed"]
    assert report["problems"]


def test_gate_refuses_a_different_robot(tmp_path):
    identity = _canonical_run_identity()
    identity["bodies"]["names"].remove("link4")
    run_json = tmp_path / "clip.json"
    run_json.write_text(json.dumps({"clip": "clip.mp4", "identity": identity}))
    report = clip_qa.identity_checks(run_json)
    assert not report["passed"]
    assert any("link4" in problem or "missing bodies" in problem for problem in report["problems"])


def test_gate_accepts_the_canonical_robot(tmp_path):
    run_json = tmp_path / "clip.json"
    run_json.write_text(json.dumps({"clip": "clip.mp4", "identity": _canonical_run_identity()}))
    report = clip_qa.identity_checks(run_json)
    assert report["passed"], report["problems"]


def test_assembly_passes_when_the_whole_stage_is_teleported(tmp_path):
    """Live rendering teleports the root through physics, so the USD stage keeps the spawn pose. The check
    compares the robot's CONFIGURATION (links relative to the root), not its absolute stage placement."""
    data = assembly_sidecar()
    import numpy as _np

    yaw = _np.pi  # 180 degrees about z
    rot = _np.array([[_np.cos(yaw), -_np.sin(yaw), 0.0], [_np.sin(yaw), _np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    offset = _np.array([-3.7, 0.78, 0.0])
    for sample in data["samples"]:
        for item in sample["stage"]:
            item["xyz"] = [float(v) for v in rot @ _np.asarray(item["xyz"]) + offset]
            item["quat_wxyz"] = [0.0, 0.0, 0.0, 1.0]  # yaw 180 in wxyz
    path = tmp_path / "teleported.assembly.json"
    path.write_text(json.dumps(data))
    report = clip_qa.assembly_checks(path)
    assert report["passed"], report
    assert report["stage_root_offset_m"] > 1.0


def test_assembly_still_catches_a_detached_link_under_a_teleport(tmp_path):
    data = assembly_sidecar(detach="link2")
    for sample in data["samples"]:
        for item in sample["stage"]:
            if item["body"] == "link2":
                item["xyz"] = [item["xyz"][0], item["xyz"][1] + 0.3, item["xyz"][2]]
    path = tmp_path / "teleported_broken.assembly.json"
    path.write_text(json.dumps(data))
    report = clip_qa.assembly_checks(path)
    assert not report["passed"]


def _live_sidecar(*, detach: str | None = None) -> dict:
    """Live rendering: the stage keeps the spawn pose, the physics articulation is the rendered one."""
    data = assembly_sidecar()
    spawn = {item["body"]: dict(item) for item in data["samples"][0]["stage"]}
    for sample in data["samples"]:
        sample["stage"] = [dict(item) for item in spawn.values()]
    data["source"] = "live-fabric"
    if detach is not None:
        mid = data["samples"][len(data["samples"]) // 2]
        for item in mid["physics"]:
            if item["body"] == detach:
                item["xyz"] = [item["xyz"][0], item["xyz"][1] + 0.2, item["xyz"][2]]
    return data


def test_live_fabric_assembly_is_judged_from_the_articulation(tmp_path):
    path = tmp_path / "live.assembly.json"
    path.write_text(json.dumps(_live_sidecar()))
    report = clip_qa.assembly_checks(path)
    assert report["passed"], report
    assert report["source"] == "live-fabric"
    assert "stage_note" in report


def test_live_fabric_assembly_catches_a_detached_physics_link(tmp_path):
    path = tmp_path / "live_broken.assembly.json"
    path.write_text(json.dumps(_live_sidecar(detach="link4")))
    report = clip_qa.assembly_checks(path)
    assert not report["passed"]
    assert report["worst_link_distance_error_m"] > 0.005


def test_usd_sidecar_still_requires_the_stage_to_match(tmp_path):
    data = assembly_sidecar()
    for item in data["samples"][3]["stage"]:
        if item["body"] == "link5":
            item["xyz"] = [item["xyz"][0], item["xyz"][1] + 0.05, item["xyz"][2]]
    path = tmp_path / "usd_broken.assembly.json"
    path.write_text(json.dumps(data))
    report = clip_qa.assembly_checks(path)
    assert not report["passed"]


# ---- session 10: gate tiers and ARM STOWED ---------------------------------------------------------------------
#
# Session 9's tour passed identity, assembly, motion, path and jitter and failed only 15 fps, an 83 % still share
# and a 57 % dwell share -- and was refused as a whole. The gate now separates the failures that must scratch a
# clip (HARD) from the quality notes that ship with it (SOFT), and it checks the stowed arm the tour log carries.


# The runtime order of the fused body, as the identity block records it (session 10: NOT the contract order --
# a positional reader takes RL_calf_joint for joint1 and calls a walking leg a swinging arm).
RUNTIME_JOINT_ORDER = (
    "FR_hip_joint", "FL_hip_joint", "RR_hip_joint", "RL_hip_joint",
    "FR_thigh_joint", "FL_thigh_joint", "RR_thigh_joint", "RL_thigh_joint",
    "joint1",
    "FR_calf_joint", "FL_calf_joint", "RR_calf_joint", "RL_calf_joint",
    "joint2", "joint3", "joint4", "joint5", "joint6",
    "joint7", "joint8",
)
LEG_CALF_COLUMNS = tuple(RUNTIME_JOINT_ORDER.index(f"{leg}_calf_joint") for leg in ("FR", "FL", "RR", "RL"))
ARM_COLUMNS = tuple(RUNTIME_JOINT_ORDER.index(f"joint{i}") for i in range(1, 7))


def stowed_joint_log(log: dict, *, arm_offset: tuple[float, ...] = (0.0,) * 6, swing_rad: float = 0.0,
                     fallen_steps: int = 0, calf_swing_rad: float = 0.0, names: bool = True) -> dict:
    """A tour log in the real runtime joint order: calves bent like a walking leg, arm at the contract stow."""
    n = len(log["t"])
    phase = np.linspace(0.0, 6.0, n)
    joints = np.zeros((n, 20), dtype=np.float32)
    for column in LEG_CALF_COLUMNS:
        joints[:, column] = -1.5 + 0.5 * calf_swing_rad * np.sin(phase)
    for index, offset in enumerate(arm_offset):
        joints[:, ARM_COLUMNS[index]] = offset + 0.5 * swing_rad * np.sin(phase)
    joints[:, RUNTIME_JOINT_ORDER.index("joint7"):] = 0.044
    out = dict(log)
    out["joint_pos"] = joints
    out["fallen"] = np.zeros(n, dtype=bool)
    if names:
        out["joint_names"] = np.asarray(RUNTIME_JOINT_ORDER, dtype="U32")
    if fallen_steps:
        out["fallen"][-fallen_steps:] = True
    return out


def test_arm_stowed_passes_a_held_arm():
    report = clip_qa.arm_stowed_checks(stowed_joint_log(walk_log(occupancy_grid())))
    assert report["passed"], report
    assert report["source"] == "log joint_names"
    assert max(report["peak_to_peak_rad"]) <= clip_qa.STOWED_P2P_TOL_RAD


def test_arm_stowed_ignores_the_calves_that_session_9_mistook_for_the_arm():
    """The session-9 false alarm: a walking calf is not joint1. With the arm stowed, a 1.45 rad calf swing passes."""
    log = stowed_joint_log(walk_log(occupancy_grid()), calf_swing_rad=1.45)
    report = clip_qa.arm_stowed_checks(log)
    assert report["passed"], report
    assert max(report["peak_to_peak_rad"]) <= clip_qa.STOWED_P2P_TOL_RAD


def test_arm_stowed_refuses_a_log_that_does_not_name_its_joints():
    log = stowed_joint_log(walk_log(occupancy_grid()), names=False)
    report = clip_qa.arm_stowed_checks(log)
    assert not report["passed"]
    assert "names no" in report["reason"] and "joint1" in report["reason"]


def test_arm_stowed_fails_the_session_9_signature():
    """The defect the check exists for: joint1 1.80 rad off the contract zero, swinging 1.45 rad peak to peak."""
    log = stowed_joint_log(walk_log(occupancy_grid()), arm_offset=(1.80, 0.0, 0.0, 0.0, 0.0, 0.0),
                           swing_rad=1.45)
    report = clip_qa.arm_stowed_checks(log)
    assert not report["passed"]
    assert report["worst_pose_joint"] == "joint1"
    assert report["max_deviation_rad"][0] > clip_qa.STOWED_POSE_TOL_RAD
    assert report["peak_to_peak_rad"][0] > clip_qa.STOWED_P2P_TOL_RAD
    assert "joint1" in report["reason"]


def test_arm_stowed_passes_the_measured_gravity_droop_of_the_real_arm():
    """Session 9's tour, name-matched: the arm holds to 0.071 rad. That is physics, not a defect, and must pass."""
    log = stowed_joint_log(walk_log(occupancy_grid()), arm_offset=(0.0, 0.0714, 0.0, 0.0669, 0.0, 0.0))
    report = clip_qa.arm_stowed_checks(log)
    assert report["passed"], report


def test_arm_stowed_fails_a_pose_offset_just_over_tolerance():
    offset = clip_qa.STOWED_POSE_TOL_RAD + 0.02
    log = stowed_joint_log(walk_log(occupancy_grid()), arm_offset=(0.0, offset, 0.0, 0.0, 0.0, 0.0))
    report = clip_qa.arm_stowed_checks(log)
    assert not report["passed"]
    assert report["worst_pose_joint"] == "joint2"
    assert report["checks"][f"all_arm_joints_within_{clip_qa.STOWED_POSE_TOL_RAD:g}rad_of_stowed"] is False
    assert report["checks"][f"all_arm_joints_peak_to_peak_le_{clip_qa.STOWED_P2P_TOL_RAD:g}rad"] is True


def test_arm_stowed_fails_a_swing_just_over_tolerance():
    # swing_rad is the peak-to-peak: 0.12 rad here, so the half-amplitude 0.06 rad stays inside the pose tolerance
    # while the motion tolerance is exceeded
    log = stowed_joint_log(walk_log(occupancy_grid()), swing_rad=clip_qa.STOWED_P2P_TOL_RAD + 0.02)
    report = clip_qa.arm_stowed_checks(log)
    assert not report["passed"]
    assert max(report["max_deviation_rad"]) <= clip_qa.STOWED_POSE_TOL_RAD
    assert report["checks"][f"all_arm_joints_peak_to_peak_le_{clip_qa.STOWED_P2P_TOL_RAD:g}rad"] is False


def test_arm_stowed_fails_without_a_joint_log():
    report = clip_qa.arm_stowed_checks(walk_log(occupancy_grid()))
    assert not report["passed"]
    assert "no joint_pos" in report["reason"]


def test_arm_stowed_reports_the_target_when_the_log_has_one():
    log = stowed_joint_log(walk_log(occupancy_grid()))
    log["joint_pos_target"] = np.zeros_like(log["joint_pos"])
    report = clip_qa.arm_stowed_checks(log)
    assert max(report["target_deviation_rad"]) == 0.0


def test_tier_of_prefers_a_hard_problem():
    assert clip_qa.tier_of({}) == clip_qa.TIER_PASS
    assert clip_qa.tier_of({"problems": [], "soft_problems": ["fps 15 < 20"]}) == clip_qa.TIER_SOFT
    assert clip_qa.tier_of({"problems": ["fall"], "soft_problems": ["fps 15 < 20"]}) == clip_qa.TIER_FAIL


def test_gate_v3_delivers_a_soft_clip_and_scratches_a_fallen_one(tmp_path):
    grid = occupancy_grid()
    log = stowed_joint_log(walk_log(grid, seconds=16.0, vary=True))
    log_path = tmp_path / "walk.npz"
    np.savez_compressed(log_path, **log)
    clip = write_clip(tmp_path / "walk.mp4", panning_frames(video_speed(log)))
    # a shaky camera track: jitter fails, which is a SOFT note
    poses = poses_json(tmp_path / "shaky.json", noise_m=0.05, yaw_noise_deg=4.0)

    report = clip_qa.gate_v3(clip, log_path=log_path, poses_path=poses, long_mode=True)
    assert not report["jitter"]["passed"], report["jitter"]
    assert report["problems"] == [], report["problems"]
    assert report["soft_problems"], "the jitter must be listed as a soft note"
    assert report["tier"] == clip_qa.TIER_SOFT
    assert report["passed"], "a SOFT clip is deliverable"

    fallen_path = tmp_path / "fallen.npz"
    np.savez_compressed(fallen_path, **stowed_joint_log(walk_log(grid, seconds=16.0, vary=True),
                                                        fallen_steps=3))
    report = clip_qa.gate_v3(clip, log_path=fallen_path, poses_path=poses, long_mode=True)
    assert report["tier"] == clip_qa.TIER_FAIL
    assert not report["passed"]
    assert report["fall"]["first_fall_s"] is not None
    assert any("fall" in problem for problem in report["problems"])


def test_gate_v3_treats_a_swinging_arm_as_a_hard_failure_in_long_mode(tmp_path):
    grid = occupancy_grid()
    log = stowed_joint_log(walk_log(grid, seconds=16.0, vary=True),
                           arm_offset=(1.80, 0.0, 0.0, 0.0, 0.0, 0.0), swing_rad=1.45)
    log_path = tmp_path / "arm.npz"
    np.savez_compressed(log_path, **log)
    clip = write_clip(tmp_path / "arm.mp4", panning_frames(video_speed(log)))
    poses = chase_poses(tmp_path / "poses.json")

    report = clip_qa.gate_v3(clip, log_path=log_path, poses_path=poses, long_mode=True)
    assert report["tier"] == clip_qa.TIER_FAIL
    assert any("arm_stowed" in problem for problem in report["problems"]), report["problems"]

    # the same log outside long mode: the arm is not enforced, and the clip is not refused for it
    report = clip_qa.gate_v3(clip, log_path=log_path, poses_path=None, long_mode=False)
    assert "skipped" in report["arm_stowed"]
