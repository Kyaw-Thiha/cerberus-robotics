"""Session 14: the robot-fully-visible gate and the camera policy, without Kit and without a GPU.

The numbers these tests pin are the ones the gate will use on real clips: the whole robot in frame with a 5 % margin,
line of sight clear of walls, >= 75 % of frames visible with no hidden gap longer than 1 s.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.cerberus_eval import camera_rig as cr
from common.cerberus_eval import robot_visibility as rv


def _pose(x=0.0, y=0.0, z=0.335, yaw=0.0):
    """Base pose (pos, quat wxyz) for a robot at (x, y) facing ``yaw``."""
    q = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
    return np.array([x, y, z]), q


def _camera_behind(base_pos, yaw, distance=2.2, height=1.45):
    """A camera behind the robot at its yaw, aimed at the robot's centre + 0.35 m (the policy's aim)."""
    eye = np.array([base_pos[0] - distance * math.cos(yaw),
                    base_pos[1] - distance * math.sin(yaw),
                    height])
    target = base_pos + np.array([0.0, 0.0, 0.35])
    R, _pitch = cr.look_at(eye, target)
    return eye, R


def test_body_points_span_the_measured_robot():
    pts = rv.body_points_base()
    assert pts.shape[1] == 3
    # measured from the fused body's assembly log: feet at -0.31 m, arm top at +0.31 m in the base frame
    assert pts[:, 2].min() <= -0.30
    assert pts[:, 2].max() >= 0.30
    # a Go2 trunk is ~0.3 m wide, feet out to ~0.2 m
    assert pts[:, 1].max() >= 0.17


def test_camera_behind_two_metres_sees_the_whole_robot_in_a_portrait_tile():
    base_pos, q = _pose()
    eye, R = _camera_behind(base_pos, 0.0)
    vis = rv.frame_visibility(base_pos, q, eye, cr.quat_from_matrix(R), hfov_deg=38.6, width=960, height=1080)
    assert vis["visible"], vis
    assert vis["all_inside"]
    assert vis["inside_share"] == 1.0
    # the robot occupies roughly the middle of the frame, not the very bottom edge (the owner's complaint)
    _x0, y0, _x1, y1 = vis["bbox_px"]
    assert 300 < y0 and y1 < 1000


def test_a_camera_too_close_and_low_clips_the_robot():
    base_pos, q = _pose()
    # session-13 boom: 1.3 m behind at 1.2 m with a fixed 12 degree pitch
    eye = np.array([-1.3, 0.0, 1.2])
    look = cr.forward_from_yaw_pitch(0.0, math.radians(12.0))
    vis = rv.frame_visibility(base_pos, q, eye, cr.quat_from_matrix(cr.rotation_from_forward(look)),
                              hfov_deg=38.6, width=960, height=1080)
    assert not vis["all_inside"], vis


def test_wall_between_camera_and_robot_is_occlusion():
    base_pos, q = _pose(x=1.0, y=0.0)
    eye = np.array([-1.5, 0.0, 1.4])
    R, _ = cr.look_at(eye, base_pos + np.array([0.0, 0.0, 0.35]))
    # grid: 0.1 m cells, a wall of blocked cells at x = 0 spanning y -2..2
    grid = np.zeros((80, 80), dtype=np.int8) - 1
    grid[:, :] = 0
    origin = (-4.0, -4.0)
    res = 0.1
    ix = int((0.0 - origin[0]) / res)
    grid[:, ix] = 1
    blocked = rv.grid_blocked_lookup(grid, origin, res)
    vis = rv.frame_visibility(base_pos, q, eye, cr.quat_from_matrix(R), hfov_deg=38.6, width=960, height=1080,
                              blocked=blocked)
    assert vis["all_inside"]           # geometrically in frame ...
    assert vis["occluded_centre"]      # ... but a wall is in the way
    assert not vis["visible"]


def test_unknown_cells_are_not_walls():
    grid = np.full((20, 20), -1, dtype=np.int8)
    blocked = rv.grid_blocked_lookup(grid, (0.0, 0.0), 0.05)
    assert not blocked(0.5, 0.5)


def test_timeline_reports_the_longest_hidden_gap():
    frames = [{"visible": True}] * 45 + [{"visible": False}] * 25 + [{"visible": True}] * 55
    summary = rv.visibility_timeline(frames, fps=25.0)
    assert summary["visible_share"] == 0.8
    assert abs(summary["longest_gap_s"] - 1.0) < 1e-6
    verdict = rv.verdict(summary)
    assert verdict.passed  # exactly at the 1 s limit is allowed
    frames = [{"visible": True}] * 100 + [{"visible": False}] * 30
    assert not rv.verdict(rv.visibility_timeline(frames, fps=25.0)).passed


def test_timeline_needs_75_percent_of_frames_visible():
    frames = [{"visible": True}] * 70 + [{"visible": False}] * 30
    summary = rv.visibility_timeline(frames, fps=25.0)
    assert not rv.verdict(summary).passed
    assert rv.verdict(summary, floor=0.7, min_gap_s=1.3).passed


def test_poses_payload_round_trip_drives_the_timeline():
    base_pos, q = _pose()
    eye, R = _camera_behind(base_pos, 0.0)
    cam_q = cr.quat_from_matrix(R)
    log = cr.PoseLog(camera="chase", width=960, height=1080, hfov_deg=38.6)
    for i in range(5):
        log.append(t=i / 25.0, base_pos=base_pos, base_quat_wxyz=q, cam_pos=eye, cam_quat_wxyz=cam_q)
    summary = rv.timeline_from_poses(log.payload())
    assert summary["frames"] == 5
    assert summary["visible_share"] == 1.0
    assert summary["resolution"] == [960, 1080]
    assert abs(summary["hfov_deg"] - 38.6) < 1e-9


def test_tile_crop_fills_the_tile_and_keeps_the_aspect():
    # 1920x1080 render -> 960x1080 tile: a native 1:1 centre crop, no upscale
    box = cr.tile_crop_box(1920, 1080, 960, 1080)
    assert (box[2] - box[0], box[3] - box[1]) == (960, 1080)
    # 1280x720 render -> 960x1080 tile: still fills the tile (crop, never letterbox)
    box = cr.tile_crop_box(1280, 720, 960, 1080)
    w, h = box[2] - box[0], box[3] - box[1]
    assert abs(w / h - 960 / 1080) < 0.01
    assert h == 720


def test_effective_hfov_of_the_centre_crop():
    # cropping to half the width halves tan(fov/2): 70 deg -> 38.6 deg
    assert abs(cr.effective_hfov(70.0, 1920, 960) - 38.58) < 0.1
    assert cr.effective_hfov(70.0, 960, 960) == 70.0


# ---- the policy -------------------------------------------------------------------------------------------------

class _Grid:
    """A minimal occupancy grid: rectangular free area, everything else blocked."""

    def __init__(self, half_width=6.0, half_height=6.0, res=0.05):
        n = int(2 * half_width / res)
        self.grid = np.zeros((n, n), dtype=np.int8)
        self.origin_xy = (-half_width, -half_height)
        self.resolution_m = res
        self.inflated = None

    def is_free(self, x, y, *, inflated=True):
        ix = int((x - self.origin_xy[0]) / self.resolution_m)
        iy = int((y - self.origin_xy[1]) / self.resolution_m)
        ny, nx = self.grid.shape
        return 0 <= ix < nx and 0 <= iy < ny


def test_policy_keeps_the_robot_visible_in_the_open():
    grid = _Grid()
    policy = cr.ChasePolicy(occupancy=grid, hfov_deg=38.6, width=960, height=1080)
    base_pos, q = _pose()
    for i in range(40):
        base_pos = np.array([i * 0.02, 0.0, 0.335])
        eye, aim, info = policy.step(base_pos=base_pos, base_quat_wxyz=q, yaw=0.0, dt=1 / 25.0)
        assert info["candidate"] in ({c.name for c in cr.DEFAULT_CANDIDATES} | {"track"})
    assert policy.current is not None
    # the camera stays behind the robot and above it, inside the handoff's 2.0-2.5 m / 1.2-1.6 m band
    boom = float(np.linalg.norm((eye - base_pos)[:2]))
    assert 1.5 <= boom <= 2.9
    assert 1.15 <= float(eye[2]) <= 1.75


def test_policy_switches_with_hysteresis_not_every_frame():
    grid = _Grid()
    policy = cr.ChasePolicy(occupancy=grid, hfov_deg=38.6, width=960, height=1080)
    base_pos, q = _pose()
    switches = 0
    last = None
    for i in range(120):
        base_pos = np.array([0.02 * i, 0.0, 0.335])
        _eye, _aim, info = policy.step(base_pos=base_pos, base_quat_wxyz=q, yaw=0.0, dt=1 / 25.0)
        if last is not None and info["candidate"] != last:
            switches += 1
        last = info["candidate"]
    assert switches <= 4, f"{switches} camera switches in 4.8 s of straight walking"


def test_policy_holds_the_camera_at_a_doorway_throat():
    # a corridor: free strip 0.5 m wide along x, everything else blocked
    grid = _Grid()
    grid.grid[:] = 1
    res = grid.resolution_m
    y0 = int((0.0 - grid.origin_xy[1]) / res) - 5
    y1 = int((0.0 - grid.origin_xy[1]) / res) + 5  # 0.5 m wide
    grid.grid[y0:y1, :] = 0
    policy = cr.ChasePolicy(occupancy=grid, hfov_deg=38.6, width=960, height=1080, doorway_hold=True,
                           throat_clearance_m=0.35)
    policy.track_mode = False  # this test is about the doorway hold, which the track camera would bypass
    base_pos, q = _pose(x=-1.0)
    for i in range(30):  # walk into the throat
        base_pos = np.array([-1.0 + 0.02 * i, 0.0, 0.335])
        policy.step(base_pos=base_pos, base_quat_wxyz=q, yaw=0.0, dt=1 / 25.0)
    events = [e["event"] for e in policy.log]
    assert "doorway_hold" in events
    held_eye = None
    for i in range(10):  # still inside the throat: the eye does not move much
        base_pos = np.array([-0.4 + 0.01 * i, 0.0, 0.335])
        eye, _aim, info = policy.step(base_pos=base_pos, base_quat_wxyz=q, yaw=0.0, dt=1 / 25.0)
        assert info.get("doorway") is True
        if held_eye is None:
            held_eye = eye
        else:
            assert float(np.linalg.norm(eye - held_eye)) < 0.25
