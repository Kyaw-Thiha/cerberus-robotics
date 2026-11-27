"""The ICP odometry must recover a known motion from synthetic scans (no simulator, no SLAM package)."""

from __future__ import annotations

import numpy as np

from scripts.host.icp_odometry_npz import icp, odometry, quat_to_rot, score, sensor_cloud, sensor_offset_z


def _room_points(n: int = 900) -> np.ndarray:
    """An ASYMMETRIC cluttered room in the sensor frame.

    A bare rectangle is degenerate for point-to-point ICP (the corners slide along the walls), so the scene carries
    two off-centre pillars as well: that is what makes the recovered motion unique.
    """
    rng = np.random.default_rng(7)
    walls = rng.uniform([-2.0, -1.5], [4.0, 3.0], size=(n, 2))
    keep = (np.abs(walls[:, 0] - 1.0) > 0.35) | (np.abs(walls[:, 1] - 0.7) > 0.35)
    pillars = np.concatenate([
        rng.normal([0.4, 1.9], 0.05, size=(60, 2)),
        rng.normal([2.7, -0.6], 0.05, size=(60, 2)),
    ])
    xy = np.vstack([walls[keep], pillars])
    return np.hstack([xy, np.zeros((len(xy), 1))])


def test_quat_round_trip_is_identity_for_zero_rotation():
    # XYZW: identity is (0, 0, 0, 1). The old code read WXYZ and would have turned this into a 180-degree rotation.
    assert np.allclose(quat_to_rot(np.array([0.0, 0.0, 0.0, 1.0])), np.eye(3))


def test_a_yaw_is_read_in_xyzw_order():
    half = np.sqrt(0.5)
    rot = quat_to_rot(np.array([0.0, 0.0, half, half]))  # +90 degrees about z in XYZW
    assert np.allclose(rot @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)
    # the WXYZ reading of the same numbers is a different rotation; this is what the 4.55 m fallback measured
    assert not np.allclose(quat_to_rot(np.array([half, 0.0, 0.0, half])) @ np.array([1.0, 0.0, 0.0]),
                           [0.0, 1.0, 0.0])


def test_the_recorded_mount_is_used():
    assert sensor_offset_z('{"lidar": {"pos": [0.0, 0.0, 0.35]}}') == 0.35
    assert sensor_offset_z(None) == 0.35


def test_icp_recovers_a_known_planar_motion():
    points = _room_points()
    theta, tx, ty = 0.08, 0.25, -0.10
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    moved = points.copy()
    moved[:, :2] = points[:, :2] @ rot.T + np.array([tx, ty])

    transform, residual = icp(moved, points, np.eye(3))
    # The transform maps `moved` back onto `points`, so it must undo (rot, t).
    expected = np.linalg.inv(np.block([[rot, np.array([[tx], [ty]])], [np.zeros((1, 2)), np.ones((1, 1))]]))
    assert np.allclose(transform[:2, :2], expected[:2, :2], atol=2e-2)
    assert np.allclose(transform[:2, 2], expected[:2, 2], atol=2e-2)
    assert residual < 0.05


def test_odometry_tracks_a_straight_walk():
    points = _room_points()
    clouds = []
    for step in range(6):
        cloud = points.copy()
        cloud[:, 0] -= 0.20 * step  # the sensor walks +x, so the room slides -x in its frame
        clouds.append(cloud)
    poses, _ = odometry(clouds)
    assert np.allclose(np.diff(poses[:, 0, 2]), 0.20, atol=0.02)


def test_sensor_cloud_undoes_the_sensor_pose():
    hits = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    pose = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # origin, identity rotation, XYZW
    cloud = sensor_cloud(hits, pose)
    assert np.allclose(cloud[:, 0], [1.0, 0.0])
    assert np.allclose(cloud[:, 1], [0.0, 1.0])
    # the mount raises the sensor by 0.35 m: a hit on the base's z=0 plane sits at -0.35 in the sensor frame
    floor = np.array([[1.0, 0.0, 0.0]])
    assert np.allclose(sensor_cloud(floor, pose)[0, 2], -0.35)


def test_score_reports_zero_for_a_perfect_track():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    metrics = score(xy, xy)
    assert metrics["ate_rmse_m"] == 0.0
    assert metrics["drift_per_10m_m"] == 0.0
