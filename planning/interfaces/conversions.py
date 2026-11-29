"""Message <-> core conversions, duck-typed so they are testable without ROS2 (nodes pass real messages in).

Route flags travel in the standard ``nav_msgs/Path`` as bits in ``pose.position.z`` (1 rotate_here, 2 stop_here,
4 door_segment). A Path from another planner (z = 0 everywhere, e.g. Nav2 Smac) is turned into corner poses by
``route_from_points``: heading changes above ``corner_deg`` become rotate + stop poses and the last pose is a stop.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

from planning.interfaces.types import GridMap, Pose2D, Route, RoutePose, wrap_angle

ROTATE, STOP, DOOR = 1, 2, 4
OCC_THRESHOLD = 65


def grid_from_msg(msg, label: str = "ground_truth", unknown_blocked: bool = True) -> GridMap:
    """``nav_msgs/OccupancyGrid`` (row-major, -1 unknown, 0..100) -> GridMap (lower-left origin, yaw ignored)."""
    info = msg.info
    data = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
    blocked = (data >= OCC_THRESHOLD) | ((data < 0) if unknown_blocked else False)
    return GridMap(blocked, (float(info.origin.position.x), float(info.origin.position.y)), float(info.resolution), label)


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def route_to_rows(route: Route) -> list[tuple[float, float, float, float, int]]:
    """(x, y, z_flags, yaw, ...) rows for building a Path: returns (x, y, flags_as_z, qz, qw)."""
    rows = []
    for p in route.poses:
        flags = (ROTATE if p.rotate_here else 0) | (STOP if p.stop_here else 0) | (DOOR if p.door_segment else 0)
        _, _, qz, qw = quat_from_yaw(p.pose.yaw)
        rows.append((p.pose.x, p.pose.y, float(flags), qz, qw))
    return rows


def route_from_path_rows(rows: Sequence[tuple[float, float, float, float, float]], corner_deg: float = 20.0) -> Route:
    """Inverse of ``route_to_rows``; falls back to corner detection when no flags are present."""
    poses = []
    has_flags = any(int(r[2]) for r in rows)
    pts = [(r[0], r[1]) for r in rows]
    for i, (x, y, z, qz, qw) in enumerate(rows):
        yaw = 2.0 * math.atan2(qz, qw)
        last = i == len(rows) - 1
        if has_flags:
            f = int(z)
            poses.append(RoutePose(Pose2D(x, y, yaw), bool(f & ROTATE), bool(f & STOP) or last, "door" if f & DOOR else ""))
    if has_flags:
        return Route(tuple(poses), {"source": "path_flags"})
    return route_from_points(pts, corner_deg)


def route_from_points(pts: Sequence[tuple[float, float]], corner_deg: float = 20.0) -> Route:
    """Corner poses from a (smooth) polyline: collinear interior points are dropped, turns become rotate+stop."""
    if len(pts) < 2:
        raise ValueError("a route needs at least two points")
    thr = math.radians(corner_deg)
    heads = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in itertools.pairwise(pts) if math.dist(a, b) > 1e-9]
    keep = [0]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[keep[-1]], pts[i], pts[i + 1]
        h1, h2 = math.atan2(b[1] - a[1], b[0] - a[0]), math.atan2(c[1] - b[1], c[0] - b[0])
        if abs(wrap_angle(h2 - h1)) > thr:
            keep.append(i)
    keep.append(len(pts) - 1)
    poses = []
    for j, i in enumerate(keep):
        if j < len(keep) - 1:
            n = pts[keep[j + 1]]
            yaw = math.atan2(n[1] - pts[i][1], n[0] - pts[i][0])
        else:
            yaw = poses[-1].pose.yaw if poses else heads[-1]
        corner = 0 < j < len(keep) - 1
        poses.append(RoutePose(Pose2D(pts[i][0], pts[i][1], yaw), rotate_here=corner, stop_here=corner or j == len(keep) - 1))
    return Route(tuple(poses), {"source": "polyline_corners"})
