import math
from types import SimpleNamespace

import numpy as np
import pytest

from planning.interfaces import conversions as conv
from planning.interfaces.types import Pose2D, Route, RoutePose


def test_grid_from_msg_thresholds_and_origin():
    data = [0, 100, -1, 50, 0, 70]
    msg = SimpleNamespace(data=data, info=SimpleNamespace(width=3, height=2, resolution=0.1,
                          origin=SimpleNamespace(position=SimpleNamespace(x=-1.0, y=2.0))))
    g = conv.grid_from_msg(msg)
    assert g.shape == (2, 3) and g.origin_xy == (-1.0, 2.0)
    assert g.occupied.tolist() == [[False, True, True], [False, False, True]]
    assert not conv.grid_from_msg(msg, unknown_blocked=False).occupied[0, 2]


def test_route_roundtrip_through_path_rows():
    r = Route((RoutePose(Pose2D(0, 0, 0.0)), RoutePose(Pose2D(2, 0, math.pi / 2), True, True, "d0"),
               RoutePose(Pose2D(2, 3, math.pi / 2), False, True)))
    back = conv.route_from_path_rows(conv.route_to_rows(r))
    for a, b in zip(r.poses, back.poses):
        assert (a.rotate_here, a.stop_here, bool(a.door_segment)) == (b.rotate_here, b.stop_here, bool(b.door_segment))
        assert b.pose.x == a.pose.x and abs(math.sin(b.pose.yaw - a.pose.yaw)) < 1e-9


def test_smooth_path_becomes_corner_poses():
    pts = [(i * 0.1, 0.0) for i in range(20)] + [(1.9, j * 0.1) for j in range(1, 20)]
    r = conv.route_from_points(pts)
    assert len(r) == 3 and r.poses[1].rotate_here and r.poses[1].stop_here and r.poses[-1].stop_here
    rows = [(x, y, 0.0, 0.0, 1.0) for x, y in pts]  # no flags: the Path-from-another-planner case
    assert len(conv.route_from_path_rows(rows)) == 3


def test_node_modules_import_under_ros2():
    pytest.importorskip("rclpy")
    import importlib
    for m in ("planning.global_planner.node", "planning.local_planner.node"):
        importlib.import_module(m)
