"""bag_trajectory: odometry poses come out of a bag in stamp order."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rosbag2_py")

import bag_trajectory


def _make_bag(directory):
    import rosbag2_py
    from geometry_msgs.msg import Pose, PoseWithCovariance, Quaternion
    from nav_msgs.msg import Odometry
    from rclpy.serialization import serialize_message

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(directory), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr",
                                            output_serialization_format="cdr"))
    writer.create_topic(rosbag2_py.TopicMetadata(id=0, name="/odometry", type="nav_msgs/msg/Odometry",
                                                 serialization_format="cdr"))
    for i in range(5):
        msg = Odometry()
        msg.pose = PoseWithCovariance(pose=Pose())
        msg.pose.pose.position.x = float(i)
        msg.pose.pose.position.y = float(2 * i)
        msg.pose.pose.orientation = Quaternion(w=1.0)
        writer.write("/odometry", serialize_message(msg), int((0.1 + 0.02 * i) * 1e9))
    writer.close()


def test_extracts_positions_in_order(tmp_path):
    bag = tmp_path / "bag"
    _make_bag(bag)
    out = bag_trajectory.extract(str(bag), "/odometry")
    assert out["topic"] == "/odometry"
    assert len(out["t"]) == 5
    assert np.allclose(out["pos"][:, 0], np.arange(5))
    assert np.all(np.diff(out["t"]) > 0)
    path = tmp_path / "odom.npz"
    bag_trajectory.save(out, str(path))
    with np.load(path) as data:
        assert data["pos"].shape == (5, 3)
