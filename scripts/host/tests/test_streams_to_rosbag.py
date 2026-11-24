"""streams_to_rosbag: the tour streams become a readable bag with every topic populated."""

from __future__ import annotations

import json

import numpy as np
import pytest
import streams_to_rosbag

pytest.importorskip("rosbag2_py")
pytest.importorskip("cv2")


def _fake_streams(tmp_path, n=4):
    directory = tmp_path / "streams"
    frames = directory / "frames"
    frames.mkdir(parents=True)
    rng = np.random.default_rng(0)

    imu_t = np.linspace(0.0, 0.5, n, endpoint=False)
    imu_rows = rng.normal(size=(n, 6)).astype(np.float32)
    imu_gt = np.zeros((n, 13), dtype=np.float32)
    imu_gt[:, 3] = 1.0  # identity quaternion w,x,y,z
    np.savez(directory / "imu.npz", t=imu_t, rows=imu_rows, gt=imu_gt)

    lidar_t = np.array([0.0, 0.2])
    hits = np.array([[1.0, 0.0, 0.4], [0.0, 1.0, 0.4], [50.0, 0.0, 0.4]], dtype=np.float32)  # last one out of range
    lidar_gt = np.zeros((2, 13), dtype=np.float32)
    lidar_gt[:, 3] = 1.0
    extrinsics = {"lidar": {"pos": [0.0, 0.0, 0.35]}, "camera": {"pos": [0.0, 0.0, 0.0]}}
    np.savez(directory / "lidar.npz", t=lidar_t, hits=np.repeat(hits[None], 2, axis=0),
             gt=lidar_gt, extrinsics=json.dumps(extrinsics))

    import cv2

    files = []
    for index in range(n):
        name = f"front_{index:05d}.jpg"
        cv2.imwrite(str(frames / name), np.full((8, 8, 3), index * 20, dtype=np.uint8))
        files.append(name)
    cam_t = np.linspace(0.0, 0.5, n, endpoint=False)
    np.savez(directory / "camera.npz", t=cam_t, files=np.asarray(files), gt=imu_gt,
             intrinsics=json.dumps({"width": 8, "height": 8, "fx": 6.0, "fy": 6.0, "cx": 4.0, "cy": 4.0}),
             extrinsics=json.dumps(extrinsics))
    return directory


def test_conversion_populates_every_topic_and_reads_back(tmp_path):
    streams = _fake_streams(tmp_path)
    out = tmp_path / "bag"
    assert streams_to_rosbag.main(["--streams", str(streams), "--out", str(out)]) == 0
    again = streams_to_rosbag.read_back(out)
    assert again["timestamps_monotonic"] is True
    assert again["topics"] == {
        "/imu/data": 4, "/lidar/points": 2, "/camera/image_raw": 4, "/ground_truth/odometry": 4}
    # the out-of-range point is dropped before it reaches the cloud
    import rosbag2_py

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(out), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr",
                                            output_serialization_format="cdr"))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/lidar/points":
            from rclpy.serialization import deserialize_message
            from sensor_msgs.msg import PointCloud2

            msg = deserialize_message(data, PointCloud2)
            assert msg.width == 2
            break


def test_camera_less_streams_convert_without_a_camera_topic(tmp_path):
    streams = _fake_streams(tmp_path)
    (streams / "camera.npz").unlink()
    import shutil

    shutil.rmtree(streams / "frames")
    out = tmp_path / "bag_nocam"
    assert streams_to_rosbag.main(["--streams", str(streams), "--out", str(out)]) == 0
    again = streams_to_rosbag.read_back(out)
    assert "/camera/image_raw" not in again["topics"]
    assert again["topics"]["/imu/data"] == 4
    assert again["topics"]["/ground_truth/odometry"] == 4


def test_velodyne_layout_has_intensity_and_time_fields(tmp_path):
    streams = _fake_streams(tmp_path)
    out = tmp_path / "bag_v"
    assert streams_to_rosbag.main(["--streams", str(streams), "--out", str(out), "--point-layout",
                                   "velodyne"]) == 0
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(out), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr",
                                            output_serialization_format="cdr"))
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == "/lidar/points":
            msg = deserialize_message(data, PointCloud2)
            assert [f.name for f in msg.fields] == ["x", "y", "z", "intensity", "ring", "time"]
            assert msg.point_step == 24
            assert msg.fields[4].datatype == 4  # UINT16
            return
    raise AssertionError("no lidar message in the bag")


def test_missing_timestamps_are_rejected(tmp_path):
    streams = _fake_streams(tmp_path)
    with np.load(streams / "imu.npz") as data:
        rows, gt = data["rows"], data["gt"]
    np.savez(streams / "imu.npz", rows=rows, gt=gt)  # old format: no sim-time stamps
    with pytest.raises(SystemExit, match="no sim-time"):
        streams_to_rosbag.load_streams(streams)
