#!/usr/bin/env python3
"""Convert a house-tour stream directory (npz + JPEG frames) into a ROS 2 bag for the SLAM backends.

The tour records ``streams/imu.npz``, ``streams/lidar.npz``, ``streams/camera.npz`` and ``streams/frames/*.jpg``
(see ``scripts/house_tour.py``). FAST-LIO2 and ORB-SLAM3 want a bag, not npz, so this writes one with the ROS 2
package already present in the project environment (``rosbag2_py`` + ``rclpy.serialization``; no extra install):

* ``/imu/data``          sensor_msgs/Imu, body-frame linear acceleration and angular rate
* ``/lidar/points``      sensor_msgs/PointCloud2 (x,y,z float32), points transformed from world into the LiDAR frame
* ``/camera/image_raw``  sensor_msgs/Image rgb8, decoded from the recorded JPEG frames
* ``/ground_truth/odometry`` nav_msgs/Odometry (position + orientation + body twist), one row per stream sample

Every stamp is the tour's sim time, so the bag is self-consistent with the replay. After writing it re-opens the bag
and checks the message counts and non-decreasing timestamps -- a bag that cannot be read back is not reported as a
success. Nothing here needs a GPU; it runs on a CPU VM or locally.

Usage::

    python3 scripts/host/streams_to_rosbag.py --streams outputs/scratch/tours/house_seed0/streams \
        --out outputs/scratch/tours/house_seed0/bag [--image-every 1] [--max-range 30]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

TOPICS = {
    "/imu/data": "sensor_msgs/msg/Imu",
    "/lidar/points": "sensor_msgs/msg/PointCloud2",
    "/camera/image_raw": "sensor_msgs/msg/Image",
    "/ground_truth/odometry": "nav_msgs/msg/Odometry",
}


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_streams(directory: Path) -> dict:
    directory = Path(directory)
    out: dict = {}
    for name in ("imu", "lidar", "camera"):
        path = directory / f"{name}.npz"
        if not path.is_file():
            if name == "camera":
                out[name] = None  # the tour can record LiDAR/IMU only (--no-camera-stream)
                continue
            raise SystemExit(f"streams_to_rosbag: missing {path}")
        with np.load(path, allow_pickle=True) as data:
            out[name] = {k: data[k] for k in data.files}
    out["dir"] = directory
    for name in ("imu", "lidar"):
        if "t" not in out[name]:
            raise SystemExit(f"streams_to_rosbag: {name}.npz has no sim-time 't' array; re-record with the "
                             "current scripts/house_tour.py (it stamps every sample)")
        t = np.asarray(out[name]["t"], dtype=np.float64)
        if t.size > 1 and np.any(np.diff(t) < 0):
            raise SystemExit(f"streams_to_rosbag: {name} timestamps are not monotonic")
    return out


def _stamp(seconds: float):
    from builtin_interfaces.msg import Time

    whole = math.floor(seconds)
    return Time(sec=whole, nanosec=round((seconds - whole) * 1e9) % 1_000_000_000)


def _header(seconds: float, frame: str):
    from std_msgs.msg import Header

    return Header(stamp=_stamp(seconds), frame_id=frame)


def _yaw_pitch_roll(q: np.ndarray):
    w, x, y, z = (float(v) for v in q)
    return (math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
            math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def imu_message(t, row, gt, frame="base_link"):
    from geometry_msgs.msg import Quaternion, Vector3
    from sensor_msgs.msg import Imu

    msg = Imu()
    msg.header = _header(t, frame)
    msg.orientation = Quaternion(x=float(gt[4]), y=float(gt[5]), z=float(gt[6]), w=float(gt[3]))
    msg.angular_velocity = Vector3(x=float(row[3]), y=float(row[4]), z=float(row[5]))
    msg.linear_acceleration = Vector3(x=float(row[0]), y=float(row[1]), z=float(row[2]))
    # no covariances recorded: mark them unknown rather than pretending to a precision
    msg.orientation_covariance[0] = msg.angular_velocity_covariance[0] = msg.linear_acceleration_covariance[0] = -1.0
    return msg


LIDAR_SCAN_PERIOD_S = 0.1  # the dense LiDAR is recorded at 10 Hz (house_tour.LIDAR_RATE_HZ)


def lidar_message(t, hits, gt, extrinsics, frame="lidar", max_range=30.0, layout="xyz"):
    """PointCloud2 in the LiDAR frame. ``layout='velodyne'`` adds the intensity/time fields the FAST-LIO family's
    velodyne preprocessor reads (time 0 = one stamp per scan; our synthetic scan has no per-point timing)."""
    from sensor_msgs.msg import PointCloud2, PointField

    rot = quat_wxyz_to_matrix(np.asarray(gt[3:7]))
    offset = np.asarray(extrinsics.get("lidar", {}).get("pos", [0.0, 0.0, 0.0]), dtype=np.float64)
    points = np.asarray(hits, dtype=np.float64).reshape(-1, 3)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    local = (points - np.asarray(gt[0:3])) @ rot - offset
    ranges = np.linalg.norm(local, axis=1)
    keep = (ranges > 0.05) & (ranges <= max_range)
    local = local[keep]
    # per-point timing: the scan is built channel-major over 180 azimuth steps (32 x 180), so the azimuth index is
    # i % 180 and the sweep takes one scan period. FAST-LIO2's preprocessor uses this time field for deskew.
    point_index = np.nonzero(finite)[0][keep]

    msg = PointCloud2()
    msg.header = _header(t, frame)
    msg.height = 1
    msg.width = int(local.shape[0])
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    if layout == "velodyne":
        # velodyne_ros::Point is {float x,y,z,intensity; uint16 ring; float time} -- the FAST-LIO preprocessor
        # demands the exact `ring` field and refuses the cloud without it ("Failed to find exact match for field
        # 'ring'"). Fields and offsets must match the struct, so point_step is 24 with ring at 16 and time at 20.
        fields += [
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
            PointField(name="ring", offset=16, datatype=PointField.UINT16, count=1),
            PointField(name="time", offset=20, datatype=PointField.FLOAT32, count=1),
        ]
        cloud = np.zeros(local.shape[0], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                                ("intensity", "<f4"), ("ring", "<u2"), ("time", "<f4")])
        cloud["x"], cloud["y"], cloud["z"] = local[:, 0], local[:, 1], local[:, 2]
        # 32 channels x 180 azimuth steps, channel-major: the ring index is the channel of each ray
        cloud["ring"] = (point_index // 180) % 32
        cloud["time"] = ((point_index % 180) / 180.0 * LIDAR_SCAN_PERIOD_S).astype(np.float32)
        msg.point_step = 24
    else:
        cloud = local.astype(np.float32)
        msg.point_step = 4 * len(fields)
    msg.fields = fields
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = cloud.tobytes() if layout == "velodyne" else np.ascontiguousarray(cloud.astype(np.float32)).tobytes()
    return msg


def decode_jpeg(jpeg_bytes: bytes) -> np.ndarray:
    """RGB uint8 image from JPEG bytes; imageio on the pod, OpenCV where only that is installed."""
    try:
        import imageio.v2 as imageio

        return np.asarray(imageio.imread(io.BytesIO(jpeg_bytes)))
    except ModuleNotFoundError:
        import cv2

        bgr = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("could not decode the JPEG frame") from None
        return bgr[..., ::-1]


def image_message(t, jpeg_bytes: bytes, frame="camera_optical"):
    from sensor_msgs.msg import Image

    array = decode_jpeg(jpeg_bytes)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    array = np.ascontiguousarray(array[..., :3].astype(np.uint8))
    msg = Image()
    msg.header = _header(t, frame)
    msg.height, msg.width = int(array.shape[0]), int(array.shape[1])
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = array.tobytes()
    return msg


def odometry_message(t, gt, frame="map", child="base_link"):
    from geometry_msgs.msg import Quaternion, Vector3
    from nav_msgs.msg import Odometry

    msg = Odometry()
    msg.header = _header(t, frame)
    msg.child_frame_id = child
    msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = (
        float(gt[0]), float(gt[1]), float(gt[2]))
    msg.pose.pose.orientation = Quaternion(x=float(gt[4]), y=float(gt[5]), z=float(gt[6]), w=float(gt[3]))
    rot = quat_wxyz_to_matrix(np.asarray(gt[3:7]))
    vel_body = np.asarray(gt[7:10], dtype=np.float64) @ rot
    twist_body = np.asarray(gt[10:13], dtype=np.float64) @ rot
    msg.twist.twist.linear = Vector3(x=float(vel_body[0]), y=float(vel_body[1]), z=float(vel_body[2]))
    msg.twist.twist.angular = Vector3(x=float(twist_body[0]), y=float(twist_body[1]), z=float(twist_body[2]))
    return msg


def write_bag(streams: dict, out: Path, *, image_every: int = 1, max_range: float = 30.0,
              point_layout: str = "xyz") -> dict:
    import rosbag2_py
    from rclpy.serialization import serialize_message

    out = Path(out)
    if out.exists():
        import shutil

        shutil.rmtree(out)
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(out), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr",
                                            output_serialization_format="cdr"))
    active = {topic: kind for topic, kind in TOPICS.items()
              if streams["camera"] is not None or topic != "/camera/image_raw"}
    for index, (topic, kind) in enumerate(active.items()):
        writer.create_topic(rosbag2_py.TopicMetadata(id=index, name=topic, type=kind,
                                                     serialization_format="cdr"))

    counts = {topic: 0 for topic in active}
    extrinsics = json.loads(str(streams["lidar"].get("extrinsics", "{}")))

    imu = streams["imu"]
    for t, row, gt in zip(imu["t"], imu["rows"], imu["gt"]):
        msg = imu_message(float(t), row, gt)
        writer.write("/imu/data", serialize_message(msg), round(float(t) * 1e9))
        counts["/imu/data"] += 1

    lidar = streams["lidar"]
    for t, hits, gt in zip(lidar["t"], lidar["hits"], lidar["gt"]):
        msg = lidar_message(float(t), hits, gt, extrinsics, max_range=max_range, layout=point_layout)
        writer.write("/lidar/points", serialize_message(msg), round(float(t) * 1e9))
        counts["/lidar/points"] += 1

    camera = streams["camera"]
    if camera is not None:
        frames_dir = Path(streams["dir"]) / "frames"
        for index, (t, name, gt) in enumerate(zip(camera["t"], camera["files"], camera["gt"])):
            if index % max(1, image_every):
                continue
            path = frames_dir / str(name)
            if not path.is_file():
                raise SystemExit(f"streams_to_rosbag: frame {path} is missing")
            msg = image_message(float(t), path.read_bytes())
            writer.write("/camera/image_raw", serialize_message(msg), round(float(t) * 1e9))
            counts["/camera/image_raw"] += 1

    # ground truth goes out at the IMU rate (always present), so a camera-less bag still carries the reference
    for t, gt in zip(imu["t"], imu["gt"]):
        msg = odometry_message(float(t), gt)
        writer.write("/ground_truth/odometry", serialize_message(msg), round(float(t) * 1e9))
        counts["/ground_truth/odometry"] += 1

    writer.close()
    return {"out": str(out), "counts": counts, "topics": TOPICS}


def read_back(directory: Path) -> dict:
    """Re-open the bag and return per-topic counts plus the timestamp monotonicity verdict."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(directory), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr",
                                            output_serialization_format="cdr"))
    topics = {t.name: (t.type, get_message(t.type)) for t in reader.get_all_topics_and_types()}
    counts: dict[str, int] = {name: 0 for name in topics}
    last: dict[str, int] = {}
    monotonic = True
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        counts[topic] = counts.get(topic, 0) + 1
        deserialize_message(data, topics[topic][1])
        if topic in last and stamp < last[topic]:
            monotonic = False
        last[topic] = stamp
    return {"topics": counts, "types": {k: v[0] for k, v in topics.items()}, "timestamps_monotonic": monotonic}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--streams", required=True, help="tour streams/ directory")
    parser.add_argument("--out", required=True, help="bag output directory (replaced if it exists)")
    parser.add_argument("--image-every", type=int, default=1, help="keep every Nth camera frame")
    parser.add_argument("--max-range", type=float, default=30.0)
    parser.add_argument("--point-layout", default="xyz", choices=["xyz", "velodyne"],
                        help="velodyne adds intensity/time fields for the FAST-LIO family")
    parser.add_argument("--skip-check", action="store_true")
    args = parser.parse_args(argv)

    streams = load_streams(Path(args.streams))
    summary = write_bag(streams, Path(args.out), image_every=args.image_every, max_range=args.max_range,
                        point_layout=args.point_layout)
    if not args.skip_check:
        summary["read_back"] = read_back(Path(args.out))
        if not summary["read_back"]["timestamps_monotonic"]:
            print("streams_to_rosbag: read-back timestamps are not monotonic", file=sys.stderr)
            return 1
        empty = [k for k, v in summary["read_back"]["topics"].items() if v == 0]
        if empty:
            print(f"streams_to_rosbag: empty topics after read-back: {empty}", file=sys.stderr)
            return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
