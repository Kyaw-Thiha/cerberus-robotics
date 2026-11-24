#!/usr/bin/env python3
"""Extract a SLAM trajectory from a ROS 2 bag topic into the npz the APE tool reads.

The FAST-LIO2 / ORB-SLAM3 adapters publish ``nav_msgs/Odometry`` (or a pose-stamped topic); this walks a bag, takes
the first cited topic, and writes ``t`` (seconds) + ``pos`` (x y z), dropping rows whose stamps are not increasing.

Usage::

    python3 scripts/host/bag_trajectory.py --bag outputs/scratch/tours/.../flio_bag \\
        --topic /odometry --out outputs/scratch/tours/.../flio_odom.npz
"""

from __future__ import annotations

import argparse

import numpy as np


def extract(bag: str, topic: str | None = None) -> dict:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id="sqlite3"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr",
                                            output_serialization_format="cdr"))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    chosen = topic or next((name for name in types if name.endswith(("odometry", "pose"))), None)
    if chosen is None or chosen not in types:
        raise SystemExit(f"bag_trajectory: no odometry-like topic in {sorted(types)}")
    times: list[float] = []
    poses: list[list[float]] = []
    while reader.has_next():
        name, data, stamp = reader.read_next()
        if name != chosen:
            continue
        msg = deserialize_message(data, types[name])
        pose = msg.pose.pose if hasattr(msg.pose, "pose") else msg.pose
        times.append(stamp / 1e9)
        poses.append([pose.position.x, pose.position.y, pose.position.z])
    if len(times) < 2:
        raise SystemExit(f"bag_trajectory: {chosen} has {len(times)} messages (need >=2)")
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(poses, dtype=np.float64)
    keep = np.concatenate([[True], np.diff(t) > 0])
    return {"topic": chosen, "t": t[keep], "pos": p[keep]}


def save(extracted: dict, path: str) -> None:
    np.savez(path, t=extracted["t"], pos=extracted["pos"], topic=extracted["topic"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--topic", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = extract(args.bag, args.topic)
    save(result, args.out)
    print(f"bag_trajectory: {result['topic']} {len(result['t'])} poses -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
