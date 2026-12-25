"""Synthetic HDF5 generator matching the real Isaac Lab pick_place recorder layout (test-only).

Default ``layout="real"`` mirrors the box HDF5 structure measured on the real dataset:
  initial_state/rigid_object/<asset>/root_pose (1,7) + root_velocity
  initial_state/articulation/robot/{root_pose,joint_position,joint_velocity,root_velocity}
  states/rigid_object/<asset>/root_pose (T,7) + root_velocity
  states/articulation/robot/{root_pose,joint_position,joint_velocity,root_velocity} (T,..)
  obs/{joint_pos,joint_vel,eef_pos,eef_quat,gripper_pos,actions}
  camera_obs/{wrist_cam_rgb,wrist_cam_depth}
  actions (T,7)
``layout="legacy"`` keeps the older flat root_pos/root_quat fixture for backward-compat tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from policy.manipulation.datasets.obs_spec import selected_camera_resolution

DEFAULT_COUNTS = (4, 5, 6)
ROBOT_BASE_POSE = np.asarray([1.5, -2.6, 0.335, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _rgb_frames(ep: int, n: int, channel_offset: int, h: int | None = None, w: int | None = None) -> np.ndarray:
    h = selected_camera_resolution() if h is None else int(h)
    w = selected_camera_resolution() if w is None else int(w)
    frames = np.empty((n, h, w, 3), dtype=np.uint8)
    for t in range(n):
        frame = np.empty((h, w, 3), dtype=np.uint8)
        # Distinct per-channel values (RGB order is perceptible) and per-frame variation.
        frame[..., 0] = (20 + 15 * ep + 7 * t + channel_offset) % 256
        frame[..., 1] = (60 + 10 * t + 3 * ep + channel_offset) % 256
        frame[..., 2] = (120 + 20 * ep + 5 * t + channel_offset) % 256
        frames[t] = frame
    return frames


def write_synthetic_hdf5(
    path: str | Path,
    counts: tuple[int, ...] = DEFAULT_COUNTS,
    *,
    layout: str = "real",
    resolution: int | None = None,
) -> Path:
    """Write a multi-episode HDF5 with data/demo_N in the real (default) or legacy layout."""
    if layout not in ("real", "legacy"):
        raise ValueError(f"layout must be 'real' or 'legacy', got {layout!r}")
    h5py = __import__("h5py")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    resolution = selected_camera_resolution() if resolution is None else int(resolution)
    rng = np.random.default_rng(7)
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps(
            {
                "env_name": "go2_arx5_kitchen_pick_and_place",
                "type": 2,
                "sim_args": {"dt": 0.01, "decimation": 5, "render_interval": 2, "num_envs": 1},
            }
        )
        for ep, n in enumerate(counts):
            demo = data.create_group(f"demo_{ep}")
            demo.attrs["success"] = True
            demo.attrs["strict_success"] = True
            demo.attrs["data_source"] = "scripted"
            demo.attrs["predicate_version"] = "pick_place_strict_v1"
            demo.attrs["num_samples"] = n
            demo.attrs["task"] = "pick up the cube and place it on the plate"
            actions = rng.normal(0.0, 0.1, size=(n, 7)).astype(np.float32)
            actions[:, 6] = np.where(np.arange(n) < n // 2, 1.0, -1.0)
            demo.create_dataset("actions", data=actions)
            obs = demo.create_group("obs")
            joint_pos = rng.normal(0.0, 0.05, size=(n, 20)).astype(np.float32)
            joint_pos[:, 8] = 0.1 * ep + 0.01 * np.arange(n)  # joint1
            obs.create_dataset("joint_pos", data=joint_pos)
            obs.create_dataset("joint_vel", data=np.zeros((n, 20), dtype=np.float32))
            obs.create_dataset("eef_pos", data=np.tile(np.asarray([0.2 + 0.05 * ep, 0.1, 0.3], np.float32), (n, 1)))
            obs.create_dataset("eef_quat", data=np.tile(np.asarray([0, 0, 0, 1], np.float32), (n, 1)))
            obs.create_dataset("gripper_pos", data=np.full((n, 2), 0.02 + 0.01 * ep, dtype=np.float32))
            obs.create_dataset("actions", data=actions)
            cam = demo.create_group("camera_obs")
            cam.create_dataset("wrist_cam_rgb", data=_rgb_frames(ep, n, 0, resolution, resolution))
            cam.create_dataset(
                "wrist_cam_depth", data=np.ones((n, resolution, resolution, 1), dtype=np.float32)
            )
            init = demo.create_group("initial_state")
            states = demo.create_group("states")
            robot_pose = np.tile(ROBOT_BASE_POSE, (n, 1))
            if layout == "real":
                robot_states = states.create_group("articulation").create_group("robot")
                robot_states.create_dataset("joint_position", data=joint_pos)
                robot_states.create_dataset("joint_velocity", data=np.zeros((n, 20), dtype=np.float32))
                robot_states.create_dataset("root_pose", data=robot_pose)
                robot_states.create_dataset("root_velocity", data=np.zeros((n, 6), dtype=np.float32))
                robot_init = init.create_group("articulation").create_group("robot")
                robot_init.create_dataset("joint_position", data=joint_pos[0:1])
                robot_init.create_dataset("joint_velocity", data=np.zeros((1, 20), dtype=np.float32))
                robot_init.create_dataset("root_pose", data=ROBOT_BASE_POSE[None])
                robot_init.create_dataset("root_velocity", data=np.zeros((1, 6), dtype=np.float32))
                states_rigid = states.create_group("rigid_object")
                init_rigid = init.create_group("rigid_object")
            else:
                robot = init.create_group("robot")
                robot.create_dataset("joint_pos", data=joint_pos[0:1])
                robot.create_dataset("joint_vel", data=np.zeros((1, 20), dtype=np.float32))
                robot_states = states.create_group("robot")
                robot_states.create_dataset("root_pose", data=robot_pose)
                robot_init = robot
                robot_init.create_dataset("root_pose", data=ROBOT_BASE_POSE[None])
                states_rigid = states
                init_rigid = init
            for asset, base, off in (
                ("dex_cube", np.asarray([1.84, -2.50, 0.32]) + 0.03 * ep, 0.0),
                ("go2_arx5_plate", np.asarray([1.82, -2.68, 0.306]) + 0.02 * ep, 0.1),
            ):
                q = np.asarray([0.0, 0.0, np.sin(off / 2.0), np.cos(off / 2.0)], dtype=np.float32)
                pos_series = np.tile(base.astype(np.float32), (n, 1))
                pos_series[:, 2] += 0.001 * np.arange(n)
                quat_series = np.tile(q, (n, 1))
                pose_series = np.concatenate([pos_series, quat_series], axis=1).astype(np.float32)
                st = states_rigid.create_group(asset)
                st.create_dataset("root_pose", data=pose_series)
                st.create_dataset("root_velocity", data=np.zeros((n, 6), dtype=np.float32))
                ini = init_rigid.create_group(asset)
                ini.create_dataset("root_pose", data=pose_series[0:1])
                ini.create_dataset("root_velocity", data=np.zeros((1, 6), dtype=np.float32))
    return path


DRAWER_CAMERA_KEYS = ("wrist_cam_rgb",)


def write_synthetic_drawer_hdf5(
    path: str | Path,
    counts: tuple[int, ...] = (4, 5, 6),
    *,
    resolution: int | None = None,
    data_source: str = "rl_teacher",
    success: bool = True,
) -> Path:
    resolution = selected_camera_resolution() if resolution is None else int(resolution)
    """Write a drawer (articulated_open) HDF5 in the recorded layout: actions (T,7), obs, cameras.

    attrs: data_source=rl_teacher, success, task='open the top drawer'. States are nested
    articulation/{robot,cabinet} blocks like the drawer recorder (unused by vision conversion but
    present for layout fidelity).
    """
    h5py = __import__("h5py")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        for ep, n in enumerate(counts):
            demo = data.create_group(f"demo_{ep}")
            demo.attrs["success"] = bool(success)
            demo.attrs["strict_success"] = bool(success)
            demo.attrs["data_source"] = str(data_source)
            demo.attrs["predicate_version"] = "articulated_open_strict_v1"
            demo.attrs["task"] = "drawer"
            demo.attrs["num_samples"] = n
            actions = rng.normal(0.0, 0.05, size=(n, 7)).astype(np.float32)
            actions[:, 6] = np.where(np.arange(n) < max(1, n // 2), 1.0, -1.0)
            demo.create_dataset("actions", data=actions)
            obs = demo.create_group("obs")
            joint_pos = rng.normal(0.0, 0.02, size=(n, 20)).astype(np.float32)
            joint_pos[:, 8] = 0.15 * ep + 0.01 * np.arange(n)
            obs.create_dataset("joint_pos", data=joint_pos)
            obs.create_dataset("joint_vel", data=np.zeros((n, 20), dtype=np.float32))
            obs.create_dataset("eef_pos", data=np.tile(np.asarray([0.4 + 0.01 * ep, 0.0, 0.3], np.float32), (n, 1)))
            obs.create_dataset("eef_quat", data=np.tile(np.asarray([0.0, 0.0, 0.0, 1.0], np.float32), (n, 1)))
            obs.create_dataset("gripper_pos", data=np.full((n, 2), 0.02 + 0.005 * ep, dtype=np.float32))
            cam = demo.create_group("camera_obs")
            for offset, key in enumerate(DRAWER_CAMERA_KEYS):
                frames = np.empty((n, resolution, resolution, 3), dtype=np.uint8)
                for t in range(n):
                    frames[t, ..., 0] = (30 + 11 * ep + 5 * t + offset * 40) % 256
                    frames[t, ..., 1] = (70 + 7 * t) % 256
                    frames[t, ..., 2] = (140 + 13 * ep + 3 * t) % 256
                cam.create_dataset(key, data=frames)
            for parent_name in ("initial_state", "states"):
                parent = demo.create_group(parent_name)
                art = parent.create_group("articulation")
                robot = art.create_group("robot")
                cabinet = art.create_group("cabinet")
                robot.create_dataset("root_pose", data=np.tile(np.asarray([0, 0, 0, 0, 0, 0, 1], np.float32), (n, 1)))
                robot.create_dataset("joint_position", data=joint_pos)
                robot.create_dataset("joint_velocity", data=np.zeros((n, 20), dtype=np.float32))
                robot.create_dataset("root_velocity", data=np.zeros((n, 6), dtype=np.float32))
                cab_jp = np.zeros((n, 2), dtype=np.float32)
                cab_jp[:, 0] = 0.01 * np.arange(n) + 0.02 * ep
                cabinet.create_dataset("joint_position", data=cab_jp)
                cabinet.create_dataset("joint_velocity", data=np.zeros((n, 2), dtype=np.float32))
                cabinet.create_dataset("root_pose", data=np.tile(np.asarray([0, 0, 0, 0, 0, 0, 1], np.float32), (n, 1)))
                cabinet.create_dataset("root_velocity", data=np.zeros((n, 6), dtype=np.float32))
    return path
