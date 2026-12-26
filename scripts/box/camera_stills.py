#!/usr/bin/env python3
"""Render stills for every policy camera candidate in ONE env per setup, with pose sequence and depth checks.

The simulator path is UNTESTED IN SIMULATOR; --dry-run and the CPU projections do not import Isaac.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import zlib
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_description.sensors.arm_camera_config import (
    POLICY_CAMERA_CONFIG_PATH,
    CameraMount,
    arm_link_prim_path,
    candidate_camera_specs,
    load_policy_camera_config,
    quat_rotate_xyzw,
)

SETUPS = ("drawer", "pick_place", "floor_pick")
DEFAULT_OUT = "outputs/s25_status/cam/stills"
DEFAULT_CAMERA_CONFIG = str(POLICY_CAMERA_CONFIG_PATH)
DEFAULT_MOTIONS = "policy/manipulation/skills/camera_stills_motions.json"
DRAWER_HANDLE_WORLD_XYZ: tuple[float, float, float] = (0.44350, 0.0, 0.72720)
CAMERA_OPTICS_KEYS = ("focal_length", "focus_distance", "horizontal_aperture", "clipping_range")
DEPTH_TOLERANCE_M = 0.03
ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
GRIPPER_JOINTS = ("joint7", "joint8")
FINGERTIP_LOCAL_XYZ = (0.071, 0.0, 0.0)
POSE_TOLERANCE_JOINT_RAD = 0.01
POSE_TOLERANCE_BASE_M = 0.01
MIN_WARMUP_ROUNDS = 5
GOOD_ROUNDS_NEEDED = 3


def _config(selection: str | None, config_path: str | Path | None = None) -> tuple[dict[str, Any], list[str]]:
    path = Path(config_path or DEFAULT_CAMERA_CONFIG)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    cfg = load_policy_camera_config(path)
    if not selection:
        return cfg, [str(cfg["selected"])]
    names = list(cfg["camera_candidates"]) if str(selection).strip() == "all" else [
        item.strip() for item in str(selection).split(",") if item.strip()
    ]
    unknown = [name for name in names if name not in cfg["camera_candidates"]]
    if unknown:
        raise ValueError(f"{path}: unknown camera candidates {unknown}; available {sorted(cfg['camera_candidates'])}")
    return cfg, names


def load_camera_candidates(
    selection: str | None, config_path: str | Path | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """Candidate camera entries from policy_camera.yaml (``all`` or comma-separated names)."""
    if not selection:
        return []
    cfg, names = _config(selection, config_path)
    return [(name, dict(cfg["camera_candidates"][name])) for name in names]


def _candidate_tiled_spec(
    name: str, entry: dict[str, Any], *, resolution: int | None = None,
    data_types: tuple[str, ...] = ("rgb", "depth"),
) -> dict[str, Any]:
    """Convert one candidate entry into a stills camera spec (prim path derived from parent_link)."""
    parent = str(entry["parent_link"])
    res = int(resolution if resolution is not None else entry["resolution"])
    optics = entry["optics"]
    return {
        "prim_path": arm_link_prim_path(parent) + f"/candidate_{name}",
        "parent_link": parent,
        "pos": tuple(float(v) for v in entry["pos_xyz"]),
        "rot": tuple(float(v) for v in entry["rot_xyzw"]),
        "convention": "ros",
        "height": res,
        "width": res,
        "data_types": list(data_types),
        **{key: (tuple(optics[key]) if key == "clipping_range" else float(optics[key])) for key in CAMERA_OPTICS_KEYS},
    }


@contextmanager
def _candidate_rig_patch(setup: str, specs: dict[str, dict[str, Any]]):
    """Attach all selected candidate cameras to one env built for the setup."""
    if setup == "drawer":
        from policy.manipulation.skills.articulated_open import env_cfg as drawer_env_cfg

        original = drawer_env_cfg.drawer_camera_specs

        def candidate_specs() -> dict[str, dict[str, Any]]:
            return {name: dict(spec) for name, spec in specs.items()}

        drawer_env_cfg.drawer_camera_specs = candidate_specs
        try:
            yield specs
        finally:
            drawer_env_cfg.drawer_camera_specs = original
    else:
        from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb

        original = emb.camera_rig_placeholders

        def candidate_placeholders(rig_spec: Any, robot_xy: Any) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for name, spec in specs.items():
                entry = {
                    "prim_path": spec["prim_path"],
                    "parent_link": spec["parent_link"],
                    "data_types": list(spec["data_types"]),
                    "height": int(spec["height"]),
                    "width": int(spec["width"]),
                    "update_period": 0.0,
                    "mount": CameraMount(tuple(spec["pos"]), tuple(spec["rot"])),
                }
                entry.update({key: spec[key] for key in CAMERA_OPTICS_KEYS})
                out[name] = entry
            return out

        emb.camera_rig_placeholders = candidate_placeholders
        try:
            yield specs
        finally:
            emb.camera_rig_placeholders = original


def _axis_quat(axis: tuple[float, float, float], angle: float) -> tuple[float, float, float, float]:
    half = 0.5 * float(angle)
    s = math.sin(half)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half))


def _body_pose_base(base: dict[str, np.ndarray], body: dict[str, float] | None) -> dict[str, np.ndarray]:
    """Base root pose with a logged body height and roll/pitch; yaw stays from the captured base."""
    pos = np.asarray(base["pos"], dtype=np.float64).copy()
    quat = np.asarray(base["quat"], dtype=np.float64).copy()
    if body is None:
        return {"pos": pos, "quat": quat}
    pos[2] = float(body["height_m"])
    # Log convention (heading frame): R = Rz(yaw) Ry(pitch) Rx(roll).
    q_pitch = _axis_quat((0.0, 1.0, 0.0), float(body["pitch_rad"]))
    q_roll = _axis_quat((1.0, 0.0, 0.0), float(body["roll_rad"]))
    quat = np.asarray(_quat_mul(tuple(quat), _quat_mul(q_pitch, q_roll)), dtype=np.float64)
    return {"pos": pos, "quat": quat}


def _quat_mul(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def camera_world_pose(
    parent_pos: tuple[float, float, float],
    parent_quat_xyzw: tuple[float, float, float, float],
    mount: CameraMount,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """World pose of a camera rigidly mounted on a parent link (xyzw throughout)."""
    offset = quat_rotate_xyzw(parent_quat_xyzw, mount.pos_xyz)
    pos = tuple(float(p) + float(o) for p, o in zip(parent_pos, offset))
    return pos, _quat_mul(parent_quat_xyzw, mount.rot_xyzw)  # type: ignore[arg-type]


def project_point(
    point_world: tuple[float, float, float],
    camera_pos: tuple[float, float, float],
    camera_quat_xyzw: tuple[float, float, float, float],
    resolution: int,
    optics: dict[str, Any],
) -> dict[str, Any]:
    """Project a world point into a square ROS-optical pinhole image (pixel centres at (N-1)/2)."""
    d = tuple(float(p) - float(c) for p, c in zip(point_world, camera_pos))
    right = quat_rotate_xyzw(camera_quat_xyzw, (1.0, 0.0, 0.0))
    down = quat_rotate_xyzw(camera_quat_xyzw, (0.0, 1.0, 0.0))
    forward = quat_rotate_xyzw(camera_quat_xyzw, (0.0, 0.0, 1.0))
    x_cam = sum(a * b for a, b in zip(d, right))
    y_cam = sum(a * b for a, b in zip(d, down))
    z_cam = sum(a * b for a, b in zip(d, forward))
    focal_px = float(optics["focal_length"]) / float(optics["horizontal_aperture"]) * resolution
    center = (resolution - 1) / 2.0
    if z_cam <= 1e-9:
        pixel = None
        in_image = False
    else:
        u = center + focal_px * x_cam / z_cam
        v = center + focal_px * y_cam / z_cam
        pixel = [round(u, 2), round(v, 2)]
        in_image = bool(0.0 <= u < resolution and 0.0 <= v < resolution)
    return {
        "pixel_xy": pixel,
        "depth_m": round(z_cam, 5),
        "in_image": in_image,
        "camera_to_point_m": [round(x_cam, 5), round(y_cam, 5), round(z_cam, 5)],
        "half_fov_deg": round(
            math.degrees(math.atan(float(optics["horizontal_aperture"]) / 2.0 / float(optics["focal_length"]))),
            3,
        ),
    }


def _selected_mount_doc(name: str, entry: dict[str, Any], resolution: int) -> dict[str, Any]:
    spec = _candidate_tiled_spec(name, entry, resolution=resolution)
    return {
        "parent_link": spec["parent_link"],
        "prim_path": spec["prim_path"],
        "resolution": [spec["height"], spec["width"]],
        "mount": {"pos_xyz": list(spec["pos"]), "rot_xyzw": list(spec["rot"])},
        "optics": {key: spec[key] for key in CAMERA_OPTICS_KEYS},
        "field_of_view_deg": list(entry["field_of_view_deg"]),
        "data_sheet_url": entry["data_sheet_url"],
        "housing_size_m": list(entry["housing_size_m"]),
        "mass_kg": float(entry["mass_kg"]),
    }


def _selected_resolution(cfg: dict[str, Any]) -> int:
    return int(cfg["camera_candidates"][cfg["selected"]]["resolution"])


def start_state_plan(
    setup: str, resolution: int | None = None, candidates: str | None = None,
    *, config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Pure start-state geometry and candidate camera descriptors for dry-run/CPU tests."""
    from policy.manipulation.go2_arx5_stack import layout

    cfg, names = _config(candidates, config_path)
    resolution = int(_selected_resolution(cfg) if resolution is None else resolution)
    if setup == "drawer":
        robot_pos = tuple(float(v) for v in layout.ROBOT_BASE_POS)
        target_name = "drawer_handle"
        target_pos = DRAWER_HANDLE_WORLD_XYZ
    elif setup in ("pick_place", "floor_pick"):
        from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb

        if setup == "pick_place":
            opts = emb.KitchenOptions(pick_kind=emb.PICK_KIND_ARENA, pick_object="dex_cube")
        else:
            opts = emb.KitchenOptions(
                pick_kind=emb.PICK_KIND_ARENA, pick_object="dex_cube",
                riser_height_m=0.0, object_height_m=0.06,
            )
        geometry = emb.kitchen_geometry(opts)
        robot_pos = tuple(float(v) for v in geometry["robot_pos"])
        lo, hi = geometry["pick_range_min"], geometry["pick_range_max"]
        resting_z = float(geometry["support_top_z"]) + float(opts.object_height_m) / 2.0
        target_name = "pick_object_centre" if setup == "pick_place" else "floor_object_centre"
        target_pos = (
            round((lo[0] + hi[0]) / 2.0, 5),
            round((lo[1] + hi[1]) / 2.0, 5),
            round(resting_z, 5),
        )
    else:
        raise ValueError(f"unknown setup {setup!r}; expected one of {SETUPS}")
    look_key = {"drawer": "drawer", "pick_place": "pick", "floor_pick": "floor_pick"}[setup]
    return {
        "setup": setup,
        "status": "UNTESTED IN SIMULATOR",
        "look_pose": [float(v) for v in cfg["look_poses"][look_key]],
        "selected": str(cfg["selected"]),
        "robot_pos_xyz": [round(float(v), 5) for v in robot_pos],
        "target_name": target_name,
        "target_world_xyz": [round(float(v), 5) for v in target_pos],
        "camera_candidates": {
            name: _selected_mount_doc(name, cfg["camera_candidates"][name], resolution) for name in names
        },
    }


def write_png(path: str | Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 RGB array as PNG without third-party image libraries."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB, got {arr.shape}")
    height, width, _ = arr.shape
    rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )


def draw_cross(
    rgb: np.ndarray, pixel_xy: list[float] | tuple[float, float] | None, *,
    radius: int = 4, color: tuple[int, int, int] = (255, 0, 0),
) -> np.ndarray:
    """Return a copy of the RGB frame with a small cross at the projected pixel."""
    out = np.asarray(rgb, dtype=np.uint8).copy()
    if pixel_xy is None:
        return out
    u, v = float(pixel_xy[0]), float(pixel_xy[1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return out
    x, y = int(round(u)), int(round(v))
    h, w = out.shape[:2]
    if 0 <= y < h:
        for xx in range(max(0, x - radius), min(w, x + radius + 1)):
            out[y, xx] = color
    if 0 <= x < w:
        for yy in range(max(0, y - radius), min(h, y + radius + 1)):
            out[yy, x] = color
    return out


def make_contact_sheet(
    camera_names: list[str], pose_names: list[str], images: dict[str, dict[str, np.ndarray]]
) -> np.ndarray:
    """Rows = cameras, columns = poses; images[camera][pose] are HxWx3 uint8."""
    if not camera_names or not pose_names:
        raise ValueError("contact sheet needs at least one camera and one pose")
    first = np.asarray(images[camera_names[0]][pose_names[0]], dtype=np.uint8)
    h, w, c = first.shape
    if c != 3:
        raise ValueError(f"contact sheet tiles must be HxWx3, got {first.shape}")
    sheet = np.zeros((len(camera_names) * h, len(pose_names) * w, 3), dtype=np.uint8)
    for r, cam in enumerate(camera_names):
        for col, pose in enumerate(pose_names):
            tile = np.asarray(images[cam][pose], dtype=np.uint8)
            if tile.shape != (h, w, 3):
                raise ValueError(f"contact sheet tile {cam}/{pose} shape {tile.shape} != {(h, w, 3)}")
            sheet[r * h:(r + 1) * h, col * w:(col + 1) * w] = tile
    for r in range(1, len(camera_names)):
        sheet[r * h, :, :] = 255
    for col in range(1, len(pose_names)):
        sheet[:, col * w, :] = 255
    return sheet


# --- simulator data access (Isaac Lab 3.0 only: ProxyArray fields use .torch) -------------------------------
def _proxy_numpy(value: Any) -> np.ndarray:
    """Convert one Lab 3.0 ProxyArray field to numpy through its .torch tensor view."""
    return np.asarray(value.torch.detach().cpu().numpy())


def _data_output_numpy(value: Any) -> np.ndarray:
    return _proxy_numpy(value)


def _scene_entity(scene: Any, name: str) -> Any:
    return scene[name]


def _robot_obj(env: Any) -> Any:
    return env.scene["robot"]


def _body_pose(robot: Any, link: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    # Lab 3.0: root_quat_w and body_quat_w are xyzw.
    if link == "base":
        pos = _proxy_numpy(robot.data.root_pos_w)[0]
        quat = _proxy_numpy(robot.data.root_quat_w)[0]
        return tuple(float(v) for v in pos), tuple(float(v) for v in quat)
    ids, names = robot.find_bodies(link, preserve_order=True)
    if not len(ids):
        raise RuntimeError(f"robot has no body {link!r}; bodies={list(names)}")
    idx = int(ids[0])
    pos = _proxy_numpy(robot.data.body_pos_w)[0, idx]
    quat = _proxy_numpy(robot.data.body_quat_w)[0, idx]
    return tuple(float(v) for v in pos), tuple(float(v) for v in quat)


def _body_point(
    robot: Any, link: str, local_xyz: tuple[float, float, float]
) -> tuple[float, float, float]:
    pos, quat = _body_pose(robot, link)
    off = quat_rotate_xyzw(quat, local_xyz)
    return tuple(float(p) + float(o) for p, o in zip(pos, off))  # type: ignore[return-value]


def _joint_names(robot: Any) -> list[str]:
    return [str(name) for name in robot.data.joint_names]


def _capture_base(robot: Any) -> dict[str, np.ndarray]:
    return {
        "pos": _proxy_numpy(robot.data.root_pos_w)[0].copy(),
        "quat": _proxy_numpy(robot.data.root_quat_w)[0].copy(),
    }


def _default_joint_positions(robot: Any) -> np.ndarray:
    return _proxy_numpy(robot.data.joint_pos)[0].copy()


def _full_joint_targets(robot: Any, defaults: np.ndarray, motion: dict[str, Any]) -> np.ndarray:
    names = _joint_names(robot)
    index = {name: i for i, name in enumerate(names)}
    missing = [name for name in (*ARM_JOINTS, *GRIPPER_JOINTS) if name not in index]
    if missing:
        raise RuntimeError(f"robot missing joints {missing}; has {names}")
    out = defaults.copy()
    for name, value in zip((*ARM_JOINTS, *GRIPPER_JOINTS), (*motion["joint_targets_rad"], *motion["gripper_m"])):
        out[index[name]] = float(value)
    return out


def _capture_object_pose(obj: Any) -> dict[str, np.ndarray]:
    return {
        "pos": _proxy_numpy(obj.data.root_pos_w)[0].copy(),
        "quat": _proxy_numpy(obj.data.root_quat_w)[0].copy(),
    }


def _write_state(
    robot: Any, env_ids: Any, joint_targets: np.ndarray, base: dict[str, np.ndarray],
    object_obj: Any | None, object_pose: dict[str, np.ndarray] | None,
) -> None:
    import torch

    device = robot.device
    root_pose = torch.as_tensor(
        np.concatenate([base["pos"], base["quat"]]).astype(np.float32)[None, :], dtype=torch.float32, device=device
    )
    root_vel = torch.zeros((1, 6), dtype=torch.float32, device=device)
    joint_pos = torch.as_tensor(joint_targets.astype(np.float32)[None, :], dtype=torch.float32, device=device)
    joint_vel = torch.zeros_like(joint_pos)
    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
    robot.set_joint_position_target(joint_pos, env_ids=env_ids)
    if object_obj is not None and object_pose is not None:
        obj_pose = torch.as_tensor(
            np.concatenate([object_pose["pos"], object_pose["quat"]]).astype(np.float32)[None, :],
            dtype=torch.float32, device=device,
        )
        obj_vel = torch.zeros((1, 6), dtype=torch.float32, device=device)
        object_obj.write_root_pose_to_sim_index(root_pose=obj_pose, env_ids=env_ids)
        object_obj.write_root_velocity_to_sim_index(root_velocity=obj_vel, env_ids=env_ids)


def _grab_frames(env: Any, names: list[str], resolution: int) -> dict[str, dict[str, np.ndarray]]:
    from common.cerberus_description.sensors.camera_proof import first_env_frame, rgb_to_uint8

    out: dict[str, dict[str, np.ndarray]] = {}
    for name in names:
        sensor = _scene_entity(env.scene, name)
        output = sensor.data.output
        rgb_raw = _data_output_numpy(output["rgb"])
        rgb = rgb_to_uint8(first_env_frame(rgb_raw))
        if rgb.shape != (resolution, resolution, 3):
            raise ValueError(f"stills camera {name!r} RGB shape {rgb.shape} != {(resolution, resolution, 3)}")
        depth_raw = _data_output_numpy(output["depth"])
        depth = np.asarray(first_env_frame(depth_raw), dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.shape != (resolution, resolution):
            raise ValueError(f"stills camera {name!r} depth shape {depth.shape} != {(resolution, resolution)}")
        out[name] = {"rgb": np.ascontiguousarray(rgb), "depth": depth}
    return out


def _warm_up_pose(
    env: Any, robot: Any, object_obj: Any | None, object_pose: dict[str, np.ndarray] | None,
    joint_targets: np.ndarray, base: dict[str, np.ndarray], names: list[str], resolution: int,
    *, max_rounds: int = 30, min_rounds: int = MIN_WARMUP_ROUNDS, hold: int = GOOD_ROUNDS_NEEDED,
) -> tuple[dict[str, dict[str, np.ndarray]], int]:
    import torch
    from policy.locomotion.eval.body_videos import _frame_is_flat

    env_ids = torch.tensor([0], dtype=torch.long, device=robot.device)
    history = {name: deque(maxlen=hold) for name in names}
    frames: dict[str, dict[str, np.ndarray]] = {}
    for round_index in range(1, max(1, int(max_rounds)) + 1):
        _write_state(robot, env_ids, joint_targets, base, object_obj, object_pose)
        env.sim.step(render=False)
        _write_state(robot, env_ids, joint_targets, base, object_obj, object_pose)
        env.sim.forward()
        env.scene.update(dt=float(env.physics_dt))
        env.sim.render()
        frames = _grab_frames(env, names, resolution)
        for name in names:
            history[name].append(_frame_is_flat(frames[name]["rgb"]))
        all_good = all(len(history[name]) == hold and not any(history[name]) for name in names)
        if round_index >= int(min_rounds) and all_good:
            return frames, round_index
    return frames, int(max_rounds)


def _pose_error(robot: Any, joint_targets: np.ndarray, base: dict[str, np.ndarray]) -> dict[str, Any]:
    actual_joints = _proxy_numpy(robot.data.joint_pos)[0]
    actual_base = _proxy_numpy(robot.data.root_pos_w)[0]
    joint_error = float(np.max(np.abs(actual_joints - joint_targets)))
    base_error = float(np.linalg.norm(actual_base - base["pos"]))
    return {
        "max_joint_error_rad": round(joint_error, 6),
        "base_position_error_m": round(base_error, 6),
        "pose_ok": bool(joint_error <= POSE_TOLERANCE_JOINT_RAD and base_error <= POSE_TOLERANCE_BASE_M),
    }


def _depth_check(depth: np.ndarray, projection: dict[str, Any], resolution: int) -> dict[str, Any]:
    pixel = projection.get("pixel_xy")
    expected = projection.get("depth_m")
    out = {"depth_image_m": None, "expected_depth_m": expected, "depth_abs_error_m": None,
           "visible_by_depth": False}
    if not projection.get("in_image") or pixel is None or expected is None:
        return out
    u, v = int(round(float(pixel[0]))), int(round(float(pixel[1])))
    if not (0 <= u < resolution and 0 <= v < resolution):
        return out
    value = float(depth[v, u])
    out["depth_px"] = [u, v]
    if not math.isfinite(value):
        return out
    out["depth_image_m"] = round(value, 5)
    out["depth_abs_error_m"] = round(abs(value - float(expected)), 5)
    out["visible_by_depth"] = bool(abs(value - float(expected)) <= DEPTH_TOLERANCE_M)
    return out


def _render_pose_views(
    env: Any, setup: str, pose: dict[str, Any], names: list[str], specs: dict[str, dict[str, Any]],
    frames: dict[str, dict[str, np.ndarray]], resolution: int, target_getter: Any,
    out_dir: Path, *, flat: dict[str, bool],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    robot = _robot_obj(env)
    target_name, target_pos = target_getter(pose["name"])
    target_pos = (float(target_pos[0]), float(target_pos[1]), float(target_pos[2]))
    tips = {link: _body_point(robot, link, FINGERTIP_LOCAL_XYZ) for link in ("link7", "link8")}
    pose_doc: dict[str, Any] = {
        "joint_targets_rad": pose["joint_targets_rad"], "gripper_m": pose["gripper_m"],
        "target_name": target_name, "target_world_xyz": [round(v, 5) for v in target_pos],
        "fingertips": {}, "target": {}, "images": {},
        "cube_in_hand": False,
    }
    marked: dict[str, np.ndarray] = {}
    for name in names:
        spec = specs[name]
        ppos, pquat = _body_pose(robot, str(spec["parent_link"]))
        mount = CameraMount(tuple(spec["pos"]), tuple(spec["rot"]))
        cpos, cquat = camera_world_pose(ppos, pquat, mount)
        optics = {key: spec[key] for key in CAMERA_OPTICS_KEYS}
        projection = project_point(target_pos, cpos, cquat, resolution, optics)
        projection.update(_depth_check(frames[name]["depth"], projection, resolution))
        projection["flat"] = bool(flat[name])
        pose_doc["target"][name] = projection
        for link, world in tips.items():
            entry = {"world_xyz": [round(v, 5) for v in world],
                     **project_point(world, cpos, cquat, resolution, optics)}
            pose_doc["fingertips"].setdefault(link, {})[name] = entry
        pose_doc["images"][name] = {
            "rgb": str(out_dir / f"{setup}_{name}_{pose['name']}.png"),
            "cross": str(out_dir / f"{setup}_{name}_{pose['name']}_cross.png"),
            "flat": bool(flat[name]),
        }
        marked[name] = draw_cross(frames[name]["rgb"], projection.get("pixel_xy"))
    return pose_doc, marked


def _load_motions(path: str | Path | None, setup: str) -> list[dict[str, Any]]:
    p = Path(path or DEFAULT_MOTIONS)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    if not p.is_file():
        raise FileNotFoundError(f"stills motion pose file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data.get("setups", {}).get(setup) if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError(f"{p}: setups.{setup} must be a non-empty list of poses")
    out = []
    for item in items:
        q = item.get("joint_targets_rad")
        g = item.get("gripper_m")
        if not isinstance(q, (list, tuple)) or len(q) != 6:
            raise ValueError(f"{p}: {setup} pose {item.get('name')!r} joint_targets_rad must have 6 values")
        if not isinstance(g, (list, tuple)) or len(g) != 2:
            raise ValueError(f"{p}: {setup} pose {item.get('name')!r} gripper_m must have 2 values")
        body = item.get("body")
        if body is not None:
            if not isinstance(body, dict):
                raise ValueError(f"{p}: {setup} pose {item.get('name')!r} body must be a mapping")
            missing = [key for key in ("height_m", "roll_rad", "pitch_rad") if key not in body]
            if missing:
                raise ValueError(f"{p}: {setup} pose {item.get('name')!r} body missing {missing}")
            body = {key: float(body[key]) for key in ("height_m", "roll_rad", "pitch_rad")}
            if not all(math.isfinite(v) for v in body.values()):
                raise ValueError(f"{p}: {setup} pose {item.get('name')!r} body values must be finite")
        out.append({"name": str(item.get("name", f"pose{len(out)}")),
                    "joint_targets_rad": [float(v) for v in q], "gripper_m": [float(v) for v in g],
                    "body": body})
    return out


def _build_drawer_env(out_dir: Path, resolution: int, seed: int, device: str) -> tuple[Any, None]:
    from policy.manipulation.skills.articulated_open import env_cfg as drawer_env_cfg
    from policy.manipulation.skills.articulated_open import register
    from scripts.box_g import record_teacher_rollouts as rec

    if int(resolution) != int(drawer_env_cfg.DRAWER_CAMERA_RESOLUTION):
        raise ValueError(f"drawer cameras are {drawer_env_cfg.DRAWER_CAMERA_RESOLUTION}px; got {resolution}")
    effective_path, effective_cfg = rec.prepare_effective_teacher_config(None, out_dir / "teacher_effective.yaml")
    rec_args = argparse.Namespace(
        checkpoint="stills", out=str(out_dir / "stills_dummy.hdf5"), task="drawer",
        num_rollouts=1, num_envs=1, steps=1, seed=int(seed), leg_models=None,
        teacher_config=str(effective_path), device=device,
    )
    register.register_all()
    env, _env_cfg = rec._create_env(rec_args, num_envs=1, effective_cfg_path=effective_path, effective_cfg=effective_cfg)
    return env, None


def _build_pick_place_env(
    out_dir: Path, resolution: int, seed: int, device: str, *, floor: bool = False, app: Any = None
) -> tuple[Any, Any, str, str]:
    import tempfile

    import gymnasium as gym

    import scripts.arena_mimic_go2_arx5 as rec
    from policy.manipulation.eval import sim_runner as sr

    sr._install_offline_floorplan_fallback()
    tmp_out = Path(tempfile.mkdtemp(prefix="cerberus-stills-"))
    argv = [
        "record", "--headless", "--overwrite", "--pick_kind", "arena", "--pick_object", "dex_cube",
        "--num_envs", "1", "--num_demos", "1", "--max_attempts", "1",
        "--output", str(tmp_out / "stills.hdf5"), "--seed", str(seed), "--device", device,
        "--enable_cameras", "--camera_resolution", str(resolution),
        "--hold_mode", "as_run", "--max_episode_steps", "20",
    ]
    if floor:
        argv += ["--riser_height_m", "0", "--object_height_m", "0.06"]
    rec_args = rec.build_parser().parse_args(argv)
    plan = rec.resolve_plan(rec_args)
    rec.registry.get_backend(rec.BACKEND).prepare_scene_env(plan["scene_id"])
    if app is None:
        app = rec._launch_app(rec_args)
    rec._purge_leaked_isaaclab_assets()
    rec.registry.get_backend(rec.BACKEND).register_embodiment(rec.GO2_ARX5_EMBODIMENT)
    name, env_cfg, _kwargs = rec._compose_env(rec_args, mimic=True)
    env = gym.make(name, cfg=env_cfg).unwrapped
    pick_name = rec.emb.pick_entity_name(rec.emb.options_from_namespace(rec_args))
    plate_name = rec.emb.PLATE_NAME
    return env, app, pick_name, plate_name


def _target_provider(env: Any, setup: str, pick_name: str | None, plate_name: str | None):
    if setup == "drawer":
        handle = _proxy_numpy(env.cabinet_frame.data.target_pos_w)[0, 0]
        return lambda _pose: ("drawer_handle", tuple(float(v) for v in handle))
    if setup == "pick_place":
        obj = _scene_entity(env.scene, pick_name)
        plate = _scene_entity(env.scene, plate_name)
        def pick_target(pose_name: str):
            if pose_name == "place":
                p = _proxy_numpy(plate.data.root_pos_w)[0]
                return "place_goal", tuple(float(v) for v in p)
            p = _proxy_numpy(obj.data.root_pos_w)[0]
            return "object_centre", tuple(float(v) for v in p)
        return pick_target
    obj = _scene_entity(env.scene, pick_name)
    def floor_target(_pose_name: str):
        p = _proxy_numpy(obj.data.root_pos_w)[0]
        return "floor_object_centre", tuple(float(v) for v in p)
    return floor_target


def render(args: argparse.Namespace, app: Any = None) -> int:
    """Simulator-side entry point: ONE env/launch per setup, all candidates attached. Writes before close."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup = str(args.setup)
    cfg, names = _config(args.candidates, args.config)
    resolution = int(_selected_resolution(cfg) if args.resolution is None else args.resolution)
    specs = candidate_camera_specs(names, config=cfg, resolution=resolution, data_types=("rgb", "depth"))
    for name in names:
        specs[name] = _candidate_tiled_spec(name, cfg["camera_candidates"][name], resolution=resolution)
    motions = _load_motions(args.motions, setup)
    app_used = app
    pick_name: str | None = None
    plate_name: str | None = None
    with _candidate_rig_patch(setup, specs):
        if setup == "drawer":
            env, _app_i = _build_drawer_env(out_dir, resolution, int(args.seed), str(args.device))
        else:
            env, app_i, pick_name, plate_name = _build_pick_place_env(
                out_dir, resolution, int(args.seed), str(args.device),
                floor=(setup == "floor_pick"), app=app_used,
            )
            if app_used is None:
                app_used = app_i
        env.reset()
        robot = _robot_obj(env)
        base = _capture_base(robot)
        defaults = _default_joint_positions(robot)
        object_obj = None
        object_pose = None
        if setup in ("pick_place", "floor_pick"):
            object_obj = _scene_entity(env.scene, pick_name)
            object_pose = _capture_object_pose(object_obj)
        target_getter = _target_provider(env, setup, pick_name, plate_name)
        poses_doc: dict[str, Any] = {}
        contact_images: dict[str, dict[str, np.ndarray]] = {name: {} for name in names}
        all_poses_have_good_camera = True
        for pose in motions:
            joint_targets = _full_joint_targets(robot, defaults, pose)
            pose_base = _body_pose_base(base, pose.get("body"))
            frames, rounds = _warm_up_pose(
                env, robot, object_obj, object_pose, joint_targets, pose_base, names, resolution,
                max_rounds=int(args.warmup_renders),
                min_rounds=MIN_WARMUP_ROUNDS, hold=GOOD_ROUNDS_NEEDED,
            )
            from policy.locomotion.eval.body_videos import _frame_is_flat
            flat = {name: bool(_frame_is_flat(frames[name]["rgb"])) for name in names}
            errors = _pose_error(robot, joint_targets, pose_base)
            pose_doc, marked = _render_pose_views(
                env, setup, pose, names, specs, frames, resolution, target_getter, out_dir, flat=flat
            )
            pose_doc.update(errors)
            pose_doc["body_pose"] = pose.get("body")
            pose_doc["warmup_rounds"] = rounds
            pose_doc["flat_cameras"] = sorted(name for name, is_flat in flat.items() if is_flat)
            if not any(not is_flat for is_flat in flat.values()):
                all_poses_have_good_camera = False
            for name in names:
                rgb_path = out_dir / f"{setup}_{name}_{pose['name']}.png"
                cross_path = out_dir / f"{setup}_{name}_{pose['name']}_cross.png"
                write_png(rgb_path, frames[name]["rgb"])
                write_png(cross_path, marked[name])
                contact_images[name][pose["name"]] = marked[name]
            poses_doc[pose["name"]] = pose_doc
        pose_names = [p["name"] for p in motions]
        sheet = make_contact_sheet(names, pose_names, contact_images)
        sheet_path = out_dir / f"{setup}_contact_sheet.png"
        write_png(sheet_path, sheet)
        doc = {
            "schema": 2,
            "setup": setup,
            "status": "UNTESTED IN SIMULATOR",
            "selected": str(cfg["selected"]),
            "candidates": {name: _selected_mount_doc(name, cfg["camera_candidates"][name], resolution) for name in names},
            "motions_file": str(args.motions or DEFAULT_MOTIONS),
            "contact_sheet": str(sheet_path),
            "depth_tolerance_m": DEPTH_TOLERANCE_M,
            "poses": poses_doc,
            "note": "target visible is decided by depth at the projected pixel within 3 cm, not by eye",
        }
        if setup in ("pick_place", "floor_pick"):
            doc["carry_note"] = (
                "cube is not in the hand in stills: the carry pose is arm-only and the cube is held at its start pose"
            )
            doc["object_pose_fixed_at_start"] = True
        json_path = out_dir / f"stills_{setup}.json"
        json_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"setup": setup, "json": str(json_path), "contact_sheet": str(sheet_path),
                      "candidates": names, "poses": pose_names}, indent=2))
    if app_used is not None:
        app_used.close()
    return 0 if all_poses_have_good_camera else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", choices=SETUPS, default="drawer")
    ap.add_argument("--candidates", default=None,
                    help="camera candidates from policy_camera.yaml: 'all' or comma-separated names")
    ap.add_argument("--config", default=DEFAULT_CAMERA_CONFIG, help="policy camera yaml")
    ap.add_argument("--motions", default=DEFAULT_MOTIONS, help="stills motion pose JSON")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--resolution", type=int, default=None,
                    help="square image size; default is the selected camera's resolution in policy_camera.yaml")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--warmup-renders", type=int, default=30)
    ap.add_argument("--data-dir", default=None, help="host cerberus-data dir used by the box wrapper")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and container command; no Isaac")
    ap.add_argument("--render", action="store_true", help="internal: build the env inside the simulator and render")
    ap.add_argument("--headless", action="store_true", default=True)
    return ap


def container_command(args: argparse.Namespace) -> tuple[str, Path]:
    from scripts.box import box_jobs

    data = box_jobs.host_data_dir(args)
    out_host = Path(args.out)
    out_cont = box_jobs.to_container(out_host, data)
    argv = [
        "--render", "--setup", str(args.setup), "--out", out_cont,
        "--resolution", str(int(args.resolution)), "--seed", str(int(args.seed)),
        "--device", str(args.device), "--headless",
    ]
    if args.candidates:
        argv += ["--candidates", str(args.candidates)]
    if args.motions:
        argv += ["--motions", str(args.motions)]
    if args.config and str(args.config) != DEFAULT_CAMERA_CONFIG:
        argv += ["--config", str(args.config)]
    inner = box_jobs.container_inner(
        "scripts/box/camera_stills.py", argv, data_dir=data, python_exe=box_jobs.ISAACLAB_SH
    )
    log_path = box_jobs.work_dir_of(args) / "logs" / f"camera_stills_{args.setup}.log"
    return inner, log_path


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--render" in raw_argv:
        args = build_parser().parse_args(raw_argv)
        if str(args.setup) != "drawer":
            return render(args)
        from isaaclab.app import AppLauncher

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        app_args = parser.parse_args([])
        app_args.headless = True
        app_args.enable_cameras = True
        app_args.device = str(args.device)
        app = AppLauncher(app_args).app
        return render(args, app=app)
    args = build_parser().parse_args(raw_argv)
    plan = start_state_plan(
        str(args.setup), args.resolution, args.candidates,
        config_path=args.config,
    )
    if args.resolution is None:
        args.resolution = int(plan["camera_candidates"][plan["selected"]]["resolution"][0])
    from scripts.box import box_jobs

    inner, log_path = container_command(args)
    plan["container_command"] = box_jobs.host_command(inner)
    plan["log_path"] = str(log_path)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    rc, _out = box_jobs.run_inner(
        f"camera_stills_{args.setup}", inner, log_path, retries=2,
        container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
    )
    print(f"[camera_stills] setup={args.setup} rc={rc} log={log_path}")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
