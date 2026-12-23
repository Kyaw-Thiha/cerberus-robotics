#!/usr/bin/env python3
"""Render one still per robot-mounted policy camera for the drawer and pick_place start states.

Simulator path is UNTESTED IN SIMULATOR (Isaac Lab is not on the laptop); --dry-run and the CPU
projection helpers do not import Isaac. The wrapper launches the simulator through the same
container/kit_retry path as scripts/box/box_jobs.py. No GRScenes data is used: the drawer uses the
stock Lab cabinet and pick_place uses the Lightwheel kitchen in the Arena image.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.cerberus_description.sensors.arm_camera_config import (
    DEFAULT_CAMERA_MODE,
    GLOBAL_CAMERA_OPTICS,
    IDENTITY_XYZW,
    WRIST_CAMERA_OPTICS,
    CameraMount,
    CameraRigSpec,
    camera_rig_placeholders,
    quat_rotate_xyzw,
)

SETUPS = ("drawer", "pick_place")
DEFAULT_OUT = "outputs/s23_status/cam/stills"
# Closed-drawer handle in the env frame (S19 P1 measured: outputs/s19_status/drawer/p1_analysis.md).
DRAWER_HANDLE_WORLD_XYZ: tuple[float, float, float] = (0.44350, 0.0, 0.72720)
CAMERA_IMAGE_KEYS = {"wrist_cam": "wrist_cam_rgb", "global_cam": "global_cam_rgb"}
CAMERA_OPTICS = {"wrist_cam": WRIST_CAMERA_OPTICS, "global_cam": GLOBAL_CAMERA_OPTICS}


def _quat_mul(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float, float]:
    """Hamilton product of two xyzw quaternions."""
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


def _drawer_cameras() -> dict[str, dict[str, Any]]:
    from policy.manipulation.skills.articulated_open.env_cfg import drawer_camera_specs

    return drawer_camera_specs()


def _spec_mount(camera: dict[str, Any]) -> CameraMount:
    """Camera mount from either descriptor shape (embodiment ``mount`` or drawer ``pos``/``rot``)."""
    if "mount" in camera:
        return camera["mount"]
    return CameraMount(camera["pos"], camera["rot"])


def _pick_place_cameras(resolution: int) -> dict[str, dict[str, Any]]:
    rig = camera_rig_placeholders(
        CameraRigSpec(camera_mode=DEFAULT_CAMERA_MODE, camera_resolution=resolution), (0.0, 0.0)
    )
    return rig


def start_state_plan(setup: str, resolution: int) -> dict[str, Any]:
    """Pure start-state geometry: robot pose, known target position and camera projections."""
    from policy.manipulation.go2_arx5_stack import layout

    if setup == "drawer":
        cameras = _drawer_cameras()
        resolution = int(cameras["wrist_cam"]["height"])
        robot_pos = tuple(float(v) for v in layout.ROBOT_BASE_POS)
        target_name = "drawer_handle"
        target_pos = DRAWER_HANDLE_WORLD_XYZ
    elif setup == "pick_place":
        from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb

        cameras = _pick_place_cameras(resolution)
        opts = emb.KitchenOptions(pick_kind=emb.PICK_KIND_ARENA, pick_object="dex_cube")
        geometry = emb.kitchen_geometry(opts)
        robot_pos = tuple(float(v) for v in geometry["robot_pos"])
        lo = geometry["pick_range_min"]
        hi = geometry["pick_range_max"]
        # Resting object centre (spawn z includes PICK_SPAWN_CLEARANCE_M).
        resting_z = float(geometry["support_top_z"]) + float(opts.object_height_m) / 2.0
        target_name = "pick_object_centre"
        target_pos = (
            round((lo[0] + hi[0]) / 2.0, 5),
            round((lo[1] + hi[1]) / 2.0, 5),
            round(resting_z, 5),
        )
    else:
        raise ValueError(f"unknown setup {setup!r}; expected one of {SETUPS}")
    out_cameras = {}
    for name, camera in cameras.items():
        mount = _spec_mount(camera)
        entry: dict[str, Any] = {
            "prim_path": camera["prim_path"],
            "parent_link": camera["parent_link"],
            "resolution": [int(camera["height"]), int(camera["width"])],
            "mount": {"pos_xyz": list(mount.pos_xyz), "rot_xyzw": list(mount.rot_xyzw)},
        }
        if camera["parent_link"] == "base":
            world_pos, world_rot = camera_world_pose(robot_pos, IDENTITY_XYZW, mount)
            entry["world_pose_robot_start"] = {
                "pos_xyz": [round(v, 5) for v in world_pos],
                "rot_xyzw": [round(v, 6) for v in world_rot],
            }
            entry["target"] = {
                "name": target_name,
                "world_xyz": [round(float(v), 5) for v in target_pos],
                **project_point(
                    target_pos, world_pos, world_rot, int(camera["width"]), CAMERA_OPTICS[name]
                ),
            }
        else:
            # The wrist pose depends on the start arm joint angles (link5 FK), only known in the simulator.
            entry["world_pose_robot_start"] = None
            entry["target"] = {"name": target_name, "needs_simulator_fk": True}
        out_cameras[name] = entry
    return {
        "setup": setup,
        "status": "UNTESTED IN SIMULATOR",
        "camera_mode": DEFAULT_CAMERA_MODE,
        "robot_pos_xyz": [round(float(v), 5) for v in robot_pos],
        "target_name": target_name,
        "target_world_xyz": [round(float(v), 5) for v in target_pos],
        "cameras": out_cameras,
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


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _body_pose(robot: Any, link: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    from common.cerberus_compat.quat import to_xyzw

    if link == "base":
        pos = _to_numpy(robot.data.root_pos_w)[0]
        quat = to_xyzw(robot.data.root_quat_w[0])
        return tuple(float(v) for v in pos), tuple(float(v) for v in quat)
    ids, names = robot.find_bodies(link, preserve_order=True)
    if not ids:
        raise RuntimeError(f"robot has no body {link!r}; bodies={names}")
    idx = int(ids[0])
    pos = _to_numpy(robot.data.body_pos_w)[0, idx]
    quat = to_xyzw(robot.data.body_quat_w[0, idx])
    return tuple(float(v) for v in pos), tuple(float(v) for v in quat)


def _camera_records(
    setup: str,
    robot: Any,
    resolution: int,
    target_pos: tuple[float, float, float],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    cameras = _drawer_cameras() if setup == "drawer" else _pick_place_cameras(resolution)
    out: dict[str, Any] = {}
    for name, camera in cameras.items():
        mount = _spec_mount(camera)
        parent_pos, parent_quat = _body_pose(robot, str(camera["parent_link"]))
        world_pos, world_rot = camera_world_pose(parent_pos, parent_quat, mount)
        out[name] = {
            "prim_path": camera["prim_path"],
            "parent_link": camera["parent_link"],
            "resolution": [int(camera["height"]), int(camera["width"])],
            "mount": {"pos_xyz": list(mount.pos_xyz), "rot_xyzw": list(mount.rot_xyzw)},
            "world_pose": {
                "pos_xyz": [round(v, 5) for v in world_pos],
                "rot_xyzw": [round(v, 6) for v in world_rot],
            },
            "target": {
                "world_xyz": [round(float(v), 5) for v in target_pos],
                **project_point(target_pos, world_pos, world_rot, int(camera["width"]), CAMERA_OPTICS[name]),
            },
        }
    return {"robot_parent_pose_source": "simulator robot.data at the reset start state"}, out


def _render_drawer(out_dir: Path, resolution: int, seed: int, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    import argparse

    from policy.manipulation.skills.articulated_open import env_cfg as drawer_env_cfg
    from policy.manipulation.skills.articulated_open import register
    from scripts.box_g import record_teacher_rollouts as rec

    if int(resolution) != int(drawer_env_cfg.DRAWER_CAMERA_RESOLUTION):
        raise ValueError(f"drawer cameras are {drawer_env_cfg.DRAWER_CAMERA_RESOLUTION}px; got {resolution}")
    effective_path, effective_cfg = rec.prepare_effective_teacher_config(
        None, out_dir / "teacher_effective.yaml"
    )
    rec_args = argparse.Namespace(
        checkpoint="stills",
        out=str(out_dir / "stills_dummy.hdf5"),
        task="drawer",
        num_rollouts=1,
        num_envs=1,
        steps=1,
        seed=int(seed),
        leg_models=None,
        teacher_config=str(effective_path),
        device=device,
    )
    register.register_all()
    env, _env_cfg = rec._create_env(
        rec_args,
        num_envs=1,
        effective_cfg_path=effective_path,
        effective_cfg=effective_cfg,
    )
    frames = rec._grab_camera_frames(env, 1, rec.CAMERA_KEYS, resolution=resolution)
    handle = _to_numpy(env.cabinet_frame.data.target_pos_w)[0, 0]
    target = tuple(float(v) for v in handle)
    meta, cameras = _camera_records("drawer", env.robot, resolution, target)
    doc = {"setup": "drawer", "target_name": "drawer_handle", "target_world_xyz": [round(v, 5) for v in target], **meta, "cameras": cameras}
    return doc, {name: frames[key][0] for name, key in CAMERA_IMAGE_KEYS.items()}


def _build_pick_place_env(resolution: int, seed: int, device: str) -> tuple[Any, Any, str]:
    import tempfile

    import gymnasium as gym

    import scripts.arena_mimic_go2_arx5 as rec
    from policy.manipulation.eval import sim_runner as sr

    sr._install_offline_floorplan_fallback()
    out_dir = Path(tempfile.mkdtemp(prefix="cerberus-stills-"))
    argv = [
        "record", "--headless", "--overwrite", "--pick_kind", "arena", "--pick_object", "dex_cube",
        "--num_envs", "1", "--num_demos", "1", "--max_attempts", "1",
        "--output", str(out_dir / "stills.hdf5"), "--seed", str(seed), "--device", device,
        "--enable_cameras", "--camera_mode", DEFAULT_CAMERA_MODE, "--camera_resolution", str(resolution),
        "--hold_mode", "as_run", "--max_episode_steps", "20",
    ]
    rec_args = rec.build_parser().parse_args(argv)
    plan = rec.resolve_plan(rec_args)
    rec.registry.get_backend(rec.BACKEND).prepare_scene_env(plan["scene_id"])
    app = rec._launch_app(rec_args)
    rec._purge_leaked_isaaclab_assets()
    rec.registry.get_backend(rec.BACKEND).register_embodiment(rec.GO2_ARX5_EMBODIMENT)
    name, env_cfg, _kwargs = rec._compose_env(rec_args, mimic=True)
    env = gym.make(name, cfg=env_cfg).unwrapped
    env.reset()
    return env, app, rec.emb.pick_entity_name(rec.emb.options_from_namespace(rec_args))  # type: ignore[return-value]


def _render_pick_place(
    out_dir: Path, resolution: int, seed: int, device: str
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    env, app, pick_name = _build_pick_place_env(resolution, seed, device)
    from policy.manipulation.eval.drawer_sim import _grab_drawer_cameras

    frames = _grab_drawer_cameras(env, resolution=resolution)
    obj = env.scene[pick_name]
    target = tuple(float(v) for v in _to_numpy(obj.data.root_pos_w)[0])
    robot = env.scene["robot"]
    meta, cameras = _camera_records("pick_place", robot, resolution, target)
    doc = {
        "setup": "pick_place",
        "target_name": "pick_object_centre",
        "target_entity": pick_name,
        "target_world_xyz": [round(v, 5) for v in target],
        **meta,
        "cameras": cameras,
    }
    return doc, {name: frames[key][0] for name, key in CAMERA_IMAGE_KEYS.items()}, app


def render(args: argparse.Namespace, app: Any = None) -> int:
    """Simulator-side entry point; writes every file before closing the app (close ends the process)."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup = str(args.setup)
    if setup == "drawer":
        doc, images = _render_drawer(out_dir, int(args.resolution), int(args.seed), str(args.device))
    else:
        doc, images, app = _render_pick_place(out_dir, int(args.resolution), int(args.seed), str(args.device))
    png_paths = {}
    for name, rgb in images.items():
        path = out_dir / f"{setup}_{name}.png"
        write_png(path, rgb)
        png_paths[name] = str(path)
    doc["images"] = png_paths
    doc["note"] = "UNTESTED IN SIMULATOR until this run; see camera_stills.py"
    json_path = out_dir / f"stills_{setup}.json"
    json_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"setup": setup, "json": str(json_path), "images": png_paths}, indent=2))
    if app is not None:
        app.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--setup", choices=SETUPS, default="drawer")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--resolution", type=int, default=224)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data-dir", default=None, help="host cerberus-data dir used by the box wrapper")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and container command; no Isaac")
    ap.add_argument("--render", action="store_true", help="internal: build the env inside the simulator and render")
    ap.add_argument("--headless", action="store_true", default=True)
    return ap


def container_command(args: argparse.Namespace) -> tuple[str, Path]:
    """Inner container command in the scripts/box/box_jobs.py style, plus the host log path."""
    from scripts.box import box_jobs

    data = box_jobs.host_data_dir(args)
    out_host = Path(args.out)
    out_cont = box_jobs.to_container(out_host, data)
    argv = [
        "--render", "--setup", str(args.setup), "--out", out_cont,
        "--resolution", str(int(args.resolution)), "--seed", str(int(args.seed)),
        "--device", str(args.device), "--headless",
    ]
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
    plan = start_state_plan(str(args.setup), int(args.resolution))
    from scripts.box import box_jobs

    inner, log_path = container_command(args)
    plan["container_command"] = box_jobs.host_command(inner)
    plan["log_path"] = str(log_path)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    rc, _out = box_jobs.run_inner(
        f"camera_stills_{args.setup}",
        inner,
        log_path,
        retries=2,
        container_prefix=os.environ.get("QUEUE_CONTAINER_NAME", ""),
    )
    print(f"[camera_stills] setup={args.setup} rc={rc} log={log_path}")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
