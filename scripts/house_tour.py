#!/usr/bin/env python3
"""Record-once house tour WITH the SLAM sensor streams: the one physics run the clips and the SLAM eval replay.

One continuous JEPLO drive through the room route (never teleported between stops), storing:

* ``tour.npz`` -- the base tour record (time, root pose XYZW, commands, goals, planned paths, occupancy grid) plus
  ``joint_pos`` so ``scripts/scene_clip.py --replay-log`` renders the real motion, and the streams below;
* ``streams/imu.npz``, ``streams/lidar.npz``, ``streams/camera.npz`` + ``streams/frames/*.jpg`` -- IMU (linear
  acceleration and angular rate in the body frame), a dense 360 degree LiDAR ray cast, and stereo/RGB frames with
  intrinsics, all stamped with SIM time, plus a ground-truth pose row per stream sample;
* ``poses.json`` -- the camera pose log the Gate v2/V3 pose checks read (written by the replay, not here).

The LiDAR targets the scene's height-scan proxy (``scan_proxy.usd``: one static triangle mesh of walls, furniture
and floors with the ceilings removed). That is a single mesh, so the plain ``RayCaster`` can cast against it -- the
raw house has empty meshes the multi-mesh caster rejects. It is NOT the 25x60 JEPLO depth image: 30 m range,
360 degrees, 32 beams.

Usage (on the pod, after the scene and checkpoints are in place)::

    /workspace/isaaclab/isaaclab.sh -p scripts/house_tour.py --scene grscenes:<id> --start x,y,yaw \
        --route outputs/scratch/tours/rooms.json --out outputs/scratch/tours/house_seed0 \
        --embodiment go2 --checkpoint policy/locomotion/checkpoints/<ckpt>.pt --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

LIDAR_BEAMS = 32
LIDAR_AZIMUTH_RES_DEG = 2.0
LIDAR_MAX_RANGE_M = 30.0
LIDAR_RATE_HZ = 10.0
IMU_RATE_HZ = 200.0
CAMERA_RATE_HZ = 15.0
CAMERA_WIDTH, CAMERA_HEIGHT = 320, 240


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", required=True, help="x,y,yaw of the admitted spawn")
    parser.add_argument("--route", default=None,
                        help="rooms.json from scripts/host/room_route.py: [{name, stop_xy, face_xy}, ...]")
    parser.add_argument("--goals", type=int, default=5, help="goals when no route file is given")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embodiment", default="go2", help="go2 is legs-only: the comparison run uses the same rig")
    parser.add_argument("--policy", default="ppo", choices=["ppo", "jeplo"],
                        help="ppo drives the GA checkpoint; jeplo drives the released JEPLO ONNX pair")
    parser.add_argument("--models", default="third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported",
                        help="JEPLO ONNX directory (with --policy jeplo)")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--settle-steps", type=int, default=90)
    parser.add_argument("--max-total-time", type=float, default=120.0)
    parser.add_argument("--min-net", type=float, default=15.0)
    parser.add_argument("--goal-tolerance", type=float, default=0.3)
    parser.add_argument("--stop-s", type=float, default=1.8, help="pause at each stop (sim seconds)")
    parser.add_argument("--no-streams", action="store_true", help="skip IMU/LiDAR/camera (clip-only debug run)")
    parser.add_argument("--no-camera-stream", action="store_true",
                        help="record IMU/LiDAR only (the RTX camera sensor can exceed VRAM on the full scene)")
    parser.add_argument("--no-live-video", action="store_true", help="never capture live video here; replay renders")
    parser.add_argument("--video", default=None,
                        help="write a live CHASE mp4 here (the robot is read from the live articulation: always "
                             "assembled). Disables the front camera stream by default to stay inside VRAM.")
    parser.add_argument("--video-fps", type=int, default=15)
    parser.add_argument("--video-resolution", default="960x540")
    parser.add_argument("--video-start-s", type=float, default=0.0)
    parser.add_argument("--video-max-s", type=float, default=0.0, help="0 = the whole tour")
    parser.add_argument("--chase-distance", type=float, default=1.6)
    parser.add_argument("--chase-height", type=float, default=0.9)
    parser.add_argument("--chase-pitch", type=float, default=12.0)
    # the stream camera is a CameraCfg: without this the RTX context never enables camera rendering
    parser.add_argument("--enable_cameras", action="store_true", default=True)
    return parser


def default_out_dir() -> Path:
    return _REPO_ROOT / "outputs" / "scratch" / "tours" / f"house_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def load_route(path: str | None, grid, start: tuple[float, float], goals: int, seed: int):
    """Route goals: explicit room stops when a rooms.json is given, else farthest-first from the planner."""
    from planning.tour import pick_tour_goals

    if not path:
        return pick_tour_goals(grid, start, seed=seed, n=goals, min_total_m=6.0), []
    rooms = json.loads(Path(path).read_text(encoding="utf-8"))
    stops = []
    for room in rooms:
        x, y = float(room["stop_xy"][0]), float(room["stop_xy"][1])
        stops.append((x, y))
    return stops, rooms


def base_prim_path(embodiment: str) -> str:
    """The Go2 ``base`` link's prim path: the fused robot nests it under Geometry, the stock Go2 does not."""
    return ("/World/envs/env_0/Robot/Geometry/base" if embodiment == "go2_arx5"
            else "/World/envs/env_0/Robot/base")


def make_sensors(include_camera: bool = True, base_prim: str = "/World/envs/env_0/Robot/base"):
    """IMU (200 Hz), dense 360 degree LiDAR (10 Hz, 30 m) and, optionally, one RGB camera (15 Hz).

    The camera sensor keeps a full RTX render target alive for the whole run; on the L40 the camera + two ray
    casters + the 3.5k-material preview exceeded 46 GB during shader compilation. Callers that only need SLAM's
    LiDAR/IMU inputs pass include_camera=False.
    """
    from isaaclab.sensors import CameraCfg, ImuCfg, RayCasterCfg, patterns

    base = base_prim
    imu = ImuCfg(prim_path=base, update_period=1.0 / IMU_RATE_HZ, debug_vis=False)
    lidar = RayCasterCfg(
        prim_path=base,
        update_period=1.0 / LIDAR_RATE_HZ,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.35)),
        ray_alignment="base",  # full 3D pattern: a yaw-only or height-scan alignment would flatten the ring
        pattern_cfg=patterns.LidarPatternCfg(
            channels=LIDAR_BEAMS,
            vertical_fov_range=[-25.0, 15.0],
            horizontal_fov_range=[-180.0, 180.0],
            horizontal_res=LIDAR_AZIMUTH_RES_DEG,
        ),
        max_distance=LIDAR_MAX_RANGE_M,
        mesh_prim_paths=["/World/scan_proxy"],
        debug_vis=False,
    )
    if not include_camera:
        return {"imu": imu, "lidar": lidar}
    import isaaclab.sim as sim_utils

    camera = CameraCfg(
        prim_path=f"{base}/front_cam",
        update_period=1.0 / CAMERA_RATE_HZ,
        height=CAMERA_HEIGHT,
        width=CAMERA_WIDTH,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, focus_distance=400.0, horizontal_aperture=20.955,
                                         clipping_range=(0.1, 1.0e5)),
        offset=CameraCfg.OffsetCfg(pos=(0.32, 0.0, 0.05)),
    )
    return {"imu": imu, "lidar": lidar, "front_cam": camera}


def intrinsics(width: int, height: int) -> dict:
    """Pinhole intrinsics for the camera above (focal length in mm, horizontal aperture 20.955 mm)."""
    focal_px = (18.0 / 20.955) * width
    return {"fx": focal_px, "fy": focal_px, "cx": width / 2.0, "cy": height / 2.0,
            "width": width, "height": height}


class StreamRecorder:
    """Sample IMU / LiDAR / camera at their own rates, stamped with sim time; keep ground truth per sample."""

    def __init__(self, env, out: Path, *, enabled: bool = True, with_camera: bool = True) -> None:
        self.env = env
        self.out = out
        self.with_camera = with_camera
        self.enabled = enabled and not getattr(env, "cerberus_no_streams", False)
        self.dir = out / "streams"
        self.frames_dir = self.dir / "frames"
        self.imu_t: list[float] = []
        self.imu_rows: list[list[float]] = []
        self.imu_gt: list[list[float]] = []
        self.lidar_t: list[float] = []
        self.lidar_hits: list[np.ndarray] = []
        self.lidar_gt: list[list[float]] = []
        self.camera_rows: list[dict] = []
        if not self.enabled:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.scene = env.unwrapped.scene
        self.robot = self.scene["robot"]

    def gt(self) -> list[float]:
        data = self.robot.data
        pos = [float(v) for v in data.root_pos_w[0].detach().cpu()]
        quat = [float(v) for v in data.root_quat_w[0].detach().cpu()]  # w,x,y,z
        vel = [float(v) for v in data.root_lin_vel_w[0].detach().cpu()]
        omega = [float(v) for v in data.root_ang_vel_w[0].detach().cpu()]
        return pos + quat + vel + omega

    def sample(self, sim_time: float) -> None:
        if not self.enabled:
            return
        try:
            imu = self.scene["imu"].data
            self.imu_t.append(float(sim_time))
            self.imu_rows.append([float(v) for v in imu.lin_acc_b[0].detach().cpu()]
                                 + [float(v) for v in imu.ang_vel_b[0].detach().cpu()])
            self.imu_gt.append(self.gt())
        except Exception as exc:  # noqa: BLE001 - a missing sensor is a finding, recorded, not fatal
            print(f"[house_tour] IMU sample skipped: {type(exc).__name__}: {exc}", flush=True)
        try:
            lidar = self.scene["lidar"]
            if getattr(lidar.data, "ray_hits_w", None) is not None:
                hits = lidar.data.ray_hits_w[0].detach().cpu().numpy().astype(np.float32)
                if not self.lidar_hits or not np.array_equal(hits, self.lidar_hits[-1]):
                    self.lidar_t.append(float(sim_time))
                    self.lidar_hits.append(hits)
                    self.lidar_gt.append(self.gt())
        except Exception as exc:  # noqa: BLE001
            print(f"[house_tour] LiDAR sample skipped: {type(exc).__name__}: {exc}", flush=True)
        if not self.with_camera:
            return
        try:
            camera = self.scene["front_cam"]
            rgb = camera.data.output.get("rgb")
            if rgb is not None:
                import imageio.v2 as imageio

                image = rgb[0].detach().cpu().numpy().astype(np.uint8)[..., :3]
                name = f"front_{len(self.camera_rows):05d}.jpg"
                imageio.imwrite(self.frames_dir / name, image, quality=88)
                self.camera_rows.append({"t": float(sim_time), "file": name, "gt": self.gt()})
        except Exception as exc:  # noqa: BLE001
            print(f"[house_tour] camera sample skipped: {type(exc).__name__}: {exc}", flush=True)

    @staticmethod
    def _measured_hz(times: list[float]) -> float | None:
        if len(times) < 2 or times[-1] <= times[0]:
            return None
        return round((len(times) - 1) / (times[-1] - times[0]), 3)

    def write(self, *, extrinsics: dict) -> dict:
        if not self.enabled:
            return {"enabled": False}
        # configured rates are what the sensors ASK for; only the measured rates describe the arrays written. The
        # IMU sensor updates internally at 200 Hz, but this recorder reads it once per 50 Hz control step, so the
        # stream is 50 Hz and the summary must say so instead of repeating the configured number.
        summary = {"enabled": True, "imu_samples": len(self.imu_rows), "lidar_frames": len(self.lidar_hits),
                   "camera_frames": len(self.camera_rows), "camera_enabled": self.with_camera,
                   "lidar_beams": LIDAR_BEAMS,
                   "lidar_azimuth_res_deg": LIDAR_AZIMUTH_RES_DEG, "lidar_max_range_m": LIDAR_MAX_RANGE_M,
                   "configured_imu_rate_hz": IMU_RATE_HZ, "configured_camera_rate_hz": CAMERA_RATE_HZ,
                   "imu_rate_hz": self._measured_hz(self.imu_t),
                   "lidar_rate_hz": self._measured_hz(self.lidar_t),
                   "camera_rate_hz": self._measured_hz([float(r["t"]) for r in self.camera_rows])}
        if self.imu_rows:
            np.savez_compressed(self.dir / "imu.npz", t=np.asarray(self.imu_t, dtype=np.float64),
                                rows=np.asarray(self.imu_rows, dtype=np.float32),
                                gt=np.asarray(self.imu_gt, dtype=np.float32))
        if self.lidar_hits:
            np.savez_compressed(self.dir / "lidar.npz", t=np.asarray(self.lidar_t, dtype=np.float64),
                                hits=np.asarray(self.lidar_hits, dtype=np.float32),
                                gt=np.asarray(self.lidar_gt, dtype=np.float32),
                                extrinsics=json.dumps(extrinsics))
        if self.camera_rows:
            np.savez_compressed(self.dir / "camera.npz",
                                t=np.asarray([row["t"] for row in self.camera_rows], dtype=np.float64),
                                files=np.asarray([row["file"] for row in self.camera_rows]),
                                gt=np.asarray([row["gt"] for row in self.camera_rows], dtype=np.float32),
                                intrinsics=json.dumps(intrinsics(CAMERA_WIDTH, CAMERA_HEIGHT)),
                                extrinsics=json.dumps(extrinsics))
        return summary


class TourRender:
    """Live chase camera + assembly read-back for one tour run.

    The renderer draws the articulation PhysX is simulating, so the robot cannot come apart in the picture the way
    the session-7 USD-authored replay did.  The same loop records, at 12+ sampled moments, each link's composed
    world transform from the stage AND its physics body transform; ``clip_qa.assembly_checks`` compares them.
    """

    def __init__(self, env, robot, path: Path, *, fps: int, resolution: str, start_s: float, max_s: float,
                 distance: float, height: float, pitch: float, run_meta: dict, occupancy=None) -> None:
        import imageio

        from common.cerberus_eval import camera_rig as cr

        self.path = path
        self.fps = max(1, int(fps))
        self.frame_dt = 1.0 / self.fps
        self.start_s = max(0.0, float(start_s))
        self.max_s = max(0.0, float(max_s))
        self.next_t = self.start_s
        self.frames = 0
        self.run_meta = dict(run_meta)
        self.env = env
        self.robot = robot
        width, height_px = (int(v) for v in str(resolution).lower().split("x"))
        spec = cr.CameraSpec("chase", "chase", (width, height_px), hfov_deg=70.0, distance=distance,
                             height=height, pitch_down_deg=pitch, near_clip_m=0.12)
        self.rig = cr.CameraRig(robot_prim_path="/World/envs/env_0/Robot", specs=[spec])
        self.occupancy = occupancy
        self.log = cr.pose_log_for(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio.get_writer(str(path), fps=self.fps, macro_block_size=None)
        self.assembly_samples: list[dict] = []
        self._next_assembly_t = self.start_s
        self._rest_pairs: list = []
        self._arm_links = ["base_link", "link1", "link2", "link3", "link4", "link5", "link6",
                           "link7", "link8", "eef_link"]
        self._stage_paths: dict[str, str] | None = None
        print(f"[tour-render] {width}x{height_px} @ {self.fps} fps -> {path} "
              f"(start {self.start_s:.1f}s, max {self.max_s or 'whole tour'})", flush=True)

    # -- USD helpers ---------------------------------------------------------------------------------------------

    def _resolve_stage_paths(self) -> dict[str, str]:
        if self._stage_paths is not None:
            return self._stage_paths
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        paths: dict[str, str] = {}

        def walk(prim, depth: int) -> None:
            if depth <= 0:
                return
            for child in prim.GetChildren():
                name = child.GetName()
                if name in self.robot.body_names and name not in paths:
                    paths[name] = child.GetPath().pathString
                walk(child, depth - 1)

        root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
        if root and root.IsValid():
            walk(root, 10)
        self._stage_paths = paths
        return paths

    def _compute_rest_pairs(self, stage_paths: dict[str, str]) -> list[list]:
        """Adjacent link pairs whose origin distance is joint-invariant (prismatic fingers excluded)."""
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        prims = {name: stage.GetPrimAtPath(path) for name, path in stage_paths.items()}
        pairs = []
        for child, prim in prims.items():
            if child in ("link7", "link8"):
                continue
            parent = prim.GetParent()
            while parent and parent.IsValid() and parent.GetName() not in prims:
                parent = parent.GetParent()
            if parent is None or not parent.IsValid():
                continue
            name = parent.GetName()
            a = prims[name]
            from pxr import UsdGeom

            pa = UsdGeom.Xformable(a).ComputeLocalToWorldTransform(0.0).ExtractTranslation()
            pc = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0).ExtractTranslation()
            pairs.append([name, child, float((pc - pa).GetLength())])
        return pairs

    def _sample_assembly(self, t: float) -> None:
        if t + 1e-9 < self._next_assembly_t or len(self.assembly_samples) >= 48:
            return
        try:
            import omni.usd
            from pxr import UsdGeom

            stage = omni.usd.get_context().get_stage()
            paths = self._resolve_stage_paths()
            if not self._rest_pairs:
                self._rest_pairs = self._compute_rest_pairs(paths)
            pos = self.robot.data.body_link_pos_w[0].detach().cpu().numpy()
            # Isaac Lab 3.0 reports body_link_quat_w as XYZW (same convention as root_quat_w)
            quat = self.robot.data.body_link_quat_w[0].detach().cpu().numpy()
            physics = {name: [float(v) for v in pos[i]] + [float(quat[i][3]), float(quat[i][0]),
                                                           float(quat[i][1]), float(quat[i][2])]
                       for i, name in enumerate(self.robot.body_names)}
            stage_rows, physics_rows = [], []
            for name, path in paths.items():
                prim = stage.GetPrimAtPath(path)
                if not prim or not prim.IsValid():
                    continue
                matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
                translation = matrix.ExtractTranslation()
                rotation = matrix.ExtractRotationQuat()
                real = float(rotation.GetReal())
                imag = rotation.GetImaginary()
                row = {"body": name, "xyz": [float(translation[i]) for i in range(3)],
                       "quat_wxyz": [real, float(imag[0]), float(imag[1]), float(imag[2])]}
                stage_rows.append(row)
                p = physics.get(name)
                if p is not None:
                    physics_rows.append({"body": name, "xyz": p[:3], "quat_wxyz": p[3:]})
            if stage_rows:
                self.assembly_samples.append({"t": round(float(t), 3), "stage": stage_rows,
                                              "physics": physics_rows})
            self._next_assembly_t = t + 0.5
        except Exception as exc:  # noqa: BLE001 - the gate will fail the clip, the tour keeps going
            print(f"[tour-render] assembly sample skipped: {type(exc).__name__}: {exc}", flush=True)
            self._next_assembly_t = t + 0.5

    # -- per control step ----------------------------------------------------------------------------------------

    def maybe_capture(self, t: float) -> None:
        if t + 1e-9 < self.start_s or (self.max_s > 0 and t - self.start_s > self.max_s):
            return
        self._sample_assembly(t)
        if t + 1e-9 < self.next_t:
            return
        self.next_t += self.frame_dt
        data = self.robot.data
        base_pos = data.root_pos_w[0].detach().cpu().numpy()
        q = [float(v) for v in data.root_quat_w[0].detach().cpu()]  # xyzw
        rig_quat = (q[3], q[0], q[1], q[2])
        self.rig.update(base_pos=base_pos, base_quat_wxyz=rig_quat, occupancy=self.occupancy,
                        low_pass=1.0, dt=self.frame_dt)
        self.env.unwrapped.sim.render()
        frame = self.rig.capture("chase")
        self.writer.append_data(frame)
        cam_pos, cam_quat = self.rig.world_pose("chase")
        self.log.append(t=t - self.start_s, base_pos=base_pos, base_quat_wxyz=rig_quat,
                        cam_pos=cam_pos, cam_quat_wxyz=cam_quat)
        self.frames += 1
        if self.frames % max(self.fps * 5, 1) == 0:
            print(f"[tour-render] {self.frames} frames at t={t:.1f}s", flush=True)

    def close(self) -> Path:
        from common.cerberus_eval.atomic_io import write_json_atomic

        self.writer.close()
        self.rig.close()
        poses_path = self.path.with_name(self.path.stem + ".poses.json")
        self.log.write(poses_path)
        # the spawn-pose silhouette check needs a reference render and a robot mask; neither exists yet, so say so
        # instead of faking an IoU. The stage-vs-physics transform check below is the decisive assembly evidence.
        assembly = {
            "schema": "cerberus.assembly.v1",
            "source": "live-fabric",
            "robot": self.run_meta.get("embodiment", "go2_arx5"),
            "rest": {"adjacent_pairs": self._rest_pairs, "arm_links": self._arm_links,
                     "mount_local_xyz": [0.0, 0.0, 0.07]},
            "samples": self.assembly_samples,
            "silhouette": {"iou": None, "reason": "no mask source in this stack"},
        }
        assembly_path = self.path.with_name(self.path.stem + ".assembly.json")
        write_json_atomic(assembly_path, assembly)
        write_json_atomic(self.path.with_name(self.path.stem + ".json"), {
            "clip": str(self.path), "poses": str(poses_path), "assembly": str(assembly_path),
            "camera": "chase", "frames": self.frames, "fps": self.fps,
            **self.run_meta,
        })
        print(f"[tour-render] wrote {self.path} ({self.frames} frames), {poses_path}, {assembly_path} "
              f"({len(self.assembly_samples)} assembly samples)", flush=True)
        return self.path


def run(args) -> int:
    import torch

    from planning.local_planner.core.pure_pursuit import PurePursuitConfig
    from planning.tour import TourConfig, run_tour, tour_npz_payload
    from policy.locomotion.eval import scene_env as se
    from scripts.explore_tour import load_grid, nearest_free
    from scripts.nav_eval import IsaacBackend

    out = Path(args.out) if args.out else default_out_dir()
    out.mkdir(parents=True, exist_ok=True)

    grid = load_grid(args.scene, None)
    parts = [float(v) for v in args.start.split(",")]
    start = nearest_free(grid, parts[0], parts[1])
    yaw = parts[2] if len(parts) > 2 else 0.0
    goals, rooms = load_route(args.route, grid, start, args.goals, args.seed)
    if not goals:
        print("[house_tour] no goals: the grid or the route file is empty", file=sys.stderr)
        return 1
    print(f"[house_tour] start={tuple(round(v, 2) for v in (start[0], start[1], yaw))} "
          f"goals={[(round(x, 2), round(y, 2)) for x, y in goals]}", flush=True)

    task = se.task_for_embodiment(args.embodiment)
    base_prim = base_prim_path(args.embodiment)
    sensors = {} if args.no_streams else make_sensors(include_camera=not args.no_camera_stream,
                                                      base_prim=base_prim)
    policy_kind = args.policy
    if policy_kind == "jeplo":
        from isaaclab.sensors import RayCasterCfg

        from plugins.jeplo.pattern import RaySphericalSlicePatternCfg
        from scripts.jeplo_nav import OFFSET_POS, OFFSET_QUAT_WXYZ, JeploIsaacBackend

        sensors["jeplo_lidar"] = RayCasterCfg(
            prim_path=base_prim,
            offset=RayCasterCfg.OffsetCfg(pos=OFFSET_POS, rot=OFFSET_QUAT_WXYZ),
            ray_alignment="base", pattern_cfg=RaySphericalSlicePatternCfg(), max_distance=2.0,
            mesh_prim_paths=["/World/scan_proxy"], update_period=0.1, debug_vis=False)
    env, scene = se.build_loco_env(args.scene, [(start[0], start[1], yaw, grid.floor_z)], task=task,
                                  seed=args.seed, episode_length_s=max(120.0, args.max_total_time + 60.0),
                                  with_cameras=False, extra_sensors=sensors)
    robot = env.unwrapped.scene["robot"]

    # A0: log and verify WHO this robot is before a single step is recorded. No silent fallback.
    from common.cerberus_eval import robot_identity

    identity = robot_identity.collect_identity(
        robot=robot, env_cfg=env.unwrapped.cfg,
        policy={"kind": args.policy, "checkpoint": args.checkpoint or args.models, "task": task},
    )
    identity_problems = robot_identity.require_canonical(identity)
    if identity_problems:
        print("[house_tour] FAIL: the robot is not the canonical Go2 + ARX5:", flush=True)
        for problem in identity_problems:
            print(f"  - {problem}", flush=True)
        return 1
    print(f"[house_tour] identity PASS: {len(identity['bodies']['names'])} bodies, "
          f"{len(identity['joints']['names'])} joints, {identity['total_mass_kg']:.3f} kg", flush=True)

    if policy_kind == "jeplo":
        os.environ["JEPLO_MODELS"] = str(Path(args.models))
        backend = JeploIsaacBackend(env, se)
        checkpoint = str(Path(args.models))
        zero = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
        for _ in range(args.settle_steps):
            backend.policy.set_command(zero, dt=0.02)
            actions = backend.policy.act(backend.observation(zero))["actions"]
            env.step(torch.tensor([actions], device=env.unwrapped.device, dtype=torch.float32))
    else:
        hook = se.VelocityCommandHook(env)
        checkpoint = args.checkpoint or "policy/locomotion/checkpoints/go2_locomotion_ga_v1_candidate.pt"
        policy = se.load_policy(env, task=task, checkpoint=checkpoint)
        backend = IsaacBackend(env, hook, policy)
        zero = torch.zeros((1, 3), device=env.unwrapped.device)
        for _ in range(args.settle_steps):
            hook.apply(zero)
            env.step(policy(se.fresh_observations(env)))
    print(f"[house_tour] settled for {args.settle_steps} zero-command steps with {policy_kind}", flush=True)

    if args.video and not args.no_camera_stream:
        # one RTX camera at a time: the chase render owns the render target for the whole tour
        print("[house_tour] --video given: front camera stream disabled to stay inside VRAM", flush=True)
        args.no_camera_stream = True
    recorder = StreamRecorder(env, out, enabled=not args.no_streams,
                              with_camera=not args.no_camera_stream)
    renderer = None
    occupancy = None
    if args.video:
        try:
            from planning.occupancy import load_npz

            occupancy = load_npz(Path(scene.get("usd_path", "")).parent / "occupancy.npz")
            print("[house_tour] chase camera uses the occupancy grid for boom collision", flush=True)
        except Exception as exc:  # noqa: BLE001 - the boom stays at full length
            print(f"[house_tour] no boom-collision grid ({type(exc).__name__})", flush=True)
        renderer = TourRender(env, robot, Path(args.video), fps=args.video_fps,
                              resolution=args.video_resolution, start_s=args.video_start_s,
                              max_s=args.video_max_s, distance=args.chase_distance,
                              height=args.chase_height, pitch=args.chase_pitch,
                              run_meta={"kind": "live chase tour", "embodiment": args.embodiment,
                                        "scene": args.scene, "policy": policy_kind,
                                        "checkpoint": checkpoint, "identity": identity},
                              occupancy=occupancy)
    sim_time = {"t": 0.0}
    stop_rows: list[dict] = []

    def extra():
        data = robot.data
        # the control step (step_dt), not physics_dt: one record row per control step
        sim_dt = float(getattr(env.unwrapped, "step_dt", 0.02))
        sim_time["t"] += sim_dt  # the tour's control dt; streams carry this same clock
        recorder.sample(sim_time["t"])
        if renderer is not None:
            renderer.maybe_capture(sim_time["t"])
        return {
            "root_pos": [float(v) for v in data.root_pos_w[0].detach().cpu()],
            "root_quat_xyzw": [float(v) for v in data.root_quat_w[0].detach().cpu()],
            "joint_pos": [float(v) for v in data.joint_pos[0].detach().cpu()],
        }

    config = TourConfig(goal_tolerance_m=args.goal_tolerance, max_total_time_s=args.max_total_time)
    try:
        result = run_tour(backend, grid, goals, config=config,
                          pursuit=PurePursuitConfig(dt=config.dt, goal_tolerance_m=config.goal_tolerance_m),
                          extra=extra)
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception as exc:  # noqa: BLE001 - the tour result matters even if the video failed
                print(f"[house_tour] video close failed: {type(exc).__name__}: {exc}", flush=True)

    extra_arrays = {
        "joint_pos": np.asarray([row.get("joint_pos") for row in result.rows], dtype=np.float32)}
    if policy_kind == "jeplo":
        extra_arrays["lidar_depth"] = np.asarray(backend._depth_rows, dtype=np.float16).reshape(-1, 25, 60)
        extra_arrays["lidar_depth_scale"] = np.array([2.0])
    payload = tour_npz_payload(grid, result, scene_id=args.scene, extra_arrays=extra_arrays)
    np.savez_compressed(out / "tour.npz", **payload)

    stream_summary = recorder.write(extrinsics={"imu": base_prim, "lidar": {"pos": [0.0, 0.0, 0.35]},
                                                "camera": {"pos": [0.32, 0.0, 0.05],
                                                           "width": CAMERA_WIDTH, "height": CAMERA_HEIGHT}})
    for index, (goal, reached, dist) in enumerate(zip(result.goals, result.reached, result.final_distances_m)):
        name = rooms[index]["name"] if index < len(rooms) else f"stop {index + 1}"
        stop = {"name": name, "goal": [round(goal[0], 3), round(goal[1], 3)], "reached": bool(reached),
                "final_distance_m": round(float(dist), 3)}
        # the stop counts as reached only within the gate's 0.3 m, and a miss is printed, not hidden
        stop["missed"] = not (reached and float(dist) <= 0.3)
        stop_rows.append(stop)
        print(f"[house_tour] stop {name}: {'reached' if not stop['missed'] else 'MISSED'} ({dist:.2f} m)", flush=True)

    summary = {
        "scene": args.scene, "seed": args.seed, "embodiment": args.embodiment, "mode": "physics",
        "start": [start[0], start[1], yaw], "goals": result.goals, "reached": result.reached,
        "final_distances_m": result.final_distances_m, "net_displacement_m": result.net_displacement_m,
        "path_length_m": result.path_length_m, "duration_s": result.duration_s, "fallen": result.fallen,
        "notes": result.notes, "stops": stop_rows, "streams": stream_summary, "npz": str(out / "tour.npz"),
        "policy": policy_kind, "checkpoint": checkpoint, "rooms_file": args.route,
        "identity": identity,
        "video": str(args.video) if args.video else None,
    }
    (out / "tour.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    ok = (not result.fallen and result.net_displacement_m >= args.min_net
          and all(not stop["missed"] for stop in stop_rows))
    print(("PASS " if ok else "FAIL ") + f"house tour net={result.net_displacement_m:.2f} m")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    from common.cerberus_compat.launcher import add_launcher_args

    add_launcher_args(parser)
    args = parser.parse_args(argv)
    from common.cerberus_worlds.registry import get_backend

    get_backend("plain_usd").prepare_scene_env(args.scene)
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return run(args)
    except Exception:  # noqa: BLE001 - SimulationApp.close() exits 0 and eats the traceback
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
