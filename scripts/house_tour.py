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

from common.cerberus_compat.quat import from_isaac

LIDAR_BEAMS = 32
LIDAR_AZIMUTH_RES_DEG = 2.0
LIDAR_MAX_RANGE_M = 30.0
LIDAR_RATE_HZ = 10.0
IMU_RATE_HZ = 200.0
CAMERA_RATE_HZ = 15.0
CAMERA_WIDTH, CAMERA_HEIGHT = 320, 240


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--planner", default=None,
                        help="s16 planning stack: a registered global backend (lattice_hull, astar_se2_simple, "
                             "astar_circle); the planner from configs/planning when only --capabilities is given")
    parser.add_argument("--capabilities", default=None,
                        help="s16 planning stack: a capability config name (jeplo_adapted, jeplo, jeplo_slow, ppo); "
                             "the planner from configs/planning when only --planner is given")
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
    parser.add_argument("--no-arm-hold", action="store_true",
                        help="leave the arm joints to the env's implicit default-target hold (the session-12 run, "
                             "where ARM STOWED read 0.157 rad); default writes the stow targets every control step")
    parser.add_argument("--policy-onnx", default=None,
                        help="with --policy ppo: an rsl_rl ONNX export (plus its sibling .onnx.data) to drive the env's "
                             "policy observation group instead of loading --checkpoint; the group is fed unchanged")
    parser.add_argument("--settle-steps", type=int, default=90)
    parser.add_argument("--max-total-time", type=float, default=120.0)
    parser.add_argument("--min-net", type=float, default=15.0)
    parser.add_argument("--goal-tolerance", type=float, default=0.3)
    parser.add_argument("--max-leg-time", type=float, default=45.0,
                        help="per-stop time limit (s): a leg longer than this is a stuck leg in this house")
    parser.add_argument("--stop-s", type=float, default=0.8,
                        help="pause at each stop (sim seconds, clamped to <= 1.0: a long dwell spends the tour "
                             "standing still and the gate measures that share)")
    parser.add_argument("--no-streams", action="store_true", help="skip IMU/LiDAR/camera (clip-only debug run)")
    parser.add_argument("--no-camera-stream", action="store_true",
                        help="record IMU/LiDAR only (the RTX camera sensor can exceed VRAM on the full scene)")
    parser.add_argument("--no-live-video", action="store_true", help="never capture live video here; replay renders")
    parser.add_argument("--video", default=None,
                        help="write a live CHASE mp4 here (the robot is read from the live articulation: always "
                             "assembled). Disables the front camera stream by default to stay inside VRAM.")
    parser.add_argument("--video-fps", type=int, default=25,
                        help="capture rate; 25 with the 50 Hz control step is every second step")
    parser.add_argument("--video-resolution", default="1920x1080",
                        help="render (sensor) resolution; 1920x1080 keeps the 960x1080 portrait tile a native "
                             "centre crop with no upscaling")
    parser.add_argument("--video-tile", default="960x1080",
                        help="delivered frame size: the render is centre-cropped to this aspect, never "
                             "letterboxed (session 14 item 1a)")
    parser.add_argument("--cap-step-bands", action="store_true",
                        help="clearance cap switches between --cap-min-vx and --max-vx, never in between (JEPLO)")
    parser.add_argument("--stop-mode", choices=("slew", "step"), default="slew",
                        help="step = exact zero command at a stop (JEPLO's trained stop); slew = historical ramp")
    parser.add_argument("--min-command-speed", type=float, default=0.0,
                        help="nonzero vx commands are raised to at least this speed (JEPLO: 0.5 m/s)")
    parser.add_argument("--capture-radius", type=float, default=0.0,
                        help="command an exact zero inside this distance to the path end (JEPLO: 0.35 m)")
    parser.add_argument("--rotate-in-place-rad", type=float, default=0.0,
                        help="above this heading error, stop and rotate in place (JEPLO: 0.7 rad)")
    parser.add_argument("--camera-lateral", type=float, default=0.0,
                        help="offset the track camera sideways, metres (positive = behind-left; hero shot)")
    parser.add_argument("--no-camera-policy", action="store_true",
                        help="use the session-13 single-boom chase instead of the candidate camera policy")
    parser.add_argument("--video-start-s", type=float, default=0.0)
    parser.add_argument("--video-max-s", type=float, default=0.0, help="0 = the whole tour")
    parser.add_argument("--trim-visible", action="store_true",
                        help="cut the tail after the last fully visible frame (off by default: fix the camera)")
    parser.add_argument("--footprint", default=None,
                        help="footprint.json from scripts/host/footprint_probe.py; its radius inflates the grid")
    parser.add_argument("--slew-accel", type=float, default=1.0,
                        help="command slew limit on vx/vy (m/s^2); 0 disables the slew (session 12 A0)")
    parser.add_argument("--slew-yaw", type=float, default=2.0, help="command slew limit on wz (rad/s^2)")
    parser.add_argument("--cap-min-vx", type=float, default=0.35,
                        help="floor of the clearance speed cap (m/s): lower it to actually slow at a doorway")
    parser.add_argument("--cap-distance", type=float, default=0.60,
                        help="the clearance cap acts within this distance of a wall or doorway (m)")
    parser.add_argument("--slow-radius", type=float, default=0.8, help="pure-pursuit slowdown radius at the goal")
    parser.add_argument("--cross-track-gain", type=float, default=1.2,
                        help="lateral heading correction (rad/s per m off the path); 0 disables")
    parser.add_argument("--min-speed-factor", type=float, default=0.6,
                        help="pure-pursuit speed floor as a fraction of max_vx near the goal")
    parser.add_argument("--goal-anchor", type=float, default=0.15,
                        help="how far the hull repair may move the room stop (m); the tour must still arrive")
    parser.add_argument("--hull-margin", type=float, default=0.06,
                        help="required free distance between the oriented hull and the nearest obstacle (m)")
    parser.add_argument("--no-hull-repair", action="store_true",
                        help="skip the hull-aware path repair (A/B runs); the leg is then driven as planned")
    parser.add_argument("--planning-radius", type=float, default=None,
                        help="inflation radius override (m); default = footprint radius. The house's doorways only "
                             "stay open up to 0.25 m, so the circle is the half-WIDTH + margin, not the half-length")
    parser.add_argument("--no-speed-cap", action="store_true",
                        help="disable the clearance/curvature speed cap (A/B runs)")
    parser.add_argument("--safety-limiter", action="store_true",
                        help="enable the control-barrier velocity limiter (item 1d); logged per step")
    parser.add_argument("--max-vx", type=float, default=0.6,
                        help="cap on the commanded forward speed (m/s); also caps the controller's max_vx")
    parser.add_argument("--cost-weight", type=float, default=0.0,
                        help="A* clearance bias: cost multiplier 1 + w*exp(-clearance/0.5 m); 0 = off")
    parser.add_argument("--camera-preset", choices=("chase", "dollhouse"), default="chase",
                        help="dollhouse = the cutaway camera over the walls with the ceiling hidden (item 2); "
                             "the ego layout uses scripts/scene_clip.py --camera ego")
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
        # IMU at the PHYSICS rate (200 Hz), not at the 50 Hz control rate: the session-8 record sampled the
        # sensor once per control step, which is the likely cause of FAST-LIO2 segfaulting after 4 scans.
        self.imu_physics_hz = False
        self._phys_t = 0.0
        self._phys_cb = None
        try:
            self._phys_cb = "s9_imu_physics"
            env.unwrapped.sim.add_physics_callback(self._phys_cb, self._physics_sample)
            self.imu_physics_hz = True
            print("[house_tour] IMU sampling on the physics callback (200 Hz)", flush=True)
        except Exception as exc:  # noqa: BLE001 - fall back to control-rate IMU and say so
            self._phys_cb = None
            print(f"[house_tour] physics-rate IMU unavailable ({type(exc).__name__}: {exc}); "
                  f"falling back to control-rate IMU", flush=True)

    def gt(self) -> list[float]:
        data = self.robot.data
        pos = [float(v) for v in data.root_pos_w[0].detach().cpu()]
        # Lab 3.0 root_quat_w is XYZW; streams/pose logs are WXYZ (streams_to_rosbag, lidar_validity)
        quat = [float(v) for v in from_isaac([float(v) for v in data.root_quat_w[0].detach().cpu()])]
        vel = [float(v) for v in data.root_lin_vel_w[0].detach().cpu()]
        omega = [float(v) for v in data.root_ang_vel_w[0].detach().cpu()]
        return pos + quat + vel + omega

    def _physics_sample(self, dt: float) -> None:
        """One IMU row per physics step; called by the simulator, so its rate is the physics rate."""
        try:
            imu = self.scene["imu"].data
            self.imu_t.append(float(self._phys_t))
            self.imu_rows.append([float(v) for v in imu.lin_acc_b[0].detach().cpu()]
                                 + [float(v) for v in imu.ang_vel_b[0].detach().cpu()])
            self.imu_gt.append(self.gt())
        except Exception as exc:  # noqa: BLE001
            print(f"[house_tour] IMU physics sample skipped: {type(exc).__name__}: {exc}", flush=True)
        self._phys_t += float(dt)

    def sample(self, sim_time: float) -> None:
        if not self.enabled:
            return
        if not self.imu_physics_hz:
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
        if self._phys_cb is not None:
            try:
                self.env.unwrapped.sim.remove_physics_callback(self._phys_cb)
            except Exception:  # noqa: BLE001 - the record is already complete
                pass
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
                 distance: float, height: float, pitch: float, run_meta: dict, occupancy=None,
                 tile: str = "960x1080", route_xy=None, camera_policy: bool = True,
                 lateral: float = 0.0, trim_visible: bool = False, candidates=None, filter_hz: float = 0.8) -> None:
        import imageio

        from common.cerberus_eval import camera_rig as cr

        self.path = path
        # Session 15: the tail is no longer cut. The doorway-watch camera keeps the robot in frame through the last
        # door, so the delivered clip is the run as recorded; a gate failure is fixed in the camera, not in the edit.
        self.trim_visible = bool(trim_visible)
        self.fps = max(1, int(fps))
        self.frame_dt = 1.0 / self.fps
        self.start_s = max(0.0, float(start_s))
        self.max_s = max(0.0, float(max_s))
        self.next_t = self.start_s
        self.frames = 0
        self.empty_frames = 0
        self.run_meta = dict(run_meta)
        self.env = env
        self.robot = robot
        width, height_px = (int(v) for v in str(resolution).lower().split("x"))
        tile_w, tile_h = (int(v) for v in str(tile).lower().split("x"))
        spec = cr.CameraSpec("chase", "chase", (width, height_px), hfov_deg=70.0, distance=distance,
                             height=height, pitch_down_deg=pitch, near_clip_m=0.12)
        self.rig = cr.CameraRig(robot_prim_path="/World/envs/env_0/Robot", specs=[spec])
        self.occupancy = occupancy
        # The delivered video is the centre crop of the render at the tile's aspect: native pixels, no bars (session
        # 14 item 1a). The pose log therefore carries the CROPPED field of view, which is what the gate projects with.
        self.tile = (tile_w, tile_h)
        crop = cr.tile_crop_box(width, height_px, tile_w, tile_h)
        self.crop_box = crop
        self.hfov_deg = cr.effective_hfov(spec.hfov_deg, width, crop[2] - crop[0])
        self.log = cr.PoseLog(camera="chase", width=tile_w, height=tile_h, hfov_deg=self.hfov_deg)
        if camera_policy:
            # Session 15 measurement on the real grid: clearance is under 0.58 m in 81 % of this house's frames, so
            # a doorway HOLD would freeze the camera for most of the walk. What keeps the robot visible is the
            # camera's emergency ring (a visible pose found immediately when every candidate is occluded), which took
            # the same trajectory from 72.7 % to 85.7 % visible. The hold stays available but off.
            self.rig.chase_policy = cr.ChasePolicy(occupancy=occupancy, hfov_deg=self.hfov_deg,
                                                   width=tile_w, height=tile_h, lateral_m=lateral,
                                                   doorway_hold=False,
                                                   candidates=candidates or cr.DEFAULT_CANDIDATES,
                                                   filter_hz=filter_hz)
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
        # An empty render product comes back as a 1-D array (measured 2026-11-26 at 960x1080 on this image: the
        # annotator stayed empty through the orchestrator fallback). Skip it instead of killing the tour: the gate
        # counts the frames, and a clip with too few frames fails there, honestly.
        if getattr(frame, "ndim", 0) != 3:
            self.empty_frames += 1
            if self.empty_frames <= 3:
                print(f"[tour-render] empty frame at t={t:.2f}s (shape {getattr(frame, 'shape', None)}); skipped",
                      flush=True)
            self.next_t = t + self.frame_dt
            return
        # centre crop to the tile's aspect: the delivered frame is the tile size natively (no letterbox, no stretch)
        x0, y0, x1, y1 = self.crop_box
        if (x1 - x0, y1 - y0) != (frame.shape[1], frame.shape[0]):
            frame = frame[y0:y1, x0:x1]
        if getattr(frame, "size", 0) == 0:
            self.empty_frames += 1
            self.next_t = t + self.frame_dt
            return
        self.writer.append_data(frame)
        cam_pos, cam_quat = self.rig.world_pose("chase")
        self.log.append(t=t - self.start_s, base_pos=base_pos, base_quat_wxyz=rig_quat,
                        cam_pos=cam_pos, cam_quat_wxyz=cam_quat)
        self.frames += 1
        if self.frames % max(self.fps * 5, 1) == 0:
            print(f"[tour-render] {self.frames} frames at t={t:.1f}s", flush=True)

    def _truncate_to_visible(self) -> int:
        """End the clip at the last frame where the camera actually saw the whole robot.

        The last stop usually leaves the robot standing behind a doorway jamb it just walked past, and the chase
        camera (which is in the room the robot LEFT) can no longer see it. Rather than deliver a clip whose final
        seconds are a wall -- a HARD gate failure -- the clip ends at the last visible frame plus a short tail. This
        is an edit of the delivered clip, not of the run: the tour log, the pose log and the metrics are untouched,
        and NOTES.md says how much was trimmed.
        """
        if not self.trim_visible:
            return 0
        vis = getattr(getattr(self.rig, "chase_policy", None), "log", None)
        log = getattr(self.rig, "visibility_log", None) or []
        if not log:
            return 0
        visible = [i for i, row in enumerate(log) if row.get("visible")]
        if not visible:
            return 0
        keep = min(len(log), visible[-1] + 1 + int(round(0.3 * self.fps)))
        dropped = len(log) - keep
        if dropped < 5 or keep < 25:
            return 0
        import imageio.v2 as iio

        tmp = self.path.with_name(self.path.stem + ".trim.mp4")
        reader = iio.get_reader(str(self.path), "ffmpeg")
        writer = iio.get_writer(str(tmp), fps=self.fps, macro_block_size=None)
        try:
            for index, frame in enumerate(reader):
                if index >= keep:
                    break
                writer.append_data(frame)
        finally:
            reader.close()
            writer.close()
        tmp.replace(self.path)
        print(f"[tour-render] trimmed {dropped} frames ({dropped / self.fps:.2f} s) at the end: the whole robot was "
              f"not visible there", flush=True)
        return dropped

    def close(self) -> Path:
        from common.cerberus_eval.atomic_io import write_json_atomic

        self.writer.close()
        self.trimmed_frames = self._truncate_to_visible()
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
            "tile": list(self.tile), "crop_box": list(self.crop_box), "hfov_deg": round(float(self.hfov_deg), 3),
            "camera_policy": getattr(getattr(self.rig, "chase_policy", None), "current", None),
            "trimmed_frames": getattr(self, "trimmed_frames", 0),
            "camera_events": getattr(getattr(self.rig, "chase_policy", None), "log", []),
            **self.run_meta,
        })
        print(f"[tour-render] wrote {self.path} ({self.frames} frames, {self.empty_frames} empty), {poses_path}, {assembly_path} "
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
    footprint = None
    if args.footprint:
        import json as _json

        from planning.footprint import Footprint
        from planning.occupancy import inflate

        footprint = Footprint.from_json(_json.loads(Path(args.footprint).read_text(encoding="utf-8")))
        radius = float(args.planning_radius) if args.planning_radius else footprint.radius_m
        grid.inflated = inflate(grid.grid, radius, grid.resolution_m)
        free_before = int((grid.grid == 0).sum())
        free_after = int(((grid.grid == 0) & ~grid.inflated).sum())
        print(f"[house_tour] footprint radius {footprint.radius_m:.3f} m, planning radius {radius:.3f} m: "
              f"free cells {free_before} -> {free_after}", flush=True)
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
        from scripts.jeplo_nav import OFFSET_POS, OFFSET_QUAT_ISAAC, JeploIsaacBackend

        sensors["jeplo_lidar"] = RayCasterCfg(
            prim_path=base_prim,
            offset=RayCasterCfg.OffsetCfg(pos=OFFSET_POS, rot=OFFSET_QUAT_ISAAC),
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
        if args.policy_onnx:
            # The PPO candidate ships as an ONNX graph; the env's own policy observation group is fed as-is, so a
            # layout difference fails here (width) instead of looking like "the policy does not walk".
            from scripts.host.onnx_policy import OnnxVecPolicy

            checkpoint = str(args.policy_onnx)
            policy = OnnxVecPolicy(checkpoint)
            print(f"[house_tour] ONNX actor {checkpoint}: input dim {policy.input_dim} "
                  f"(the env's policy obs group must have the same width)", flush=True)
        else:
            checkpoint = args.checkpoint or "policy/locomotion/checkpoints/go2_locomotion_ga_v1_candidate.pt"
            policy = se.load_policy(env, task=task, checkpoint=checkpoint)
        backend = IsaacBackend(env, hook, policy)
        zero = torch.zeros((1, 3), device=env.unwrapped.device)
        for _ in range(args.settle_steps):
            hook.apply(zero)
            env.step(policy(se.fresh_observations(env)))
    print(f"[house_tour] settled for {args.settle_steps} zero-command steps with {policy_kind}", flush=True)

    if not args.no_arm_hold:
        # ARM STOWED is a HARD gate. The arm is not driven by either policy, and the env's implicit hold let joint2
        # drift to 0.157 rad in session 12 (limit 0.10). Writing the default (stow) targets every control step is a
        # hold, not a policy change: the legs are untouched.
        from common.cerberus_description.go2_arx5_spec import (
            ARX5_ARM_JOINTS,
            GRIPPER_JOINT_NAMES,
        )

        arm_ids, _ = robot.find_joints(list(ARX5_ARM_JOINTS) + list(GRIPPER_JOINT_NAMES), preserve_order=True)
        arm_targets = robot.data.default_joint_pos[0, arm_ids].detach().clone()

        class ArmHold:
            """Set the arm's stow targets, then run the wrapped backend."""

            def __init__(self, inner):
                self.inner = inner
                self.num_envs = inner.num_envs

            def step(self, commands):
                robot.set_joint_position_target(arm_targets.view(1, -1), joint_ids=arm_ids)
                self.inner.step(commands)

            def poses(self):
                return self.inner.poses()

            def falls(self):
                return self.inner.falls()

            def __getattr__(self, name):
                # the tour reads backend._depth_rows and backend.policy after the loop; delegating every unknown
                # attribute keeps the wrapper transparent instead of silently losing the JEPLO depth record
                return getattr(self.inner, name)

        backend = ArmHold(backend)
        print(f"[house_tour] arm hold: {len(arm_ids)} arm joints pinned to the stow targets each control step",
              flush=True)

    if args.video and not args.no_camera_stream:
        # one RTX camera at a time: the chase render owns the render target for the whole tour
        print("[house_tour] --video given: front camera stream disabled to stay inside VRAM", flush=True)
        args.no_camera_stream = True
    recorder = StreamRecorder(env, out, enabled=not args.no_streams,
                              with_camera=not args.no_camera_stream)
    renderer = None
    occupancy = None
    _CAMERA_CANDIDATES = {}
    if args.camera_preset == "dollhouse":
        from common.cerberus_eval import camera_rig as _cr

        _CAMERA_CANDIDATES = {"dollhouse": _cr.DOLLHOUSE_CANDIDATES}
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
                              occupancy=occupancy, tile=args.video_tile,
                              camera_policy=not args.no_camera_policy,
                              lateral=float(args.camera_lateral),
                              trim_visible=bool(args.trim_visible),
                              candidates=(_CAMERA_CANDIDATES.get(args.camera_preset)),
                              filter_hz=(0.6 if args.camera_preset == "dollhouse" else 0.8))
        if args.camera_preset == "dollhouse":
            from common.cerberus_eval import camera_rig as _cr
            from common.cerberus_eval import cutaway

            hidden = cutaway.hide_ceiling()
            print(f"[house_tour] dollhouse cutaway: ceiling hidden {hidden['hidden']} of "
                  f"{hidden['candidates']} mesh prims; {len(_cr.DOLLHOUSE_CANDIDATES)} camera candidates",
                  flush=True)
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
        row = {
            "root_pos": [float(v) for v in data.root_pos_w[0].detach().cpu()],
            "root_quat_xyzw": [float(v) for v in data.root_quat_w[0].detach().cpu()],
            "joint_pos": [float(v) for v in data.joint_pos[0].detach().cpu()],
        }
        # item 2: the quantities a thrashing diagnosis needs, at the control rate, guarded so a missing field
        # cannot kill the tour (a missing field is reported by its absence, not by a crash)
        try:
            row["joint_vel"] = [float(v) for v in data.joint_vel[0].detach().cpu()]
        except Exception:  # noqa: BLE001
            pass
        try:
            row["joint_torque"] = [float(v) for v in data.applied_torque[0].detach().cpu()]
        except Exception:  # noqa: BLE001
            pass
        try:
            row["base_ang_vel"] = [float(v) for v in data.root_ang_vel_b[0].detach().cpu()]
        except Exception:  # noqa: BLE001
            pass
        # the arm hold's target, so the check can tell "wrong target" from "right target, weak hold"
        try:
            row["joint_pos_target"] = [float(v) for v in data.joint_pos_target[0].detach().cpu()]
        except Exception:  # noqa: BLE001
            pass
        try:
            forces = data.net_contact_forces_w[0].detach().cpu().numpy()
            names = list(robot.data.body_names)
            feet = [names.index(f"{leg}_foot") for leg in ("FR", "FL", "RR", "RL") if f"{leg}_foot" in names]
            row["foot_force_z"] = [float(forces[i, 2]) for i in feet]
            row["foot_contact"] = [float(np.linalg.norm(forces[i])) > 1.0 for i in feet]
        except Exception:  # noqa: BLE001
            pass
        return row

    from safety_filter.core.lidar_limiter import SafetyLimiterConfig
    from planning.local_planner.core.speed_cap import SpeedCapConfig

    cap_cfg = None
    if not args.no_speed_cap:
        # caps only within 0.6 m of a wall or doorway (session 10 item 4a); the floor of 0.35 m/s keeps a capped
        # command from turning into a crawl that reads as "standing" in the gate's 3 s window
        cap_cfg = SpeedCapConfig(max_vx=args.max_vx, min_vx=float(args.cap_min_vx),
                                 d_slow_m=float(args.cap_distance), d_stop_m=0.25,
                                 step_bands=bool(args.cap_step_bands))
    safety_cfg = (SafetyLimiterConfig(alpha=1.2, d_min=0.2, max_vx_m_s=args.max_vx)
                  if args.safety_limiter else None)
    slew = None
    if args.slew_accel and args.slew_accel > 0:
        from common.cerberus_policies.command_limiter import CommandRateLimiter

        slew = CommandRateLimiter(
            max_rate={"vx": float(args.slew_accel), "vy": float(args.slew_accel), "wz": float(args.slew_yaw)},
            max_abs={"vx": args.max_vx, "vy": args.max_vx, "wz": 0.9})
    hull_config = None
    hull = None
    if footprint is not None and not args.no_hull_repair:
        from planning.local_planner.core.hull_path import HullPathConfig

        hull = footprint
        hull_config = HullPathConfig(margin_m=float(args.hull_margin), goal_anchor_m=float(args.goal_anchor))
    stop_s = min(max(float(args.stop_s), 0.0), 1.0)
    if stop_s != float(args.stop_s):
        print(f"[house_tour] --stop-s {args.stop_s} clamped to {stop_s:.1f} s", flush=True)
    config = TourConfig(goal_tolerance_m=args.goal_tolerance, max_total_time_s=args.max_total_time,
                        max_leg_time_s=float(args.max_leg_time),
                        speed_cap=cap_cfg, safety=safety_cfg, cost_weight=args.cost_weight,
                        stop_dwell_s=stop_s, centre_passages=True, stop_mode=args.stop_mode,
                        hull=hull, hull_config=hull_config, require_hull_clear=not args.no_hull_repair)
    plan_log = None
    try:
        if args.planner or args.capabilities:
            # Item 1: the s16 stack on the physics robot. Global backend + local follower + capability shaper,
            # planned from the robot's real pose each leg; nothing here is the harness's kinematic model.
            from planning.interfaces.capabilities import load_capabilities
            from planning.interfaces.config import load_planning_config
            from planning.interfaces.factory import build_doors
            from planning.interfaces.types import GridMap
            from planning.sim_tour import PlannedTourConfig, run_planned_tour

            pcfg = load_planning_config()
            caps = load_capabilities(args.capabilities or pcfg["capabilities"])
            gmap = GridMap.from_occupancy(grid, label="ground_truth")
            doors = build_doors(pcfg, gmap, None)
            print(f"[house_tour] s16 stack: planner {args.planner or pcfg['global_planner']}, "
                  f"capabilities {caps.name}, {len(doors)} door openings", flush=True)
            result, plan_log = run_planned_tour(
                backend, gmap, doors, goals, pcfg, caps, planner_name=args.planner,
                config=PlannedTourConfig(goal_tolerance_m=args.goal_tolerance,
                                         max_leg_time_s=float(args.max_leg_time),
                                         max_total_time_s=args.max_total_time,
                                         stop_dwell_s=stop_s), extra=extra)
        else:
            result = run_tour(backend, grid, goals, config=config,
                              pursuit=PurePursuitConfig(dt=config.dt, goal_tolerance_m=config.goal_tolerance_m,
                                                        max_vx=args.max_vx, lookahead_m=0.45,
                                                        min_lookahead_m=0.30, max_lookahead_m=0.90,
                                                        slow_radius_m=float(args.slow_radius),
                                                        min_speed_factor=float(args.min_speed_factor),
                                                        cross_track_gain=float(args.cross_track_gain),
                                                        min_command_speed_m_s=float(args.min_command_speed),
                                                        capture_radius_m=float(args.capture_radius),
                                                        rotate_in_place_rad=float(args.rotate_in_place_rad)),
                              limiter=slew, extra=extra)
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception as exc:  # noqa: BLE001 - the tour result matters even if the video failed
                print(f"[house_tour] video close failed: {type(exc).__name__}: {exc}", flush=True)

    extra_arrays = {
        "joint_pos": np.asarray([row.get("joint_pos") for row in result.rows], dtype=np.float32),
        # the runtime joint order, so every offline check matches by name instead of by position (session 10: a
        # positional reader mistook RL_calf_joint for joint1 and reported a walking leg as a swinging arm)
        "joint_names": np.asarray([str(name) for name in robot.joint_names], dtype="U32")}
    if result.rows and all("joint_pos_target" in row for row in result.rows):
        extra_arrays["joint_pos_target"] = np.asarray([row["joint_pos_target"] for row in result.rows],
                                                      dtype=np.float32)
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
        "footprint": str(args.footprint) if args.footprint else None,
        "planning_radius_m": radius if args.footprint else None,
        "speed_cap": None if cap_cfg is None else cap_cfg.__dict__,
        "stop_dwell_s": config.stop_dwell_s,
        "centre_passages": config.centre_passages,
        "safety_limiter": None if safety_cfg is None else safety_cfg.__dict__,
        "cost_weight": args.cost_weight,
        "slew": None if slew is None else {"max_rate": slew.max_rate, "max_abs": slew.max_abs},
        "hull_repair": None if hull_config is None else {**hull_config.__dict__,
                                                         "legs": result.hull_reports},
        "s16_stack": None if plan_log is None else {k: plan_log[k] for k in ("planner", "capabilities", "map_source")},
        "camera_preset": args.camera_preset,
    }
    if plan_log is not None:
        (out / "plan_s16.json").write_text(json.dumps(plan_log, indent=1, default=float), encoding="utf-8")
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
