#!/usr/bin/env python3
"""Box A check: run the adapted JEPLO v1 perceptive leg policy on the Sim 6.2 / Isaac Lab 3.0 stack.

**UNTESTED IN SIMULATOR** (this script cannot run on the CPU laptop; its pure helpers are CPU-tested in
``policy/locomotion/plugins/jeplo_lab3/deploy/tests/test_v1_inference_check.py``). Until a pod run produces a JSON with ``"run_label":
"MEASURED"``, the simulator path below is NOT RUN.

What it does (thin; simulator imports are lazy inside :func:`run` / :func:`main`):

1. Builds the fused Go2+ARX5 (``go2_arx5``) **locomotion** Play task through the existing eval harness
   ``policy.locomotion.eval.scene_env``: by default the platform's **Flat** Play intrinsics task
   ``Isaac-Velocity-Flat-Unitree-Go2-Arx5-Cerberus-Play-v0`` (terrain type ``plane``, not the rough generator),
   or ``build_loco_env`` with ``--env scene``. It reuses the same task/command hook/telemetry as the tour and
   speed-sweep scripts. The JEPLO LiDAR ray caster is added as scene sensor ``jeplo_lidar`` with the authors'
   spherical-slice pattern and the flat task's ``/World/ground`` plane (or the scene scan proxy).
   (Note: the task card mentions ``policy/manipulation/go2_arx5_stack/env_cfg.py``; that env is a fixed-base
   tabletop manipulation task with no leg action/velocity command and cannot stand/walk or fall. The walking
   go2_arx5 env is defined in ``policy/locomotion/core/platforms/go2_arx5/env_cfg.py`` and built by
   ``scene_env.task_for_embodiment("go2_arx5")`` -- see ``docs/jeplo_deploy_half.md``.)
2. Loads the existing adapted v1 ONNX pair via ``deploy.jepa_encoder_infer.open_onnx_sessions`` (no checkpoint is
   copied into git; pass ``--models`` or set ``JEPLO_MODELS``: pod data dir from
   ``scripts/host/s12b_jeplo_export.sh:15`` / local harness copy ``outputs/scratch/s12/b/jeplo/adapted_onnx``).
3. Stands for ``--stand-steps`` (default 50 = 1 s at 50 Hz) with zero command, then walks with forward command
   ``vx=0.6 m/s`` (configurable) for ``--walk-steps`` (default 150, at least 100 = 2 s).
4. Logs commanded vs measured base velocity (body-frame linear/angular velocity from the robot data) and whether
   the robot fell (Lab termination flags or base height below ``--fall-height``) to JSON.
5. Writes observation pieces at step 0 (and at the first walking step) to the JSON so a human can diff them
   against the Phase 0 pipeline, plus diagnostic switches for the known diff list:
   ``--quat-order``, ``--lidar-pattern``, ``--lidar-offset-quat``, ``--lidar-projection``, ``--normalisation``,
   ``--joint-order``, ``--action-scale``/``--action-offset`` and ``--dt``. The env's actual ``sim.dt`` and
   ``decimation`` are read from the built env cfg and recorded (env construction itself is not duplicated here).

Usage (in the Isaac container)::

    /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py --headless \\
        --models /workspace/cerberus-data/s12b/jeplo/adapted_onnx \\
        --out outputs/scratch/jeplo_v1_inference_check/box_a.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Import sibling deploy modules without a generic top-level ``deploy`` package on sys.path.
# Normal package import is used when imported as policy.locomotion.plugins.jeplo_lab3.deploy.*;
# direct script execution uses a private synthetic package rooted at this file's directory.
try:
    if not __package__:
        raise ImportError("direct script execution")
    from . import jepa_encoder_infer as je
    from . import lidar_to_depth_image as l2d
    from .quat import projected_gravity_xyzw, wxyz_to_xyzw
except ImportError:
    import importlib.util
    import types

    def _load_sibling_module(filename: str):
        deploy_dir = Path(__file__).resolve().parent
        pkg_name = "_jeplo_lab3_deploy_internal"
        pkg = sys.modules.get(pkg_name)
        if pkg is None:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(deploy_dir)]  # type: ignore[attr-defined]
            pkg.__package__ = pkg_name
            sys.modules[pkg_name] = pkg
        mod_name = filename[:-3]
        full = f"{pkg_name}.{mod_name}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, deploy_dir / filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
        return module

    je = _load_sibling_module("jepa_encoder_infer.py")
    l2d = _load_sibling_module("lidar_to_depth_image.py")
    _deploy_quat = _load_sibling_module("quat.py")
    projected_gravity_xyzw = _deploy_quat.projected_gravity_xyzw
    wxyz_to_xyzw = _deploy_quat.wxyz_to_xyzw

SENSOR_OFFSET_POS = (0.275, 0.0, 0.148)
# 180 deg about x in Lab 3.0 XYZW (the authors' Lab 2.3.2 WXYZ tuple (0, 1, 0, 0)).
SENSOR_OFFSET_QUAT_XYZW_X180 = (1.0, 0.0, 0.0, 0.0)
# What the existing scripts pass as RayCasterCfg.OffsetCfg.rot in WXYZ on Lab 3.0 (see docs RISKS item 1).
SENSOR_OFFSET_QUAT_XYZW_LEGACY_WXYZ = (0.0, 1.0, 0.0, 0.0)
WALK_COMMAND_VX = 0.6
ENV_ACTION_SCALE = 0.25  # stock velocity task JointPositionActionCfg scale (Lab 3.0 ref rough_env_cfg.py:61)
MIN_WALK_STEPS = 100


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=os.environ.get("JEPLO_MODELS"),
                   help="directory holding the adapted sensor_estimator.onnx + policy.onnx "
                        "(or set JEPLO_MODELS; see scripts/host/s12b_jeplo_export.sh:15)")
    p.add_argument("--out", required=True, help="JSON output path")
    p.add_argument("--env", default="flat", choices=("flat", "scene"),
                   help="flat = flat Play task of go2_arx5 (terrain_type plane; default); scene = GRScenes scene")
    p.add_argument("--scene", default=None, help="grscenes:<id> when --env scene")
    p.add_argument("--start", default=None, help="x,y[,yaw[,floor_z]] spawn when --env scene")
    p.add_argument("--episode-length-s", type=float, default=180.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stand-steps", type=int, default=50, help="zero-command steps at 50 Hz before walking")
    p.add_argument("--walk-steps", type=int, default=150, help=f"forward-command steps (>= {MIN_WALK_STEPS})")
    p.add_argument("--vx", type=float, default=WALK_COMMAND_VX, help="forward command m/s (default 0.6)")
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--wz", type=float, default=0.0)
    p.add_argument("--fall-height", type=float, default=0.15, help="base z below this counts as a fall")
    # --- diagnosis diff switches -----------------------------------------------------------------------------
    p.add_argument("--quat-order", default="xyzw", choices=("xyzw", "wxyz"),
                   help="how data.root_quat_w is read (Lab 3.0 is xyzw; wxyz emulates a mixed-up stack)")
    p.add_argument("--lidar-pattern", default="authors", choices=("authors", "fov_endpoints", "bin_centres"),
                   help="authors = JEPLO lidar_pattern.py bin-centre angles; fov_endpoints = plugins/jeplo/pattern.py "
                        "linspace endpoints; bin_centres = generator spherical-bin centres")
    p.add_argument("--lidar-offset-quat", default="x180", choices=("x180", "legacy"),
                   help="x180 = correct Lab 3.0 XYZW 180-deg-x offset (1,0,0,0); legacy = existing scripts' (0,1,0,0)")
    p.add_argument("--lidar-projection", default="ray_order", choices=("ray_order", "spherical"),
                   help="ray_order = per-ray range reshape (exact for the 25x60 grid caster); spherical = JEPLO "
                        "generator spherical bin projection, UNRELIABLE with the authors half-bin pattern "
                        "(use ray_order or bin_centres)")
    p.add_argument("--normalisation", default="jeplo", choices=("jeplo", "none"),
                   help="jeplo = fixed obs scales + depth/2.0; none = all obs scales 1 + depth in metres")
    p.add_argument("--joint-order", default="contract", choices=("contract", "runtime_slice"),
                   help="contract = select leg joints by name (correct); runtime_slice = treat the first 12 runtime "
                        "joints positionally as the contract order (wrong-order diagnosis)")
    p.add_argument("--action-scale", type=float, default=je.ACTION_SCALE)
    p.add_argument("--action-offset", default="default", choices=("default", "zero"))
    p.add_argument("--dt", type=float, default=0.02, help="control step used for time/logging (env actual dt logged)")
    p.add_argument("--lidar-seed", type=int, default=0)
    p.add_argument("--lidar-noise-std", type=float, default=l2d.NOISE_STD_M)
    p.add_argument("--lidar-dropout", type=float, default=l2d.BOTTOM_DROPOUT_FRACTION)
    p.add_argument("--depth-delay-frames", type=int, default=0,
                   help="estimator-frame delay for the depth stack: 0 = authors' deployment (default), "
                        "1 = training's oldest-two-of-three buffer (100 ms at 10 Hz); INFERRED risk for diagnosis")
    return p


def _first_scalar(value):
    """First scalar of a tensor/list/array (None when unavailable)."""
    if value is None:
        return None
    try:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if hasattr(value, "reshape"):
            value = value.reshape(-1)
        if len(value) == 0:
            return None
        first = value[0]
        return first.item() if hasattr(first, "item") else first
    except Exception:  # noqa: BLE001 - diagnostic only
        return None


def collect_terrain_info(cfg, raw_env) -> dict[str, Any]:
    """Record the terrain type and (if generator-based) row/column of env 0."""
    terrain_cfg = getattr(getattr(cfg, "scene", None), "terrain", None)
    terrain_type = getattr(terrain_cfg, "terrain_type", None)
    runtime_terrain = getattr(getattr(raw_env, "scene", None), "terrain", None)
    row = _first_scalar(getattr(runtime_terrain, "terrain_levels", None))
    col = _first_scalar(getattr(runtime_terrain, "terrain_types", None))
    return {
        "terrain_type": str(terrain_type) if terrain_type is not None else None,
        "terrain_level_row": int(row) if row is not None else None,
        "terrain_type_column": int(col) if col is not None else None,
        "is_flat_plane": terrain_type == "plane",
    }


def run_label_for(completed_steps: int) -> str:
    """MEASURED only when at least one simulator step actually completed."""
    if int(completed_steps) > 0:
        return "MEASURED (simulator run of this script; check the log for the app/run)"
    return "NOT RUN (no simulator step completed)"


def runtime_versions_info(torch_module=None) -> dict[str, Any]:
    """Lab/Sim distribution versions, Python/torch versions and the detected quaternion convention."""
    from common.cerberus_compat.quat import isaac_quat_convention
    from common.cerberus_compat.urdf_converter import framework_versions

    versions = framework_versions()
    out = {
        "framework_versions": versions,
        "isaaclab_version": versions.get("isaaclab"),
        "isaacsim_version": versions.get("isaacsim"),
        "quaternion_convention_detected": isaac_quat_convention(),
        "python_version": sys.version.split()[0],
    }
    if torch_module is not None:
        out["torch_version"] = getattr(torch_module, "__version__", None)
    return out


def raw_quat_to_xyzw(raw_quat, quat_order: str) -> np.ndarray:
    """Interpret ``data.root_quat_w`` per the diagnostic switch and return Lab 3.0 XYZW."""
    q = np.asarray(raw_quat, dtype=np.float64).reshape(4)
    if quat_order == "xyzw":
        return q
    if quat_order == "wxyz":
        return wxyz_to_xyzw(q)
    raise ValueError(f"unknown quat_order {quat_order!r}")


def quat_rotate_xyzw(q_xyzw, v) -> np.ndarray:
    """Lab 3.0 ``quat_apply`` (XYZW): rotate vector ``v`` by quaternion ``q``."""
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    vec = np.asarray(v, dtype=np.float64)
    xyz, w = q[:3], q[3]
    t = 2.0 * np.cross(xyz, vec)
    return vec + w * t + np.cross(xyz, t)


def quat_mul_xyzw(a, b) -> np.ndarray:
    """Quaternion product ``a * b`` in XYZW."""
    ax, ay, az, aw = (float(v) for v in np.asarray(a, dtype=np.float64).reshape(4))
    bx, by, bz, bw = (float(v) for v in np.asarray(b, dtype=np.float64).reshape(4))
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def sensor_pose_from_base(base_pos_w, base_quat_xyzw, offset_pos, offset_quat_xyzw):
    """Sensor world pose from the base pose and the sensor offset (all XYZW), as JEPLO ``_get_sensor_pose_w``."""
    q = np.asarray(base_quat_xyzw, dtype=np.float64).reshape(4)
    pos = np.asarray(base_pos_w, dtype=np.float64).reshape(3) + quat_rotate_xyzw(q, offset_pos)
    quat = quat_mul_xyzw(q, offset_quat_xyzw)
    norm = float(np.linalg.norm(quat))
    if norm > 0:
        quat = quat / norm
    return pos, quat


def ray_directions(
    pattern: str,
    *,
    vertical_fov_deg=(-4.5, 45.5),
    horizontal_fov_deg=(-60.0, 60.0),
    vertical_num_rays: int = 25,
    horizontal_num_rays: int = 60,
) -> np.ndarray:
    """Spherical-slice ray directions (V*H, 3), row-major (vertical outer, horizontal inner), sensor frame."""
    vn, hn = int(vertical_num_rays), int(horizontal_num_rays)
    v_lo, v_hi = (float(v) for v in vertical_fov_deg)
    h_lo, h_hi = (float(v) for v in horizontal_fov_deg)
    v_res = (v_hi - v_lo) / vn
    h_res = (h_hi - h_lo) / hn
    if pattern == "authors":
        v_deg = np.linspace(v_lo + v_res / 2.0, v_hi - v_res / 2.0, vn)
        h_deg = np.linspace(h_lo + h_res / 2.0, h_hi - h_res / 2.0, hn)
    elif pattern == "fov_endpoints":
        v_deg = np.linspace(v_lo, v_hi, vn)
        h_deg = np.linspace(h_lo, h_hi, hn)
    elif pattern == "bin_centres":
        v_deg = v_lo + v_res * np.arange(vn)
        h_deg = h_lo + h_res * np.arange(hn)
    else:
        raise ValueError(f"unknown lidar pattern {pattern!r}")
    vert, horiz = np.meshgrid(np.radians(v_deg), np.radians(h_deg), indexing="ij")
    x = np.cos(vert) * np.cos(horiz)
    y = np.cos(vert) * np.sin(horiz)
    z = np.sin(vert)
    return np.stack([x, y, z], axis=-1).reshape(-1, 3)


def ray_order_range_grid(ranges, *, max_distance_m: float = l2d.MAX_DISTANCE_M,
                         min_range_m: float = l2d.MIN_RANGE_M) -> np.ndarray:
    """Lab raycaster ranges -> ``(25, 60)`` range grid in metres, invalid/far rays = max distance."""
    r = np.asarray(ranges, dtype=np.float64).reshape(-1)
    if r.size != l2d.V * l2d.H:
        raise ValueError(f"expected {l2d.V * l2d.H} ray ranges, got {r.size}")
    valid = np.isfinite(r) & (r > float(min_range_m)) & (r <= float(max_distance_m))
    grid = np.where(valid, r, float(max_distance_m))
    return grid.reshape(l2d.V, l2d.H)


def summarize_velocity_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean/median measured body-frame base velocity and height statistics for a phase."""
    if not rows:
        return {"count": 0}
    lin = np.asarray([r["base_lin_vel_b"] for r in rows], dtype=np.float64)
    ang = np.asarray([r["base_ang_vel_b"] for r in rows], dtype=np.float64)
    z = np.asarray([r["base_z_m"] for r in rows], dtype=np.float64)
    return {
        "count": len(rows),
        "measured_base_lin_vel_b_mean_m_s": [round(float(v), 4) for v in lin.mean(axis=0)],
        "measured_base_lin_vel_b_median_m_s": [round(float(v), 4) for v in np.median(lin, axis=0)],
        "measured_base_ang_vel_b_mean_rad_s": [round(float(v), 4) for v in ang.mean(axis=0)],
        "measured_base_ang_vel_b_median_rad_s": [round(float(v), 4) for v in np.median(ang, axis=0)],
        "base_z_min_m": round(float(z.min()), 4),
        "base_z_final_m": round(float(z[-1]), 4),
    }


def _float_list(array) -> list[float]:
    return [float(v) for v in np.asarray(array, dtype=np.float64).reshape(-1)]


def observation_dump(
    observation: dict[str, Any],
    result: dict[str, Any],
    *,
    depth_image: np.ndarray,
    depth_for_policy: np.ndarray,
    scales: dict[str, float],
    depth_normalisation: str,
) -> dict[str, Any]:
    """JSON-safe dump of the observation pieces for one control step (for the Phase 0 diff)."""
    depth = np.asarray(depth_image, dtype=np.float32)
    depth_pol = np.asarray(depth_for_policy, dtype=np.float32)
    dump = {
        "command": dict(observation.get("command") or {}),
        "raw_inputs": {
            "base_ang_vel": _float_list(observation["base_ang_vel"]),
            "projected_gravity": _float_list(observation["projected_gravity"]),
            "joint_pos_by_name": {str(k): float(v) for k, v in observation["joint_pos"].items()},
            "joint_vel_by_name": {str(k): float(v) for k, v in observation["joint_vel"].items()},
        },
        "normalisation": {
            "obs_scales": {str(k): float(v) for k, v in scales.items()},
            "depth_normalisation": depth_normalisation,
        },
        "proprio_frame_45": _float_list(result["proprio_frame"]),
        "proprio_frame_labels": je.proprio_frame_labels(scales),
        "proprio_hist_1x450": _float_list(result["proprio_hist"]),
        "depth_published_normalised_shape": list(depth.shape),
        "depth_published_normalised_sha256": hashlib.sha256(depth.tobytes()).hexdigest(),
        "depth_published_normalised_25x60": depth.tolist(),
        "depth_for_policy_shape": list(depth_pol.shape),
        "depth_for_policy_sha256": hashlib.sha256(depth_pol.tobytes()).hexdigest(),
        "depth_for_policy_25x60": depth_pol.tolist(),
        "depth_stack_1x2x25x60": np.asarray(result["depth_stack"], dtype=np.float32).tolist(),
        "feature_512": _float_list(result["feature"]),
        "hidden_512": _float_list(result["hidden"]),
        "actions_12": _float_list(result["actions"]),
        "joint_targets_by_name": {str(k): float(v) for k, v in result["joint_targets"].items()},
        "joint_targets_array_12": _float_list(result["joint_targets_array"]),
        "estimator_ran": bool(result["estimator_ran"]),
    }
    return dump


def _make_pattern_cfg(pattern_name: str):
    """Build an Isaac Lab PatternBaseCfg subclass whose rays come from :func:`ray_directions`."""
    import torch
    from isaaclab.sensors.ray_caster.patterns import PatternBaseCfg
    from isaaclab.utils import configclass

    dirs_np = ray_directions(pattern_name)

    def _pattern_func(cfg, device):
        dirs = torch.as_tensor(dirs_np, dtype=torch.float32, device=device)
        return torch.zeros_like(dirs), dirs

    @configclass
    class _JepLoLab3PatternCfg(PatternBaseCfg):
        func: Callable = _pattern_func

    return _JepLoLab3PatternCfg()


def _build_lidar_cfg(args, mesh_prim_path: str):
    """RayCasterCfg for the JEPLO sensor on the fused robot (Lab 3.0 XYZW offsets). UNTESTED IN SIMULATOR."""
    from isaaclab.sensors import RayCasterCfg

    from common.cerberus_description.go2_arx5_spec import GO2_ARX5_BASE_PRIM_REL_PATH

    offset_quat = (
        SENSOR_OFFSET_QUAT_XYZW_X180 if args.lidar_offset_quat == "x180"
        else SENSOR_OFFSET_QUAT_XYZW_LEGACY_WXYZ
    )
    return RayCasterCfg(
        prim_path=f"/World/envs/env_0/Robot/{GO2_ARX5_BASE_PRIM_REL_PATH}",
        offset=RayCasterCfg.OffsetCfg(pos=SENSOR_OFFSET_POS, rot=offset_quat),
        ray_alignment="base",
        pattern_cfg=_make_pattern_cfg(args.lidar_pattern),
        max_distance=l2d.MAX_DISTANCE_M,
        mesh_prim_paths=[mesh_prim_path],
        update_period=0.02,
        debug_vis=False,
    )


def _offset_quat_for_args(args) -> tuple[float, float, float, float]:
    return (
        SENSOR_OFFSET_QUAT_XYZW_X180 if args.lidar_offset_quat == "x180"
        else SENSOR_OFFSET_QUAT_XYZW_LEGACY_WXYZ
    )


def _runtime_joint_names(robot) -> list[str]:
    names = getattr(robot, "joint_names", None)
    if names is None:
        names = getattr(getattr(robot, "data", None), "joint_names", None)
    if not names:
        raise RuntimeError("robot exposes no joint_names; cannot map joints by name")
    return [str(n) for n in names]


def _make_observation(robot, runtime_joint_names, command: dict[str, float], depth, args) -> dict[str, Any]:
    data = robot.data
    raw_quat = [float(v) for v in data.root_quat_w[0].detach().cpu()]
    base_quat_xyzw = raw_quat_to_xyzw(raw_quat, args.quat_order)
    ang_src = getattr(data, "root_com_ang_vel_b", None)
    if ang_src is None:
        ang_src = data.root_ang_vel_b
    base_ang_vel = np.array([float(v) for v in ang_src[0].detach().cpu()], dtype=np.float32)
    projected_gravity = projected_gravity_xyzw(base_quat_xyzw).astype(np.float32)
    pos_vals = data.joint_pos[0].detach().cpu().numpy()
    vel_vals = data.joint_vel[0].detach().cpu().numpy()
    if args.joint_order == "contract":
        joint_pos = {name: float(v) for name, v in zip(runtime_joint_names, pos_vals)}
        joint_vel = {name: float(v) for name, v in zip(runtime_joint_names, vel_vals)}
    else:  # runtime_slice: emulate a positional "first 12 are legs" mistake
        joint_pos = {name: float(pos_vals[i]) for i, name in enumerate(je.JOINT_ORDER)}
        joint_vel = {name: float(vel_vals[i]) for i, name in enumerate(je.JOINT_ORDER)}
    return {
        "base_ang_vel": base_ang_vel,
        "projected_gravity": projected_gravity,
        "command": dict(command),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "depth": np.asarray(depth, dtype=np.float32),
    }


def _depth_for_step(sensor, base_pos, base_quat_xyzw, accumulator, step: int, args, offset_quat):
    """One LiDAR update (ray-order or spherical projection) -> (published image or None, latest depth or None)."""
    hits = sensor.data.ray_hits_w[0].detach().cpu().numpy()
    sensor_pos, sensor_quat = sensor_pose_from_base(
        base_pos, base_quat_xyzw, SENSOR_OFFSET_POS, offset_quat
    )
    if args.lidar_projection == "ray_order":
        ranges = l2d.ranges_from_raycaster_hits(hits, sensor_pos, sensor_quat)
        grid = ray_order_range_grid(ranges)
        return accumulator.update_grid(grid, step)
    local = l2d.points_in_sensor_frame_xyzw(hits, sensor_pos, sensor_quat)
    return accumulator.update(local, step)


def run(args) -> int:
    """Simulator run (all simulator imports are local; UNTESTED IN SIMULATOR)."""
    import torch

    from policy.locomotion.eval import scene_env as se

    if not args.models:
        raise SystemExit("--models (or JEPLO_MODELS) is required: point it at the adapted ONNX pair directory")
    if args.walk_steps < MIN_WALK_STEPS:
        raise SystemExit(f"--walk-steps must be at least {MIN_WALK_STEPS} (got {args.walk_steps})")
    if args.dt <= 0:
        raise SystemExit("--dt must be positive")

    encoder, actor = je.open_onnx_sessions(args.models)
    offset_quat = _offset_quat_for_args(args)
    from policy.locomotion.core.platforms.registry import get_platform

    platform_cfg = get_platform("go2_arx5")
    if args.env == "flat":
        task = platform_cfg.flat_play_task_id
    else:
        task = se.task_for_embodiment("go2_arx5")
    lidar_mesh_path = "/World/scan_proxy" if args.env == "scene" else "/World/ground"
    lidar_cfg = _build_lidar_cfg(args, lidar_mesh_path)
    extra_sensors = {"jeplo_lidar": lidar_cfg}
    if args.env == "flat":
        env, _scene = se.build_flat_env(
            task=task, num_envs=1, episode_length_s=args.episode_length_s, seed=args.seed,
            extra_sensors=extra_sensors,
        )
    else:
        if not args.scene:
            raise SystemExit("--scene is required with --env scene")
        parts = [float(v) for v in (args.start or "0,0,0").split(",")]
        yaw = parts[2] if len(parts) > 2 else 0.0
        floor_z = parts[3] if len(parts) > 3 else 0.0
        env, _scene = se.build_loco_env(
            args.scene, [(parts[0], parts[1], yaw, floor_z)], task=task, seed=args.seed,
            episode_length_s=args.episode_length_s, with_cameras=False, extra_sensors=extra_sensors,
        )

    raw_env = env.unwrapped
    terrain_info = collect_terrain_info(getattr(raw_env, "cfg", None), raw_env)
    if args.env == "flat" and not terrain_info["is_flat_plane"]:
        raise RuntimeError(
            f"--env flat task {task} resolved to terrain_type={terrain_info['terrain_type']!r}, expected 'plane' "
            "(refusing to report a rough/random-terrain check as flat)"
        )
    runtime_info = runtime_versions_info(torch)
    robot = raw_env.scene["robot"]
    sensor = raw_env.scene["jeplo_lidar"]
    runtime_joint_names = _runtime_joint_names(robot)
    runtime_defaults = {
        name: float(v) for name, v in zip(
            runtime_joint_names, robot.data.default_joint_pos[0].detach().cpu().numpy()
        )
    }
    env_default_legs = np.array(
        [runtime_defaults[name] for name in je.JOINT_ORDER], dtype=np.float64
    )
    scales = je.obs_scales("jeplo" if args.normalisation == "jeplo" else "none")
    runner = je.LegPolicyRunner(
        encoder, actor,
        scales=scales,
        action_scale=args.action_scale,
        action_offset=args.action_offset,
        estimator_every=je.ESTIMATOR_EVERY,
        depth_delay_frames=int(args.depth_delay_frames),
    )
    accumulator = l2d.SphericalDepthAccumulator(
        noise_std_m=args.lidar_noise_std,
        bottom_dropout_fraction=args.lidar_dropout,
        seed=args.lidar_seed,
    )
    hook = se.VelocityCommandHook(env)
    cfg = raw_env.cfg
    sim_dt = float(getattr(getattr(cfg, "sim", None), "dt", float("nan")))
    decimation = int(getattr(cfg, "decimation", 0) or 0)
    env_control_dt = sim_dt * decimation if decimation else float("nan")
    device = raw_env.device

    zero_cmd = {"vx": 0.0, "vy": 0.0, "wz": 0.0}
    walk_cmd = {"vx": float(args.vx), "vy": float(args.vy), "wz": float(args.wz)}
    depth_latest = np.ones((l2d.V, l2d.H), dtype=np.float32)
    stand_rows: list[dict[str, Any]] = []
    walk_rows: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    dump_step0 = None
    dump_first_walk = None
    walk_start_pos = None
    walk_end_pos = None
    overall_fell = False
    fall_step = None
    completed = 0
    total_steps = int(args.stand_steps) + int(args.walk_steps)
    for step in range(total_steps):
        phase = "stand" if step < int(args.stand_steps) else "walk"
        command = zero_cmd if phase == "stand" else walk_cmd
        if phase == "walk" and walk_start_pos is None:
            walk_start_pos = robot.data.root_pos_w[0].detach().cpu().numpy().copy()
        cmd_tensor = torch.tensor(
            [[command["vx"], command["vy"], command["wz"]]], device=device, dtype=torch.float32
        )
        hook.apply(cmd_tensor)
        raw_quat = [float(v) for v in robot.data.root_quat_w[0].detach().cpu()]
        base_quat_xyzw = raw_quat_to_xyzw(raw_quat, args.quat_order)
        base_pos = robot.data.root_pos_w[0].detach().cpu().numpy()
        published = _depth_for_step(sensor, base_pos, base_quat_xyzw, accumulator, step, args, offset_quat)
        if published is not None:
            depth_latest = np.asarray(published, dtype=np.float32)
        depth_for_policy = (
            (depth_latest * l2d.MAX_DISTANCE_M).astype(np.float32)
            if args.normalisation == "none" else depth_latest
        )
        obs = _make_observation(robot, runtime_joint_names, command, depth_for_policy, args)
        result = runner.act(obs)
        if step == 0:
            dump_step0 = observation_dump(
                obs, result, depth_image=depth_latest, depth_for_policy=depth_for_policy,
                scales=scales, depth_normalisation=args.normalisation,
            )
        if phase == "walk" and dump_first_walk is None:
            dump_first_walk = observation_dump(
                obs, result, depth_image=depth_latest, depth_for_policy=depth_for_policy,
                scales=scales, depth_normalisation=args.normalisation,
            )
        # Lab velocity action manager: target = default + 0.25*raw. Send the raw action that produces the
        # runner's chosen target (equals runner["actions"] for the default 0.25/default-offset case).
        wanted_targets = np.asarray(result["joint_targets_array"], dtype=np.float64)
        raw_env_actions = (wanted_targets - env_default_legs) / ENV_ACTION_SCALE
        env.step(torch.as_tensor(
            raw_env_actions.reshape(1, 12), device=device, dtype=torch.float32
        ))
        completed += 1
        data = robot.data
        lin_b = np.array([float(v) for v in data.root_lin_vel_b[0].detach().cpu()])
        ang_b = np.array([float(v) for v in data.root_ang_vel_b[0].detach().cpu()])
        base_pos_after = np.array([float(v) for v in data.root_pos_w[0].detach().cpu()])
        fall_flag = bool(se.read_fall_flags(env)[0].item())
        fell_now = fall_flag or base_pos_after[2] < float(args.fall_height)
        row = {
            "step": step,
            "t": round(step * float(args.dt), 4),
            "phase": phase,
            "commanded": dict(command),
            "base_lin_vel_b": [round(float(v), 4) for v in lin_b],
            "base_ang_vel_b": [round(float(v), 4) for v in ang_b],
            "base_z_m": round(float(base_pos_after[2]), 4),
            "termination_flag": fall_flag,
        }
        (stand_rows if phase == "stand" else walk_rows).append(row)
        trace.append(row)
        if phase == "walk":
            walk_end_pos = base_pos_after[:2].copy()
        if fell_now:
            overall_fell = True
            fall_step = step
            break

    walk_rows_completed = len(walk_rows)
    stand_rows_completed = len(stand_rows)
    measured_stand = summarize_velocity_rows(stand_rows)
    measured_walk = summarize_velocity_rows(walk_rows)
    measured_walk.update({
        "commanded": dict(walk_cmd),
    })
    measured_stand.update({"commanded": dict(zero_cmd)})
    if walk_start_pos is not None and walk_end_pos is not None and walk_rows_completed > 0:
        measured_walk["displacement_xy_m"] = [round(float(v), 4) for v in (walk_end_pos - walk_start_pos[:2])]
        d_xy = float(np.linalg.norm(walk_end_pos - walk_start_pos[:2]))
        measured_walk["displacement_norm_m"] = round(d_xy, 4)
        duration = float(walk_rows_completed) * float(args.dt)
        measured_walk["mean_speed_from_displacement_m_s"] = round(d_xy / duration, 4) if duration > 0 else None
    summary = {
        "script": "policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py",
        "script_label": "UNTESTED IN SIMULATOR before a pod run; this JSON is written only after simulator steps",
        "run_label": run_label_for(completed),
        "models_dir": str(args.models),
        "model_files": {
            "sensor_estimator": str(Path(args.models) / "sensor_estimator.onnx"),
            "policy": str(Path(args.models) / "policy.onnx"),
        },
        "capability_config": "configs/capabilities/jeplo_adapted.yaml (command rules from docs/COMMON.md)",
        "args": {
            "env": args.env, "scene": args.scene, "start": args.start, "seed": args.seed,
            "episode_length_s": args.episode_length_s,
            "stand_steps": args.stand_steps, "walk_steps": args.walk_steps,
            "vx": args.vx, "vy": args.vy, "wz": args.wz,
            "fall_height": args.fall_height,
            "quat_order": args.quat_order, "lidar_pattern": args.lidar_pattern,
            "lidar_offset_quat": args.lidar_offset_quat, "lidar_projection": args.lidar_projection,
            "normalisation": args.normalisation, "joint_order": args.joint_order,
            "action_scale": args.action_scale, "action_offset": args.action_offset,
            "dt": args.dt, "lidar_seed": args.lidar_seed,
            "lidar_noise_std": args.lidar_noise_std, "lidar_dropout": args.lidar_dropout,
            "depth_delay_frames": int(args.depth_delay_frames),
        },
        "runtime": runtime_info,
        "terrain": terrain_info,
        "env": {
            "task": task,
            "env_kind": args.env,
            "lidar_mesh_prim_path": lidar_mesh_path,
            "num_envs": int(raw_env.num_envs),
            "runtime_joint_names": runtime_joint_names,
            "leg_runtime_indices": je.runtime_leg_indices(runtime_joint_names).tolist(),
            "env_default_joint_pos_legs": [round(float(v), 6) for v in env_default_legs],
            "env_action_scale": ENV_ACTION_SCALE,
            "sim_dt": sim_dt,
            "decimation": decimation,
            "env_control_dt": env_control_dt,
            "policy_dt": args.dt,
            "dt_matches_env": bool(np.isfinite(env_control_dt) and abs(args.dt - env_control_dt) < 1e-9),
        },
        "stand": {
            "requested_steps": int(args.stand_steps),
            "completed_steps": stand_rows_completed,
            "fell": bool(overall_fell and fall_step is not None and fall_step < int(args.stand_steps)),
            **measured_stand,
        },
        "walk": {
            "requested_steps": int(args.walk_steps),
            "completed_steps": walk_rows_completed,
            "fell": bool(overall_fell and fall_step is not None and fall_step >= int(args.stand_steps)),
            **measured_walk,
        },
        "fell": bool(overall_fell),
        "fall_step": fall_step,
        "completed_steps": completed,
        "estimator_calls": runner.estimator_calls,
        "actor_calls": runner.actor_calls,
        "observation_dump_step0": dump_step0,
        "observation_dump_first_walk_step": dump_first_walk,
        "trace": trace,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        f"[jeplo_v1_check] wrote {out_path} | fell={overall_fell} fall_step={fall_step} "
        f"stand={stand_rows_completed} walk={walk_rows_completed} "
        f"walk_cmd={walk_cmd} measured_walk={measured_walk}",
        flush=True,
    )
    return 0 if not overall_fell else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    from common.cerberus_compat.launcher import add_launcher_args

    add_launcher_args(parser)
    args = parser.parse_args(argv)
    if args.env == "scene" and not args.scene:
        parser.error("--scene is required with --env scene")
    if args.walk_steps < MIN_WALK_STEPS:
        parser.error(f"--walk-steps must be at least {MIN_WALK_STEPS}")
    if args.dt <= 0:
        parser.error("--dt must be positive")
    if args.env == "scene":
        from common.cerberus_worlds.registry import get_backend

        get_backend("plain_usd").prepare_scene_env(args.scene)
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    app = app_launcher.app
    try:
        return run(args)
    except BaseException:  # noqa: BLE001 - record the traceback; close() can exit 0 and hide it
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    finally:
        app.close()


if __name__ == "__main__":
    sys.exit(main())
