"""Dynamic per-step arm-occlusion pixel mask for the JEPLO 60x25 LiDAR image (INFERRED geometry).

NOT JEPLO-derived (GPL-3.0) code: the authors only define the ray pattern; this module computes which of
those rays hit the arm from our own FK + capsule configuration.

`arm_occlusion_pixel_mask(arm_joint_pos_by_name, ray_dirs_sensor, capsules_cfg, sensor_pose_in_base)`
returns a boolean ``(..., 25, 60)`` mask (True = that pixel's ray hits an arm capsule within max range).
Leading dimensions are environments: ``arm_joint_pos_by_name`` is a mapping of the six arm joint names to
arrays of shape ``batch_shape`` (scalars for one pose). ``ray_dirs_sensor`` is the 60x25 ray pattern in
the sensor frame (shape ``(25, 60, 3)`` or flat ``(1500, 3)`` row-major); ``sensor_pose_in_base`` is either
``(origin_m, quat_wxyz)`` or a mapping with the same field names as ``config.yaml``'s ``sensor`` section;
``capsules_cfg`` is the capsule list from ``config.yaml`` (or a full config mapping).

Occluded pixels in the depth image: JEPLO fills unfilled rays with ``max_distance`` and normalises by the
same range, so a no-hit pixel is ``2.0 m`` (normalised ``1.0``) — see
``third_party/jeplo/.../sensor/spherical_depth_generator.py:231,302``; the dynamic mask therefore marks
pixels that must be overwritten with ``1.0`` rather than a wall/obstacle range.

Per-step cost estimate (INFERRED, not measured on GPU): each call tests ``rays x capsules`` pairs per
environment; with the config defaults ``1500 x 10 = 15,000`` ray-capsule segment-distance tests per env,
i.e. ``15,000 * num_envs`` per control step (61,440,000 pairs per step at 4096 envs), plus one arm FK per
env and one 10-capsule transform. The numpy implementation loops envs and capsules in Python (CPU only);
the optional ``torch_mask.py`` twin vectorises the same maths on a torch device.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
_BLOCKING = None
_KIN = None


def _load_blocking():
    global _BLOCKING
    if _BLOCKING is None:
        try:
            from . import blocking as module  # type: ignore
        except Exception:  # noqa: BLE001 - file-path load when not imported as a package
            path = HERE / "blocking.py"
            spec = importlib.util.spec_from_file_location("_al_blocking_for_dynamic_mask", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        _BLOCKING = module
    return _BLOCKING


def _load_kin():
    global _KIN
    if _KIN is None:
        blocking = _load_blocking()
        _KIN, _ = blocking.load_reused_modules()
    return _KIN


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else HERE / "config.yaml"
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config {p} did not parse to a mapping")
    return data


def _parse_sensor_pose(sensor_pose_in_base) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(origin_base_m (3,), quat_wxyz (4,))`` from a mapping or a (origin, quat) pair."""
    if isinstance(sensor_pose_in_base, Mapping):
        origin = None
        quat = None
        for key in ("origin_base_m", "origin_m", "pos"):
            if key in sensor_pose_in_base:
                origin = sensor_pose_in_base[key]
                break
        for key in ("orientation_quat_wxyz", "quat_wxyz", "rot", "quat"):
            if key in sensor_pose_in_base:
                quat = sensor_pose_in_base[key]
                break
        if origin is None or quat is None:
            raise ValueError("sensor_pose_in_base mapping needs an origin and a wxyz quaternion")
    else:
        try:
            origin, quat = sensor_pose_in_base
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "sensor_pose_in_base must be (origin_m, quat_wxyz) or a mapping with origin+quaternion"
            ) from exc
    origin_arr = np.asarray(origin, dtype=float).reshape(-1)
    quat_arr = np.asarray(quat, dtype=float).reshape(-1)
    if origin_arr.shape != (3,):
        raise ValueError(f"sensor origin must have shape (3,), got {origin_arr.shape}")
    if quat_arr.shape != (4,):
        raise ValueError(f"sensor quaternion must have shape (4,), got {quat_arr.shape}")
    return origin_arr, quat_arr


def _capsule_list_and_range(capsules_cfg, max_range_m, config):
    if isinstance(capsules_cfg, Mapping):
        caps = capsules_cfg["capsules"]
        if max_range_m is None and "pattern" in capsules_cfg:
            max_range_m = float(capsules_cfg["pattern"]["max_range_m"])
    elif capsules_cfg is None:
        caps = config["capsules"]
    else:
        caps = list(capsules_cfg)
    if not caps:
        raise ValueError("capsules_cfg must contain at least one capsule")
    if max_range_m is None:
        max_range_m = float(config["pattern"]["max_range_m"])
    return list(caps), float(max_range_m)


def _joint_arrays(arm_joint_pos_by_name, kin, batch_shape):
    if not isinstance(arm_joint_pos_by_name, Mapping):
        raise TypeError("arm_joint_pos_by_name must be a mapping keyed by arm joint name")
    missing = [n for n in kin.JOINT_NAMES if n not in arm_joint_pos_by_name]
    unknown = [n for n in arm_joint_pos_by_name if n not in kin.JOINT_NAMES]
    if missing or unknown:
        raise ValueError(f"arm_joint_pos_by_name keys mismatch: missing={missing}, unknown={unknown}")
    arrays = [np.asarray(arm_joint_pos_by_name[n], dtype=float) for n in kin.JOINT_NAMES]
    shape = arrays[0].shape
    for name, arr in zip(kin.JOINT_NAMES, arrays, strict=True):
        if arr.shape != shape:
            raise ValueError(f"joint {name} has shape {arr.shape}, expected {shape} for all joints")
    if shape != batch_shape:
        raise ValueError(f"joint arrays have leading shape {shape}, expected {batch_shape}")
    return arrays


def _gripper_values(gripper_joint_pos_by_name, config, batch_shape):
    defaults = {
        "joint7": float(config["gripper"]["joint7_m"]),
        "joint8": float(config["gripper"]["joint8_m"]),
    }
    if gripper_joint_pos_by_name is None:
        return {"joint7": np.full(batch_shape, defaults["joint7"]), "joint8": np.full(batch_shape, defaults["joint8"])}
    if not isinstance(gripper_joint_pos_by_name, Mapping):
        raise TypeError("gripper_joint_pos_by_name must be a mapping keyed by joint7/joint8")
    unknown = [k for k in gripper_joint_pos_by_name if k not in defaults]
    if unknown:
        raise ValueError(f"unknown gripper joint names: {unknown}")
    out = {}
    for name, default in defaults.items():
        value = np.asarray(gripper_joint_pos_by_name.get(name, default), dtype=float)
        if value.shape == ():
            out[name] = np.full(batch_shape, float(value))
        elif value.shape == batch_shape:
            out[name] = value
        else:
            raise ValueError(f"gripper {name} shape {value.shape} does not match batch shape {batch_shape}")
    return out


def arm_occlusion_pixel_mask(
    arm_joint_pos_by_name,
    ray_dirs_sensor,
    capsules_cfg,
    sensor_pose_in_base,
    *,
    max_range_m: float | None = None,
    gripper_joint_pos_by_name=None,
    config_path: str | Path | None = None,
) -> np.ndarray:
    """Boolean ``(..., 25, 60)`` mask of JEPLO rays hitting an arm capsule (True = occluded by the arm).

    Pure numpy, CPU geometry (**INFERRED**, never measured in a simulator). See module docstring for
    arguments, the no-hit pixel value and the per-step cost estimate.
    """
    blocking = _load_blocking()
    kin = _load_kin()
    config = load_config(config_path)
    caps, max_range = _capsule_list_and_range(capsules_cfg, max_range_m, config)
    origin, quat = _parse_sensor_pose(sensor_pose_in_base)
    rot = blocking.quat_wxyz_to_matrix(quat)

    dirs = np.asarray(ray_dirs_sensor, dtype=float)
    n_v = int(config["pattern"]["vertical_rays"])
    n_h = int(config["pattern"]["horizontal_rays"])
    if dirs.ndim == 3 and dirs.shape == (n_v, n_h, 3):
        dirs_flat = dirs.reshape(n_v * n_h, 3)
    elif dirs.ndim == 2 and dirs.shape == (n_v * n_h, 3):
        dirs_flat = dirs
    else:
        raise ValueError(
            f"ray_dirs_sensor must have shape ({n_v}, {n_h}, 3) or ({n_v * n_h}, 3), got {dirs.shape}"
        )
    dirs_base = dirs_flat @ rot.T
    norms = np.linalg.norm(dirs_base, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError("ray_dirs_sensor contains a zero-length direction")

    # Determine the batch shape from the joint arrays (all six must share it).
    if not isinstance(arm_joint_pos_by_name, Mapping):
        raise TypeError("arm_joint_pos_by_name must be a mapping keyed by arm joint name")
    first_name = kin.JOINT_NAMES[0]
    if first_name not in arm_joint_pos_by_name:
        raise ValueError(f"arm_joint_pos_by_name missing {first_name}")
    batch_shape = np.asarray(arm_joint_pos_by_name[first_name], dtype=float).shape
    joint_arrays = _joint_arrays(arm_joint_pos_by_name, kin, batch_shape)
    gripper = _gripper_values(gripper_joint_pos_by_name, config, batch_shape)

    n_envs = int(np.prod(batch_shape)) if batch_shape else 1
    q_batch = np.stack(joint_arrays, axis=-1).reshape(n_envs, kin.N_DOF)
    g7 = gripper["joint7"].reshape(n_envs)
    g8 = gripper["joint8"].reshape(n_envs)
    hits = np.zeros((n_envs, n_v * n_h), dtype=bool)
    for env_idx in range(n_envs):
        starts, ends, radii = blocking.pose_capsule_segments(
            q_batch[env_idx], caps, kin, {"joint7": float(g7[env_idx]), "joint8": float(g8[env_idx])}
        )
        for cap_idx in range(len(caps)):
            hits[env_idx] |= blocking.ray_capsule_hits(
                origin, dirs_base, max_range, starts[cap_idx], ends[cap_idx], radii[cap_idx]
            )
    return hits.reshape(batch_shape + (n_v, n_h))
