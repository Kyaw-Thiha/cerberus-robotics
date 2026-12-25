"""Eval-side observation builder for pick_place policies (pure numpy, no torch)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from policy.manipulation.datasets.obs_spec import (
    ENV_STATE_KEY,
    IMAGE_KEYS,
    STATE_KEY,
    build_environment_state,
    build_precise_state,
    build_state,
    command_spec_for,
    load_observation_spec,
    resolve_variant,
)


class ObservationBuilderError(ValueError):
    """Raised when raw env observations do not match the observation spec."""


def _batch(arr: Any, tail_shape: tuple[int, ...], name: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == len(tail_shape):
        a = a[None]
    if a.ndim != len(tail_shape) + 1 or a.shape[1:] != tail_shape:
        raise ObservationBuilderError(f"{name} must have shape (B, {', '.join(map(str, tail_shape))}), got {a.shape}")
    return a


def build_eval_observation_batch(
    raw_obs: Mapping[str, Any],
    *,
    spec: Mapping[str, Any] | None = None,
    obs_variant: str | None = None,
    skill: str | None = None,
) -> dict[str, np.ndarray]:
    """Convert raw env observation dict into the LeRobot policy input dict (batched).

    Raw observation keys (leading batch dimension optional for single env):
      joint_pos (B,20), gripper_pos (B,2), eef_pos (B,3), eef_quat (B,4);
      vision: camera image under ``images.wrist`` or ``wrist_cam_rgb`` (uint8 RGB HWC, 0..255);
              global/front-camera observations are rejected (arm-mounted policy camera only);
      privileged: cube/plate poses as ``cube_pose`` (B,7) [pos3+quat4 xyzw] and ``plate_pose`` (B,7)
              in env-local world frame, or ``states`` dict with cube/plate root_pos/root_quat.
    Images become float32 CHW in [0, 1] with channels kept in RGB order (no BGR swap).
    """
    spec = spec or load_observation_spec(skill=skill or "pick_place")
    variant = resolve_variant(spec, obs_variant)
    joint_pos = _batch(raw_obs["joint_pos"], (len(spec["runtime_joint_order"]),), "joint_pos")
    b = joint_pos.shape[0]
    out: dict[str, np.ndarray] = {}
    if command_spec_for(spec) is not None:
        gripper = _batch(raw_obs["gripper"], (1,), "gripper")
        roll = _batch(raw_obs["body_roll"], (1,), "body_roll")
        pitch = _batch(raw_obs["body_pitch"], (1,), "body_pitch")
        height = _batch(raw_obs["body_height"], (1,), "body_height")
        lin = _batch(raw_obs["base_lin_vel"], (2,), "base_lin_vel")
        yaw = _batch(raw_obs["base_yaw_rate"], (1,), "base_yaw_rate")
        for name, arr in (("gripper", gripper), ("body_roll", roll), ("body_pitch", pitch),
                          ("body_height", height), ("base_lin_vel", lin), ("base_yaw_rate", yaw)):
            if arr.shape[0] != b:
                raise ObservationBuilderError(f"{name} batch {arr.shape[0]} != joint_pos batch {b}")
        out[STATE_KEY] = build_precise_state(
            spec, joint_pos, gripper[:, 0], roll[:, 0], pitch[:, 0], height[:, 0], lin, yaw[:, 0]
        )
    else:
        gripper_pos = _batch(raw_obs["gripper_pos"], (2,), "gripper_pos")
        eef_pos = _batch(raw_obs["eef_pos"], (3,), "eef_pos")
        eef_quat = _batch(raw_obs["eef_quat"], (4,), "eef_quat")
        for name, arr in (("gripper_pos", gripper_pos), ("eef_pos", eef_pos), ("eef_quat", eef_quat)):
            if arr.shape[0] != b:
                raise ObservationBuilderError(f"{name} batch {arr.shape[0]} != joint_pos batch {b}")
        out[STATE_KEY] = build_state(spec, joint_pos, gripper_pos, eef_pos, eef_quat).astype(np.float32)
    for image_key in IMAGE_KEYS.values():
        if image_key not in variant["features"]:
            continue
        cam = image_key.rsplit(".", 1)[-1]
        source = str(variant["features"][image_key]["source"])
        cam_key = source.rsplit("/", 1)[-1]
        frame = None
        images = raw_obs.get("images")
        if isinstance(images, Mapping) and (
            "global_cam_rgb" in images or "observation.images.global" in images
        ):
            raise ObservationBuilderError(
                "raw observation contains a legacy global/front camera image; policy cameras are ARM-mounted only "
                "(observation.images.wrist from the selected arm camera)"
            )
        if isinstance(images, Mapping):
            frame = images.get(cam) if cam in images else images.get(cam_key)
        if frame is None:
            frame = raw_obs.get(cam_key)
        if frame is None:
            raise ObservationBuilderError(f"raw observation lacks camera {cam_key!r} for {image_key}")
        arr = np.asarray(frame)
        if arr.ndim == 3:
            arr = arr[None]
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ObservationBuilderError(f"{image_key} must be (B,H,W,3), got {arr.shape}")
        resolution = [int(v) for v in spec["env"]["image_resolution"]]
        if [int(arr.shape[1]), int(arr.shape[2])] != resolution:
            raise ObservationBuilderError(f"{image_key} resolution {arr.shape[1:3]} != {resolution}")
        if arr.dtype != np.uint8:
            raise ObservationBuilderError(f"{image_key} must be uint8 RGB, got {arr.dtype}")
        if arr.shape[0] != b:
            raise ObservationBuilderError(f"{image_key} batch {arr.shape[0]} != {b}")
        # HWC -> CHW, RGB kept as recorded (no channel swap), scaled to [0,1] float32.
        out[image_key] = np.ascontiguousarray(arr.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0
    if ENV_STATE_KEY in variant["features"]:
        cube_pose = raw_obs.get("cube_pose")
        plate_pose = raw_obs.get("plate_pose")
        if cube_pose is None or plate_pose is None:
            states = raw_obs.get("states") if isinstance(raw_obs.get("states"), Mapping) else {}
            frame = spec["base_frame"]
            cube_state = states.get(frame["cube_asset"], raw_obs) if isinstance(states, Mapping) else raw_obs
            plate_state = states.get(frame["plate_asset"], raw_obs) if isinstance(states, Mapping) else raw_obs
            cp = cube_state.get("root_pos") if isinstance(cube_state, Mapping) else None
            cq = cube_state.get("root_quat") if isinstance(cube_state, Mapping) else None
            pp = plate_state.get("root_pos") if isinstance(plate_state, Mapping) else None
            pq = plate_state.get("root_quat") if isinstance(plate_state, Mapping) else None
            if cp is None or cq is None or pp is None or pq is None:
                raise ObservationBuilderError("privileged variant needs cube_pose/plate_pose or states poses")
            cube_pose = np.concatenate([_batch(cp, (3,), "cube_pos"), _batch(cq, (4,), "cube_quat")], axis=1)
            plate_pose = np.concatenate([_batch(pp, (3,), "plate_pos"), _batch(pq, (4,), "plate_quat")], axis=1)
        cube_pose = _batch(cube_pose, (7,), "cube_pose")
        plate_pose = _batch(plate_pose, (7,), "plate_pose")
        if cube_pose.shape[0] != b or plate_pose.shape[0] != b:
            raise ObservationBuilderError("cube/plate pose batch mismatch")
        out[ENV_STATE_KEY] = build_environment_state(
            spec,
            cube_pose[:, :3],
            cube_pose[:, 3:7],
            plate_pose[:, :3],
            plate_pose[:, 3:7],
        )
    return out


def assert_eval_observation(
    obs: Mapping[str, Any],
    *,
    spec: Mapping[str, Any] | None = None,
    obs_variant: str | None = None,
    skill: str | None = None,
) -> list[str]:
    """Check keys/shapes/dtypes/ranges of a built eval observation batch; returns problem strings."""
    spec = spec or load_observation_spec(skill=skill or "pick_place")
    variant = resolve_variant(spec, obs_variant)
    problems: list[str] = []
    expected = set(variant["features"])
    missing = expected - set(obs)
    extra = set(obs) - expected
    if missing:
        problems.append(f"missing keys {sorted(missing)}")
    if extra:
        if any("global" in str(k).lower() for k in extra):
            problems.append("legacy global/front camera key present; ARM-mounted wrist camera only")
        else:
            problems.append(f"unexpected keys {sorted(extra)}")
    state = np.asarray(obs.get(STATE_KEY, []))
    command_spec = command_spec_for(spec)
    want_state = command_spec.dim if command_spec is not None else 15
    if state.ndim != 2 or state.shape[1] != want_state or state.dtype != np.float32:
        problems.append(f"observation.state shape/dtype {state.shape}/{state.dtype}")
    for image_key in IMAGE_KEYS.values():
        if image_key not in variant["features"] or image_key not in obs:
            continue
        img = np.asarray(obs[image_key])
        expected_shape = tuple(int(v) for v in variant["features"][image_key]["shape"])
        # expected_shape is HWC in the spec; eval image is CHW
        h, w, c = expected_shape
        if img.ndim != 4 or img.shape[1:] != (c, h, w):
            problems.append(f"{image_key} shape {img.shape} != (B,{c},{h},{w})")
        if img.dtype != np.float32:
            problems.append(f"{image_key} dtype {img.dtype} != float32")
        if img.size and (float(img.min()) < 0.0 or float(img.max()) > 1.0):
            problems.append(f"{image_key} range [{img.min()}, {img.max()}] outside [0,1]")
    if ENV_STATE_KEY in variant["features"] and ENV_STATE_KEY in obs:
        env_state = np.asarray(obs[ENV_STATE_KEY])
        if env_state.ndim != 2 or env_state.shape[1] != 14 or env_state.dtype != np.float32:
            problems.append(f"environment_state shape/dtype {env_state.shape}/{env_state.dtype}")
    return problems
