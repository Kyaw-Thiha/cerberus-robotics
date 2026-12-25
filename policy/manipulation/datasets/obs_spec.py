"""Pure-python observation/action spec loader and observation vector builders for IL skills.

Reads sibling ``skills/<skill>/observation.yaml`` (pick_place or articulated_open drawer); no torch/
h5py/lerobot imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SKILLS_ROOT = Path(__file__).resolve().parents[1] / "skills"
DEFAULT_SKILL = "pick_place"
SPEC_PATHS: dict[str, Path] = {
    "pick_place": SKILLS_ROOT / "pick_place" / "observation.yaml",
    "articulated_open": SKILLS_ROOT / "articulated_open" / "observation.yaml",
    "floor_pick": SKILLS_ROOT / "floor_pick" / "observation.yaml",
    "counter_pick": SKILLS_ROOT / "counter_pick" / "observation.yaml",
}
SPEC_PATH = SPEC_PATHS[DEFAULT_SKILL]
OBS_VARIANTS: tuple[str, ...] = ("vision", "privileged")
SELECTED_CAMERA = "selected"
COMMAND_SPEC_ID = "precise_body_command"


def selected_camera_resolution() -> int:
    """Square policy image size from the selected camera in policy_camera.yaml (single source)."""
    from common.cerberus_description.sensors.arm_camera_config import (
        load_policy_camera_config,
        policy_camera_entry,
    )

    _name, entry = policy_camera_entry(config=load_policy_camera_config())
    return int(entry["resolution"])


def command_spec_for(spec: Mapping[str, Any]):
    """CommandSpec named by an observation spec (never retyped); None for the legacy 15/7 specs."""
    from policy.interfaces.body_command import PRECISE_BODY_COMMAND

    name = spec.get("command_spec")
    if name in (None, ""):
        return None
    if str(name) != COMMAND_SPEC_ID:
        raise ObsSpecError(f"unknown command_spec {name!r}; expected {COMMAND_SPEC_ID!r}")
    return PRECISE_BODY_COMMAND
IMAGE_KEYS: dict[str, str] = {
    "wrist": "observation.images.wrist",
}
FORBIDDEN_GLOBAL_IMAGE_FEATURE = "observation.images.global"
GLOBAL_CAMERA_ERROR = (
    "old dataset/checkpoint uses a global/front camera (observation.images.global or camera_sensors global); "
    "policy cameras are ARM-mounted only now: re-record with the selected arm camera and observation.images.wrist"
)
ENV_STATE_KEY = "observation.environment_state"
STATE_KEY = "observation.state"
ACTION_KEY = "action"


class ObsSpecError(ValueError):
    """Raised when the observation spec or variant is invalid."""


def spec_path_for(skill: str = DEFAULT_SKILL) -> Path:
    if path := SPEC_PATHS.get(str(skill)):
        return path
    raise ObsSpecError(f"unknown skill {skill!r}; expected one of {sorted(SPEC_PATHS)}")


def _resolve_camera_tokens(spec: dict[str, Any], image_resolution: Sequence[int] | None = None) -> None:
    """Replace the 'selected' camera tokens with the policy camera size (or a recorded dataset size)."""
    if image_resolution is None:
        res = [selected_camera_resolution()] * 2
    else:
        res = [int(v) for v in image_resolution]
        if len(res) != 2 or res[0] != res[1]:
            raise ObsSpecError(f"image_resolution must be square [H, W], got {list(image_resolution)!r}")
    env = spec.get("env")
    if isinstance(env, dict) and env.get("image_resolution") in (SELECTED_CAMERA, "camera", None):
        env["image_resolution"] = list(res)
    for variant in (spec.get("variants") or {}).values():
        if not isinstance(variant, Mapping):
            continue
        for key, feature in (variant.get("features") or {}).items():
            if not str(key).startswith("observation.images."):
                continue
            if feature.get("shape") in (SELECTED_CAMERA, "camera", None):
                channels = int(feature.get("channels", 3))
                feature["shape"] = [res[0], res[1], channels]
    if spec.get("command_spec"):
        command_spec = command_spec_for(spec)
        action = spec.setdefault("action", {})
        if isinstance(action, dict):
            action["dim"] = command_spec.dim
        for variant in (spec.get("variants") or {}).values():
            features = (variant or {}).get("features") or {}
            if STATE_KEY in features:
                features[STATE_KEY]["shape"] = [command_spec.dim]
                features[STATE_KEY].setdefault("command_spec", command_spec.name)


def load_observation_spec(
    path: str | Path | None = None, *, skill: str = DEFAULT_SKILL,
    image_resolution: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Load and validate an observation/action spec (default pick_place; path overrides skill).

    ``image_resolution`` overrides the policy camera size when loading an old dataset with its own
    recorded resolution; otherwise the size comes from the selected policy_camera.yaml candidate.
    """
    spec_path = Path(path) if path is not None else spec_path_for(skill)
    with spec_path.open(encoding="utf-8") as fh:
        spec = yaml.safe_load(fh) or {}
    _resolve_camera_tokens(spec, image_resolution)
    validate_observation_spec(spec)
    return spec


def validate_observation_spec(spec: Mapping[str, Any]) -> None:
    if not isinstance(spec, Mapping):
        raise ObsSpecError("observation spec must be a mapping")
    variants = spec.get("variants")
    if not isinstance(variants, Mapping) or not variants:
        raise ObsSpecError("spec must define at least one observation variant")
    if set(variants) - set(OBS_VARIANTS):
        raise ObsSpecError(f"unknown spec variants {sorted(set(variants) - set(OBS_VARIANTS))}")
    variant = spec.get("obs_variant")
    if variant not in variants:
        raise ObsSpecError(f"obs_variant must be one of {list(variants)}, got {variant!r}")
    command_spec = command_spec_for(spec)
    for name, v in variants.items():
        if not isinstance(v, Mapping) or not isinstance(v.get("features"), Mapping):
            raise ObsSpecError(f"variant {name!r} must define features")
        for feature_key in v["features"]:
            if str(feature_key) == FORBIDDEN_GLOBAL_IMAGE_FEATURE or (
                str(feature_key).startswith("observation.images.") and feature_key not in IMAGE_KEYS.values()
            ):
                raise ObsSpecError(
                    f"variant {name!r} has forbidden camera feature {feature_key!r}: {GLOBAL_CAMERA_ERROR}"
                )
        if STATE_KEY not in v["features"]:
            raise ObsSpecError(f"variant {name!r} lacks {STATE_KEY}")
        shape = v["features"][STATE_KEY].get("shape")
        want_state = command_spec.dim if command_spec is not None else 15
        if not isinstance(shape, list) or len(shape) != 1 or int(shape[0]) != want_state:
            raise ObsSpecError(f"variant {name!r} observation.state shape must be [{want_state}], got {shape!r}")
    action = spec.get("action")
    want_action = command_spec.dim if command_spec is not None else 7
    if not isinstance(action, Mapping) or int(action.get("dim", 0)) != want_action:
        raise ObsSpecError(f"action must have dim {want_action}, got {action!r}")
    order = spec.get("runtime_joint_order")
    if not isinstance(order, list) or len(order) != 20 or len(set(order)) != 20:
        raise ObsSpecError("runtime_joint_order must list 20 unique joint names")
    for name in list(spec.get("arm_joint_names") or []) + list(spec.get("gripper_joint_names") or []):
        if name not in order:
            raise ObsSpecError(f"joint {name!r} absent from runtime_joint_order")


def resolve_variant(spec: Mapping[str, Any], obs_variant: str | None = None) -> dict[str, Any]:
    """Return ``{"name": ..., "features": ..., ...}`` for the selected variant (spec default when None)."""
    variants = spec["variants"]
    name = obs_variant if obs_variant is not None else spec["obs_variant"]
    if name not in variants:
        raise ObsSpecError(f"unknown obs_variant {name!r}; expected one of {list(variants)}")
    variant = dict(spec["variants"][name])
    variant["name"] = name
    variant["features"] = dict(variant["features"])
    return variant


def feature_keys(spec: Mapping[str, Any], obs_variant: str | None = None) -> tuple[str, ...]:
    """LeRobot feature keys (excluding action) for a variant, in a stable order."""
    variant = resolve_variant(spec, obs_variant)
    keys: list[str] = []
    for image_key in IMAGE_KEYS.values():
        if image_key in variant["features"]:
            keys.append(image_key)
    keys.append(STATE_KEY)
    if ENV_STATE_KEY in variant["features"]:
        keys.append(ENV_STATE_KEY)
    return tuple(keys)


def all_dataset_features(spec: Mapping[str, Any], obs_variant: str | None = None) -> dict[str, dict[str, Any]]:
    """LeRobot v3 ``info.json`` feature entries for one variant plus ``action``."""
    variant = resolve_variant(spec, obs_variant)
    out: dict[str, dict[str, Any]] = {}
    for key, ft in variant["features"].items():
        dtype = "video" if ft.get("lerobot_dtype") == "video" else str(ft["dtype"])
        out[key] = {
            "dtype": dtype,
            "shape": [int(v) for v in ft["shape"]],
            "names": ["height", "width", "channels"] if dtype == "video" else None,
        }
    out[ACTION_KEY] = {"dtype": "float32", "shape": [int(spec["action"]["dim"])], "names": None}
    return out


def joint_indices(spec: Mapping[str, Any], names: Sequence[str]) -> list[int]:
    """Indices of ``names`` in the recorded runtime joint order, by name only."""
    order = list(spec["runtime_joint_order"])
    index = {name: i for i, name in enumerate(order)}
    missing = [name for name in names if name not in index]
    if missing:
        raise ObsSpecError(f"joint(s) not in runtime_joint_order: {missing}")
    return [index[name] for name in names]


def arm_joint_indices(spec: Mapping[str, Any]) -> list[int]:
    return joint_indices(spec, spec["arm_joint_names"])


def build_precise_state(
    spec: Mapping[str, Any],
    joint_pos: np.ndarray,
    gripper: np.ndarray,
    body_roll: np.ndarray,
    body_pitch: np.ndarray,
    body_height: np.ndarray,
    base_lin_vel: np.ndarray,
    base_yaw_rate: np.ndarray,
) -> np.ndarray:
    """Assemble the precise-body-command observation/action vector in CommandSpec field order."""
    command_spec = command_spec_for(spec)
    if command_spec is None:
        raise ObsSpecError(f"skill spec {spec.get('skill')!r} does not declare command_spec")
    jp = np.asarray(joint_pos, dtype=np.float32)
    if jp.ndim != 2:
        raise ObsSpecError("joint_pos must be 2-D (T, dim)")
    n = jp.shape[0]
    cols: dict[str, np.ndarray] = {
        "arm_joint_pos": jp[:, arm_joint_indices(spec)],
        "gripper": np.asarray(gripper, dtype=np.float32).reshape(n, 1),
        "base_lin_vel": np.asarray(base_lin_vel, dtype=np.float32).reshape(n, 2),
        "base_yaw_rate": np.asarray(base_yaw_rate, dtype=np.float32).reshape(n, 1),
        "body_roll": np.asarray(body_roll, dtype=np.float32).reshape(n, 1),
        "body_pitch": np.asarray(body_pitch, dtype=np.float32).reshape(n, 1),
        "body_height": np.asarray(body_height, dtype=np.float32).reshape(n, 1),
    }
    out = np.zeros((n, command_spec.dim), dtype=np.float32)
    for name, sl in command_spec.slices.items():
        out[:, sl] = cols[name]
    return out


def build_state(
    spec: Mapping[str, Any],
    joint_pos: np.ndarray,
    gripper_pos: np.ndarray,
    eef_pos: np.ndarray,
    eef_quat: np.ndarray,
) -> np.ndarray:
    """Assemble the 15-d observation.state: arm joints (6), gripper (2), eef pos (3), eef quat (4)."""
    jp = np.asarray(joint_pos, dtype=np.float32)
    gp = np.asarray(gripper_pos, dtype=np.float32)
    ep = np.asarray(eef_pos, dtype=np.float32)
    eq = np.asarray(eef_quat, dtype=np.float32)
    if jp.ndim != 2 or gp.ndim != 2 or ep.ndim != 2 or eq.ndim != 2:
        raise ObsSpecError("state inputs must be 2-D (T, dim)")
    n = jp.shape[0]
    if not (gp.shape[0] == ep.shape[0] == eq.shape[0] == n):
        raise ObsSpecError("state inputs have mismatched T")
    arm = jp[:, arm_joint_indices(spec)]
    if gp.shape[1] != 2 or ep.shape[1] != 3 or eq.shape[1] != 4:
        raise ObsSpecError(
            f"expected gripper(2)/eef_pos(3)/eef_quat(4), got {gp.shape[1]}/{ep.shape[1]}/{eq.shape[1]}"
        )
    return np.concatenate([arm, gp, ep, eq], axis=1).astype(np.float32)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]], axis=-1)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of xyzw quaternions (broadcast)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    qv = np.stack([v[..., 0], v[..., 1], v[..., 2], np.zeros_like(v[..., 0])], axis=-1)
    return quat_mul(quat_mul(q, qv), quat_conjugate(q))[..., :3]


def to_base_frame(
    pos: np.ndarray,
    quat: np.ndarray,
    base_pos: Sequence[float],
    base_quat: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Transform env-local positions/orientations (xyzw) into the robot base frame."""
    bp = np.asarray(base_pos, dtype=np.float64)
    bq = np.asarray(base_quat, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    quat = np.asarray(quat, dtype=np.float64)
    inv = quat_conjugate(bq)
    base_pos_out = quat_rotate(inv, pos - bp)
    base_quat_out = quat_mul(inv, quat)
    norm = np.linalg.norm(base_quat_out, axis=-1, keepdims=True)
    base_quat_out = base_quat_out / np.where(norm == 0.0, 1.0, norm)
    return base_pos_out.astype(np.float32), base_quat_out.astype(np.float32)


def build_environment_state(
    spec: Mapping[str, Any],
    cube_pos: np.ndarray,
    cube_quat: np.ndarray,
    plate_pos: np.ndarray,
    plate_quat: np.ndarray,
    *,
    base_pos: np.ndarray | Sequence[float] | None = None,
    base_quat: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Assemble the 14-d privileged observation.environment_state in the robot base frame.

    ``base_pos``/``base_quat`` default to the spec's fixed base frame, and may be per-frame arrays read
    from the HDF5 robot root_pose (world frame) when available.
    """
    frame = spec["base_frame"]
    bp = frame["robot_base_pos"] if base_pos is None else base_pos
    bq = frame["robot_base_quat"] if base_quat is None else base_quat
    cp, cq = to_base_frame(cube_pos, cube_quat, bp, bq)
    pp, pq = to_base_frame(plate_pos, plate_quat, bp, bq)
    if cp.ndim == 1:
        cp, cq, pp, pq = cp[None], cq[None], pp[None], pq[None]
    return np.concatenate([cp, cq, pp, pq], axis=1).astype(np.float32)


def validate_feature_compatibility(
    info_features: Mapping[str, Mapping[str, Any]],
    spec: Mapping[str, Any],
    obs_variant: str | None = None,
) -> list[str]:
    """Return a list of mismatches between a dataset's info.json features and the variant spec."""
    expected = all_dataset_features(spec, obs_variant)
    problems: list[str] = []
    for key in info_features:
        if str(key) == FORBIDDEN_GLOBAL_IMAGE_FEATURE or (
            str(key).startswith("observation.images.") and key not in expected
        ):
            problems.append(f"{GLOBAL_CAMERA_ERROR}: unexpected feature {key!r}")
    for key, want in expected.items():
        got = info_features.get(key)
        if got is None:
            problems.append(f"missing feature {key!r}")
            continue
        if got.get("dtype") != want["dtype"]:
            problems.append(f"{key}: dtype {got.get('dtype')!r} != {want['dtype']!r}")
        got_shape = [int(v) for v in got.get("shape", [])]
        if got_shape != want["shape"]:
            # LeRobot v3 stores video features channel-first [C,H,W]; the spec lists [H,W,C].
            if not (want["dtype"] == "video" and len(got_shape) == 3
                    and got_shape[0] == want["shape"][2]
                    and got_shape[1:] == want["shape"][:2]):
                problems.append(f"{key}: shape {got.get('shape')!r} != {want['shape']!r}")
    return problems
