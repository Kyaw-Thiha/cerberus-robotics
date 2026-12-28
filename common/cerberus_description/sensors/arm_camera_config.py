"""Pure-python policy camera config for Go2 + ARX5 (Isaac Lab 3.0 only), read from ``policy_camera.yaml``.

Arm-mounted policy cameras only; the yaml is the single source of mount, optics, candidates and look poses.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --- policy camera config (single source of camera numbers) ---------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
POLICY_CAMERA_CONFIG_PATH = REPO_ROOT / "policy" / "manipulation" / "skills" / "policy_camera.yaml"
POLICY_CAMERA_SCHEMA = 1
POLICY_CAMERA_LOOK_KEYS = ("drawer", "pick", "place", "floor_pick")
ARM_LINKS = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6")

# --- switches / limits ----------------------------------------------------------------------------------------
CAMERA_MODES: tuple[str, ...] = ("arm",)
DEFAULT_CAMERA_MODE = "arm"
RANDOMIZATION_PROFILES: tuple[str, ...] = ("off", "light", "full")
DEFAULT_CAMERA_RANDOMIZATION = "off"
DEFAULT_CAMERA_RESOLUTION = 224
MIN_CAMERA_RESOLUTION = 16
MAX_CAMERA_RESOLUTION = 8192
CAMERA_UPDATE_PERIOD_S = 0.0
_ENV_NS = "{ENV_REGEX_NS}"
ROBOT_PRIM_PATH = _ENV_NS + "/Robot"
IDENTITY_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


def arm_link_prim_path(parent_link: str) -> str:
    """Prim path of an ARX5 arm link; the Go2 body ``base`` is not an arm link."""
    link = str(parent_link)
    if link not in ARM_LINKS:
        raise ValueError(f"parent_link must be an ARX5 arm link {ARM_LINKS}, got {parent_link!r}")
    base = ROBOT_PRIM_PATH + "/Geometry/base/base_link"
    if link == "base_link":
        return base
    return base + "".join(f"/link{i}" for i in range(1, ARM_LINKS.index(link) + 1))


def load_policy_camera_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate ``policy_camera.yaml`` (the only source of policy camera numbers)."""
    import yaml

    config_path = Path(path) if path is not None else POLICY_CAMERA_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"policy camera config not found: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{config_path}: policy camera config must be a mapping")
    if int(data.get("schema", -1)) != POLICY_CAMERA_SCHEMA:
        raise ValueError(
            f"{config_path}: schema must be {POLICY_CAMERA_SCHEMA}, got {data.get('schema')!r}"
        )
    candidates = data.get("camera_candidates")
    if not isinstance(candidates, dict) or not candidates:
        raise ValueError(f"{config_path}: camera_candidates must be a non-empty mapping")
    for name, entry in candidates.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{config_path}: camera candidate {name!r} must be a mapping")
        arm_link_prim_path(entry.get("parent_link"))
        for key in ("pos_xyz", "rot_xyzw", "resolution", "optics", "field_of_view_deg",
                    "data_sheet_url", "housing_size_m", "mass_kg"):
            if key not in entry:
                raise ValueError(f"{config_path}: camera candidate {name!r} missing {key!r}")
        pos, rot = entry["pos_xyz"], entry["rot_xyzw"]
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise ValueError(f"{config_path}: {name}.pos_xyz must have 3 values")
        if not isinstance(rot, (list, tuple)) or len(rot) != 4:
            raise ValueError(f"{config_path}: {name}.rot_xyzw must have 4 values")
        if abs(math.sqrt(sum(float(v) ** 2 for v in rot)) - 1.0) > 1e-3:
            raise ValueError(f"{config_path}: {name}.rot_xyzw must be unit length")
        res = entry["resolution"]
        if isinstance(res, bool) or not isinstance(res, int) or res <= 0:
            raise ValueError(f"{config_path}: {name}.resolution must be a positive int")
        optics = entry["optics"]
        if not isinstance(optics, dict):
            raise ValueError(f"{config_path}: {name}.optics must be a mapping")
        for key in ("focal_length", "focus_distance", "horizontal_aperture"):
            value = float(optics.get(key, 0.0))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{config_path}: {name}.optics.{key} must be > 0")
        clip = optics.get("clipping_range")
        if not isinstance(clip, (list, tuple)) or len(clip) != 2:
            raise ValueError(f"{config_path}: {name}.optics.clipping_range must be [near, far]")
        near, far = float(clip[0]), float(clip[1])
        if not (math.isfinite(near) and math.isfinite(far) and 0.0 <= near < far):
            raise ValueError(f"{config_path}: {name}.optics.clipping_range must satisfy 0 <= near < far")
        fov = entry["field_of_view_deg"]
        if not isinstance(fov, (list, tuple)) or len(fov) != 2 or any(float(v) <= 0 for v in fov):
            raise ValueError(f"{config_path}: {name}.field_of_view_deg must be [h, v] > 0")
        housing = entry["housing_size_m"]
        if not isinstance(housing, (list, tuple)) or len(housing) != 3 or any(float(v) <= 0 for v in housing):
            raise ValueError(f"{config_path}: {name}.housing_size_m must be [x, y, z] > 0")
        if not str(entry["data_sheet_url"]).strip():
            raise ValueError(f"{config_path}: {name}.data_sheet_url must be non-empty")
        if not math.isfinite(float(entry["mass_kg"])) or float(entry["mass_kg"]) <= 0.0:
            raise ValueError(f"{config_path}: {name}.mass_kg must be > 0")
    selected = data.get("selected")
    if selected not in candidates:
        raise ValueError(f"{config_path}: selected {selected!r} is not in camera_candidates {sorted(candidates)}")
    looks = data.get("look_poses")
    if not isinstance(looks, dict):
        raise ValueError(f"{config_path}: look_poses must be a mapping")
    for key in POLICY_CAMERA_LOOK_KEYS:
        values = looks.get(key)
        if not isinstance(values, (list, tuple)) or len(values) != 6:
            raise ValueError(f"{config_path}: look_poses.{key} must have 6 joint angles joint1..joint6")
        if any(not math.isfinite(float(v)) for v in values):
            raise ValueError(f"{config_path}: look_poses.{key} contains a non-finite angle")
    starts = data.get("skill_start_poses")
    if starts is not None:
        if not isinstance(starts, dict):
            raise ValueError(f"{config_path}: skill_start_poses must be a mapping")
        for key, values in starts.items():
            if not isinstance(values, (list, tuple)) or len(values) != 6:
                raise ValueError(
                    f"{config_path}: skill_start_poses.{key} must have 6 joint angles joint1..joint6"
                )
            if any(not math.isfinite(float(v)) for v in values):
                raise ValueError(f"{config_path}: skill_start_poses.{key} contains a non-finite angle")
    return data


def policy_look_pose_joints(key: str, *, config: Mapping[str, Any] | None = None) -> list[float]:
    """Skill start/look joint pose: ``skill_start_poses[key]`` when set, else ``look_poses[key]``."""
    data = dict(config) if config is not None else load_policy_camera_config()
    name = str(key)
    starts = data.get("skill_start_poses") or {}
    looks = data.get("look_poses") or {}
    raw = starts.get(name, looks.get(name))
    if raw is None:
        raise KeyError(
            f"policy_camera.yaml has no look pose {name!r}; known: {sorted(set(looks) | set(starts))}"
        )
    values = [float(v) for v in raw]
    if len(values) != 6 or any(not math.isfinite(v) for v in values):
        raise ValueError(f"policy_camera.yaml pose {name!r} must have 6 finite joint angles")
    return values


def policy_camera_entry(name: str | None = None, config: Mapping[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Return ``(name, candidate)``; ``name=None`` selects ``selected`` from the config."""
    cfg = dict(config) if config is not None else load_policy_camera_config()
    selected = str(cfg["selected"]) if name is None else str(name)
    entries = cfg["camera_candidates"]
    if selected not in entries:
        raise ValueError(f"unknown policy camera {selected!r}; available {sorted(entries)}")
    return selected, entries[selected]


def policy_camera_tiled_spec(
    name: str | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    resolution: int | None = None,
    data_types: Sequence[str] = ("rgb",),
    sensor_name: str | None = None,
) -> dict[str, Any]:
    """Camera rig descriptor for one policy_camera candidate (prim path under its parent arm link)."""
    cam_name, entry = policy_camera_entry(name, config)
    parent = str(entry["parent_link"])
    sensor = str(sensor_name) if sensor_name is not None else f"candidate_{cam_name}"
    res = int(resolution if resolution is not None else entry["resolution"])
    optics = entry["optics"]
    return {
        "prim_path": arm_link_prim_path(parent) + "/" + sensor,
        "parent_link": parent,
        "pos": tuple(float(v) for v in entry["pos_xyz"]),
        "rot": tuple(float(v) for v in entry["rot_xyzw"]),
        "convention": "ros",
        "height": res,
        "width": res,
        "data_types": list(data_types),
        "focal_length": float(optics["focal_length"]),
        "focus_distance": float(optics["focus_distance"]),
        "horizontal_aperture": float(optics["horizontal_aperture"]),
        "clipping_range": (float(optics["clipping_range"][0]), float(optics["clipping_range"][1])),
    }


def candidate_camera_specs(
    names: Sequence[str] | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    resolution: int | None = None,
    data_types: Sequence[str] = ("rgb", "depth"),
) -> dict[str, dict[str, Any]]:
    """Rig descriptors for all (or named) candidates, keyed by candidate name, for the stills env."""
    cfg = dict(config) if config is not None else load_policy_camera_config()
    selected = [str(n) for n in (names if names is not None else cfg["camera_candidates"].keys())]
    return {
        name: policy_camera_tiled_spec(
            name, config=cfg, resolution=resolution,
            data_types=data_types, sensor_name=f"candidate_{name}",
        )
        for name in selected
    }


# --- quaternion helpers (xyzw unless the name says otherwise) -----------------------------------------------
def wxyz_to_xyzw(q: Sequence[float]) -> tuple[float, float, float, float]:
    """Reorder a w-first quaternion to xyzw."""
    if len(q) != 4:
        raise ValueError(f"quaternion must have 4 components, got {len(q)}")
    w, x, y, z = (float(v) for v in q)
    return (x, y, z, w)


def xyzw_to_wxyz(q: Sequence[float]) -> tuple[float, float, float, float]:
    """Reorder an xyzw quaternion to w-first."""
    if len(q) != 4:
        raise ValueError(f"quaternion must have 4 components, got {len(q)}")
    x, y, z, w = (float(v) for v in q)
    return (w, x, y, z)


def quat_rotate_xyzw(q: Sequence[float], vector: Sequence[float]) -> tuple[float, float, float]:
    """Rotate ``vector`` by ``q`` (xyzw)."""
    if len(q) != 4:
        raise ValueError(f"quaternion must have 4 components, got {len(q)}")
    if len(vector) != 3:
        raise ValueError(f"vector must have 3 components, got {len(vector)}")
    x, y, z, w = (float(v) for v in q)
    vx, vy, vz = (float(v) for v in vector)
    r = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    return tuple(r[i][0] * vx + r[i][1] * vy + r[i][2] * vz for i in range(3))  # type: ignore[return-value]


def _normalize(v: Sequence[float]) -> tuple[float, float, float]:
    norm = math.sqrt(sum(float(c) * float(c) for c in v))
    if norm <= 0.0:
        raise ValueError("cannot normalize a zero vector")
    return tuple(float(c) / norm for c in v)  # type: ignore[return-value]


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _normalize_quat(q: Sequence[float]) -> tuple[float, float, float, float]:
    norm = math.sqrt(sum(float(c) * float(c) for c in q))
    if norm <= 0.0:
        raise ValueError("cannot normalize a zero quaternion")
    return tuple(float(c) / norm for c in q)  # type: ignore[return-value]


def _matrix_to_quat_xyzw(columns: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Convert a rotation matrix given as basis-vector columns to an xyzw quaternion."""
    m00, m10, m20 = columns[0]
    m01, m11, m21 = columns[1]
    m02, m12, m22 = columns[2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return _normalize_quat((x, y, z, w))


def look_at_quat_xyzw(
    eye: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float, float]:
    """Optical-frame (ROS) rotation pointing +Z at ``target`` with world ``up`` (+X right, +Y down)."""
    forward = _normalize(tuple(float(t) - float(e) for t, e in zip(target, eye)))
    up_n = _normalize(up)
    if abs(_dot(forward, up_n)) > 1.0 - 1e-9:
        raise ValueError("look_at is degenerate: forward is parallel to up")
    right = _normalize(_cross(forward, up_n))
    down = _cross(forward, right)
    return _matrix_to_quat_xyzw((right, down, forward))


@dataclass(frozen=True)
class CameraMount:
    """A camera offset in its parent link's frame, with the rotation in xyzw."""

    pos_xyz: tuple[float, float, float]
    rot_xyzw: tuple[float, float, float, float]


# --- policy camera validation ---------------------------------------------------------------------------------
def validate_camera_mode(mode: Any) -> str:
    if mode not in CAMERA_MODES:
        raise ValueError(
            f"camera_mode must be one of {CAMERA_MODES}, got {mode!r}; Go2 body/front and room "
            "cameras are no longer policy inputs (old datasets/checkpoints must be re-recorded/retrained)"
        )
    return mode


def validate_camera_resolution(resolution: Any) -> int:
    if isinstance(resolution, bool) or not isinstance(resolution, int):
        raise ValueError(f"camera_resolution must be an int, got {resolution!r}")
    if not MIN_CAMERA_RESOLUTION <= resolution <= MAX_CAMERA_RESOLUTION:
        raise ValueError(
            f"camera_resolution must be in [{MIN_CAMERA_RESOLUTION}, {MAX_CAMERA_RESOLUTION}], got {resolution}"
        )
    return resolution


def validate_policy_cameras(cameras: Mapping[str, Mapping[str, Any]]) -> None:
    """Raise if any policy input camera is not attached to an ARX5 arm link (base_link..link6)."""
    for name, camera in cameras.items():
        parent = camera.get("parent_link")
        prim_path = str(camera.get("prim_path", ""))
        if not isinstance(parent, str) or parent not in ARM_LINKS:
            raise ValueError(
                f"policy input camera {name!r} is not attached to an ARM link ({ARM_LINKS[0]}..{ARM_LINKS[-1]}): "
                f"parent_link={parent!r}, prim_path={prim_path!r}. The Go2 base, front/body camera and "
                "room/fixed cameras are never policy inputs; old datasets/checkpoints made with a global "
                "camera must be re-recorded/retrained with the arm-mounted selected camera."
            )
        prefix = arm_link_prim_path(parent) + "/"
        if not prim_path.startswith(prefix):
            raise ValueError(
                f"policy input camera {name!r} is not attached to an ARM link ({ARM_LINKS[0]}..{ARM_LINKS[-1]}): "
                f"parent_link={parent!r} expects prim_path under {prefix!r}, got {prim_path!r}. A room-fixed "
                "camera or Go2 body camera is never a policy input."
            )


def validate_randomization_profile(profile: Any) -> str:
    if profile not in RANDOMIZATION_PROFILES:
        raise ValueError(
            f"camera_randomization must be one of {RANDOMIZATION_PROFILES}, got {profile!r}"
        )
    return profile


@dataclass(frozen=True)
class CameraRigSpec:
    """Validated arm-camera switches shared by the CLI, the embodiment and the tests."""

    camera_mode: str = DEFAULT_CAMERA_MODE
    camera_resolution: int = DEFAULT_CAMERA_RESOLUTION
    camera_randomization: str = DEFAULT_CAMERA_RANDOMIZATION

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_mode", validate_camera_mode(self.camera_mode))
        object.__setattr__(self, "camera_resolution", validate_camera_resolution(self.camera_resolution))
        object.__setattr__(self, "camera_randomization", validate_randomization_profile(self.camera_randomization))

    @classmethod
    def from_args(cls, args: Any) -> CameraRigSpec:
        return cls(
            camera_mode=getattr(args, "camera_mode", DEFAULT_CAMERA_MODE),
            camera_resolution=getattr(args, "camera_resolution", DEFAULT_CAMERA_RESOLUTION),
            camera_randomization=getattr(args, "camera_randomization", DEFAULT_CAMERA_RANDOMIZATION),
        )

    @property
    def resolution_xy(self) -> tuple[int, int]:
        return (self.camera_resolution, self.camera_resolution)

    @property
    def camera_names(self) -> tuple[str, ...]:
        return ("wrist_cam",)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_mode": self.camera_mode,
            "camera_resolution": self.camera_resolution,
            "camera_randomization": self.camera_randomization,
            "update_period_s": CAMERA_UPDATE_PERIOD_S,
            "camera_names": list(self.camera_names),
        }


def camera_rig_placeholders(spec: CameraRigSpec, robot_xy: Sequence[float]) -> dict[str, Any]:
    """Isaac-free description of the single selected arm-mounted policy camera."""
    del robot_xy
    cfg = load_policy_camera_config()
    selected = str(cfg["selected"])
    entry = cfg["camera_candidates"][selected]
    tiled = policy_camera_tiled_spec(
        selected, config=cfg, resolution=spec.camera_resolution, data_types=("rgb", "depth"), sensor_name="wrist_cam"
    )
    height, width = spec.resolution_xy
    rig: dict[str, Any] = {
        "wrist_cam": {
            "prim_path": tiled["prim_path"],
            "parent_link": tiled["parent_link"],
            "data_types": ["rgb", "depth"],
            "height": height,
            "width": width,
            "update_period": CAMERA_UPDATE_PERIOD_S,
            "mount": CameraMount(tuple(tiled["pos"]), tuple(tiled["rot"])),
            "focal_length": tiled["focal_length"],
            "focus_distance": tiled["focus_distance"],
            "horizontal_aperture": tiled["horizontal_aperture"],
            "clipping_range": tiled["clipping_range"],
            "candidate": selected,
            "field_of_view_deg": list(entry["field_of_view_deg"]),
        }
    }
    validate_policy_cameras(rig)
    return rig
