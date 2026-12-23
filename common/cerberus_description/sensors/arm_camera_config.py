"""Pure-python camera configuration for the Go2 + ARX5 manipulation embodiment.

No ``isaaclab`` import: this module holds the dataclasses, validation and the mount maths the
Arena embodiment (``common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py``) composes into
real ``CameraCfg`` objects inside :func:`_build_arena_classes`. Keeping the numbers and the
quaternion conversion here makes all of it unit-testable on a CPU-only box.

Two cameras make up the rig
---------------------------
* ``wrist_cam`` -- RGB + depth on ``link5``, on a short mast above the link5 housing ~10.8 cm
  from ``joint6`` (the wrist joint), aimed by look-at at the TCP/pad midpoint so the jaws sit at
  the lower edge of the frame instead of occluding it. See :func:`wrist_camera_mount`.
* ``global_cam`` -- selected by :data:`CAMERA_MODES`:
  ``"body"`` (default, the only policy input) the Go2 body front camera from the robot
  description, ``"fixed"`` a scene camera outside the robot (debug/videos only, rejected as a
  policy input), or ``"none"`` (wrist only).

Quaternion order
----------------
Isaac Lab >= 3.0 ``OffsetCfg.rot`` is **xyzw** (identity ``(0, 0, 0, 1)``); Lab 2.x was wxyz.
See the note at the top of ``sensor_configs.py``. The literals in this module are stored
w-first only where they are copied verbatim from that file, and are converted to xyzw here with
a pure-python reorder (``to_isaac`` from ``common.cerberus_compat.quat`` depends on the
*installed* Lab's convention, so it is a cross-check in the tests, not the source of truth).
Camera ``rot`` values are therefore written xyzw, explicitly, for the Lab 3.0 line.

The ``randomization`` profile is a reserved slot: ``"off"`` | ``"light"`` | ``"full"``. Nothing
randomises anything yet; a later Replicator pass will consume it.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# --- switches ------------------------------------------------------------------------------------------------
CAMERA_MODES: tuple[str, ...] = ("fixed", "body", "none")
DEFAULT_CAMERA_MODE = "body"
RANDOMIZATION_PROFILES: tuple[str, ...] = ("off", "light", "full")
DEFAULT_CAMERA_RANDOMIZATION = "off"
DEFAULT_CAMERA_RESOLUTION = 224
MIN_CAMERA_RESOLUTION = 16
MAX_CAMERA_RESOLUTION = 8192
# Camera rate = control rate: 0.0 asks Lab to update the sensor every env step.
CAMERA_UPDATE_PERIOD_S = 0.0
# Pinhole optics shared by the embodiment, the drawer rig and the stills projection.
WRIST_CAMERA_OPTICS: dict[str, Any] = {
    "focal_length": 2.8,
    "focus_distance": 28.0,
    "horizontal_aperture": 5.376,
    "clipping_range": (0.02, 1.0e3),
}
GLOBAL_CAMERA_OPTICS: dict[str, Any] = {
    "focal_length": 24.0,
    "focus_distance": 400.0,
    "horizontal_aperture": 20.955,
    "clipping_range": (0.1, 1.0e5),
}

# --- prim paths ----------------------------------------------------------------------------------------------
_ENV_NS = "{ENV_REGEX_NS}"
ROBOT_PRIM_PATH = _ENV_NS + "/Robot"
WRIST_CAMERA_LINK = "link5"
# Links are nested one prim per link in the fused USD (see go2_arx5_spec.ARX5_BODY_PRIM_REL_PATH).
WRIST_CAMERA_PRIM_PATH = (
    ROBOT_PRIM_PATH
    + "/Geometry/base/base_link/link1/link2/link3/link4/link5/wrist_cam"
)
# Attached to the Go2 body `base` prim; its pose comes from the Go2 description's front camera.
BODY_GLOBAL_CAMERA_PRIM_PATH = ROBOT_PRIM_PATH + "/Geometry/base/front_cam"
BODY_GLOBAL_CAMERA_LINK = "base"
# Outside the robot on purpose (SHOWCASE_CAMERA_CFG shape): a rigid parent-child offset would
# inherit the Go2 body's roll/pitch, contradicting a level third-person view.
FIXED_GLOBAL_CAMERA_PRIM_PATH = _ENV_NS + "/GlobalCam"
# Single source: the Go2 description xacro (`front_camera_joint` on trunk, coincident with `base`).
# The stock Go2 front camera sits at (0.32715, -0.00003, 0.04297); the nav stereo in
# sensor_configs.FRONT_CAMERA_LEFT_CFG is at (0.32, -0.06, 0.05) (mid-baseline 0.32, 0, 0.05).
ROBOT_DESCRIPTION_XACRO = Path(__file__).resolve().parents[1] / "urdf" / "go2.urdf.xacro"
BODY_FRONT_CAMERA_JOINT_NAME = "front_camera_joint"
BODY_FRONT_CAMERA_POS_XYZ_FALLBACK: tuple[float, float, float] = (0.32715, -0.00003, 0.04297)

# --- wrist mount maths ---------------------------------------------------------------------------------------
WRIST_JOINT_NAME = "joint6"
WRIST_PARENT_LINK_NAME = WRIST_CAMERA_LINK
# `<joint name="joint6"><origin xyz="0.02895 0 0.0865" rpy="-3.1416 0 0"/>` in the fused URDF,
# expressed in link5 (joint6's parent). Used when the URDF is not on disk; the parser below is the
# source of truth and the tests assert the two agree.
JOINT6_ORIGIN_IN_LINK5_XYZ: tuple[float, float, float] = (0.02895, 0.0, 0.0865)

# Where the camera sits in link5. Derivation (review rev2, BLOCKER 2):
#   * the old mount was 10 cm *along the line joint6 -> link5 origin*, i.e. (-0.0028, 0, -0.0083);
#     that is inside link5's housing (bounds x[-0.0310,0.0319] y[-0.0309,0.0310] z[0.0020,0.1151])
#     and looked sideways across it, so the forearm occluded the grasp;
#   * the eye must clear the housing and look at the grasp, so it is on a short mast above the
#     housing top cap: z = 0.19 (7.5 cm above 0.1151) on the link5 axis, 0.1075 m from joint6
#     (inside the required 0.08-0.14 m wrist-standoff band);
#   * a straight +X rotation would look over the grasp (the pad is 30 deg below the
#     horizontal from this eye), so the rotation is now a look-at at the pad midpoint.
WRIST_CAMERA_EYE_IN_LINK5_XYZ: tuple[float, float, float] = (0.0, 0.0, 0.19)
# |eye - joint6| with the URDF's joint6 origin; the tests recompute it from the URDF.
WRIST_CAMERA_MOUNT_DISTANCE_M = 0.1075

# TCP/pad midpoint in link5. The spec's TCP is `eef_link` on link6 at GO2_ARX5_TCP_OFFSET_XYZ =
# (0.1502, 0, 0); joint6's rotation is pi about X, which leaves +X unchanged, so the offset adds
# directly in link5. TCP_TO_PAD_MID_OFFSET_XYZ_M is still (0, 0, 0) in the spec (the measured
# 0.0636 m pad-midpoint defect is not yet applied to the action frame), so the look-at target is
# the TCP itself: joint6 + (0.1502, 0, 0) = (0.17915, 0, 0.0865) in link5.
TCP_OFFSET_FROM_JOINT6_XYZ: tuple[float, float, float] = (0.1502, 0.0, 0.0)
TCP_TO_PAD_MID_OFFSET_XYZ: tuple[float, float, float] = (0.0, 0.0, 0.0)

_ASSET_DIR = Path(__file__).resolve().parents[3] / "data" / "assets" / "go2_arx5"
# The URDF lives in urdf/ in the repo layout and at the asset-dir root in the packaged asset folder
# (cerberus-q2/data/assets/go2_arx5); prefer whichever exists.
DEFAULT_URDF_PATH = next(
    (p for p in (_ASSET_DIR / "urdf" / "go2_arx5.urdf", _ASSET_DIR / "go2_arx5.urdf") if p.is_file()),
    _ASSET_DIR / "urdf" / "go2_arx5.urdf",
)

# --- quaternion helpers (ordered xyzw unless the name says otherwise) ----------------------------------------
IDENTITY_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

# w-first copy of sensor_configs._ROS_FRONT_ROT_WXYZ: ROS optical frame (+Z forward, -Y up)
# mounted on a +X-forward body. I.e. camera forward -> parent +X, camera right -> parent -Y,
# camera down -> parent -Z. `convention="ros"` is the camera-axis convention, independent of
# quaternion order.
ROS_FRONT_ROT_WXYZ: tuple[float, float, float, float] = (0.5, -0.5, 0.5, -0.5)


def wxyz_to_xyzw(q: Sequence[float]) -> tuple[float, float, float, float]:
    """Reorder a w-first quaternion to xyzw (pure python, no installed-Lab dependence)."""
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


# Look along +X of the parent (link6/eef approach axis): -0.5, 0.5, -0.5, 0.5 in xyzw.
ROS_FRONT_ROT_XYZW: tuple[float, float, float, float] = wxyz_to_xyzw(ROS_FRONT_ROT_WXYZ)


def quat_rotate_xyzw(
    q: Sequence[float], vector: Sequence[float]
) -> tuple[float, float, float]:
    """Rotate ``vector`` by ``q`` (xyzw). Rows of the rotation matrix are applied directly."""
    if len(q) != 4:
        raise ValueError(f"quaternion must have 4 components, got {len(q)}")
    if len(vector) != 3:
        raise ValueError(f"vector must have 3 components, got {len(vector)}")
    x, y, z, w = (float(v) for v in q)
    vx, vy, vz = (float(v) for v in vector)
    # R = I + 2w[v]x + 2[v]x^2 with v = (x, y, z): the standard quaternion rotation matrix.
    r = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    return tuple(
        r[i][0] * vx + r[i][1] * vy + r[i][2] * vz for i in range(3)
    )  # type: ignore[return-value]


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


def _matrix_to_quat_xyzw(columns: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Convert a rotation matrix given as basis-vector *columns* to an xyzw quaternion."""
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


def _normalize_quat(
    q: Sequence[float],
) -> tuple[float, float, float, float]:
    norm = math.sqrt(sum(float(c) * float(c) for c in q))
    if norm <= 0.0:
        raise ValueError("cannot normalize a zero quaternion")
    return tuple(float(c) / norm for c in q)  # type: ignore[return-value]


def look_at_quat_xyzw(
    eye: Sequence[float],
    target: Sequence[float],
    up: Sequence[float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float, float]:
    """Optical-frame (ROS) rotation that points the camera at ``target`` with world ``up``.

    Camera axes: +Z forward (``target - eye``), +X right (``cross(forward, up)``), +Y down. This
    is the same axis convention ``convention="ros"`` expects from ``ROS_FRONT_ROT_XYZW``.
    """
    forward = _normalize(tuple(float(t) - float(e) for t, e in zip(target, eye)))
    up_n = _normalize(up)
    if abs(_dot(forward, up_n)) > 1.0 - 1e-9:
        raise ValueError("look_at is degenerate: forward is parallel to up")
    right = _normalize(_cross(forward, up_n))
    down = _cross(forward, right)  # already unit: both operands are orthonormal
    return _matrix_to_quat_xyzw((right, down, forward))


# --- wrist camera mount --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraMount:
    """A camera offset in its parent link's frame, with the rotation in xyzw."""

    pos_xyz: tuple[float, float, float]
    rot_xyzw: tuple[float, float, float, float]


def read_joint_origin(
    urdf_path: str | Path, joint_name: str
) -> tuple[float, float, float]:
    """Return the ``<origin xyz>`` of a URDF joint (its child frame in the parent link frame)."""
    tree = ET.parse(str(urdf_path))
    for joint in tree.getroot().iter("joint"):
        if joint.get("name") != joint_name:
            continue
        origin = joint.find("origin")
        if origin is None or origin.get("xyz") is None:
            return (0.0, 0.0, 0.0)
        values = [float(v) for v in origin.get("xyz").split()]
        if len(values) != 3:
            raise ValueError(f"joint {joint_name!r} origin xyz must have 3 values, got {values}")
        return tuple(values)  # type: ignore[return-value]
    raise KeyError(f"joint {joint_name!r} not found in {urdf_path}")


def wrist_pad_midpoint_in_link5(
    joint6: Sequence[float] = JOINT6_ORIGIN_IN_LINK5_XYZ,
) -> tuple[float, float, float]:
    """TCP/pad midpoint in link5: joint6 + TCP offset + the (currently zero) pad offset."""
    if len(joint6) != 3:
        raise ValueError(f"joint6 must have 3 components, got {joint6!r}")
    return tuple(  # type: ignore[return-value]
        float(a) + float(b) + float(c) for a, b, c in zip(joint6, TCP_OFFSET_FROM_JOINT6_XYZ, TCP_TO_PAD_MID_OFFSET_XYZ)
    )


def wrist_camera_mount(
    urdf_path: str | Path | None = None,
    distance_m: float | None = None,
) -> CameraMount:
    """Camera pose on ``link5`` on a short mast above the housing, aimed at the pad midpoint.

    The eye lies on the line from ``joint6`` through :data:`WRIST_CAMERA_EYE_IN_LINK5_XYZ`, at
    ``distance_m`` (default :data:`WRIST_CAMERA_MOUNT_DISTANCE_M` = 0.1075) from ``joint6``; with
    the URDF joint6 that is ``(0.0, 0.0, 0.19)`` (within float rounding). That point is 7.5 cm above the link5
    housing top cap (``z = 0.1151``) and 7.9 mm above link6's bounding-box top, so neither link
    blocks the sight line (mesh ray test in the tests; rev2 checked the old mount hit link5 at
    22 mm). The attitude is :func:`look_at_quat_xyzw` from the eye to the pad midpoint, i.e. the
    camera looks ~30 deg down the approach axis instead of blindly along ``+X``; the finger bodies
    project below the optical axis (99% of their mesh vertices) with the grasp at frame centre.
    ``rot_xyzw`` is xyzw (Lab 3.0 order).
    """
    dist = WRIST_CAMERA_MOUNT_DISTANCE_M if distance_m is None else float(distance_m)
    if not math.isfinite(dist) or dist <= 0.0:
        raise ValueError(f"distance_m must be finite and > 0, got {distance_m!r}")
    if urdf_path is None:
        # The repo URDF is the source of truth; fall back to the documented constant so an
        # install without data/assets still imports and composes (values are asserted equal).
        path = DEFAULT_URDF_PATH
        joint6 = (
            read_joint_origin(path, WRIST_JOINT_NAME)
            if path.is_file()
            else JOINT6_ORIGIN_IN_LINK5_XYZ
        )
    else:
        joint6 = read_joint_origin(Path(urdf_path), WRIST_JOINT_NAME)
    direction = _normalize(
        tuple(e - j for e, j in zip(WRIST_CAMERA_EYE_IN_LINK5_XYZ, JOINT6_ORIGIN_IN_LINK5_XYZ))
    )
    eye = tuple(float(j) + dist * d for j, d in zip(joint6, direction))
    target = wrist_pad_midpoint_in_link5(joint6)
    return CameraMount(pos_xyz=eye, rot_xyzw=look_at_quat_xyzw(eye, target))  # type: ignore[arg-type]


# --- body front camera mount --------------------------------------------------------------------------------
def body_front_camera_pos_xyz(
    description_path: str | Path | None = None,
) -> tuple[float, float, float]:
    """Go2 front camera position on ``base`` from the description xacro (documented fallback when absent)."""
    path = ROBOT_DESCRIPTION_XACRO if description_path is None else Path(description_path)
    if path.is_file():
        return read_joint_origin(path, BODY_FRONT_CAMERA_JOINT_NAME)
    return BODY_FRONT_CAMERA_POS_XYZ_FALLBACK


BODY_GLOBAL_CAMERA_POS_XYZ: tuple[float, float, float] = body_front_camera_pos_xyz()


def body_front_camera_mount(description_path: str | Path | None = None) -> CameraMount:
    """Robot-mounted front camera pose on ``base`` (position from the description, ROS optical axes)."""
    return CameraMount(body_front_camera_pos_xyz(description_path), ROS_FRONT_ROT_XYZW)


# --- fixed global camera pose -------------------------------------------------------------------------------
# Third-person view of the pick area, env-local. The robot sits at KitchenOptions.robot_xy with
# identity yaw (layout.py); the pick/plate region is robot + (0.32..0.36, +-0.06..0.12, ~0.33).
FIXED_GLOBAL_CAMERA_EYE_OFFSET_XYZ: tuple[float, float, float] = (-0.55, -0.55, 0.85)
FIXED_GLOBAL_CAMERA_TARGET_OFFSET_XYZ: tuple[float, float, float] = (0.34, 0.0, 0.33)


def fixed_global_camera_pose(
    robot_xy: Sequence[float],
    eye_offset_xyz: Sequence[float] = FIXED_GLOBAL_CAMERA_EYE_OFFSET_XYZ,
    target_offset_xyz: Sequence[float] = FIXED_GLOBAL_CAMERA_TARGET_OFFSET_XYZ,
) -> CameraMount:
    """Static scene-camera pose (env-local pos + xyzw) that frames the counter/pick area."""
    if len(robot_xy) < 2:
        raise ValueError(f"robot_xy must have at least 2 components, got {robot_xy!r}")
    x0, y0 = float(robot_xy[0]), float(robot_xy[1])
    # Offsets are robot-relative for xy; the eye z is absolute (floor = 0).
    ex, ey, ez = (float(v) for v in eye_offset_xyz)
    tx, ty, tz = (float(v) for v in target_offset_xyz)
    eye = (x0 + ex, y0 + ey, ez)
    target = (x0 + tx, y0 + ty, tz)
    return CameraMount(pos_xyz=eye, rot_xyzw=look_at_quat_xyzw(eye, target))


# --- config dataclass ----------------------------------------------------------------------------------------
def validate_camera_mode(mode: Any) -> str:
    if mode not in CAMERA_MODES:
        raise ValueError(f"camera_mode must be one of {CAMERA_MODES}, got {mode!r}")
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
    """Raise if any policy input camera is not rigidly attached to the robot."""
    for name, camera in cameras.items():
        parent = camera.get("parent_link")
        prim_path = str(camera.get("prim_path", ""))
        if parent is None or not prim_path.startswith(ROBOT_PRIM_PATH + "/"):
            raise ValueError(
                f"policy input camera {name!r} is not attached to the robot: "
                f"parent_link={parent!r}, prim_path={prim_path!r} (must be under {ROBOT_PRIM_PATH}/). "
                "A room-fixed camera is never a policy input; old datasets/checkpoints made with "
                "camera_mode 'fixed' must be re-recorded/retrained with camera_mode 'body'."
            )


def validate_randomization_profile(profile: Any) -> str:
    if profile not in RANDOMIZATION_PROFILES:
        raise ValueError(
            f"camera_randomization must be one of {RANDOMIZATION_PROFILES}, got {profile!r}"
        )
    return profile


@dataclass(frozen=True)
class CameraRigSpec:
    """Validated camera switches, shared by the CLI, the embodiment and the tests."""

    camera_mode: str = DEFAULT_CAMERA_MODE
    camera_resolution: int = DEFAULT_CAMERA_RESOLUTION
    camera_randomization: str = DEFAULT_CAMERA_RANDOMIZATION

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_mode", validate_camera_mode(self.camera_mode))
        object.__setattr__(
            self, "camera_resolution", validate_camera_resolution(self.camera_resolution)
        )
        object.__setattr__(
            self, "camera_randomization", validate_randomization_profile(self.camera_randomization)
        )

    @classmethod
    def from_args(cls, args: Any) -> CameraRigSpec:
        """Build from an argparse namespace (missing attributes fall back to the defaults)."""
        return cls(
            camera_mode=getattr(args, "camera_mode", DEFAULT_CAMERA_MODE),
            camera_resolution=getattr(args, "camera_resolution", DEFAULT_CAMERA_RESOLUTION),
            camera_randomization=getattr(
                args, "camera_randomization", DEFAULT_CAMERA_RANDOMIZATION
            ),
        )

    @property
    def resolution_xy(self) -> tuple[int, int]:
        """(height, width) -- square frames, matching the 224x224 default."""
        return (self.camera_resolution, self.camera_resolution)

    @property
    def has_global_camera(self) -> bool:
        return self.camera_mode != "none"

    @property
    def camera_names(self) -> tuple[str, ...]:
        return ("wrist_cam", "global_cam") if self.has_global_camera else ("wrist_cam",)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_mode": self.camera_mode,
            "camera_resolution": self.camera_resolution,
            "camera_randomization": self.camera_randomization,
            "update_period_s": CAMERA_UPDATE_PERIOD_S,
            "camera_names": list(self.camera_names),
        }


def camera_rig_placeholders(spec: CameraRigSpec, robot_xy: Sequence[float]) -> dict[str, Any]:
    """Isaac-free description of every camera the embodiment should spawn.

    The embodiment turns these into ``CameraCfg`` objects after the app launches; tests and
    dry-run reports read them directly. Values mirror Isaac Lab 3.0 ``CameraCfg`` fields.
    """
    height, width = spec.resolution_xy
    rig: dict[str, Any] = {
        "wrist_cam": {
            "prim_path": WRIST_CAMERA_PRIM_PATH,
            "parent_link": WRIST_CAMERA_LINK,
            "data_types": ["rgb", "depth"],
            "height": height,
            "width": width,
            "update_period": CAMERA_UPDATE_PERIOD_S,
            "mount": wrist_camera_mount(),
        }
    }
    if spec.camera_mode == "fixed":
        rig["global_cam"] = {
            "prim_path": FIXED_GLOBAL_CAMERA_PRIM_PATH,
            "parent_link": None,
            "data_types": ["rgb"],
            "height": height,
            "width": width,
            "update_period": CAMERA_UPDATE_PERIOD_S,
            "mount": fixed_global_camera_pose(robot_xy),
        }
    elif spec.camera_mode == "body":
        rig["global_cam"] = {
            "prim_path": BODY_GLOBAL_CAMERA_PRIM_PATH,
            "parent_link": BODY_GLOBAL_CAMERA_LINK,
            "data_types": ["rgb"],
            "height": height,
            "width": width,
            "update_period": CAMERA_UPDATE_PERIOD_S,
            "mount": body_front_camera_mount(),
        }
    validate_policy_cameras(rig)
    return rig
