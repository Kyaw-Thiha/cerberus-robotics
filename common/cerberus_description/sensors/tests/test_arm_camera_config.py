"""CPU-only tests for the pure-python Go2 + ARX5 camera config (no isaaclab)."""

import math
import struct
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.cerberus_compat.quat import ENV_OVERRIDE, to_isaac
from common.cerberus_description.sensors import arm_camera_config as cam

ROOT = Path(__file__).resolve().parents[4]


def _close(a, b, tol=1e-9):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x == pytest.approx(y, abs=tol)


def _norm(v):
    return math.sqrt(sum(c * c for c in v))


# --- config composition -------------------------------------------------------------------------------------
def test_defaults_are_body_224_no_randomization():
    spec = cam.CameraRigSpec()
    assert spec.camera_mode == "body"
    assert spec.camera_resolution == 224
    assert spec.resolution_xy == (224, 224)
    assert spec.camera_randomization == "off"
    assert spec.has_global_camera is True
    assert spec.camera_names == ("wrist_cam", "global_cam")


@pytest.mark.parametrize("mode", ["body", "none"])
def test_policy_camera_modes_compose(mode):
    spec = cam.CameraRigSpec(camera_mode=mode)
    rig = cam.camera_rig_placeholders(spec, (1.5, -2.6))
    assert "wrist_cam" in rig
    assert ("global_cam" in rig) is (mode != "none")
    assert cam.CAMERA_MODES == ("fixed", "body", "none")


def test_fixed_room_camera_is_rejected_as_a_policy_camera():
    spec = cam.CameraRigSpec(camera_mode="fixed")
    with pytest.raises(ValueError, match="not attached to the robot"):
        cam.camera_rig_placeholders(spec, (1.5, -2.6))


def test_resolution_is_configurable_and_square():
    spec = cam.CameraRigSpec(camera_resolution=128)
    rig = cam.camera_rig_placeholders(spec, (0.0, 0.0))
    for name in spec.camera_names:
        assert rig[name]["height"] == 128
        assert rig[name]["width"] == 128
        assert rig[name]["update_period"] == 0.0


def test_wrist_is_rgb_depth_at_control_rate():
    rig = cam.camera_rig_placeholders(cam.CameraRigSpec(), (0.0, 0.0))
    wrist = rig["wrist_cam"]
    assert wrist["data_types"] == ["rgb", "depth"]
    assert wrist["prim_path"].endswith("/link5/wrist_cam")
    assert wrist["prim_path"].startswith("{ENV_REGEX_NS}/Robot/")
    assert wrist["update_period"] == cam.CAMERA_UPDATE_PERIOD_S == 0.0
    assert wrist["height"] == wrist["width"] == 224


def test_none_mode_composes_wrist_only_and_adds_no_global_camera():
    spec = cam.CameraRigSpec(camera_mode="none")
    rig = cam.camera_rig_placeholders(spec, (1.5, -2.6))
    assert set(rig) == {"wrist_cam"}
    assert spec.camera_names == ("wrist_cam",)
    assert spec.has_global_camera is False
    assert rig["wrist_cam"]["data_types"] == ["rgb", "depth"]
    assert all("GlobalCam" not in camera["prim_path"] for camera in rig.values())
    assert all("front_cam" not in camera["prim_path"] for camera in rig.values())


def test_resolution_override_applies_to_wrist_and_global():
    spec = cam.CameraRigSpec(camera_mode="body", camera_resolution=320)
    rig = cam.camera_rig_placeholders(spec, (0.0, 0.0))
    assert set(rig) == {"wrist_cam", "global_cam"}
    for name in ("wrist_cam", "global_cam"):
        assert (rig[name]["height"], rig[name]["width"]) == (320, 320)
        assert rig[name]["update_period"] == 0.0


def test_global_camera_shapes():
    fixed = {
        "global_cam": {
            "prim_path": cam.FIXED_GLOBAL_CAMERA_PRIM_PATH,
            "parent_link": None,
        }
    }
    with pytest.raises(ValueError, match="not attached to the robot"):
        cam.validate_policy_cameras(fixed)

    body = cam.camera_rig_placeholders(cam.CameraRigSpec(camera_mode="body"), (1.5, -2.6))
    assert body["global_cam"]["prim_path"] == cam.BODY_GLOBAL_CAMERA_PRIM_PATH
    assert body["global_cam"]["parent_link"] == cam.BODY_GLOBAL_CAMERA_LINK == "base"
    assert body["global_cam"]["mount"].pos_xyz == pytest.approx((0.32715, -0.00003, 0.04297))
    assert body["global_cam"]["mount"].rot_xyzw == cam.ROS_FRONT_ROT_XYZW


def test_body_front_camera_pose_comes_from_the_go2_description(tmp_path):
    if not cam.ROBOT_DESCRIPTION_XACRO.is_file():
        pytest.skip(f"description xacro not present: {cam.ROBOT_DESCRIPTION_XACRO}")
    origin = cam.read_joint_origin(cam.ROBOT_DESCRIPTION_XACRO, cam.BODY_FRONT_CAMERA_JOINT_NAME)
    assert origin == pytest.approx((0.32715, -0.00003, 0.04297))
    assert cam.BODY_GLOBAL_CAMERA_POS_XYZ == pytest.approx(origin)
    assert cam.body_front_camera_mount().pos_xyz == pytest.approx(origin)
    # The nav stereo mid-baseline (0.32, 0, 0.05) is 7 mm away; the description camera is the source.
    assert cam.body_front_camera_pos_xyz(tmp_path / "missing.urdf") == pytest.approx(
        cam.BODY_FRONT_CAMERA_POS_XYZ_FALLBACK
    )


def test_validate_policy_cameras_passes_wrist_and_body_rig():
    rig = cam.camera_rig_placeholders(cam.CameraRigSpec(), (1.5, -2.6))
    cam.validate_policy_cameras(rig)
    assert set(rig) == {"wrist_cam", "global_cam"}
    with pytest.raises(ValueError, match="not attached to the robot"):
        cam.validate_policy_cameras(
            {"global_cam": {"prim_path": cam.BODY_GLOBAL_CAMERA_PRIM_PATH, "parent_link": None}}
        )
    with pytest.raises(ValueError, match="not attached to the robot"):
        cam.validate_policy_cameras(
            {"global_cam": {"prim_path": "{ENV_REGEX_NS}/GlobalCam", "parent_link": "base"}}
        )


def test_randomization_profiles_are_stored_but_inert():
    for profile in ("off", "light", "full"):
        spec = cam.CameraRigSpec(camera_randomization=profile)
        assert spec.camera_randomization == profile
        assert spec.to_dict()["camera_randomization"] == profile


@pytest.mark.parametrize("kwargs", [
    {"camera_mode": "wrist"},
    {"camera_mode": None},
    {"camera_resolution": 0},
    {"camera_resolution": -8},
    {"camera_resolution": "224"},
    {"camera_resolution": True},
    {"camera_resolution": 10_000},
    {"camera_randomization": "heavy"},
    {"camera_randomization": None},
])
def test_invalid_values_raise(kwargs):
    with pytest.raises(ValueError):
        cam.CameraRigSpec(**kwargs)


def test_from_args_defaults_and_values():
    assert cam.CameraRigSpec.from_args(SimpleNamespace()) == cam.CameraRigSpec()
    spec = cam.CameraRigSpec.from_args(
        SimpleNamespace(camera_mode="body", camera_resolution=96, camera_randomization="full")
    )
    assert (spec.camera_mode, spec.camera_resolution, spec.camera_randomization) == ("body", 96, "full")


def test_to_dict_is_pure_data():
    d = cam.CameraRigSpec(camera_mode="none").to_dict()
    assert d == {
        "camera_mode": "none",
        "camera_resolution": 224,
        "camera_randomization": "off",
        "update_period_s": 0.0,
        "camera_names": ["wrist_cam"],
    }


# --- quaternion order ---------------------------------------------------------------------------------------
def test_identity_is_xyzw():
    assert cam.IDENTITY_XYZW == (0.0, 0.0, 0.0, 1.0)
    assert cam.xyzw_to_wxyz(cam.IDENTITY_XYZW) == (1.0, 0.0, 0.0, 0.0)
    assert cam.wxyz_to_xyzw((1.0, 0.0, 0.0, 0.0)) == cam.IDENTITY_XYZW


def test_wxyz_xyzw_roundtrip_and_length_check():
    q = (0.1, -0.2, 0.3, 0.9)
    assert cam.xyzw_to_wxyz(cam.wxyz_to_xyzw(q)) == pytest.approx(q)
    with pytest.raises(ValueError):
        cam.wxyz_to_xyzw((1.0, 0.0, 0.0))


def test_ros_front_rotation_maps_expected_axes_under_xyzw():
    # Camera optical axes in the parent frame: +Z forward -> +X, +X right -> -Y, +Y down -> -Z.
    q = cam.ROS_FRONT_ROT_XYZW
    _close(cam.quat_rotate_xyzw(q, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0), 1e-9)
    _close(cam.quat_rotate_xyzw(q, (1.0, 0.0, 0.0)), (0.0, -1.0, 0.0), 1e-9)
    _close(cam.quat_rotate_xyzw(q, (0.0, 1.0, 0.0)), (0.0, 0.0, -1.0), 1e-9)
    # identity leaves vectors untouched
    _close(cam.quat_rotate_xyzw(cam.IDENTITY_XYZW, (1.0, 2.0, 3.0)), (1.0, 2.0, 3.0))


def test_ros_front_rotation_matches_to_isaac_xyzw(monkeypatch):
    # Cross-check against sensor_configs.py's w-first literal through the compat helper. Pin the
    # convention: on this box (no isaaclab) the native order is wxyz, but Lab 3.0 writes xyzw.
    monkeypatch.setenv(ENV_OVERRIDE, "xyzw")
    assert tuple(to_isaac(cam.ROS_FRONT_ROT_WXYZ)) == pytest.approx(cam.ROS_FRONT_ROT_XYZW)
    assert cam.ROS_FRONT_ROT_XYZW == (-0.5, 0.5, -0.5, 0.5)
    # And the w-first literal really is w-first: identity wxyz maps to the xyzw identity.
    monkeypatch.setenv(ENV_OVERRIDE, "wxyz")
    assert tuple(to_isaac(cam.ROS_FRONT_ROT_WXYZ)) == pytest.approx(cam.ROS_FRONT_ROT_WXYZ)


# --- wrist mount maths --------------------------------------------------------------------------------------
def test_urdf_joint6_origin_matches_documented_constant():
    if not cam.DEFAULT_URDF_PATH.is_file():
        pytest.skip(f"URDF not present (gitignored asset): {cam.DEFAULT_URDF_PATH}")
    origin = cam.read_joint_origin(cam.DEFAULT_URDF_PATH, "joint6")
    assert origin == pytest.approx(cam.JOINT6_ORIGIN_IN_LINK5_XYZ)


def _segment_hits_aabb(eye, target, lo, hi) -> bool:
    """Slab test: does the eye->target segment intersect the axis-aligned box [lo, hi]?"""
    tmin, tmax = 0.0, 1.0
    for axis in range(3):
        d = target[axis] - eye[axis]
        if abs(d) < 1e-12:
            if eye[axis] < lo[axis] or eye[axis] > hi[axis]:
                return False
            continue
        t1 = (lo[axis] - eye[axis]) / d
        t2 = (hi[axis] - eye[axis]) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
            return False
    return True


def test_wrist_mount_clears_the_link5_housing():
    """Analytic clearance against the link5 mesh bounds from the USD (rev2's occlusion finding)."""
    mount = cam.wrist_camera_mount()
    eye = mount.pos_xyz
    pad = cam.wrist_pad_midpoint_in_link5()
    forward = cam.quat_rotate_xyzw(mount.rot_xyzw, (0.0, 0.0, 1.0))
    beyond = tuple(pad[i] + 0.10 * forward[i] for i in range(3))
    lo = (-0.0310, -0.0309, 0.0020)
    hi = (0.0319, 0.0310, 0.1151)
    assert not _segment_hits_aabb(eye, pad, lo, hi)
    assert not _segment_hits_aabb(eye, beyond, lo, hi)
    # The old mount (inside the housing, looking +X) DID intersect: this is the regression lock.
    assert _segment_hits_aabb((-0.0028, 0.0, -0.0083), pad, lo, hi)


def test_wrist_mount_is_ten_cm_proximal_of_joint6():
    mount = cam.wrist_camera_mount()
    joint6 = cam.JOINT6_ORIGIN_IN_LINK5_XYZ
    distance = _norm([m - j for m, j in zip(mount.pos_xyz, joint6)])
    assert distance == pytest.approx(cam.WRIST_CAMERA_MOUNT_DISTANCE_M)
    assert 0.08 <= distance <= 0.14  # the required wrist-standoff band
    # On a mast above the housing, not inside it: above the link5 top cap and link6's top.
    assert mount.pos_xyz[2] > 0.1151 and mount.pos_xyz[2] > 0.117
    assert mount.pos_xyz == pytest.approx((0.0, 0.0, 0.19), abs=1e-4)


def test_wrist_mount_optical_axis_points_at_the_pad_midpoint():
    mount = cam.wrist_camera_mount()
    pad = cam.wrist_pad_midpoint_in_link5()
    assert pad == pytest.approx((0.17915, 0.0, 0.0865), abs=1e-9)
    forward = cam.quat_rotate_xyzw(mount.rot_xyzw, (0.0, 0.0, 1.0))
    want = [p - e for p, e in zip(pad, mount.pos_xyz)]
    n = _norm(want)
    axis_error = math.degrees(math.acos(max(-1.0, min(1.0, sum(f * w / n for f, w in zip(forward, want))))))
    assert axis_error <= 2.0
    # A look-at, not the blind +X rotation.
    assert mount.rot_xyzw != cam.ROS_FRONT_ROT_XYZW


def test_wrist_mount_quaternion_is_xyzw_and_matches_look_at():
    mount = cam.wrist_camera_mount()
    # Numeric xyzw check: rotating the camera optical axis (+Z) gives the eye->pad direction;
    # a wxyz misread would rotate a different vector and fail this.
    eye = mount.pos_xyz
    pad = cam.wrist_pad_midpoint_in_link5()
    forward = cam.quat_rotate_xyzw(mount.rot_xyzw, (0.0, 0.0, 1.0))
    wanted = cam._normalize(tuple(p - e for p, e in zip(pad, eye)))
    _close(forward, wanted, 1e-9)
    right = cam.quat_rotate_xyzw(mount.rot_xyzw, (1.0, 0.0, 0.0))
    down = cam.quat_rotate_xyzw(mount.rot_xyzw, (0.0, 1.0, 0.0))
    _close(cam._cross(forward, down), tuple(-c for c in right), 1e-9)
    assert len(mount.rot_xyzw) == 4 and _norm(mount.rot_xyzw) == pytest.approx(1.0)
    assert mount.rot_xyzw == cam.look_at_quat_xyzw(mount.pos_xyz, cam.wrist_pad_midpoint_in_link5())
    # Round-trip through the w-first form proves the order (a wxyz read would not invert to itself).
    assert cam.xyzw_to_wxyz(cam.wxyz_to_xyzw(mount.rot_xyzw)) == pytest.approx(mount.rot_xyzw)
    assert mount.rot_xyzw[3] == pytest.approx(cam.look_at_quat_xyzw(
        mount.pos_xyz, cam.wrist_pad_midpoint_in_link5())[3])


def test_wrist_mount_distance_is_a_parameter():
    mount = cam.wrist_camera_mount(distance_m=0.05)
    joint6 = cam.JOINT6_ORIGIN_IN_LINK5_XYZ
    assert _norm([m - j for m, j in zip(mount.pos_xyz, joint6)]) == pytest.approx(0.05)


@pytest.mark.parametrize("distance", [0.0, -0.1, float("nan"), float("inf")])
def test_wrist_mount_rejects_bad_distance(distance):
    with pytest.raises(ValueError):
        cam.wrist_camera_mount(distance_m=distance)


def test_wrist_mount_reads_an_explicit_urdf(tmp_path):
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(textwrap.dedent("""
        <robot name="t">
          <joint name="joint6" type="revolute">
            <origin xyz="0.03 0 0.09" rpy="-3.1416 0 0"/>
            <parent link="link5"/><child link="link6"/>
          </joint>
        </robot>
    """))
    mount = cam.wrist_camera_mount(urdf)
    joint6 = (0.03, 0.0, 0.09)
    direction = cam._normalize(tuple(e - j for e, j in zip(cam.WRIST_CAMERA_EYE_IN_LINK5_XYZ,
                                                          cam.JOINT6_ORIGIN_IN_LINK5_XYZ)))
    _close(mount.pos_xyz, tuple(j + cam.WRIST_CAMERA_MOUNT_DISTANCE_M * d for j, d in zip(joint6, direction)), 1e-9)
    assert mount.rot_xyzw == cam.look_at_quat_xyzw(
        mount.pos_xyz, cam.wrist_pad_midpoint_in_link5(joint6))
    with pytest.raises(KeyError):
        cam.read_joint_origin(urdf, "joint5")


# --- fixed global camera ------------------------------------------------------------------------------------
def test_fixed_global_camera_looks_at_the_pick_area():
    pose = cam.fixed_global_camera_pose((1.5, -2.6))
    eye = pose.pos_xyz
    ex, ey, ez = cam.FIXED_GLOBAL_CAMERA_EYE_OFFSET_XYZ
    tx, ty, tz = cam.FIXED_GLOBAL_CAMERA_TARGET_OFFSET_XYZ
    assert eye == pytest.approx((1.5 + ex, -2.6 + ey, ez))
    target = (1.5 + tx, -2.6 + ty, tz)
    forward = cam.quat_rotate_xyzw(pose.rot_xyzw, (0.0, 0.0, 1.0))
    expected = [t - e for t, e in zip(target, eye)]
    n = _norm(expected)
    _close(forward, tuple(c / n for c in expected), 1e-9)
    assert len(pose.rot_xyzw) == 4 and _norm(pose.rot_xyzw) == pytest.approx(1.0)


def test_look_at_rejects_degenerate_up():
    with pytest.raises(ValueError):
        cam.look_at_quat_xyzw((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))


# --- import isolation ---------------------------------------------------------------------------------------
def test_module_imports_without_isaaclab():
    code = (
        "import sys\n"
        "import common.cerberus_description.sensors.arm_camera_config\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('isaaclab', 'isaaclab_arena', 'isaaclab_tasks', 'isaacsim', 'omni', 'pxr', 'torch')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


# --- CLI composition (shared with Arena's external-environment interop) --------------------------------------
def test_embodiment_cli_helper_adds_camera_flags_and_skips_arena_enable_cameras():
    import argparse

    from common.cerberus_worlds.arena_assets import go2_arx5_embodiment as emb

    parser = argparse.ArgumentParser()
    # Arena's own add_isaaclab_arena_cli_args already registers this exact flag for external envs.
    parser.add_argument("--enable_cameras", action="store_true", default=False)
    emb.add_environment_cli_args(parser)
    defaults = parser.parse_args([])
    assert defaults.enable_cameras is False
    assert defaults.camera_mode == "body"
    assert defaults.camera_resolution == 224
    assert defaults.camera_randomization == "off"
    args = parser.parse_args(
        ["--enable_cameras", "--camera_mode", "none", "--camera_resolution", "96", "--camera_randomization", "full"]
    )
    spec = cam.CameraRigSpec.from_args(args)
    assert args.enable_cameras is True
    assert (spec.camera_mode, spec.camera_resolution, spec.camera_randomization) == ("none", 96, "full")


# --- wrist mount mesh ray test ------------------------------------------------------------------------------
MESH_DIR = ROOT / "third_party" / "arx-model" / "X5" / "X5A" / "meshes"


def _stl_triangles(path: Path):
    """Binary STL -> list of triangles (3 vertices), or skip when it is not the expected binary file."""
    data = path.read_bytes()
    if len(data) < 84:
        pytest.skip(f"{path} is not a binary STL")
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * count:
        pytest.skip(f"{path} is not a binary STL of {count} triangles")
    out = []
    for i in range(count):
        v = struct.unpack_from("<12f", data, 84 + 50 * i)
        out.append(((v[3], v[4], v[5]), (v[6], v[7], v[8]), (v[9], v[10], v[11])))
    return out


def _to_link5(point, link: str, joint6, joint7, joint8):
    """Fused-frame transform: joint6 is pi about X from link5; joint7/8 carry a link6 offset."""
    if link == "link5":
        return tuple(float(c) for c in point)
    x, y, z = point
    ox, oy, oz = {"link6": (0.0, 0.0, 0.0), "link7": joint7, "link8": joint8}[link]
    px, py, pz = x + ox, y + oy, z + oz
    return (joint6[0] + px, joint6[1] - py, joint6[2] - pz)


def _ray_hit(origin, direction, tri):
    """Moller-Trumbore; returns t > 0 or None."""
    a, b, c = tri
    e1 = [b[i] - a[i] for i in range(3)]
    e2 = [c[i] - a[i] for i in range(3)]
    p = (direction[1] * e2[2] - direction[2] * e2[1],
         direction[2] * e2[0] - direction[0] * e2[2],
         direction[0] * e2[1] - direction[1] * e2[0])
    det = sum(e1[i] * p[i] for i in range(3))
    if abs(det) < 1e-12:
        return None
    inv = 1.0 / det
    tv = [origin[i] - a[i] for i in range(3)]
    u = sum(tv[i] * p[i] for i in range(3)) * inv
    if u < 0.0 or u > 1.0:
        return None
    q = (tv[1] * e1[2] - tv[2] * e1[1],
         tv[2] * e1[0] - tv[0] * e1[2],
         tv[0] * e1[1] - tv[1] * e1[0])
    v = sum(direction[i] * q[i] for i in range(3)) * inv
    if v < 0.0 or u + v > 1.0:
        return None
    t = sum(e2[i] * q[i] for i in range(3)) * inv
    return t if t > 0.0 else None


def test_wrist_mount_mesh_rays_clear_link5_and_link6():
    """Ray-test the real STLs (no trimesh here): no link5/link6 hit on eye->pad or eye->pad+10 cm."""
    needed = [MESH_DIR / f"link{link}.STL" for link in (5, 6, 7, 8)]
    if not MESH_DIR.is_dir() or not all(p.is_file() for p in needed):
        pytest.skip(f"ARX5 STL meshes not present under {MESH_DIR}")
    urdf = cam.DEFAULT_URDF_PATH
    if not urdf.is_file():
        pytest.skip("URDF not present to place the finger meshes")
    joint6 = cam.read_joint_origin(urdf, "joint6")
    joint7 = cam.read_joint_origin(urdf, "joint7")
    joint8 = cam.read_joint_origin(urdf, "joint8")
    mount = cam.wrist_camera_mount()
    eye = mount.pos_xyz
    pad = cam.wrist_pad_midpoint_in_link5()
    forward = cam.quat_rotate_xyzw(mount.rot_xyzw, (0.0, 0.0, 1.0))
    beyond = tuple(pad[i] + 0.10 * forward[i] for i in range(3))

    def first_hit(target, links):
        d = [target[i] - eye[i] for i in range(3)]
        length = _norm(d)
        direction = [x / length for x in d]
        best = (float("inf"), None)
        for link in links:
            for tri in _stl_triangles(MESH_DIR / f"{link}.STL"):
                transformed = tuple(_to_link5(v, link, joint6, joint7, joint8) for v in tri)
                t = _ray_hit(eye, direction, transformed)
                if t is not None and t < best[0]:
                    best = (t, link)
        return best[0], best[1], length

    for target, label in ((pad, "pad midpoint"), (beyond, "10 cm beyond")):
        t, link, length = first_hit(target, ("link5", "link6"))
        assert t > length, f"{label}: ray hits {link} at {t:.4f} m (segment {length:.4f} m)"

    # Fingers: their bodies must be at the lower edge, not across the view.
    d = [pad[i] - eye[i] for i in range(3)]
    length = _norm(d)
    direction = [x / length for x in d]
    up = (0.0, 0.0, 1.0)
    right = cam._normalize(cam._cross(direction, up))
    down = cam._cross(direction, right)
    below = total = 0
    for link in ("link7", "link8"):
        for tri in _stl_triangles(MESH_DIR / f"{link}.STL"):
            for vertex in tri:
                p = _to_link5(vertex, link, joint6, joint7, joint8)
                v = [p[i] - eye[i] for i in range(3)]
                depth = sum(v[i] * direction[i] for i in range(3))
                if depth <= 0.02:
                    continue
                total += 1
                if sum(v[i] * down[i] for i in range(3)) > 0.0:
                    below += 1
    assert total > 0
    assert below / total >= 0.95, f"only {below}/{total} finger vertices are below the optical axis"
    # Any finger geometry on the sight line is the grasp itself (the jaw faces at the pad), not a
    # finger body in front of it: it can only be reached right at the target.
    t, link, length = first_hit(pad, ("link7", "link8"))
    if t != float("inf"):
        assert t > 0.9 * length, f"finger {link} blocks the view {length - t:.3f} m before the pad"
