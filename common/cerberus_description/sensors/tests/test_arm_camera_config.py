"""CPU-only tests for the pure-python Go2 + ARX5 camera config (no isaaclab)."""

import math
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
def test_defaults_are_fixed_224_no_randomization():
    spec = cam.CameraRigSpec()
    assert spec.camera_mode == "fixed"
    assert spec.camera_resolution == 224
    assert spec.resolution_xy == (224, 224)
    assert spec.camera_randomization == "off"
    assert spec.has_global_camera is True
    assert spec.camera_names == ("wrist_cam", "global_cam")


@pytest.mark.parametrize("mode", ["fixed", "body", "none"])
def test_every_camera_mode_composes(mode):
    spec = cam.CameraRigSpec(camera_mode=mode)
    rig = cam.camera_rig_placeholders(spec, (1.5, -2.6))
    assert "wrist_cam" in rig
    assert ("global_cam" in rig) is (mode != "none")
    assert cam.CAMERA_MODES == ("fixed", "body", "none")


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


def test_global_camera_shapes():
    fixed = cam.camera_rig_placeholders(cam.CameraRigSpec(camera_mode="fixed"), (1.5, -2.6))
    assert fixed["global_cam"]["prim_path"] == cam.FIXED_GLOBAL_CAMERA_PRIM_PATH
    assert not fixed["global_cam"]["prim_path"].startswith("{ENV_REGEX_NS}/Robot")
    assert fixed["global_cam"]["parent_link"] is None

    body = cam.camera_rig_placeholders(cam.CameraRigSpec(camera_mode="body"), (1.5, -2.6))
    assert body["global_cam"]["prim_path"] == cam.BODY_GLOBAL_CAMERA_PRIM_PATH
    assert body["global_cam"]["mount"].pos_xyz == (0.32, 0.0, 0.05)
    assert body["global_cam"]["mount"].rot_xyzw == cam.ROS_FRONT_ROT_XYZW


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
    origin = cam.read_joint_origin(cam.DEFAULT_URDF_PATH, "joint6")
    assert origin == pytest.approx(cam.JOINT6_ORIGIN_IN_LINK5_XYZ)


def test_wrist_mount_is_ten_cm_proximal_of_joint6():
    mount = cam.wrist_camera_mount()
    joint6 = cam.JOINT6_ORIGIN_IN_LINK5_XYZ
    assert _norm([m - j for m, j in zip(mount.pos_xyz, joint6)]) == pytest.approx(0.10)
    # Exact point on the link5->joint6 line: joint6 - 0.10 * unit(joint6).
    assert mount.pos_xyz == pytest.approx((-0.0028, 0.0, -0.0083), abs=1e-4)
    # Which lands essentially at link5's origin (the forearm is 9.12 cm long).
    assert _norm(mount.pos_xyz) < 0.01
    assert mount.rot_xyzw == cam.ROS_FRONT_ROT_XYZW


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
    mount = cam.wrist_camera_mount(urdf, distance_m=0.10)
    expected = (0.03, 0.0, 0.09)
    n = _norm(expected)
    _close(mount.pos_xyz, tuple(c - 0.10 * c / n for c in expected), 1e-9)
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
    assert defaults.camera_mode == "fixed"
    assert defaults.camera_resolution == 224
    assert defaults.camera_randomization == "off"
    args = parser.parse_args(
        ["--enable_cameras", "--camera_mode", "none", "--camera_resolution", "96", "--camera_randomization", "full"]
    )
    spec = cam.CameraRigSpec.from_args(args)
    assert args.enable_cameras is True
    assert (spec.camera_mode, spec.camera_resolution, spec.camera_randomization) == ("none", 96, "full")
