"""CPU-only tests for the arm-mounted policy camera config (no isaaclab)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from common.cerberus_description.sensors import arm_camera_config as cam


def _close(a, b, tol=1e-9):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x == pytest.approx(y, abs=tol)


def test_defaults_are_arm_224_no_randomization():
    spec = cam.CameraRigSpec()
    assert spec.camera_mode == "arm"
    assert spec.camera_resolution == 224
    assert spec.resolution_xy == (224, 224)
    assert spec.camera_randomization == "off"
    assert spec.camera_names == ("wrist_cam",)


@pytest.mark.parametrize("mode", ["body", "fixed", "none", "wrist", None])
def test_only_arm_camera_mode_is_valid(mode):
    with pytest.raises(ValueError, match="camera_mode"):
        cam.CameraRigSpec(camera_mode=mode)


def test_camera_rig_placeholders_is_one_selected_arm_camera():
    rig = cam.camera_rig_placeholders(cam.CameraRigSpec(), (1.5, -2.6))
    assert set(rig) == {"wrist_cam"}
    wrist = rig["wrist_cam"]
    assert wrist["parent_link"] == "link6"
    assert wrist["prim_path"].endswith("/link6/wrist_cam")
    assert wrist["prim_path"] == cam.arm_link_prim_path("link6") + "/wrist_cam"
    assert wrist["data_types"] == ["rgb", "depth"]
    assert wrist["height"] == wrist["width"] == 224
    assert wrist["update_period"] == 0.0
    assert wrist["candidate"] == "pi_wide_link6"
    assert wrist["field_of_view_deg"] == [69.57, 67.0]
    assert (wrist["focal_length"], wrist["focus_distance"]) == (24.0, 400.0)
    assert cam.validate_policy_cameras(rig) is None


def test_resolution_is_configurable_and_square():
    spec = cam.CameraRigSpec(camera_resolution=128)
    rig = cam.camera_rig_placeholders(spec, (0.0, 0.0))
    wrist = rig["wrist_cam"]
    assert wrist["height"] == wrist["width"] == 128
    assert wrist["update_period"] == 0.0
    assert spec.camera_names == ("wrist_cam",)


def test_validate_policy_cameras_arm_only():
    body_mount = {"global_cam": {"prim_path": cam.ROBOT_PRIM_PATH + "/Geometry/base/front_cam", "parent_link": "base"}}
    with pytest.raises(ValueError, match="ARM link"):
        cam.validate_policy_cameras(body_mount)
    room_camera = {"global_cam": {"prim_path": "{ENV_REGEX_NS}/GlobalCam", "parent_link": None}}
    with pytest.raises(ValueError, match="ARM link"):
        cam.validate_policy_cameras(room_camera)
    arm_mount = {
        "wrist_cam": {
            "prim_path": cam.arm_link_prim_path("link5") + "/wrist_cam",
            "parent_link": "link5",
        }
    }
    assert cam.validate_policy_cameras(arm_mount) is None
    two_arms = {
        **arm_mount,
        "second_arm_cam": {
            "prim_path": cam.arm_link_prim_path("link6") + "/second_arm_cam",
            "parent_link": "link6",
        },
    }
    assert cam.validate_policy_cameras(two_arms) is None
    wrong_parent_path = {"bad": {"prim_path": cam.arm_link_prim_path("link5") + "/cam", "parent_link": "link6"}}
    with pytest.raises(ValueError, match="ARM link"):
        cam.validate_policy_cameras(wrong_parent_path)


def test_validate_camera_resolution_limits():
    for bad in (0, -8, "224", True, 10_000):
        with pytest.raises(ValueError):
            cam.validate_camera_resolution(bad)
    assert cam.validate_camera_resolution(16) == 16
    assert cam.validate_camera_resolution(8192) == 8192


def test_randomization_profiles_are_stored_but_inert():
    for profile in ("off", "light", "full"):
        spec = cam.CameraRigSpec(camera_randomization=profile)
        assert spec.camera_randomization == profile
        assert spec.to_dict()["camera_randomization"] == profile
    with pytest.raises(ValueError):
        cam.CameraRigSpec(camera_randomization="heavy")


def test_from_args_defaults_and_values():
    assert cam.CameraRigSpec.from_args(SimpleNamespace()) == cam.CameraRigSpec()
    spec = cam.CameraRigSpec.from_args(
        SimpleNamespace(camera_mode="arm", camera_resolution=96, camera_randomization="full")
    )
    assert (spec.camera_mode, spec.camera_resolution, spec.camera_randomization) == ("arm", 96, "full")


def test_to_dict_is_pure_data():
    d = cam.CameraRigSpec().to_dict()
    assert d == {
        "camera_mode": "arm",
        "camera_resolution": 224,
        "camera_randomization": "off",
        "update_period_s": 0.0,
        "camera_names": ["wrist_cam"],
    }
    assert d["camera_mode"] in cam.CAMERA_MODES == ("arm",)


# --- quaternion helpers -------------------------------------------------------------------------------------
def test_identity_and_reorder_roundtrip():
    assert cam.IDENTITY_XYZW == (0.0, 0.0, 0.0, 1.0)
    assert cam.xyzw_to_wxyz(cam.IDENTITY_XYZW) == (1.0, 0.0, 0.0, 0.0)
    assert cam.wxyz_to_xyzw((1.0, 0.0, 0.0, 0.0)) == cam.IDENTITY_XYZW
    q = (0.1, -0.2, 0.3, 0.9)
    assert cam.xyzw_to_wxyz(cam.wxyz_to_xyzw(q)) == pytest.approx(q)
    with pytest.raises(ValueError):
        cam.wxyz_to_xyzw((1.0, 0.0, 0.0))


def test_quat_rotate_xyzw_axes_and_identity():
    _close(cam.quat_rotate_xyzw(cam.IDENTITY_XYZW, (1.0, 2.0, 3.0)), (1.0, 2.0, 3.0))
    # +90 deg about Z maps +X to +Y.
    q = (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5))
    _close(cam.quat_rotate_xyzw(q, (1.0, 0.0, 0.0)), (0.0, 1.0, 0.0), 1e-9)


def test_look_at_quat_maps_optical_axes():
    q = cam.look_at_quat_xyzw((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    _close(cam.quat_rotate_xyzw(q, (0.0, 0.0, 1.0)), (1.0, 0.0, 0.0), 1e-9)
    _close(cam.quat_rotate_xyzw(q, (1.0, 0.0, 0.0)), (0.0, -1.0, 0.0), 1e-9)
    _close(cam.quat_rotate_xyzw(q, (0.0, 1.0, 0.0)), (0.0, 0.0, -1.0), 1e-9)
    with pytest.raises(ValueError, match="degenerate"):
        cam.look_at_quat_xyzw((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def test_arm_link_prim_path_chain():
    base = cam.ROBOT_PRIM_PATH + "/Geometry/base/base_link"
    assert cam.arm_link_prim_path("base_link") == base
    assert cam.arm_link_prim_path("link1") == base + "/link1"
    assert cam.arm_link_prim_path("link6") == base + "/link1/link2/link3/link4/link5/link6"
    with pytest.raises(ValueError, match="ARX5 arm link"):
        cam.arm_link_prim_path("base")
