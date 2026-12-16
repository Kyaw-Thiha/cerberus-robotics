"""CPU regression tests for the confirmed quaternion-order fixes (task jdeploy2 item 7).

Known yaw rotation used throughout: +30 deg about +Z. In Lab 3.0 XYZW it is
``(0, 0, sin(15 deg), cos(15 deg))``; in Cerberus internal WXYZ it is
``(cos(15 deg), 0, 0, sin(15 deg))``. ``CERBERUS_QUAT_CONVENTION=xyzw`` emulates Lab 3.0 on the laptop, where the
``isaaclab`` package is not installed.
"""

from __future__ import annotations

import importlib
import math
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
SIN15 = math.sin(math.radians(15.0))
COS15 = math.cos(math.radians(15.0))
Q_XYZW_YAW30 = (0.0, 0.0, SIN15, COS15)
Q_WXYZ_YAW30 = (COS15, 0.0, 0.0, SIN15)


class _Vec:
    def __init__(self, values):
        self.values = list(values)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)

    def __iter__(self):
        return iter(self.values)


class _Data:
    def __init__(self):
        self.root_pos_w = [_Vec([1.0, 2.0, 0.35])]
        self.root_quat_w = [_Vec(Q_XYZW_YAW30)]
        self.root_lin_vel_w = [_Vec([0.0, 0.0, 0.0])]
        self.root_ang_vel_w = [_Vec([0.0, 0.0, 0.0])]
        self.joint_pos = [_Vec([0.0] * 20)]
        self.joint_vel = [_Vec([0.0] * 20)]


class _Robot:
    def __init__(self):
        self.data = _Data()
        self.written = {}

    def write_root_pose_to_sim(self, value):
        self.written["root_pose"] = value

    def write_root_velocity_to_sim(self, value):
        self.written["root_vel"] = value

    def write_joint_state_to_sim(self, pos, vel):
        self.written["joint_pos"] = pos
        self.written["joint_vel"] = vel


class _StubTensor:
    def __init__(self, values):
        self.values = list(values)


class _TorchStub:
    float32 = "float32"

    @staticmethod
    def tensor(values, device=None, dtype=None):
        vals = list(values)
        if len(vals) == 1 and isinstance(vals[0], (list, tuple)):
            vals = list(vals[0])
        return _StubTensor(vals)


def test_known_yaw_rotation_helper_path(monkeypatch):
    monkeypatch.setenv("CERBERUS_QUAT_CONVENTION", "xyzw")
    from common.cerberus_compat.quat import from_isaac
    from common.cerberus_eval.camera_rig import yaw_of

    # the pre-fix WXYZ formula applied directly to XYZW data returns 180 deg for every yaw-only quat
    assert yaw_of(Q_XYZW_YAW30) == pytest.approx(math.pi, abs=1e-9)
    # the fixed route: convert Lab-native XYZW -> internal WXYZ through the shared helper, then yaw_of
    assert from_isaac(Q_XYZW_YAW30) == pytest.approx(Q_WXYZ_YAW30)
    assert yaw_of(tuple(from_isaac(Q_XYZW_YAW30))) == pytest.approx(math.radians(30.0), abs=1e-9)


def test_lidar_offset_constant_is_lab_native_xyzw(monkeypatch):
    monkeypatch.setenv("CERBERUS_QUAT_CONVENTION", "xyzw")
    jeplo_nav = importlib.import_module("scripts.jeplo_nav")
    jeplo_nav = importlib.reload(jeplo_nav)
    assert getattr(jeplo_nav, "OFFSET_QUAT_ISAAC", None) == pytest.approx((1.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize(
    "rel",
    [
        "scripts/jeplo_nav.py",
        "scripts/jeplo_nav_eval.py",
        "scripts/host/course_eval.py",
        "scripts/house_tour.py",
    ],
)
def test_lidar_offset_sites_use_native_constant(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert "OFFSET_QUAT_ISAAC" in text, rel
    assert "rot=OFFSET_QUAT_WXYZ" not in text, rel


def test_house_tour_gt_writes_wxyz_stream_contract(monkeypatch):
    monkeypatch.setenv("CERBERUS_QUAT_CONVENTION", "xyzw")
    import house_tour

    recorder = object.__new__(house_tour.StreamRecorder)
    recorder.robot = types.SimpleNamespace(data=_Data())
    row = recorder.gt()
    assert row[3:7] == pytest.approx(Q_WXYZ_YAW30)


def test_scene_clip_capture_state_converts_to_wxyz(monkeypatch):
    monkeypatch.setenv("CERBERUS_QUAT_CONVENTION", "xyzw")
    import scene_clip

    state = scene_clip.capture_state(_Robot())
    assert state["root_quat_wxyz"] == pytest.approx(Q_WXYZ_YAW30)


def test_scene_clip_apply_state_converts_wxyz_to_xyzw(monkeypatch):
    monkeypatch.setenv("CERBERUS_QUAT_CONVENTION", "xyzw")
    monkeypatch.setitem(sys.modules, "torch", _TorchStub)
    import scene_clip

    state = {
        "state_version": 2,
        "root_pos_w": [1.0, 2.0, 0.35],
        "root_quat_wxyz": list(Q_WXYZ_YAW30),
        "root_lin_vel_w": [0.0, 0.0, 0.0],
        "root_ang_vel_w": [0.0, 0.0, 0.0],
        "joint_pos": [0.0] * 20,
        "joint_vel": [0.0] * 20,
    }
    target = _Robot()
    scene_clip.apply_state(target, state, "cpu")
    assert target.written["root_pose"].values[3:] == pytest.approx(Q_XYZW_YAW30)


@pytest.mark.parametrize(
    "rel",
    [
        "scripts/scene_stills.py",
        "scripts/scene_arm_grasp.py",
        "scripts/scene_pick_place.py",
        "scripts/scene_clip.py",
    ],
)
def test_yaw_sites_use_shared_helpers(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert "quat[0] * quat[3] + quat[1] * quat[2]" not in text, rel
    assert "cr.yaw_of(from_isaac(" in text, rel


@pytest.mark.parametrize("rel", ["scripts/scene_arm_grasp.py", "scripts/scene_pick_place.py"])
def test_pose_log_inputs_convert_to_wxyz(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert "base_quat_wxyz=tuple(float(v) for v in bquat)" not in text, rel
    assert "from_isaac([float(v) for v in bquat])" in text, rel


def test_scene_clip_apply_state_converts_legacy_unversioned_xyzw(monkeypatch):
    monkeypatch.setenv("CERBERUS_QUAT_CONVENTION", "xyzw")
    monkeypatch.setitem(sys.modules, "torch", _TorchStub)
    import scene_clip

    # Pre-fix (unversioned) files stored Lab 3.0 XYZW under root_quat_wxyz.
    state = {
        "root_pos_w": [1.0, 2.0, 0.35],
        "root_quat_wxyz": list(Q_XYZW_YAW30),
        "root_lin_vel_w": [0.0, 0.0, 0.0],
        "root_ang_vel_w": [0.0, 0.0, 0.0],
        "joint_pos": [0.0] * 20,
        "joint_vel": [0.0] * 20,
    }
    target = _Robot()
    scene_clip.apply_state(target, state, "cpu")
    assert target.written["root_pose"].values[3:] == pytest.approx(Q_XYZW_YAW30)


def test_scene_clip_apply_state_refuses_unknown_version(monkeypatch):
    import scene_clip

    state = {"state_version": 999, "root_pos_w": [0, 0, 0], "root_quat_wxyz": [0, 0, 0, 1],
             "joint_pos": [], "joint_vel": []}
    with pytest.raises(ValueError, match="state_version"):
        scene_clip.apply_state(_Robot(), state, "cpu")
