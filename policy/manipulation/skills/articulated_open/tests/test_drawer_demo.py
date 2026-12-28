"""CPU tests for the drawer skill adapter: frames, script stages, reset, ray caster targets, fake episodes."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from policy.manipulation.demo_collection import scenes, skill_env
from policy.manipulation.skills.articulated_open import drawer_demo as dd

class _LazyTorch:
    """Import torch on first attribute use so collecting this file does not load torch."""

    _NAMES = {"as_tensor", "zeros", "float", "float32", "bool", "cos", "sin", "long", "device", "Tensor", "tensor", "full"}

    def __getattr__(self, name):
        if name not in self._NAMES:
            raise AttributeError(name)
        import torch

        return getattr(torch, name)


torch = _LazyTorch()
REPO = Path(__file__).resolve().parents[5]
NOMINAL = 0.38
TERRAIN_Z = 0.01
STEP_DT = 0.02
HANDLE_X = 0.4435
HANDLE_Z = 0.7272
HANDLE_QUAT_W = np.array([0.5, 0.5, 0.5, 0.5])
JOINT_NAMES = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "joint8",
]
CABINET_JOINTS = ["drawer_bottom_joint", "drawer_top_joint", "door_left_joint", "door_right_joint"]


# ---- pure frame tests -----------------------------------------------------------------------------
def test_quaternion_order_xyzw_and_known_rotations():
    q_yaw90 = np.array([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    q_roll90 = np.array([math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)])
    np.testing.assert_allclose(dd.quat_rotate(q_yaw90, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(dd.quat_rotate(q_roll90, [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-9)
    # q_a * q_b applies b first then a; order matters.
    ab = dd.quat_mul(q_yaw90, q_roll90)
    ba = dd.quat_mul(q_roll90, q_yaw90)
    assert not np.allclose(ab, ba)
    np.testing.assert_allclose(dd.quat_to_matrix(ab), dd.quat_to_matrix(q_yaw90) @ dd.quat_to_matrix(q_roll90), atol=1e-9)
    q = dd.matrix_to_quat(dd.quat_to_matrix(ab))
    assert np.allclose(dd.quat_to_matrix(q), dd.quat_to_matrix(ab), atol=1e-9)
    np.testing.assert_allclose(dd.quat_rotate(dd.quat_inv(q_yaw90), dd.quat_rotate(q_yaw90, [0.2, -0.3, 0.4])), [0.2, -0.3, 0.4], atol=1e-9)


def test_handle_pose_gives_eef_link_grasp_orientation_and_p1_ee_frame():
    # P1 v2 probe measured handle_quat_xyzw = (0.5, 0.5, 0.5, 0.5) world with the robot at yaw 0.
    cfg = dd.load_config()["script"]
    handle_pos = np.array([HANDLE_X, 0.0, HANDLE_Z])
    handle_quat = HANDLE_QUAT_W
    h = dd.quat_to_matrix(handle_quat)
    axis = np.asarray(cfg["drawer_axis_in_handle_frame"], float)
    outward = h @ (axis / np.linalg.norm(axis))
    np.testing.assert_allclose(outward, [-1.0, 0.0, 0.0], atol=1e-9)
    hand_quat = dd.quat_mul(handle_quat, cfg["hand_quat_in_handle_frame_xyzw"])
    hand = dd.quat_to_matrix(hand_quat)
    # The command frame is eef_link: x is out of the gripper (+handle z, into the drawer) and
    # y is the finger closing axis (joint7/8 slide along +-y from go2_arx5_spec), vertical here.
    np.testing.assert_allclose(hand[:, 0], [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(hand[:, 1], [0.0, 0.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(hand[:, 2], [0.0, -1.0, 0.0], atol=1e-9)
    # Bar direction is handle x = world y (drawer front is the handle xy plane); fingers close
    # along world z, across the bar rather than along it.
    bar = h[:, 0]
    np.testing.assert_allclose(bar, [0.0, 1.0, 0.0], atol=1e-9)
    assert abs(float(hand[:, 1] @ bar)) < 1e-9
    # Adding EE_FRAME_ROT back reproduces the P1 measured ee_frame orientation.
    ee = dd.quat_to_matrix(dd.quat_mul(hand_quat, dd.EE_FRAME_ROT_XYZW))
    np.testing.assert_allclose(ee, [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], atol=1e-9)
    # And the teacher recorder conversion from ee_frame returns the same eef_link quat.
    converted = dd.ee_frame_to_eef_link_quat(dd.quat_mul(hand_quat, dd.EE_FRAME_ROT_XYZW))
    np.testing.assert_allclose(converted, hand_quat, atol=1e-9)
    assert hand_quat[3] > 0.0  # xyzw: w is the last component


def test_heading_handle_pose_round_trip_with_yaw_and_offset():
    yaw = math.radians(30.0)
    q_yaw = dd.quat_from_yaw(yaw)
    r_yaw = dd.quat_to_matrix(q_yaw)
    root_pos = np.array([0.12, -0.05, TERRAIN_Z + NOMINAL])
    handle_pos_h = np.array([HANDLE_X, 0.02, HANDLE_Z - NOMINAL])
    handle_quat_h = HANDLE_QUAT_W
    handle_pos_w = root_pos + r_yaw @ handle_pos_h
    handle_quat_w = dd.quat_mul(q_yaw, handle_quat_h)
    pos_h, quat_h = dd.heading_handle_pose(
        handle_pos_w[None, :], handle_quat_w[None, :], r_yaw[None, :, :],
        root_pos[None, :], q_yaw[None, :],
    )
    np.testing.assert_allclose(pos_h[0], handle_pos_h, atol=1e-9)
    np.testing.assert_allclose(quat_h[0], handle_quat_h, atol=1e-9)


def test_layout_sampling_is_deterministic_bounded_and_covers_cells():
    cfg = dd.load_config()["layout"]
    seen = set()
    for seed in range(40000, 40200):
        lay = dd.sample_layout(seed)
        assert lay["skill"] == "drawer" and lay["seed"] == seed
        x, y = lay["robot_pos"][:2]
        assert cfg["robot_x_range_m"][0] <= x <= cfg["robot_x_range_m"][1]
        assert cfg["robot_y_range_m"][0] <= y <= cfg["robot_y_range_m"][1]
        assert abs(lay["robot_yaw"]) <= max(abs(v) for v in cfg["robot_yaw_range_rad"]) + 1e-12
        assert lay == dd.sample_layout(seed)
        seen.add(dd.layout_cell(lay))
    assert len(seen) == 25  # the start jitter grid has 5x5 cells
    local = dd.env_local_layout(dd.sample_layout(40001))
    assert local["skill"] == "drawer" and len(local["robot_xy"]) == 2


def test_predicate_uses_existing_success_unchanged_and_variants():
    pred, load_params = dd.predicate_and_params()
    params = load_params()
    dt = 0.04
    series = [0.0] * 3 + [0.35] * 30
    traj = {"joint_pos": np.asarray(series), "joint_lower": 0.0, "joint_upper": 0.4, "dt": dt, "task": "drawer"}
    res = pred(traj, params)
    assert res.strict_success is True and res.reason == "ok"
    assert res.max_fraction == pytest.approx(0.875)
    short = dict(traj, joint_pos=np.asarray([0.0] * 3 + [0.35] * 10))
    assert pred(short, params).strict_success is False
    assert dd.variant_names() == ["teacher_path", "grip_test", "script"]
    cfg = dd.load_variant_config("script")
    for key in ("control_dt_s", "expert_every_k", "record_every_k", "script", "teacher_path"):
        assert key in cfg
    with pytest.raises(ValueError, match="unknown drawer variant"):
        dd.load_variant_config("nope")
    assert dd.variant_unavailable("script", None) == ""
    missing = dd.variant_unavailable("teacher_path", None)
    assert isinstance(missing, str) and "teacher hand path not found" in missing


def _state(ee, handle=(HANDLE_X, 0.0, HANDLE_Z - NOMINAL), ee_quat=(0.0, 0.0, 0.0, 1.0),
           handle_quat=tuple(HANDLE_QUAT_W), q=0.0, handle_pos_world=None, handle_quat_world=None,
           drawer_joint_pos=None):
    hp = np.asarray(handle, dtype=float)
    hq = np.asarray(handle_quat, dtype=float)
    hw = hp + np.array([0.0, 0.0, NOMINAL]) if handle_pos_world is None else np.asarray(handle_pos_world, float)
    hqw = hq if handle_quat_world is None else np.asarray(handle_quat_world, float)
    return {
        "ee_pos": np.asarray(ee, dtype=float),
        "ee_quat": np.asarray(ee_quat, dtype=float),
        "handle_pos": hp,
        "handle_quat": hq,
        "handle_pos_world": hw,
        "handle_quat_world": hqw,
        "drawer_joint_pos": float(q if drawer_joint_pos is None else drawer_joint_pos),
        "drawer_joint_lower": 0.0,
        "drawer_joint_upper": 0.4,
    }


def _world_motion(state, root_pos, yaw):
    """Rebuild state for a robot whose heading frame moved to (root_pos, yaw)."""
    q_yaw = dd.quat_from_yaw(yaw)
    rot = dd.quat_to_matrix(q_yaw)
    hw = np.asarray(state["handle_pos_world"], float)
    hqw = np.asarray(state["handle_quat_world"], float)
    hp = rot.T @ (hw - np.asarray(root_pos, float))
    hq = dd.quat_mul(dd.quat_inv(q_yaw), hqw)
    out = dict(state)
    out["handle_pos"] = hp
    out["handle_quat"] = hq
    return out


def _heading_to_world(cmd_pos, cmd_quat, root_pos, yaw):
    q_yaw = dd.quat_from_yaw(yaw)
    rot = dd.quat_to_matrix(q_yaw)
    return np.asarray(root_pos, float) + rot @ np.asarray(cmd_pos, float), dd.quat_mul(q_yaw, np.asarray(cmd_quat, float))


def _simulate_script(steps=800, *, open_drawer=True, body_lag=True):
    cfg = dd.load_variant_config("script")
    params = {"open_threshold": 0.33, "hold_time_s": 1.0}
    expert = dd.DrawerScriptExpert(dd.sample_layout(40000), cfg, params)
    handle0 = np.array([HANDLE_X, 0.0, HANDLE_Z - NOMINAL])
    outward = np.array([-1.0, 0.0, 0.0])
    ee = np.array([0.25, 0.0, 0.20])
    q = 0.0
    phases = []
    cmds = []
    state = _state(ee)
    for _ in range(steps):
        cmd = expert.step(state)
        phases.append(cmd.phase)
        cmds.append(cmd)
        target = np.asarray(cmd.hand_pos)
        ee = target if not body_lag else ee + (target - ee) * 0.5
        handle = handle0 + outward * q
        if open_drawer and cmd.gripper < 0.0 and np.linalg.norm(ee - handle) <= 0.03:
            q = min(0.4, q + max(0.0, float(np.dot(ee - state["ee_pos"], outward))))
        state = _state(ee, handle=handle, q=q)
        if cmd.done:
            break
    return expert, phases, cmds, state


def test_script_expert_stages_orientation_and_hold_success():
    expert, phases, cmds, state = _simulate_script()
    assert expert.done and expert.success and expert.failure_tag is None
    assert phases[-1] == "done"
    order = ["pregrasp", "approach", "close", "pull", "hold"]
    for name in order:
        assert name in phases, (name, sorted(set(phases)))
    idx = [order.index(p) for p in phases if p in order]
    assert idx == sorted(idx)  # phases only move forward
    last = cmds[-1]
    assert last.gripper < 0.0  # holds the drawer open until success
    # Command orientation is the handle frame times the configured xyzw relative quat.
    expected_q = dd.quat_mul(HANDLE_QUAT_W, dd.load_config()["script"]["hand_quat_in_handle_frame_xyzw"])
    np.testing.assert_allclose(last.hand_quat, expected_q, atol=1e-9)
    assert np.linalg.norm(last.hand_quat) == pytest.approx(1.0, abs=1e-9)
    for name, cmd in zip(phases, cmds):
        if name in ("close", "pull", "hold"):
            assert cmd.gripper < 0.0
        elif name in ("pregrasp", "approach"):
            assert cmd.gripper >= 0.0


def test_script_expert_fails_with_slip_tag_when_drawer_never_opens():
    expert, phases, _cmds, _state_out = _simulate_script(steps=900, open_drawer=False)
    assert expert.done and not expert.success and expert.failure_tag == "slip"
    assert phases[-1] == "failed"


def test_script_expert_backs_up_near_the_chest_and_waits_at_the_end_of_the_pull():
    """Close robots pull to the chest: the body backs up and waits at the end of the pull."""
    cfg = dd.load_variant_config("script")
    expert = dd.DrawerScriptExpert(dd.sample_layout(40000), cfg, {"open_threshold": 0.33, "hold_time_s": 1.0})
    expert.step(_state([0.30, 0.0, 0.34]))
    expert.phase = "pull"
    near = float(cfg["script"]["back_up_hand_x_m"])
    assert expert.step(_state([near - 0.05, 0.0, 0.34], q=0.05)).base_lin_vel[0] < 0.0
    assert expert.step(_state([near + 0.05, 0.0, 0.34], q=0.05)).base_lin_vel[0] == 0.0
    expert._pull_distance = float(cfg["script"]["max_pull_m"])
    cmd = expert.step(_state([near - 0.05, 0.0, 0.34], q=0.12))  # 30% open: still catching up
    assert not cmd.done and cmd.phase == "pull"
    assert expert.step(_state([near - 0.05, 0.0, 0.34], q=0.136)).phase == "hold"  # 34% open


def test_teacher_path_recording_is_relative_to_handle_and_followed(tmp_path):
    tmp = tmp_path
    handle0_w = np.array([HANDLE_X, 0.0, HANDLE_Z])
    handle0_q = HANDLE_QUAT_W
    handle0_mat = dd.quat_to_matrix(handle0_q)
    # Hand path in the handle frame: grasp handle, pull outward 0.20 m while closed, then hold.
    n_steps = 80
    pos_rel = np.zeros((n_steps, 3))
    quat_rel = np.tile(dd.load_config()["script"]["hand_quat_in_handle_frame_xyzw"], (n_steps, 1))
    grip = np.ones(n_steps)
    grip[20:] = -1.0
    # Use the actual outward axis in the handle frame: h^T * (-x world)
    handle_frame_out = handle0_mat.T @ np.array([-1.0, 0.0, 0.0])
    for t in range(n_steps):
        pull = min(0.20, max(0.0, (t - 20) * 0.005))
        pos_rel[t] = handle_frame_out * pull
    path = tmp / "test_handle_pull.npz"
    np.savez(path, hand_pos_in_handle=pos_rel, hand_quat_in_handle=quat_rel, gripper=grip, control_dt_s=0.02)
    try:
        cfg = dd.load_variant_config("teacher_path")
        expert = dd.DrawerTeacherPathExpert(dd.sample_layout(40000), cfg, {"open_threshold": 0.33, "hold_time_s": 1.0}, path)
        # Robot yaw/offset changes the heading handle pose; path must stay attached to the handle.
        yaw = math.radians(-20.0)
        q_yaw = dd.quat_from_yaw(yaw)
        r_yaw = dd.quat_to_matrix(q_yaw)
        root_pos = np.array([0.08, 0.06, TERRAIN_Z + NOMINAL])
        handle_w = root_pos + r_yaw @ np.array([HANDLE_X, 0.0, HANDLE_Z - NOMINAL])
        handle_q_w = dd.quat_mul(q_yaw, HANDLE_QUAT_W)
        pos_h, quat_h = dd.heading_handle_pose(
            handle_w[None, :], handle_q_w[None, :], r_yaw[None, :, :], root_pos[None, :], q_yaw[None, :]
        )
        state = _state(pos_h[0] + np.array([0.1, 0.0, 0.0]), handle=pos_h[0], handle_quat=quat_h[0],
                       q=0.0, handle_pos_world=handle_w, handle_quat_world=handle_q_w)
        first_cmd = expert.step(state)
        np.testing.assert_allclose(first_cmd.hand_pos, pos_h[0], atol=1e-9)
        np.testing.assert_allclose(first_cmd.hand_quat, dd.quat_mul(quat_h[0], quat_rel[0]), atol=1e-9)
        q = 0.0
        for _ in range(400):
            cmd = expert.step(state)
            last_pos = np.asarray(cmd.hand_pos)
            if cmd.gripper < 0.0:
                q = min(0.4, q + 0.005)
            hw = handle_w + np.array([-q, 0.0, 0.0])
            state = _state(last_pos, handle=pos_h[0], handle_quat=quat_h[0], q=q,
                           handle_pos_world=hw, handle_quat_world=handle_q_w)
            state = _world_motion(state, root_pos, yaw)
            if cmd.done:
                break
        assert cmd.done and cmd.success
        assert q >= 0.33 * 0.4
    finally:
        path.unlink(missing_ok=True)


def test_teacher_path_unreadable_is_reported(tmp_path, monkeypatch):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not an npz")
    monkeypatch.setenv("CERBERUS_DRAWER_TEACHER_HAND_PATH", str(bad))
    reason = dd.variant_unavailable("teacher_path", None)
    assert isinstance(reason, str) and "not usable" in reason
    good = tmp_path / "good.npz"
    np.savez(good, hand_pos_in_handle=np.zeros((2, 3)), hand_quat_in_handle=np.tile([0, 0, 0, 1.0], (2, 1)),
             gripper=np.ones(2), control_dt_s=0.02)
    monkeypatch.setenv("CERBERUS_DRAWER_TEACHER_HAND_PATH", str(good))
    assert dd.variant_unavailable("teacher_path", None) == ""


def _simulate_script_moving(steps=900):
    """Robot drifts 3 cm and turns 5 deg during approach and during pull; expert must stay attached."""
    cfg = dd.load_variant_config("script")
    expert = dd.DrawerScriptExpert(dd.sample_layout(40000), cfg, {"open_threshold": 0.33, "hold_time_s": 1.0})
    handle0_w = np.array([HANDLE_X, 0.0, HANDLE_Z + TERRAIN_Z])
    handle_quat_w = HANDLE_QUAT_W.copy()
    outward_w = np.array([-1.0, 0.0, 0.0])
    root_pos = np.array([0.0, 0.0, NOMINAL + TERRAIN_Z])
    yaw = 0.0
    hand_w = np.array([0.25, 0.0, 0.20 + NOMINAL + TERRAIN_Z])
    hand_q_w = dd.quat_mul(dd.quat_from_yaw(0.0), dd.quat_mul(handle_quat_w, cfg["script"]["hand_quat_in_handle_frame_xyzw"]))
    q = 0.0
    # Build initial state in world (robot yaw 0: heading origin = root pos).
    def _make_state():
        hw = handle0_w + outward_w * q
        handle_h = dd.quat_to_matrix(dd.quat_from_yaw(yaw)).T @ (hw - root_pos)
        hq_h = dd.quat_mul(dd.quat_inv(dd.quat_from_yaw(yaw)), handle_quat_w)
        hand_h = dd.quat_to_matrix(dd.quat_from_yaw(yaw)).T @ (hand_w - root_pos)
        hand_q_h = dd.quat_mul(dd.quat_inv(dd.quat_from_yaw(yaw)), hand_q_w)
        return {
            "ee_pos": hand_h,
            "ee_quat": hand_q_h,
            "handle_pos": handle_h,
            "handle_quat": hq_h,
            "handle_pos_world": hw,
            "handle_quat_world": handle_quat_w,
            "drawer_joint_pos": float(q),
            "drawer_joint_lower": 0.0,
            "drawer_joint_upper": 0.4,
        }
    phases = []
    expert_phase_state = None
    approach_drift = 0.0
    pull_drift = 0.0
    pull_start_root = None
    pull_start_yaw = None
    for step in range(steps):
        if expert.phase in ("pregrasp", "approach"):
            # 3 cm drift and 5 deg turn while reaching the handle.
            approach_drift = min(1.0, approach_drift + 1.0 / 60.0)
            root_pos[0] = 0.03 * approach_drift
            root_pos[1] = 0.02 * approach_drift
            yaw = math.radians(5.0) * approach_drift
        if expert.phase == "pull":
            if pull_start_root is None:
                pull_start_root = root_pos.copy()
                pull_start_yaw = yaw
            # Another 3 cm drift and a 5 deg turn while pulling the drawer.
            pull_drift = min(1.0, pull_drift + 1.0 / 40.0)
            root_pos[:] = pull_start_root + np.array([-0.03, 0.01, 0.0]) * pull_drift
            yaw = pull_start_yaw - math.radians(5.0) * pull_drift
        st = _make_state()
        cmd = expert.step(st)
        phases.append(cmd.phase)
        target_w, target_q_w = _heading_to_world(cmd.hand_pos, cmd.hand_quat, root_pos, yaw)
        prev_hand_w = hand_w.copy()
        hand_w = hand_w + (target_w - hand_w) * 0.5
        hand_q_w = target_q_w
        hw = handle0_w + outward_w * q
        if cmd.gripper < 0.0 and np.linalg.norm(hand_w - hw) <= 0.035:
            q = min(0.4, q + max(0.0, float(np.dot(hand_w - prev_hand_w, outward_w))))
        if cmd.done:
            expert_phase_state = (cmd, q, root_pos.copy(), yaw)
            break
    return expert, phases, expert_phase_state


def test_script_expert_tracks_live_handle_under_drift_and_turn():
    expert, phases, end = _simulate_script_moving()
    assert end is not None, phases[-5:]
    cmd, q, _root, _yaw = end
    assert cmd.done and cmd.success
    assert q >= 0.33 * 0.4
    for name in ("pregrasp", "approach", "close", "pull", "hold"):
        assert name in phases, (name, sorted(set(phases)))


def test_teacher_path_stays_attached_to_handle_world_pose_under_drift_and_turn(tmp_path):
    cfg = dd.load_variant_config("teacher_path")
    tmp = tmp_path
    n = 12
    rel = np.zeros((n, 3))
    rel[:, 0] = -np.linspace(0.0, 0.11, n)  # 1 cm per sample, under 5 cm
    rel_quat = np.tile(dd.load_config()["script"]["hand_quat_in_handle_frame_xyzw"], (n, 1))
    path = tmp / "test_drift_teacher_path.npz"
    np.savez(path, hand_pos_in_handle=rel, hand_quat_in_handle=rel_quat,
             gripper=np.ones(n), control_dt_s=0.02)
    try:
        expert = dd.DrawerTeacherPathExpert(dd.sample_layout(40000), cfg,
                                            {"open_threshold": 0.33, "hold_time_s": 1.0}, path)
        handle_w = np.array([HANDLE_X, 0.0, HANDLE_Z + TERRAIN_Z])
        handle_q = HANDLE_QUAT_W
        rot_h = dd.quat_to_matrix(handle_q)
        root = np.array([0.0, 0.0, NOMINAL + TERRAIN_Z])
        yaw = 0.0
        # Initial state with robot yaw 0.
        st = {
            "ee_pos": np.array([0.25, 0.0, 0.20]),
            "ee_quat": np.array([0, 0, 0, 1.0]),
            "handle_pos": handle_w - root,
            "handle_quat": handle_q,
            "handle_pos_world": handle_w,
            "handle_quat_world": handle_q,
            "drawer_joint_pos": 0.0,
            "drawer_joint_lower": 0.0,
            "drawer_joint_upper": 0.4,
        }
        for k in range(8):
            # Before each expert step move the robot 3 cm and turn 5 deg.
            root = root + np.array([0.005, 0.003, 0.0])
            yaw = math.radians(5.0 * min(1.0, (k + 1) / 4.0))
            st = _world_motion(st, root, yaw)
            cmd = expert.step(st)
            cmd_w, _q_w = _heading_to_world(cmd.hand_pos, cmd.hand_quat, root, yaw)
            expected_w = handle_w + rot_h @ rel[k]
            np.testing.assert_allclose(cmd_w, expected_w, atol=1e-9)
    finally:
        path.unlink(missing_ok=True)


def test_clearance_report_target_pull_safe_and_old_teacher_distance():
    rep = dd.clearance_report()
    assert rep["old_teacher_distance_m"]["robot_base_to_cabinet_center"] == pytest.approx(0.8)
    assert rep["old_teacher_distance_m"]["robot_base_to_handle_closed"] == pytest.approx(0.4435)
    by_name = {c["case"]: c for c in rep["cases"]}
    for name in ("closed", "script_target", "max_pull"):
        for height in ("nominal", "max"):
            row = by_name[name]["by_body_height"][height]
            assert not row["robot_head_overlap_3d"], (name, height, row)
            assert not row["arm_base_overlap_3d"], (name, height, row)
            assert not row["handle_robot_overlap_3d"], (name, height, row)
            assert not row["handle_arm_overlap_3d"], (name, height, row)
    # Full-range pull is only a warning at the tallest body pose.
    full_nom = by_name["full_range"]["by_body_height"]["nominal"]
    full_max = by_name["full_range"]["by_body_height"]["max"]
    assert not full_nom["arm_base_overlap_3d"]
    assert full_max["arm_base_overlap_3d"]


def test_lidar_status_file_switches_mode(monkeypatch, tmp_path):
    status = tmp_path / "status.json"
    monkeypatch.setenv("CERBERUS_DRAWER_LIDAR_STATUS", str(status))
    monkeypatch.delenv("CERBERUS_DRAWER_LIDAR", raising=False)
    assert dd.lidar_mode() == "multi_mesh"
    dd.write_lidar_status({"use_ground_only": True, "lidar_mode": "ground_only", "reasons": ["bad"]})
    assert dd.lidar_mode() == "ground_only"
    assert json.loads(status.read_text())["use_ground_only"] is True
    dd.write_lidar_status({"use_ground_only": False, "lidar_mode": "multi_mesh", "reasons": []})
    assert dd.lidar_mode() == "multi_mesh"
    monkeypatch.setenv("CERBERUS_DRAWER_LIDAR", "ground_only")
    assert dd.lidar_mode() == "ground_only"
    monkeypatch.setenv("CERBERUS_DRAWER_LIDAR", "bogus")
    with pytest.raises(ValueError, match="multi_mesh or ground_only"):
        dd.lidar_mode()


def test_teacher_path_rejects_large_step(tmp_path):
    n = 3
    handle_pos = np.array([HANDLE_X, 0.0, HANDLE_Z])
    handle_quat = HANDLE_QUAT_W
    bad = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.16, 0.0, 0.0]])
    with pytest.raises(ValueError, match="exceeds"):
        dd.validate_hand_path_steps(bad, max_step_m=0.05)
    from policy.manipulation.skills.articulated_open import drawer_teacher_path as tp
    with pytest.raises(ValueError, match="exceeds"):
        tp.save_hand_path(tmp_path / "bad.npz", handle_pos + bad, np.tile(handle_quat, (n, 1)),
                          np.ones(n), handle_pos, handle_quat, 0.02)
    with pytest.raises(ValueError, match="exceeds"):
        np.savez(tmp_path / "bad2.npz", hand_pos_in_handle=bad,
                 hand_quat_in_handle=np.tile([0, 0, 0, 1.0], (n, 1)), gripper=np.ones(n), control_dt_s=0.02)
        dd._load_teacher_path(tmp_path / "bad2.npz")


def _counted_seed_targets():
    from policy.manipulation.demo_collection import scenes

    cfg = dd.load_config()
    cab = cfg["cabinet"]
    script = cfg["script"]
    q_handle_w = dd.quat_mul(cab["quat_xyzw"], cab["handle_offset_quat_xyzw"])
    handle_w = np.array([cfg["collision"]["handle_x_closed_m"], 0.0, cfg["collision"]["handle_z_m"]])
    poses, quats = [], []
    for seed in scenes.COUNTED_SEEDS:
        lay = dd.sample_layout(seed)
        yaw = float(lay["robot_yaw"])
        q_yaw = dd.quat_from_yaw(yaw)
        rot = dd.quat_to_matrix(q_yaw)
        root = np.array([*lay["robot_pos"][:2], NOMINAL])
        handle_h = rot.T @ (handle_w - root)
        q_handle_h = dd.quat_mul(dd.quat_inv(q_yaw), q_handle_w)
        outward = dd.quat_to_matrix(q_handle_h) @ (
            np.asarray(script["drawer_axis_in_handle_frame"], float)
            / np.linalg.norm(script["drawer_axis_in_handle_frame"])
        )
        grasps = []
        for pull in (-0.10, 0.0, 0.10, 0.20):  # pregrasp (outward 0.10), grasp, 10, 20 cm pull
            dist = abs(pull) if pull >= 0.0 else float(script["approach_offset_m"])
            point = handle_h + outward * dist
            grasps.append(point)
        poses.append(np.stack(grasps))
        quats.append(dd.quat_mul(q_handle_h, script["hand_quat_in_handle_frame_xyzw"]))
    return np.asarray(poses), np.asarray(quats)


def test_counted_seeds_hand_x_points_from_pregrasp_to_handle_within_20deg():
    poses, quats = _counted_seed_targets()
    assert poses.shape == (50, 4, 3) and quats.shape == (50, 4)
    angles = []
    for i in range(poses.shape[0]):
        pregrasp, grasp = poses[i, 0], poses[i, 1]
        to_handle = grasp - pregrasp
        to_handle = to_handle / np.linalg.norm(to_handle)
        hand_x = dd.quat_to_matrix(quats[i])[:, 0]
        angle = math.degrees(math.acos(float(np.clip(hand_x @ to_handle, -1.0, 1.0))))
        angles.append(angle)
    assert max(angles) <= 20.0, max(angles)
    assert max(angles) <= 1e-4  # configured orientation is exactly into the drawer


def test_live_ik_solves_pregrasp_grasp_and_pull_poses_for_counted_seeds():
    from policy.ik.live_ik import LiveBodyIK

    poses, quats = _counted_seed_targets()
    # Flatten (seed, pose) rows; 80 warm IK steps per pose.
    pos = torch.tensor(poses.reshape(-1, 3), dtype=torch.float32)
    quat = torch.tensor(np.repeat(quats[:, None, :], 4, axis=1).reshape(-1, 4), dtype=torch.float32)
    ik = LiveBodyIK(task_config="separate_body_v2")
    n = pos.shape[0]
    roll = torch.zeros(n)
    pitch = torch.zeros(n)
    height = torch.full((n,), ik.nominal_height)
    for _ in range(80):
        out = ik.solve(pos, quat, roll, pitch, height)
        roll, pitch, height = out["body_roll"], out["body_pitch"], out["body_height"]
    solved = out["solved"].numpy().reshape(50, 4).mean(axis=0)
    # pregrasp, grasp, 10 cm pull, 20 cm pull
    assert (solved >= 0.95).all(), solved
    assert solved.tolist() == [1.0, 1.0, 1.0, 1.0]


# ---- fake scene / env for configure + full episode ------------------------------------------------
class FakeProxy:
    def __init__(self, tensor):
        self._t = torch.as_tensor(tensor)

    @property
    def torch(self):
        return self._t


class _DummyCfg:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __getitem__(self, key):
        return self.kwargs[key]


class _DummyCfgNoAttr(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(**kwargs)
        self.__dict__.update(kwargs)


def _install_fake_isaaclab(monkeypatch):
    class Dummy(_DummyCfg):
        pass

    class InitialStateCfg(Dummy):
        pass

    class OffsetCfg(Dummy):
        pass

    class FrameCfg(Dummy):
        pass

    class RaycastTargetCfg(Dummy):
        pass

    Dummy.InitialStateCfg = InitialStateCfg
    Dummy.OffsetCfg = OffsetCfg

    class FrameTransformerCfg(Dummy):
        pass

    FrameTransformerCfg.FrameCfg = FrameCfg

    class MultiMeshRayCasterCfg(Dummy):
        pass

    MultiMeshRayCasterCfg.RaycastTargetCfg = RaycastTargetCfg

    modules = {}
    for name in (
        "isaaclab", "isaaclab.sim", "isaaclab.assets", "isaaclab.sensors", "isaaclab.actuators",
        "isaaclab.utils", "isaaclab.utils.assets", "isaaclab.sensors.frame_transformer",
        "isaaclab.sensors.ray_caster", "isaaclab.sensors.ray_caster.multi_mesh_ray_caster_cfg",
        "isaaclab.app",
    ):
        mod = types.ModuleType(name)
        modules[name] = mod
    sim_utils = modules["isaaclab.sim"]
    for cls in ("UsdFileCfg", "RigidBodyPropertiesCfg", "MassPropertiesCfg", "CollisionPropertiesCfg",
                "CuboidCfg", "RigidBodyMaterialCfg", "PinholeCameraCfg"):
        setattr(sim_utils, cls, Dummy)
    assets = modules["isaaclab.assets"]
    assets.ArticulationCfg = Dummy
    assets.RigidObjectCfg = Dummy
    assets.AssetBaseCfg = Dummy
    actuators = modules["isaaclab.actuators"]
    actuators.ImplicitActuatorCfg = Dummy
    sensors = modules["isaaclab.sensors"]
    sensors.ContactSensorCfg = Dummy
    sensors.TiledCameraCfg = Dummy
    sensors.CameraCfg = Dummy
    sensors.FrameTransformerCfg = FrameTransformerCfg
    modules["isaaclab.utils.assets"].ISAAC_NUCLEUS_DIR = "/fake/nucleus"
    modules["isaaclab.sensors.frame_transformer"].OffsetCfg = Dummy.OffsetCfg
    modules["isaaclab.sensors.ray_caster.multi_mesh_ray_caster_cfg"].MultiMeshRayCasterCfg = MultiMeshRayCasterCfg

    class AppLauncher:
        def __init__(self, *args, **kwargs):
            self.app = SimpleNamespace(close=lambda: None)

        @staticmethod
        def add_app_launcher_args(parser):
            return parser

    modules["isaaclab.app"].AppLauncher = AppLauncher
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return modules


def test_configure_scene_adds_cabinet_frame_and_multi_mesh_lidar_targets(monkeypatch):
    _install_fake_isaaclab(monkeypatch)
    monkeypatch.delenv("CERBERUS_DRAWER_LIDAR", raising=False)
    cfg = SimpleNamespace(scene=SimpleNamespace(
        mid360=SimpleNamespace(
            prim_path="{ENV_REGEX_NS}/Robot/base", update_period=0.02,
            offset=SimpleNamespace(pos=(0.275, 0.0, 0.148), rot=(1.0, 0.0, 0.0, 0.0)),
            pattern_cfg=object(), max_distance=2.0, ray_alignment="base",
            drift_range=(-0.03, 0.03), debug_vis=False,
        )
    ))
    layouts = [dd.sample_layout(40000)]
    dd.configure_scene(cfg, layouts)
    assert cfg.scene.cabinet.kwargs["prim_path"] == "{ENV_REGEX_NS}/Cabinet"
    assert cfg.scene.cabinet_frame.kwargs["prim_path"] == "{ENV_REGEX_NS}/Cabinet/sektion"
    lidar = cfg.scene.mid360
    assert lidar.kwargs["class_type"].endswith(":Mid360MultiMeshRayCaster")
    targets = lidar.kwargs["mesh_prim_paths"]
    assert targets[0] == "/World/ground"
    exprs = [getattr(t, "kwargs", {}).get("prim_expr", t) for t in targets]
    assert exprs == [
        "/World/ground",
        "{ENV_REGEX_NS}/Cabinet/sektion",
        "{ENV_REGEX_NS}/Cabinet/drawer_top",
        "{ENV_REGEX_NS}/Cabinet/drawer_handle_top",
    ]
    tracked = [getattr(t, "kwargs", {}).get("track_mesh_transforms") for t in targets[1:]]
    assert tracked == [True, True, True]
    # Fallback switch keeps the training sensor and its ground-only target list.
    monkeypatch.setenv("CERBERUS_DRAWER_LIDAR", "ground_only")
    cfg2 = SimpleNamespace(scene=SimpleNamespace(mid360=SimpleNamespace(
        prim_path="{ENV_REGEX_NS}/Robot/base", update_period=0.02,
        offset=SimpleNamespace(pos=(0.275, 0.0, 0.148), rot=(1.0, 0.0, 0.0, 0.0)),
        pattern_cfg=object(), max_distance=2.0, ray_alignment="base",
        drift_range=(-0.03, 0.03), debug_vis=False, mesh_prim_paths=["/World/ground"],
    )))
    dd.configure_scene(cfg2, layouts)
    assert cfg2.scene.mid360.mesh_prim_paths == ["/World/ground"]


class FakeRobot:
    def __init__(self, raw):
        self.raw = raw
        self.data = FakeRobotData()
        self.data.root_lin_vel_b = FakeProxy(np.zeros((raw.num_envs, 3), dtype=np.float32))
        self.data.root_ang_vel_b = FakeProxy(np.zeros((raw.num_envs, 3), dtype=np.float32))
        self.data.default_root_pose = FakeProxy(
            np.tile([0.0, 0.0, NOMINAL, 0.0, 0.0, 0.0, 1.0], (raw.num_envs, 1)).astype(np.float32)
        )
        self.data.default_joint_pos = FakeProxy(np.zeros((raw.num_envs, 20), dtype=np.float32))
        self.finger_target = np.full((raw.num_envs, 2), 0.044, dtype=np.float32)

    def find_joints(self, names, preserve_order=True):
        ids = [JOINT_NAMES.index(n) for n in names]
        return ids, list(names)

    def write_root_pose_to_sim_index(self, root_pose, env_ids=None):
        pose = root_pose.detach().cpu().numpy()
        n = self.raw.num_envs
        for i in range(n):
            old = self.raw.root_pos[i].copy()
            old_yaw = _yaw_from_quat(self.raw.root_quat[i])
            new_pos = pose[i, :3].astype(float)
            new_q = pose[i, 3:7] / np.linalg.norm(pose[i, 3:7])
            new_yaw = _yaw_from_quat(new_q)
            delta = self.raw.hand_w[i] - old
            self.raw.hand_w[i] = new_pos + _rot_z(new_yaw - old_yaw) @ delta
            self.raw.root_pos[i] = new_pos
            self.raw.root_quat[i] = new_q

    def write_root_velocity_to_sim_index(self, root_velocity=None, env_ids=None):
        pass

    def write_joint_position_to_sim_index(self, position, env_ids=None):
        self.raw.joint_pos[:] = position.detach().cpu().numpy()

    def write_joint_velocity_to_sim_index(self, velocity, env_ids=None):
        self.raw.joint_vel[:] = velocity.detach().cpu().numpy()

    def set_joint_position_target_index(self, target, joint_ids=None, env_ids=None):
        arr = target.detach().cpu().numpy()
        if joint_ids is not None:
            ids = [int(v) for v in (joint_ids.tolist() if hasattr(joint_ids, "tolist") else joint_ids)]
            if ids == [18, 19]:
                self.finger_target[:] = arr[:, :2]
                return
        self.targets = arr


class FakeRobotData:
    pass


class FakeCabinet:
    def __init__(self, raw):
        self.raw = raw
        self.data = FakeRobotData()
        self.data.joint_pos = FakeProxy(np.zeros((raw.num_envs, 4), dtype=np.float32))
        self.data.joint_vel = FakeProxy(np.zeros((raw.num_envs, 4), dtype=np.float32))
        limits = np.zeros((raw.num_envs, 4, 2), dtype=np.float32)
        limits[:, :, 1] = [0.4, 0.4, 1.57, 1.57]
        limits[:, :, 0] = [0.0, 0.0, -1.57, 0.0]
        self.data.joint_pos_limits = FakeProxy(limits)
        self.data.root_pos_w = FakeProxy((raw.origins + np.array([0.8, 0.0, 0.4])).astype(np.float32))
        self.data.root_quat_w = FakeProxy(np.tile([0.0, 0.0, 1.0, 0.0], (raw.num_envs, 1)).astype(np.float32))

    def find_joints(self, names, preserve_order=True):
        return [CABINET_JOINTS.index(n) for n in names], list(names)

    def write_root_pose_to_sim_index(self, root_pose, env_ids=None):
        pose = root_pose.detach().cpu().numpy()
        self.data.root_pos_w = FakeProxy(pose[:, :3].astype(np.float32))
        self.data.root_quat_w = FakeProxy(pose[:, 3:7].astype(np.float32))

    def write_root_velocity_to_sim_index(self, root_velocity=None, env_ids=None):
        pass

    def write_joint_position_to_sim_index(self, position, env_ids=None):
        arr = position.detach().cpu().numpy().astype(np.float32)
        self.data.joint_pos = FakeProxy(arr)
        self.raw.drawer_q[:] = arr[:, 1]

    def write_joint_velocity_to_sim_index(self, velocity, env_ids=None):
        self.data.joint_vel = FakeProxy(velocity.detach().cpu().numpy().astype(np.float32))

    def set_joint_position_target_index(self, target, joint_ids=None, env_ids=None):
        self.target = target.detach().cpu().numpy()


class FakeFrame:
    def __init__(self, raw):
        self.raw = raw
        self.data = FakeRobotData()
        self.data.target_pos_w = FakeProxy(np.zeros((raw.num_envs, 1, 3), dtype=np.float32))
        self.data.target_quat_w = FakeProxy(np.zeros((raw.num_envs, 1, 4), dtype=np.float32))


class FakeSensor:
    def __init__(self, raw):
        self.raw = raw
        self.data = FakeRobotData()
        self.data.force_matrix_w = FakeProxy(np.zeros((raw.num_envs, 1, 1, 3), dtype=np.float32))

    def refresh(self):
        force = np.zeros((self.raw.num_envs, 1, 1, 3), dtype=np.float32)
        force[self.raw.attached, 0, 0, 0] = 10.0
        self.data.force_matrix_w = FakeProxy(force)


class FakeCamera:
    def __init__(self, raw, rgb):
        self.raw = raw
        self.rgb = rgb
        self.data = FakeRobotData()
        self.data.output = {}

    def set_world_poses_from_view(self, eyes, targets, env_ids=None):
        pass

    def refresh(self):
        self.data.output = {"rgb": FakeProxy(self.rgb)}
        self.data.pos_w = FakeProxy(self.raw.camera_pos_w.astype(np.float32))
        self.data.quat_w_world = FakeProxy(self.raw.camera_quat_w.astype(np.float32))


class FakeScene:
    def __init__(self, num_envs):
        self.num_envs = num_envs
        self._entities = {}
        self.mid360 = SimpleNamespace(
            prim_path="{ENV_REGEX_NS}/Robot/base", update_period=0.02,
            offset=SimpleNamespace(pos=(0.275, 0.0, 0.148), rot=(1.0, 0.0, 0.0, 0.0)),
            pattern_cfg=object(), max_distance=2.0, ray_alignment="base",
            drift_range=(-0.03, 0.03), debug_vis=False, mesh_prim_paths=["/World/ground"],
        )
        self.env_origins = None
        ground = SimpleNamespace(apply_roughness=True)
        self.terrain = SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={"parkour_flat": ground}))

    def __getitem__(self, key):
        return self._entities[key]

    def write_data_to_sim(self):
        pass

    def update(self, dt):
        pass


class FakeSim:
    def forward(self):
        pass

    def render(self):
        pass


class FakeCfg:
    def __init__(self):
        self.sim = SimpleNamespace(dt=0.005)
        self.episode_length_s = 25.0
        self.decimation = 4
        self.body_config = {"observation": {"nominal_base_height_m": NOMINAL}}
        self.scene = FakeScene(0)


class FakeRawEnv:
    def __init__(self, num_envs, cfg, *, dirty_cabinet=False):
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = "cpu"
        self.sim = FakeSim()
        self.scene = cfg.scene
        self.scene.num_envs = self.num_envs
        origins = np.zeros((self.num_envs, 3), dtype=np.float32)
        for i in range(self.num_envs):
            origins[i] = [10.0 * i + 2.0, -3.0 + 0.5 * i, TERRAIN_Z]
        self.scene.env_origins = FakeProxy(origins)
        self.origins = origins.astype(float)
        self.root_pos = self.origins + np.array([0.0, 0.0, NOMINAL])
        self.root_quat = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1)).astype(float)
        self.joint_pos = np.zeros((self.num_envs, 20), dtype=np.float32)
        self.joint_vel = np.zeros((self.num_envs, 20), dtype=np.float32)
        self.hand_w = self.origins + np.array([0.25, 0.0, 0.20 + NOMINAL])
        self.hand_quat_h = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1)).astype(float)
        self.command_hp = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.command_hq = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1)).astype(float)
        self.camera_pos_w = self.origins + np.array([0.10, 0.0, 0.55])
        self.camera_quat_w = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1))
        self.attached = np.zeros(self.num_envs, dtype=bool)
        self.drawer_q = np.full(self.num_envs, 0.3 if dirty_cabinet else 0.0)
        self.fall_mask_t = torch.zeros(self.num_envs, dtype=torch.bool)
        self.robot = FakeRobot(self)
        self.cabinet = FakeCabinet(self)
        self.frame = FakeFrame(self)
        self.rgb = np.zeros((self.num_envs, 224, 224, 3), dtype=np.uint8)
        for i in range(self.num_envs):
            self.rgb[i, :8, :8, :] = (10 + i) % 255
        self.video_rgb = np.zeros((self.num_envs, 180, 320, 3), dtype=np.uint8)
        for i in range(self.num_envs):
            self.video_rgb[i, :8, :8, :] = (20 + i) % 255
        self.camera = FakeCamera(self, self.rgb)
        self.video_cam = FakeCamera(self, self.video_rgb)
        self.sensors = (FakeSensor(self), FakeSensor(self))
        self.scene._entities = {
            "robot": self.robot, "cabinet": self.cabinet, "cabinet_frame": self.frame,
            "wrist_cam": self.camera, "video_cam": self.video_cam,
            "finger_left_sensor": self.sensors[0], "finger_right_sensor": self.sensors[1],
        }
        self._robot = self.robot
        self.dirty_cabinet = dirty_cabinet
        self.dirty_q = np.full(self.num_envs, 0.3 if dirty_cabinet else 0.0)
        self._refresh()

    @property
    def step_dt(self):
        return STEP_DT

    def _yaw(self):
        return np.array([_yaw_from_quat(q) for q in self.root_quat])

    def _rot(self):
        return np.stack([_rot_z(y) for y in self._yaw()])

    def _origin(self):
        return self.root_pos.copy()  # upright at nominal height

    def _handle_world(self):
        out = np.zeros((self.num_envs, 3))
        quat = np.tile(HANDLE_QUAT_W, (self.num_envs, 1))
        for i in range(self.num_envs):
            base = self.origins[i] + np.array([HANDLE_X, 0.0, HANDLE_Z])
            out[i] = base + np.array([-1.0, 0.0, 0.0]) * self.drawer_q[i]
        return out, quat

    def _refresh(self):
        self.camera_pos_w = self.hand_w + np.array([0.10, 0.0, -0.23])
        self.robot.data.root_pos_w = FakeProxy(self.root_pos.astype(np.float32))
        self.robot.data.root_quat_w = FakeProxy(self.root_quat.astype(np.float32))
        self.robot.data.joint_pos = FakeProxy(self.joint_pos)
        self.robot.data.joint_vel = FakeProxy(self.joint_vel)
        jp = np.zeros((self.num_envs, 4), dtype=np.float32)
        jp[:, 1] = self.drawer_q
        self.cabinet.data.joint_pos = FakeProxy(jp)
        self.cabinet.data.joint_vel = FakeProxy(np.zeros_like(jp))
        hw, hq = self._handle_world()
        self.frame.data.target_pos_w = FakeProxy(hw[:, None, :].astype(np.float32))
        self.frame.data.target_quat_w = FakeProxy(hq[:, None, :].astype(np.float32))
        self.camera.refresh()
        self.video_cam.refresh()
        for sensor in self.sensors:
            sensor.refresh()

    def _heading_frame(self):
        root_pos_t = torch.as_tensor(self.root_pos, dtype=torch.float32)
        root_quat_t = torch.as_tensor(self.root_quat, dtype=torch.float32)
        yaw = self._yaw()
        yaw_q = torch.zeros((self.num_envs, 4), dtype=torch.float32)
        yaw_q[:, 3] = torch.cos(torch.as_tensor(yaw / 2.0, dtype=torch.float32))
        yaw_q[:, 2] = torch.sin(torch.as_tensor(yaw / 2.0, dtype=torch.float32))
        rot_yaw = torch.as_tensor(self._rot(), dtype=torch.float32)
        return root_pos_t, root_quat_t, yaw_q, rot_yaw, root_pos_t

    def body_state(self):
        yaw = self._yaw()
        origin = self._origin()
        hand_h = np.zeros((self.num_envs, 3))
        hand_q_h = np.zeros((self.num_envs, 4))
        for i in range(self.num_envs):
            hand_h[i] = _rot_z(-yaw[i]) @ (self.hand_w[i] - origin[i])
            hand_q_h[i] = dd.quat_mul(dd.quat_inv(dd.quat_from_yaw(yaw[i])), self.hand_quat_h[i])
        return {
            "root_pos_w": torch.as_tensor(self.root_pos, dtype=torch.float32),
            "root_quat_w": torch.as_tensor(self.root_quat, dtype=torch.float32),
            "hand_pos_heading": torch.as_tensor(hand_h, dtype=torch.float32),
            "hand_quat_heading": torch.as_tensor(hand_q_h, dtype=torch.float32),
        }

    def reset(self):
        self.root_pos = self.origins + np.array([0.0, 0.0, NOMINAL])
        self.root_quat = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1)).astype(float)
        self.joint_pos[:] = 0.0
        self.attached[:] = False
        if not self.dirty_cabinet:
            self.drawer_q[:] = 0.0
        look, _ = _look_pose()
        self.hand_w = self._origin() + look[None, :]
        self._refresh()
        return {"policy": torch.zeros((self.num_envs, 10))}, {}

    def _get_observations(self):
        return {"policy": torch.zeros((self.num_envs, 10))}

    def set_command(self, hand_pos, hand_quat, base_lin, base_yaw, env_ids=None):
        self.command_hp = np.asarray(hand_pos.detach().cpu().numpy(), dtype=np.float32)
        self.command_hq = np.asarray(hand_quat.detach().cpu().numpy(), dtype=np.float32)

    def release_command(self):
        pass

    def fall_mask(self):
        return self.fall_mask_t

    def step(self, actions):
        yaw = self._yaw()
        origin = self._origin()
        alpha = 1.0 - math.exp(-STEP_DT / 0.10)
        for i in range(self.num_envs):
            target_w = origin[i] + _rot_z(yaw[i]) @ self.command_hp[i]
            old = self.hand_w[i].copy()
            self.hand_w[i] += (target_w - self.hand_w[i]) * alpha
            grip_closed = self.robot.finger_target[i, 0] < 0.02
            hw, _ = self._handle_world()
            dist = float(np.linalg.norm(self.hand_w[i] - hw[i]))
            if grip_closed and dist <= 0.035:
                self.attached[i] = True
            if not grip_closed:
                self.attached[i] = False
            if self.attached[i]:
                delta = self.hand_w[i] - old
                self.drawer_q[i] = float(np.clip(self.drawer_q[i] + max(0.0, -delta[0]), 0.0, 0.4))
            self.hand_quat_h[i] = self.command_hq[i]
        self._refresh()
        return (
            {"policy": torch.zeros((self.num_envs, 10))},
            torch.zeros((self.num_envs,), dtype=torch.float32),
            torch.zeros((self.num_envs,), dtype=torch.bool),
            torch.zeros((self.num_envs,), dtype=torch.bool),
            {},
        )


def _rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _yaw_from_quat(q):
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _look_pose():
    from policy.manipulation.skills.object_lift import expert as expert_mod
    return expert_mod.look_pose_target("drawer")


class FakeWrapper:
    def __init__(self, raw):
        self.unwrapped = raw
        self.device = "cpu"

    def close(self):
        pass


class FakeCommon:
    def __init__(self, *, dirty_cabinet=False):
        self.dirty_cabinet = dirty_cabinet
        self.last_cfg = None
        self.last_raw = None

    def setup_whole_body_play(self, args, num_envs, capture=False, configure_cfg=None):
        cfg = FakeCfg()
        if configure_cfg is not None:
            configure_cfg(cfg)
        raw = FakeRawEnv(cfg.scene.num_envs, cfg, dirty_cabinet=self.dirty_cabinet)
        self.last_cfg = cfg
        self.last_raw = raw
        return FakeWrapper(raw), raw

    def load_body_backend(self, name, *, checkpoint=None, device=None, random_init=False):
        class FakeBody:
            def act(self, obs, command):
                policy_obs = obs["policy"] if isinstance(obs, dict) else obs
                batch = int(policy_obs.shape[0])
                return torch.zeros((batch, 18), dtype=torch.float32)

            def reset(self, env_ids=None):
                pass

        return FakeBody()

    def action_mapping(self, task_name="joint_body_v1"):
        return {
            "offset": np.zeros(18), "scale": np.ones(18),
            "arm_soft_low": np.full(6, -10.0), "arm_soft_high": np.full(6, 10.0),
        }

    def split_observation(self, obs, extras=None):
        if isinstance(obs, dict) and "policy" in obs:
            return obs["policy"], obs.get("depth")
        return obs, None


def _args(tmp_path, body, variant="script"):
    return SimpleNamespace(
        skill="drawer", body=body, checkpoint="", episodes=1, seed_list="demos_smoke",
        variant=variant, weight_estimator="off", command_guard="off", object_mass_kg=None,
        out=str(tmp_path / "drawer.hdf5"), device="cpu", seed=42, data_dir=str(tmp_path),
        run_inside=False, list_variants=False, dry_run=False, work_dir=None,
    )


@pytest.mark.parametrize("body", ["go2_arx5_joint_body_v4", "go2_arx5_separate_body_practice"])
def test_full_fake_episode_both_bodies(monkeypatch, tmp_path, body):
    from scripts.box_g import run_skill_demos as runner

    _install_fake_isaaclab(monkeypatch)
    fake_common = FakeCommon(dirty_cabinet=True)  # reset must clear a dirty drawer
    monkeypatch.setattr(skill_env, "_load_body_common", lambda: fake_common)
    args = _args(tmp_path, body)
    seeds = [90000]
    layouts = [scenes.sample_layout("drawer", seeds[0])]
    expert_cfg = dd.load_variant_config("script")
    env = skill_env.RealSkillEnv(args, "drawer", layouts, expert_cfg)
    env_cfg_now = skill_env.load_env_config()
    planned_s = float(env_cfg_now["settle_time_s"]) + int(env_cfg_now["max_episode_steps"]) * env.step_dt
    assert fake_common.last_cfg.episode_length_s > planned_s
    try:
        final = runner.execute_loop(args, env, seeds, layouts)
        assert final["kept"] == 1, final
        assert final["successes"] == 1, final
        summary = __import__("json").loads(Path(final["summary"]).read_text())
        assert summary["episodes"][0]["success"] is True
        assert summary["episodes"][0]["failure_tag"] is None
        with h5py.File(str(args.out), "r") as f:
            ep = f["data/demo_0"]
            for key in (
                "camera_obs/wrist_cam_rgb", "states/articulation/robot/hand_pos",
                "states/articulation/robot/root_pose", "states/articulation/robot/root_lin_vel_b",
                "states/articulation/robot/root_ang_vel_b",
                "states/articulation/robot/hand_quat", "states/camera/wrist_cam/pos_w",
                "states/camera/wrist_cam/quat_w", "states/rigid_object/skill_object/root_pos_w",
                "states/rigid_object/skill_object/root_quat_w", "states/articulation/cabinet/joint_position",
                "states/articulation/cabinet/root_pos_w", "states/drawer_joint_pos", "states/drawer/handle_pos",
                "states/drawer/handle_quat", "states/drawer/handle_pos_world", "states/drawer/handle_quat_world",
            ):
                assert key in ep, key
            t = ep["actions"].shape[0]
            assert ep["states/drawer_joint_pos"].shape in ((t,), (t, 1))
            assert ep["states/drawer/handle_quat"].shape == (t, 4)
            assert ep["states/drawer/handle_pos"].shape == (t, 3)
            # Reset cleared the dirty drawer: first sample starts closed and the drawer opened by the end.
            jp = ep["states/drawer_joint_pos"][:].reshape(t)
            assert abs(float(jp[0])) <= 0.02, jp[:5]
            assert float(np.max(jp)) >= 0.33 * 0.4
            # Quaternion is xyzw with unit length per step.
            q = ep["states/drawer/handle_quat"][:]
            u = ep["states/drawer/handle_quat_world"][:]
            assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-4)
            assert np.allclose(np.linalg.norm(u, axis=1), 1.0, atol=1e-4)
            assert ep["actions"].shape[1] == 7 and ep["actions_full"].shape[1] == 10
    finally:
        env.close()
        args_path = Path(args.out)
        args_path.unlink(missing_ok=True)
        args_path.with_suffix(".summary.json").unlink(missing_ok=True)


def test_drawer_not_run_reports_reason_without_crash(monkeypatch, tmp_path):
    from scripts.box_g import run_skill_demos as runner

    _install_fake_isaaclab(monkeypatch)
    monkeypatch.setenv("CERBERUS_DRAWER_TEACHER_HAND_PATH", str(tmp_path / "missing.npz"))
    args = _args(tmp_path, "go2_arx5_joint_body_v4", variant="teacher_path")
    args.run_inside = True
    fake_common = FakeCommon()
    monkeypatch.setattr(skill_env, "_load_body_common", lambda: fake_common)
    rc = runner.run(args)
    assert rc == 0
    import json
    summary = json.loads(Path(args.out).with_suffix(".summary.json").read_text())
    assert summary["status"] == "NOT_RUN" and "teacher hand path" in summary["reason"]
    assert summary["episodes"] == []


def test_script_expert_hold_resumes_pull_when_drawer_falls_below_goal():
    cfg = dd.load_variant_config("script")
    expert = dd.DrawerScriptExpert(dd.sample_layout(40000), cfg,
                                   {"open_threshold": 0.33, "hold_time_s": 1.0})
    start = _state([0.30, 0.0, 0.34], q=0.2)
    expert.reset(start)
    expert.phase = "hold"
    expert._pull_stage = "pull"
    expert._pull_distance = 0.1
    cmd = expert.step(_state([0.30, 0.0, 0.34], q=0.05))  # 12.5% open, handle still held
    assert not cmd.done and cmd.failure_tag is None
    assert cmd.phase == "pull"
    assert cmd.gripper < 0.0
    assert expert._pull_distance >= 0.1


def test_hand_sliding_along_the_bar_is_pushed_back():
    expert = dd.DrawerScriptExpert(
        dd.sample_layout(40000), dd.load_variant_config("script"), {"open_threshold": 0.33, "hold_time_s": 1.0})
    state = _state((HANDLE_X - 0.1, 0.0, HANDLE_Z - NOMINAL))
    expert.reset(state)
    expert.phase, expert._pull_stage = "pull", "pull"
    ee = np.asarray(state["ee_pos"], dtype=float)
    bar = expert._hand_rot(state)[:, 2]
    expert._slip_ref = expert._current_relative(state, ee)
    moved = dict(state, ee_pos=ee - 0.002 * bar)
    expert._path_pos = moved["ee_pos"].copy()
    expert._prev_cmd = moved["ee_pos"].copy()
    for _ in range(25):
        command = expert._command_pos(moved["ee_pos"], 1.0 / 25.0, moved)
    assert 0.015 < float((command - moved["ee_pos"]) @ bar) < 0.03
