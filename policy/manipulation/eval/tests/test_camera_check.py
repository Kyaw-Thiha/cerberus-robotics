"""CPU tests for policy/manipulation/eval/camera_check.py (no Isaac, no GPU)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from policy.manipulation.eval import camera_check as cc
from scripts.box import camera_stills

_REPO = Path(__file__).resolve().parents[4]
_BODY = "go2_arx5_joint_body_v5"


def _ros_to_world_quat(q_ros):
    return cc.quat_mul(np.asarray(q_ros, dtype=float), np.array([0.5, -0.5, 0.5, 0.5]))


def _joint_row(look, q7=0.02, q8=0.02):
    names = cc._runtime_joint_names()
    row = np.zeros(len(names), dtype=np.float32)
    for name, value in zip(cc.ARX5_ARM_JOINTS, look):
        row[names.index(name)] = float(value)
    row[names.index("joint7")] = float(q7)
    row[names.index("joint8")] = float(q8)
    return row


def _episode(
    skill, seed, *, look, cam_pos, cam_quat_ros, target_pos, res=224, T=8,
    gripper_command=None, drawer_joint=None, success=True, hand_pos=None,
):
    target_pos = np.asarray(target_pos, dtype=np.float32)
    cam_pos = np.asarray(cam_pos, dtype=np.float32)
    quat_w = np.stack([_ros_to_world_quat(q) for q in cam_quat_ros], axis=0).astype(np.float32)
    rgb = np.zeros((T, res, res, 3), dtype=np.uint8)
    rgb[..., 0] = np.arange(res, dtype=np.uint8)[None, :, None]
    rgb[..., 1] = np.arange(res, dtype=np.uint8)[None, None, :]
    row = _joint_row(look)
    if gripper_command is None:
        gripper_command = np.ones(T, dtype=np.float32)
        gripper_command[T - 2:] = -1.0
    actions_full = np.zeros((T, 10), dtype=np.float32)
    actions_full[:, 7] = np.asarray(gripper_command, dtype=np.float32)
    actions = np.zeros((T, 7), dtype=np.float32)
    actions[:, 6] = actions_full[:, 7]
    episode = {
        "seed": int(seed),
        "success": bool(success),
        "joint_position": np.tile(row, (T, 1)),
        "cam_pos": cam_pos,
        "cam_quat_w": quat_w,
        "hand_pos": hand_pos,
        "target_pos": target_pos,
        "target_quat": np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (T, 1)),
        "actions_full": actions_full,
        "actions": actions,
        "rgb": rgb,
    }
    if drawer_joint is not None:
        episode["drawer_joint"] = np.asarray(drawer_joint, dtype=np.float32).reshape(T, 1)
    return episode


def _write_skill_file(path: Path, skill: str, body: str, episodes, res=224, summary_episodes=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(path), "w") as fh:
        fh.attrs["skill"] = skill
        fh.attrs["body"] = body
        data = fh.create_group("data")
        for i, ep in enumerate(episodes):
            group = data.create_group(f"demo_{i}")
            group.attrs["seed"] = int(ep["seed"])
            group.attrs["success"] = bool(ep.get("success", True))
            group.create_dataset("states/articulation/robot/joint_position", data=ep["joint_position"])
            hand_pos = ep.get("hand_pos")
            if hand_pos is None:
                hand_pos = np.zeros((len(ep["rgb"]), 3), np.float32)
            group.create_dataset(
                "states/articulation/robot/hand_pos", data=hand_pos
            )
            group.create_dataset(
                "states/articulation/robot/hand_quat",
                data=np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(ep["rgb"]), 1)),
            )
            group.create_dataset("states/camera/wrist_cam/pos_w", data=ep["cam_pos"])
            group.create_dataset("states/camera/wrist_cam/quat_w", data=ep["cam_quat_w"])
            group.create_dataset("states/rigid_object/skill_object/root_pos_w", data=ep["target_pos"])
            group.create_dataset("states/rigid_object/skill_object/root_quat_w", data=ep["target_quat"])
            group.create_dataset("actions_full", data=ep["actions_full"])
            group.create_dataset("actions", data=ep["actions"])
            if "drawer_joint" in ep:
                group.create_dataset("states/drawer/drawer_joint_pos", data=ep["drawer_joint"])
            group.create_dataset("camera_obs/wrist_cam_rgb", data=ep["rgb"])
    summary = {"skill": skill, "body": body, "variant": "nominal", "seed_list": "counted"}
    if summary_episodes is not None:
        summary["episodes"] = list(summary_episodes)
    path.with_suffix(".summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _default_geometry(skill="floor_pick", seed=0, res=224, T=8):
    spec = cc.camera_spec()
    look = [float(v) for v in spec["cfg"]["look_poses"][cc._look_key(skill, spec["cfg"])]]
    cpos, cquat = camera_stills.camera_world_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), spec["mount"])
    fwd = cc.quat_rotate(np.asarray(cquat), np.array([0.0, 0.0, 1.0]))
    start = np.asarray(cpos) + fwd * 0.55
    tcp = np.asarray(cc.GO2_ARX5_TCP_OFFSET_XYZ, dtype=float)
    positions = np.zeros((T, 3), dtype=float)
    approach_steps = T - 2  # indices 0..T-2 approach, index T-1 is lift
    for i in range(T):
        if i <= approach_steps:
            a = i / approach_steps
            positions[i] = (1.0 - a) * start + a * tcp
        else:
            positions[i] = tcp + np.array([0.0, 0.0, 0.1])
    drawer_joint = np.linspace(0.0, 0.3, T) if skill == "drawer" else None
    episode = _episode(
        skill, seed,
        look=look,
        cam_pos=np.tile(cpos, (T, 1)),
        cam_quat_ros=np.tile(np.asarray(cquat), (T, 1)),
        target_pos=positions, res=res, T=T, drawer_joint=drawer_joint,
    )
    return spec, look, episode


def _run_cli(runs: list[Path], out: Path, bodies: list[str]) -> subprocess.CompletedProcess:
    argv = [
        sys.executable, "-m", "policy.manipulation.eval.camera_check",
        "--runs", *[str(p) for p in runs], "--out", str(out), "--bodies", ",".join(bodies),
    ]
    env = {"PYTHONPATH": str(_REPO), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    return subprocess.run(argv, cwd=str(_REPO), capture_output=True, text=True, timeout=120,
                          env=env, check=False)


def test_projection_centre_edge_behind_and_224px_size():
    optics = {"focal_length": 24.0, "horizontal_aperture": 18.695119, "clipping_range": [0.05, 1000.0]}
    resolution = 224
    focal_px = 24.0 / 18.695119 * resolution
    center = (resolution - 1) / 2.0
    identity = (0.0, 0.0, 0.0, 1.0)
    centre = camera_stills.project_point((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), identity, resolution, optics)
    assert centre["pixel_xy"] == pytest.approx([center, center])
    assert centre["in_image"] is True
    assert cc._in_view((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), identity, resolution, optics) is True

    edge_x = (223.0 - center) / focal_px  # u = 223 px, inside
    edge = camera_stills.project_point((edge_x, 0.0, 1.0), (0.0, 0.0, 0.0), identity, resolution, optics)
    assert edge["pixel_xy"][0] == pytest.approx(223.0, abs=0.02)
    assert edge["in_image"] is True
    out_x = (224.0 - center) / focal_px  # u = 224 px, outside
    outside = camera_stills.project_point((out_x, 0.0, 1.0), (0.0, 0.0, 0.0), identity, resolution, optics)
    assert outside["in_image"] is False
    assert cc._in_view((out_x, 0.0, 1.0), (0.0, 0.0, 0.0), identity, resolution, optics) is False

    behind = camera_stills.project_point((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), identity, resolution, optics)
    assert behind["pixel_xy"] is None and behind["in_image"] is False
    assert cc._in_view((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), identity, resolution, optics) is False

    # Cube of side 0.1 m at 1 m: the front face at z=0.95 m spans f*0.1/0.95 pixels.
    size = cc._target_pixel_size(
        (0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (0.1, 0.1, 0.1),
        (0.0, 0.0, 0.0), identity, resolution, optics,
    )
    assert size == pytest.approx(focal_px * 0.1 / 0.95, abs=0.02)


def test_xyzw_quaternion_and_world_to_ros_convention():
    # Isaac world convention identity camera looks +X with up +Z -> ROS optical axes.
    q_ros = cc.world_quat_to_ros((0.0, 0.0, 0.0, 1.0))
    assert cc.quat_rotate(q_ros, np.array([0.0, 0.0, 1.0])) == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    assert cc.quat_rotate(q_ros, np.array([1.0, 0.0, 0.0])) == pytest.approx([0.0, -1.0, 0.0], abs=1e-9)
    assert cc.quat_rotate(q_ros, np.array([0.0, 1.0, 0.0])) == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    optics = {"focal_length": 24.0, "horizontal_aperture": 18.695119, "clipping_range": [0.05, 1000.0]}
    resolution = 224
    focal_px = 24.0 / 18.695119 * resolution
    center = (resolution - 1) / 2.0
    # 180 deg about Z, xyzw = (0, 0, 1, 0): point +x lands left of centre, +y lands above centre.
    q_180 = (0.0, 0.0, 1.0, 0.0)
    right = camera_stills.project_point((0.1, 0.0, 1.0), (0.0, 0.0, 0.0), q_180, resolution, optics)
    down = camera_stills.project_point((0.0, 0.1, 1.0), (0.0, 0.0, 0.0), q_180, resolution, optics)
    assert right["pixel_xy"][0] == pytest.approx(center - focal_px * 0.1, abs=0.02)
    assert down["pixel_xy"][1] == pytest.approx(center - focal_px * 0.1, abs=0.02)
    # Saved quat_w identity (world convention) at origin, target on +X, projects centre.
    assert cc._in_view((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), q_ros, resolution, optics) is True
    assert camera_stills.project_point(
        (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), q_ros, resolution, optics
    )["pixel_xy"] == pytest.approx([center, center])


def test_select_paths_prefers_counted_and_latest_run():
    entries = [
        {"run_index": 0, "path": Path("a.hdf5"), "skill": "floor_pick", "body": "b", "seed_list": "variant_pick"},
        {"run_index": 0, "path": Path("b.hdf5"), "skill": "floor_pick", "body": "b", "seed_list": "counted"},
        {"run_index": 1, "path": Path("c.hdf5"), "skill": "floor_pick", "body": "b", "seed_list": "counted"},
        {"run_index": 1, "path": Path("d.hdf5"), "skill": "drawer", "body": "b", "seed_list": "variant_pick"},
    ]
    assert cc._select_paths(entries, "b", "floor_pick") == [Path("c.hdf5")]
    assert cc._select_paths(entries, "b", "drawer") == [Path("d.hdf5")]
    assert cc._select_paths(entries, "other", "floor_pick") == []


def test_missing_runs_and_missing_fields_are_not_run_not_crash(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    runs2 = tmp_path / "runs2"
    runs2.mkdir()
    out = tmp_path / "out"
    proc = _run_cli([runs, runs2], out, [_BODY, "go2_arx5_separate_body_practice"])
    assert proc.returncode == 0, proc.stderr[-1000:]
    doc = json.loads((out / "camera_check.json").read_text(encoding="utf-8"))
    for body in (_BODY, "go2_arx5_separate_body_practice"):
        for skill in cc.SKILLS:
            assert doc["table"][body][skill]["status"] == "NOT RUN"
    assert "NOT RUN" in (out / "camera_check.md").read_text(encoding="utf-8")

    # A truncated file with missing datasets marks only that cell NOT RUN.
    broken = runs / "skills" / "floor_pick" / "nominal" / "counted" / "floor_pick.hdf5"
    broken.parent.mkdir(parents=True)
    with h5py.File(str(broken), "w") as fh:
        fh.attrs["skill"] = "floor_pick"
        fh.attrs["body"] = _BODY
        group = fh.create_group("data").create_group("demo_0")
        group.attrs["seed"] = 0
    out2 = tmp_path / "out2"
    proc2 = _run_cli([runs], out2, [_BODY])
    assert proc2.returncode == 0, proc2.stderr[-1000:]
    doc2 = json.loads((out2 / "camera_check.json").read_text(encoding="utf-8"))
    cell = doc2["table"][_BODY]["floor_pick"]
    assert cell["status"] == "NOT RUN"
    assert "missing dataset" in cell["reason"]
    assert doc2["table"][_BODY]["drawer"]["status"] == "NOT RUN"


def test_synthetic_episodes_for_all_four_skills_give_full_table(tmp_path, monkeypatch):
    monkeypatch.delenv("CERBERUS_CABINET_USD", raising=False)
    monkeypatch.delenv("ISAAC_NUCLEUS_DIR", raising=False)
    cc._drawer_handle_size.cache_clear()
    runs = tmp_path / "runs"
    for skill in cc.SKILLS:
        episodes = []
        for seed in (0, 1):
            _spec, _look, episode = _default_geometry(skill, seed)
            episodes.append(episode)
        path = runs / "skills" / skill / "nominal" / "counted" / f"{skill}.hdf5"
        _write_skill_file(path, skill, _BODY, episodes)
    out = tmp_path / "out"
    proc = _run_cli([runs], out, [_BODY])
    assert proc.returncode == 0, proc.stderr[-1000:]
    doc = json.loads((out / "camera_check.json").read_text(encoding="utf-8"))
    assert doc["camera"]["candidate"] == "pi_wide_link6"
    for skill in cc.SKILLS:
        cell = doc["table"][_BODY][skill]
        assert cell["status"] == "OK", cell
        assert cell["episodes"] == 2
        assert set(cell["metrics"]) == set(cc.GOALS)
        m = cell["metrics"]
        assert m["target_in_view_at_start"]["n"] == 2
        assert m["target_in_view_at_start"]["cases"] == 2
        assert m["target_in_view_at_start"]["rate"] == 1.0
        lo, hi = m["target_in_view_at_start"]["wilson_95"]
        assert 0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0 and lo <= 1.0 <= hi
        assert m["target_in_view_until_5cm"]["n"] > 0
        assert m["both_fingertips_visible_last_10cm"]["n"] == 4
        assert m["both_fingertips_visible_last_10cm"]["cases"] == 4
        assert m["smallest_target_at_start_px"]["min_px"] >= 14.0
        assert m["smallest_target_at_start_px"]["min_px_224"] == pytest.approx(
            m["smallest_target_at_start_px"]["min_px"], rel=1e-6
        )
        expected_label = "INFERRED" if skill == "drawer" else "KNOWN"
        assert m["smallest_target_at_start_px"]["label"] == expected_label
        assert cell["episodes_saved"] == 2 and cell["episodes_success"] == 2
        assert cell["episodes_failure"] == 0 and cell["saved_includes_failures"] is False
        assert "successes only" in cell["episodes_note"]
        assert cell["metrics_success_only"]["target_in_view_at_start"]["n"] == 2
        assert cell["pass"] is True, cell["missed_goals"]
        assert Path(cell["strip"]).is_file()
    assert "saved image resolution" in (out / "camera_check.md").read_text(encoding="utf-8")
    assert "|" in (out / "camera_check.md").read_text(encoding="utf-8")


def test_until_5cm_and_last_10cm_count_only_the_first_approach(tmp_path):
    spec = cc.camera_spec()
    look = [float(v) for v in spec["cfg"]["look_poses"]["floor_pick"]]
    cpos, cquat = camera_stills.camera_world_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), spec["mount"])
    fwd = cc.quat_rotate(np.asarray(cquat), np.array([0.0, 0.0, 1.0]))
    tcp = np.asarray(cc.GO2_ARX5_TCP_OFFSET_XYZ, dtype=float)
    start = np.asarray(cpos) + fwd * 0.6
    T = 10
    positions = np.zeros((T, 3), dtype=float)
    positions[0] = start
    positions[1] = 0.5 * (start + tcp)
    positions[2] = tcp + fwd * 0.08
    positions[3] = tcp + fwd * 0.03
    positions[4] = tcp
    positions[5] = tcp
    positions[6:] = np.asarray(cpos) - fwd * 0.5  # retreat/place behind the camera
    grip = np.ones(T)
    grip[4:] = -1.0
    episode = _episode(
        "floor_pick", 0, look=look,
        cam_pos=np.tile(cpos, (T, 1)),
        cam_quat_ros=np.tile(np.asarray(cquat), (T, 1)),
        target_pos=positions, T=T, gripper_command=grip,
    )
    path = tmp_path / "runs" / "skills" / "floor_pick" / "nominal" / "counted" / "floor_pick.hdf5"
    _write_skill_file(path, "floor_pick", _BODY, [episode])
    doc = cc.run_check([tmp_path / "runs"], tmp_path / "out", [_BODY])
    m = doc["table"][_BODY]["floor_pick"]["metrics"]
    # First within 5 cm is step 3; only steps 0..2 count (retreating steps 6..9 do not).
    assert m["target_in_view_until_5cm"]["n"] == 3
    assert m["target_in_view_until_5cm"]["cases"] == 3
    # Distance <= 10 cm up to the closing command at step 4: steps 2, 3, 4 only.
    assert m["both_fingertips_visible_last_10cm"]["n"] == 3
    assert m["both_fingertips_visible_last_10cm"]["cases"] == 3


def test_strip_grasp_uses_closing_command_and_lift_uses_highest_object():
    geo = {"T": 8, "dist": np.array([0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.1, 0.2]), "close_idx": 5, "lift_idx": 7}
    indices = cc._strip_indices(geo)
    assert indices["grasp"] == 5
    assert indices["lift"] == 7


def test_drawer_lift_uses_most_open_drawer_joint(tmp_path):
    spec, look, episode = _default_geometry("drawer", 0)
    # Put the highest target z at the start, but most-open drawer at step 6.
    episode["target_pos"][:] = episode["target_pos"][0]
    open_series = np.linspace(0.0, 0.3, episode["target_pos"].shape[0])
    open_series[6] = 0.31
    episode["drawer_joint"] = open_series.reshape(-1, 1).astype(np.float32)
    path = tmp_path / "runs" / "skills" / "drawer" / "nominal" / "counted" / "drawer.hdf5"
    _write_skill_file(path, "drawer", _BODY, [episode])
    doc = cc.run_check([tmp_path / "runs"], tmp_path / "out", [_BODY])
    assert doc["table"][_BODY]["drawer"]["status"] == "OK"
    # Re-read the geometry to check the lift index chosen from drawer_joint_pos.
    with h5py.File(str(path), "r") as fh:
        group = fh["data/demo_0"]
        geo = cc._episode_geometry(group, cc.camera_spec(), 0, "drawer")
    assert geo["lift_idx"] == 6
    assert geo["close_idx"] == 6  # default gripper command closes at T-2


def test_saved_failures_are_used_and_both_metrics_are_reported(tmp_path):
    _spec, _look, ok_episode = _default_geometry("floor_pick", 0)
    _spec, _look, fail_episode = _default_geometry("floor_pick", 1)
    fail_episode["success"] = False
    path = tmp_path / "runs" / "skills" / "floor_pick" / "nominal" / "counted" / "floor_pick.hdf5"
    summary_episodes = [
        {"success": True}, {"success": False}, {"success": True},
    ]
    _write_skill_file(path, "floor_pick", _BODY, [ok_episode, fail_episode],
                      summary_episodes=summary_episodes)
    doc = cc.run_check([tmp_path / "runs"], tmp_path / "out", [_BODY])
    cell = doc["table"][_BODY]["floor_pick"]
    assert cell["episodes_saved"] == 2
    assert cell["episodes_success"] == 1
    assert cell["episodes_failure"] == 1
    assert cell["saved_includes_failures"] is True
    assert cell["metrics"]["target_in_view_at_start"]["n"] == 2
    assert cell["metrics_success_only"]["target_in_view_at_start"]["n"] == 1
    assert cell["summary"]["attempts"] == 3
    assert cell["summary"]["failures"] == 1
    assert "1 success, 1 failure" in cell["episodes_note"]
    md = (tmp_path / "out" / "camera_check.md").read_text(encoding="utf-8")
    assert "floor_pick (success only)" in md


def test_success_only_files_say_failures_are_excluded_in_table(tmp_path):
    _spec, _look, episode = _default_geometry("floor_pick", 0)
    path = tmp_path / "runs" / "skills" / "floor_pick" / "nominal" / "counted" / "floor_pick.hdf5"
    _write_skill_file(path, "floor_pick", _BODY, [episode],
                      summary_episodes=[{"success": True}, {"success": False}])
    doc = cc.run_check([tmp_path / "runs"], tmp_path / "out", [_BODY])
    cell = doc["table"][_BODY]["floor_pick"]
    assert cell["episodes_failure"] == 0
    assert cell["saved_includes_failures"] is False
    assert "successes only" in cell["episodes_note"]
    assert "failures not in HDF5" in cell["episodes_note"]
    md = (tmp_path / "out" / "camera_check.md").read_text(encoding="utf-8")
    assert "successes only" in md
    assert "summary.json failure counts" in md


def test_frozen_camera_episode_is_invalid_not_zero_visibility(tmp_path):
    spec = cc.camera_spec()
    look = [float(v) for v in spec["cfg"]["look_poses"]["floor_pick"]]
    cpos, cquat = camera_stills.camera_world_pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), spec["mount"])
    T = 8
    hand = np.zeros((T, 3), dtype=np.float32)
    hand[:, 0] = np.linspace(0.0, 0.4, T)
    episode = _episode(
        "floor_pick", 0, look=look,
        cam_pos=np.tile(cpos, (T, 1)),
        cam_quat_ros=np.tile(np.asarray(cquat), (T, 1)),
        target_pos=np.tile(cpos, (T, 1)),
        T=T, hand_pos=hand,
    )
    path = tmp_path / "runs" / "skills" / "floor_pick" / "nominal" / "counted" / "floor_pick.hdf5"
    _write_skill_file(path, "floor_pick", _BODY, [episode])
    out = tmp_path / "out"
    doc = cc.run_check([tmp_path / "runs"], out, [_BODY])
    cell = doc["table"][_BODY]["floor_pick"]
    assert cell["status"] == cc.FROZEN_CAMERA_STATUS
    assert "metrics" not in cell
    md = (out / "camera_check.md").read_text(encoding="utf-8")
    assert cc.FROZEN_CAMERA_STATUS in md
    assert "%" not in md


def test_missed_goal_proposes_a_look_pose_on_saved_start_frames(tmp_path):
    spec = cc.camera_spec()
    chain = cc.load_arx5_chain()
    skill = "pick_place"
    key = cc._look_key(skill, spec["cfg"])
    current = [float(v) for v in spec["cfg"]["look_poses"][key]]
    q_cur = {name: value for name, value in zip(cc.ARX5_ARM_JOINTS, current)}
    link6_cur = cc._link6_in_base(chain, q_cur)
    world_base = np.linalg.inv(link6_cur)
    # Candidate look pose 0.8 rad joint1 away: put the target on its camera axis at step 0.
    cand = list(current)
    cand[0] += 0.8
    q_cand = {name: value for name, value in zip(cc.ARX5_ARM_JOINTS, cand)}
    link6_cand = world_base @ cc._link6_in_base(chain, q_cand)
    cam_pos_c, cam_quat_c = camera_stills.camera_world_pose(
        tuple(link6_cand[:3, 3]),
        cc._quat_xyzw_from_matrix(link6_cand[:3, :3]),
        spec["mount"],
    )
    fwd = cc.quat_rotate(np.asarray(cam_quat_c), np.array([0.0, 0.0, 1.0]))
    start = np.asarray(cam_pos_c) + fwd * 0.4
    link6_pos = np.eye(4)[:3, 3]
    cam_pos_0, cam_quat_0 = camera_stills.camera_world_pose(
        tuple(link6_pos), (0.0, 0.0, 0.0, 1.0), spec["mount"]
    )
    T = 6
    tcp = np.asarray(cc.GO2_ARX5_TCP_OFFSET_XYZ, dtype=float)
    t = np.linspace(0.0, 1.0, T)[:, None]
    positions = (1.0 - t) * start[None, :] + t * tcp[None, :]
    episode = _episode(
        skill, 3, look=current,
        cam_pos=np.tile(np.asarray(cam_pos_0), (T, 1)),
        cam_quat_ros=np.tile(np.asarray(cam_quat_0), (T, 1)),
        target_pos=positions, T=T,
    )
    path = tmp_path / "runs" / "skills" / skill / "nominal" / "counted" / f"{skill}.hdf5"
    _write_skill_file(path, skill, _BODY, [episode])
    out = tmp_path / "out"
    doc = cc.run_check([tmp_path / "runs"], out, [_BODY])
    cell = doc["table"][_BODY][skill]
    assert cell["status"] == "OK"
    assert "target_in_view_at_start" in cell["missed_goals"]
    proposal = cell["look_pose_proposal"]
    assert proposal["improves"] is True
    assert proposal["proposed_look_pose"] != proposal["current_look_pose"]
    assert len(proposal["proposed_look_pose"]) == len(cc.ARX5_ARM_JOINTS)
    assert proposal["proposed_score"]["in_view_rate"] == 1.0
    assert proposal["proposed_score"]["min_px"] >= proposal["current_score"]["min_px"]
