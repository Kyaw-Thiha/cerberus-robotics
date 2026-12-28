"""CPU tests for two-view skill video config, geometry checks, text overlay and PNG stills."""

from __future__ import annotations

import copy
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from policy.manipulation.demo_collection import scenes, skill_env, skill_videos

SEEDS = (30000, 40000, 40001, 40010, 40020, 90000)


def _scratch(name: str) -> Path:
    base = Path(tempfile.gettempdir()) / "cerberus_skill_videos"
    base.mkdir(parents=True, exist_ok=True)
    return base / name


def _install_fake_isaaclab(monkeypatch) -> None:
    class Dummy:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class RigidObjectCfg(Dummy):
        class InitialStateCfg(Dummy):
            pass

    class CameraCfg(Dummy):
        class OffsetCfg(Dummy):
            pass

    modules = {}
    for name in ("isaaclab", "isaaclab.sim", "isaaclab.assets", "isaaclab.sensors", "isaaclab.utils", "isaaclab.utils.assets"):
        modules[name] = types.ModuleType(name)
    sim_utils = modules["isaaclab.sim"]
    for cls in (
        "RigidBodyPropertiesCfg", "MassPropertiesCfg", "CollisionPropertiesCfg", "UsdFileCfg",
        "CuboidCfg", "RigidBodyMaterialCfg", "PinholeCameraCfg",
    ):
        setattr(sim_utils, cls, Dummy)
    modules["isaaclab.assets"].RigidObjectCfg = RigidObjectCfg
    modules["isaaclab.sensors"].ContactSensorCfg = Dummy
    modules["isaaclab.sensors"].TiledCameraCfg = Dummy
    modules["isaaclab.sensors"].CameraCfg = CameraCfg
    modules["isaaclab.utils.assets"].ISAAC_NUCLEUS_DIR = "/fake/nucleus"
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


def test_config_has_two_high_resolution_views_for_every_skill():
    cfg = skill_videos.load_config()
    assert skill_videos.resolution(cfg) == (1280, 720)
    for skill in skill_videos.SKILLS:
        views = cfg["views"][skill]
        assert set(views) == {"robot", "hand"}
        assert views["robot"]["shows"] and views["hand"]["shows"]
        for view in ("robot", "hand"):
            cam = skill_videos.view_camera(cfg, skill, view)
            assert (cam["width"], cam["height"]) == (1280, 720)
            assert cam["eye_xyz"] != cam["target_xyz"]


@pytest.mark.parametrize("skill", skill_videos.SKILLS)
def test_geometry_projection_has_required_points_visible(skill):
    failures = skill_videos.validate_skill_geometry(skill, SEEDS)
    assert failures == [], failures[:5]


def test_geometry_check_fails_when_hand_or_handle_is_outside_or_hidden():
    cfg = copy.deepcopy(skill_videos.load_config())
    # Camera close to the floor object: the high start hand pose leaves the frame.
    cfg["views"]["floor_pick"]["hand"]["eye_xyz"] = [0.40, -0.10, 0.30]
    cfg["views"]["floor_pick"]["hand"]["target_xyz"] = [0.40, 0.0, 0.10]
    fails = skill_videos.validate_skill_geometry("floor_pick", (40000,), cfg)
    assert any(f["element"] == "hand" and f["reason"] == "outside_or_clipped" for f in fails)

    # Looking at the drawer handle from inside the cabinet: the cabinet box hides it.
    cfg = copy.deepcopy(skill_videos.load_config())
    cfg["views"]["drawer"]["hand"]["eye_xyz"] = [1.20, 0.0, 0.73]
    cfg["views"]["drawer"]["hand"]["target_xyz"] = [0.40, 0.0, 0.73]
    fails = skill_videos.validate_skill_geometry("drawer", (40000,), cfg)
    assert any(f["element"] == "handle" and f["reason"] == "hidden_by_cabinet" for f in fails)

    # Looking through the counter box at the robot: the counter hides part of the body.
    cfg = copy.deepcopy(skill_videos.load_config())
    cfg["views"]["counter_pick"]["robot"]["eye_xyz"] = [1.20, 0.0, 0.50]
    cfg["views"]["counter_pick"]["robot"]["target_xyz"] = [0.0, 0.0, 0.40]
    fails = skill_videos.validate_skill_geometry("counter_pick", (40000,), cfg)
    assert any(f["element"] == "robot" and f["reason"] == "hidden_by_counter" for f in fails)


def test_drawer_cameras_look_from_the_robot_side():
    cfg = skill_videos.load_config()
    for view in ("robot", "hand"):
        cam = skill_videos.view_camera(cfg, "drawer", view)
        assert cam["eye_xyz"][1] < -0.5
        assert "handle" in cam["shows"] and "drawer_front" in cam["shows"]
    assert "handle" in cfg["views"]["drawer"]["robot"]["shows"]
    assert "hand" in cfg["views"]["drawer"]["robot"]["shows"]


def test_episode_lines_include_body_skill_cell_depth_and_result():
    diag = {"hold_depth_m": 0.0125, "object_slip_m": 0.002, "fail_reason": "slipped"}
    lines = skill_videos.episode_lines("body_a", "drawer", (2, 3), diag, False, "drop")
    text = "\n".join(lines)
    assert "body: body_a" in text
    assert "skill: drawer" in text
    assert "position cell: r2 c3" in text
    assert "hold depth: 12.5 mm" in text
    assert "result: fail (drop)" in text
    lines_missing = skill_videos.episode_lines("body_b", "floor_pick", None, None, True, None)
    assert "hold depth: n/a" in "\n".join(lines_missing)
    assert "result: success" in "\n".join(lines_missing)


def test_annotate_and_write_png_refuse_blank_frames(monkeypatch):
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    frame[:, :100, 0] = 120
    frame[:, 100:, 1] = 180
    annotated = skill_videos.annotate_frame(frame, ["body: x", "result: success"])
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)
    # PIL fallback when cv2 cannot be imported.
    monkeypatch.setitem(sys.modules, "cv2", None)
    fallback = skill_videos.annotate_frame(frame, ["body: x", "result: success"])
    assert not np.array_equal(fallback, frame)
    out = _scratch("annotated.png")
    skill_videos.write_png(out, annotated)
    assert out.stat().st_size > 0
    with pytest.raises(RuntimeError, match="blank"):
        skill_videos.check_frame_not_blank(np.zeros((120, 200, 3), dtype=np.uint8), "zero.png")


def test_video_stage_saves_one_png_per_view_and_refuses_blank():
    tmp = _scratch("stage_env")
    views = {
        "robot": np.full((80, 160, 3), 90, dtype=np.uint8),
        "hand": np.full((80, 160, 3), 140, dtype=np.uint8),
    }
    views["robot"][:, :40] = 10
    views["hand"][:, 40:] = 220
    env = object.__new__(skill_env.RealSkillEnv)
    env.skill = "floor_pick"
    env.video_mode = "big"
    env.video_cams = {"robot": object(), "hand": object()}
    env.video_out_dir = tmp
    env.layouts = [{"seed": 123}, {"seed": 456}]
    env._video_latest = {0: views}
    env._video_checks = {0: {"start": views}}
    env._video_grasp_seen = set()
    env.video_check_paths = []
    paths = env.video_end_checks(0)
    names = sorted(Path(p).name for p in paths)
    assert names == sorted([
        "floor_pick_seed123_end_robot.png", "floor_pick_seed123_end_hand.png",
        "floor_pick_seed123_grasp_robot.png", "floor_pick_seed123_grasp_hand.png",
    ])
    for p in paths:
        assert Path(p).is_file() and Path(p).stat().st_size > 0
    bad = {k: np.zeros_like(v) for k, v in views.items()}
    with pytest.raises(RuntimeError, match="blank"):
        env._video_save_stage(0, "start", bad)


def test_configure_scene_cfg_video_modes(monkeypatch):
    _install_fake_isaaclab(monkeypatch)
    layouts = [scenes.sample_layout("floor_pick", 40000)]
    cfg = SimpleNamespace(scene=SimpleNamespace())
    skill_env.configure_scene_cfg(cfg, "floor_pick", layouts, video_mode="big")
    robot_cam = cfg.scene.video_cam_robot
    hand_cam = cfg.scene.video_cam_hand
    video_cfg = skill_videos.load_config()
    for attr, view in ((robot_cam, "robot"), (hand_cam, "hand")):
        assert attr.kwargs["height"] == 720 and attr.kwargs["width"] == 1280
        spec = skill_videos.view_camera(video_cfg, "floor_pick", view)
        offset = attr.kwargs["offset"]
        assert list(offset.kwargs["pos"]) == spec["eye_xyz"]
        assert offset.kwargs["convention"] == "ros"
    assert robot_cam.kwargs["prim_path"] != hand_cam.kwargs["prim_path"]

    cfg_off = SimpleNamespace(scene=SimpleNamespace())
    skill_env.configure_scene_cfg(cfg_off, "floor_pick", layouts, video_mode="off")
    assert not hasattr(cfg_off.scene, "video_cam")
    assert not hasattr(cfg_off.scene, "video_cam_robot")

    cfg_small = SimpleNamespace(scene=SimpleNamespace())
    skill_env.configure_scene_cfg(cfg_small, "floor_pick", layouts, video_mode="small")
    assert cfg_small.scene.video_cam.kwargs["width"] == 320
    assert cfg_small.scene.video_cam.kwargs["height"] == 180


def test_big_video_warmup_needs_both_cameras_for_every_filmed_robot():
    import numpy as np

    from policy.manipulation.demo_collection import skill_env

    cams = {"robot": object(), "hand": object()}
    ready = {"robot": np.zeros((4, 4, 3), dtype=np.uint8), "hand": np.zeros((4, 4, 3), dtype=np.uint8)}
    ready["robot"][0, 0, 0] = 10
    ready["hand"][0, 0, 0] = 20
    blank = {"robot": np.zeros((4, 4, 3), dtype=np.uint8), "hand": ready["hand"]}
    assert skill_env._video_frames_ready(cams, [0], {}) is False
    assert skill_env._video_frames_ready(cams, [0], {0: {"robot": ready["robot"]}}) is False
    assert skill_env._video_frames_ready(cams, [0], {0: {"robot": ready["robot"], "hand": blank["hand"]}}) is True
    assert skill_env._video_frames_ready(cams, [0], {0: blank}) is False
    assert skill_env._video_frames_ready(cams, [0, 1], {0: ready, 1: ready}) is True
    assert skill_env._video_frames_ready(cams, [0, 1], {0: ready, 2: ready}) is False
    assert skill_env._video_frames_ready(cams, [0, 1], {0: ready, 1: {}}) is False
