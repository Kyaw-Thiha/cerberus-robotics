"""CPU tests for scripts/box/camera_stills.py (no Isaac imports)."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
_SCRIPT = Path(__file__).resolve().parents[1] / "camera_stills.py"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load():
    spec = importlib.util.spec_from_file_location("camera_stills_under_test", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_help_and_dry_runs_work_without_isaac():
    for setup in ("drawer", "pick_place"):
        proc = subprocess.run(
            [sys.executable, str(_SCRIPT), "--setup", setup, "--dry-run"],
            capture_output=True,
            text=True,
            cwd=str(_REPO),
            check=True,
        )
        plan = json.loads(proc.stdout)
        assert plan["setup"] == setup
        assert plan["status"] == "UNTESTED IN SIMULATOR"
        assert plan["camera_mode"] == "body"
        assert set(plan["cameras"]) == {"wrist_cam", "global_cam"}
        assert plan["cameras"]["global_cam"]["parent_link"] == "base"
        assert plan["cameras"]["wrist_cam"]["parent_link"] == "link5"
        assert plan["cameras"]["global_cam"]["prim_path"].startswith("{ENV_REGEX_NS}/Robot/")
        assert "--render" in plan["container_command"][-1]
        assert "scripts/box/camera_stills.py" in plan["container_command"][-1]
        assert "kit_retry.sh" in plan["container_command"][-1]
        assert plan["cameras"]["global_cam"]["target"]["in_image"] is False


def test_no_isaac_import_on_cpu_path():
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('cs', 'scripts/box/camera_stills.py')\n"
        "mod = importlib.util.module_from_spec(spec); sys.modules['cs'] = mod; spec.loader.exec_module(mod)\n"
        "for setup in ('drawer', 'pick_place'):\n"
        "    mod.start_state_plan(setup, 224)\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('isaaclab', 'isaacsim', 'pxr', 'omni', 'torch')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(_REPO))


def test_projection_center_and_out_of_fov():
    mod = _load()
    optics = {"focal_length": 24.0, "horizontal_aperture": 20.955}
    center = mod.project_point((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 224, optics)
    assert center["pixel_xy"] == pytest.approx([111.5, 111.5])
    assert center["in_image"] is True
    assert center["depth_m"] == pytest.approx(1.0)
    side = mod.project_point((1.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 224, optics)
    assert side["in_image"] is False
    assert side["pixel_xy"][0] > 224
    behind = mod.project_point((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), 224, optics)
    assert behind["in_image"] is False and behind["pixel_xy"] is None
    assert math.isclose(center["half_fov_deg"], math.degrees(math.atan(20.955 / 48.0)), abs_tol=1e-3)


def test_camera_world_pose_applies_parent_rotation():
    mod = _load()
    mod_arm = __import__("common.cerberus_description.sensors.arm_camera_config", fromlist=["CameraMount"])
    mount = mod_arm.CameraMount((0.3, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    # +90 deg about Z (xyzw) turns parent +X into +Y.
    half_sqrt2 = math.sqrt(0.5)
    pos, rot = mod.camera_world_pose((1.0, 2.0, 3.0), (0.0, 0.0, half_sqrt2, half_sqrt2), mount)
    assert pos == pytest.approx((1.0, 2.3, 3.0))
    assert rot == pytest.approx((0.0, 0.0, half_sqrt2, half_sqrt2))


def test_start_state_plan_projects_body_front_camera_targets():
    mod = _load()
    drawer = mod.start_state_plan("drawer", 224)
    handle = drawer["cameras"]["global_cam"]["target"]
    assert drawer["cameras"]["global_cam"]["world_pose_robot_start"]["pos_xyz"] == pytest.approx(
        (0.32715, -0.00003, 0.37797), abs=1e-4
    )
    assert handle["world_xyz"] == pytest.approx([0.4435, 0.0, 0.7272])
    assert handle["in_image"] is False
    assert handle["pixel_xy"][1] < 0

    pick = mod.start_state_plan("pick_place", 224)
    obj = pick["cameras"]["global_cam"]["target"]
    assert pick["robot_pos_xyz"] == pytest.approx([1.5, -2.6, 0.335])
    assert obj["world_xyz"] == pytest.approx([1.84, -2.51, 0.32])
    assert obj["in_image"] is False
    assert obj["depth_m"] < 0.05


class _FakeApp:
    """Simulator app whose close() ends the process at once (as observed in S22)."""

    def close(self):
        raise SystemExit("closed")


def _fake_robot():
    import numpy as np

    data = type(
        "RobotData",
        (),
        {
            "root_pos_w": np.array([[0.0, 0.0, 0.335]]),
            "root_quat_w": np.array([[1.0, 0.0, 0.0, 0.0]]),  # wxyz identity
            "body_pos_w": np.zeros((1, 1, 3)),
            "body_quat_w": np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (1, 1, 1)),
        },
    )()
    robot = type("Robot", (), {"data": data})()
    robot.find_bodies = lambda link, preserve_order=True: ([0], [link])
    return robot


def _run_fake_render(monkeypatch, tmp_path, setup):
    import numpy as np

    from scripts.box import camera_stills as cs

    monkeypatch.setenv("CERBERUS_QUAT_CONVENTION", "wxyz")
    robot = _fake_robot()
    frames = {
        "wrist_cam_rgb": [np.zeros((224, 224, 3), dtype=np.uint8)],
        "global_cam_rgb": [np.full((224, 224, 3), 7, dtype=np.uint8)],
    }
    app = _FakeApp()
    if setup == "drawer":
        from policy.manipulation.skills.articulated_open import (
            env_cfg as drawer_env_cfg,
        )
        from scripts.box_g import record_teacher_rollouts as rec

        real_specs = drawer_env_cfg.drawer_camera_specs
        calls = []

        def spy_specs():
            calls.append(1)
            return real_specs()

        monkeypatch.setattr(drawer_env_cfg, "drawer_camera_specs", spy_specs)
        cf = type("CfgFrame", (), {"data": type("D", (), {"target_pos_w": np.array([[[0.44, 0.0, 0.72]]])})()})()
        env = type("Env", (), {"robot": robot, "cabinet_frame": cf})()
        monkeypatch.setattr(rec, "prepare_effective_teacher_config", lambda src, dest: (Path(dest), {}))
        monkeypatch.setattr(rec, "_create_env", lambda *a, **k: (env, object()))
        monkeypatch.setattr(rec, "_grab_camera_frames", lambda *a, **k: frames)
        from policy.manipulation.skills.articulated_open import register

        monkeypatch.setattr(register, "register_all", lambda *a, **k: None)
        args = cs.build_parser().parse_args(
            ["--render", "--setup", "drawer", "--out", str(tmp_path), "--resolution", "224"]
        )
        with pytest.raises(SystemExit):
            cs.render(args, app=app)
        assert calls, "drawer render must go through env_cfg.drawer_camera_specs()"
    else:
        obj = type("Obj", (), {"data": type("D", (), {"root_pos_w": np.array([[1.84, -2.51, 0.32]])})()})()
        env = type("Env", (), {"scene": {"dex_cube": obj, "robot": robot}})()
        monkeypatch.setattr(cs, "_build_pick_place_env", lambda *a, **k: (env, app, "dex_cube"))
        from policy.manipulation.eval import drawer_sim

        monkeypatch.setattr(
            drawer_sim,
            "_grab_drawer_cameras",
            lambda env, *, resolution: {k: np.asarray(v) for k, v in frames.items()},
        )
        args = cs.build_parser().parse_args(
            ["--render", "--setup", "pick_place", "--out", str(tmp_path), "--resolution", "224"]
        )
        with pytest.raises(SystemExit):
            cs.render(args)
    for cam in ("wrist_cam", "global_cam"):
        assert (tmp_path / f"{setup}_{cam}.png").is_file()
    doc = json.loads((tmp_path / f"stills_{setup}.json").read_text())
    assert set(doc["cameras"]) == {"wrist_cam", "global_cam"}
    assert doc["cameras"]["global_cam"]["parent_link"] == "base"
    if setup == "drawer":
        assert doc["target_name"] == "drawer_handle"
        assert doc["cameras"]["global_cam"]["prim_path"] == "{ENV_REGEX_NS}/Robot/Geometry/base/front_cam"
    else:
        assert doc["target_name"] == "pick_object_centre"
        assert doc["target_world_xyz"] == pytest.approx([1.84, -2.51, 0.32])


def test_render_writes_files_before_app_close_for_both_setups(monkeypatch, tmp_path):
    for setup in ("drawer", "pick_place"):
        _run_fake_render(monkeypatch, tmp_path / setup, setup)


def test_write_png_header(tmp_path):
    mod = _load()
    rgb = __import__("numpy").zeros((4, 5, 3), dtype="uint8")
    rgb[..., 0] = 255
    path = tmp_path / "still.png"
    mod.write_png(path, rgb)
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"IHDR" in data and b"IEND" in data
