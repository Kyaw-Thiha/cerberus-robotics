"""CPU tests for the plugin deploy v1 inference check (pure helpers/parser; simulator path UNTESTED IN SIMULATOR)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "v1_inference_check.py"
_spec = importlib.util.spec_from_file_location("_jeplo_v1_check_under_test", SCRIPT)
jvic = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = jvic
_spec.loader.exec_module(jvic)
je = jvic.je


def test_parser_defaults_and_diagnosis_switches(monkeypatch):
    monkeypatch.setenv("JEPLO_MODELS", "/tmp/adapted_onnx")
    args = jvic.build_parser().parse_args(["--out", "/tmp/box_a.json"])
    assert args.models == "/tmp/adapted_onnx"
    assert args.out == "/tmp/box_a.json"
    assert args.env == "flat"
    assert args.stand_steps == 50
    assert args.walk_steps >= 100 and jvic.MIN_WALK_STEPS >= 100
    assert args.vx == pytest.approx(0.6) and jvic.WALK_COMMAND_VX == pytest.approx(0.6)
    assert args.quat_order == "xyzw"
    assert args.lidar_pattern == "authors"
    assert args.lidar_projection == "ray_order"
    assert args.lidar_offset_quat == "x180"
    assert args.normalisation == "jeplo"
    assert args.joint_order == "contract"
    assert args.action_scale == pytest.approx(0.25)
    assert args.action_offset == "default"
    assert args.dt == pytest.approx(0.02)
    for option, value in (
        ("--quat-order", "wxyz"), ("--lidar-pattern", "bin_centres"),
        ("--lidar-projection", "spherical"), ("--normalisation", "none"),
        ("--joint-order", "runtime_slice"), ("--action-offset", "zero"),
    ):
        assert getattr(jvic.build_parser().parse_args(["--out", "o.json", option, value]),
                       option[2:].replace("-", "_")) == value


def test_ray_patterns_angles_and_shape():
    for pattern in ("authors", "fov_endpoints", "bin_centres"):
        dirs = jvic.ray_directions(pattern)
        assert dirs.shape == (25 * 60, 3)
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)
        grid = dirs.reshape(25, 60, 3)
        theta = np.degrees(np.arcsin(grid[..., 2]))
        phi = np.degrees(np.arctan2(grid[..., 1], grid[..., 0]))
        if pattern == "authors":
            assert grid.shape == (25, 60, 3)
            np.testing.assert_allclose([theta[0, 0], theta[-1, 0]], [-3.5, 44.5], atol=1e-9)
            np.testing.assert_allclose([phi[0, 0], phi[0, -1]], [-59.0, 59.0], atol=1e-9)
        elif pattern == "fov_endpoints":
            np.testing.assert_allclose([theta[0, 0], theta[-1, 0]], [-4.5, 45.5], atol=1e-9)
            np.testing.assert_allclose([phi[0, 0], phi[0, -1]], [-60.0, 60.0], atol=1e-9)
        else:
            np.testing.assert_allclose([theta[0, 0], theta[-1, 0]], [-4.5, 43.5], atol=1e-9)
            np.testing.assert_allclose([phi[0, 0], phi[0, -1]], [-60.0, 58.0], atol=1e-9)
    with pytest.raises(ValueError):
        jvic.ray_directions("bogus")


def test_quat_order_and_sensor_pose_helpers():
    assert jvic.raw_quat_to_xyzw((0.0, 0.0, 0.0, 1.0), "xyzw").tolist() == [0.0, 0.0, 0.0, 1.0]
    # WXYZ identity (1,0,0,0) -> XYZW identity (0,0,0,1)
    assert jvic.raw_quat_to_xyzw((1.0, 0.0, 0.0, 0.0), "wxyz").tolist() == [0.0, 0.0, 0.0, 1.0]
    s = math.sqrt(0.5)
    # WXYZ 90 deg about x = (s, s, 0, 0) -> XYZW (s, 0, 0, s)
    np.testing.assert_allclose(jvic.raw_quat_to_xyzw((s, s, 0.0, 0.0), "wxyz"), [s, 0.0, 0.0, s])
    assert jvic.raw_quat_to_xyzw((s, s, 0.0, 0.0), "wxyz")[2] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        jvic.raw_quat_to_xyzw((0, 0, 0, 1), "bad")

    # forward rotation (Lab 3.0 quat_apply): 90 deg about z maps x -> y
    q_z90 = (0.0, 0.0, s, s)
    np.testing.assert_allclose(jvic.quat_rotate_xyzw(q_z90, (1.0, 0.0, 0.0)), [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(jvic.quat_rotate_xyzw((1.0, 0.0, 0.0, 0.0), (0.0, 2.0, 3.0)),
                               [0.0, -2.0, -3.0], atol=1e-12)
    # multiplication 90z * 90x = (0.5, 0.5, 0.5, 0.5)
    q_x90 = (s, 0.0, 0.0, s)
    np.testing.assert_allclose(jvic.quat_mul_xyzw(q_z90, q_x90), [0.5, 0.5, 0.5, 0.5], atol=1e-12)

    pos, quat = jvic.sensor_pose_from_base(
        (1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0), jvic.SENSOR_OFFSET_POS,
        jvic.SENSOR_OFFSET_QUAT_XYZW_X180,
    )
    np.testing.assert_allclose(pos, [1.275, 2.0, 3.148], atol=1e-12)
    np.testing.assert_allclose(quat, [1.0, 0.0, 0.0, 0.0], atol=1e-12)
    # base yaw 90 deg rotates the offset pos (0.275,0,0.148) -> (0,0.275,0.148)
    pos2, quat2 = jvic.sensor_pose_from_base(
        (1.0, 2.0, 3.0), q_z90, jvic.SENSOR_OFFSET_POS, jvic.SENSOR_OFFSET_QUAT_XYZW_X180
    )
    np.testing.assert_allclose(pos2, [1.0, 2.275, 3.148], atol=1e-12)
    np.testing.assert_allclose(quat2, [s, s, 0.0, 0.0], atol=1e-12)


def test_ray_order_range_grid():
    ranges = np.full(25 * 60, 1.2, dtype=np.float64)
    ranges[0] = np.nan
    ranges[1] = 0.05
    ranges[2] = 2.5
    ranges[3] = np.inf
    ranges[60 + 5] = 0.7  # row 1 col 5
    grid = jvic.ray_order_range_grid(ranges)
    assert grid.shape == (25, 60)
    for idx in (0, 1, 2, 3):
        assert grid.reshape(-1)[idx] == pytest.approx(2.0)
    assert grid[1, 5] == pytest.approx(0.7)
    assert grid[0, 10] == pytest.approx(1.2)
    with pytest.raises(ValueError):
        jvic.ray_order_range_grid(np.zeros(10))


def test_summarize_velocity_rows():
    assert jvic.summarize_velocity_rows([]) == {"count": 0}
    rows = [
        {"base_lin_vel_b": [0.6, 0.0, 0.0], "base_ang_vel_b": [0.0, 0.0, 0.0], "base_z_m": 0.4},
        {"base_lin_vel_b": [0.4, 0.1, -0.1], "base_ang_vel_b": [0.1, 0.0, -0.2], "base_z_m": 0.3},
    ]
    summary = jvic.summarize_velocity_rows(rows)
    assert summary["count"] == 2
    assert summary["measured_base_lin_vel_b_mean_m_s"][:2] == pytest.approx([0.5, 0.05])
    assert summary["measured_base_lin_vel_b_median_m_s"][0] == pytest.approx(0.5)
    assert summary["base_z_min_m"] == pytest.approx(0.3)
    assert summary["base_z_final_m"] == pytest.approx(0.3)


def test_observation_dump_is_json_safe_and_complete():
    scales = je.obs_scales("jeplo")
    frame = np.arange(45, dtype=np.float32)
    obs = {
        "base_ang_vel": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "projected_gravity": np.array([0.0, 0.0, -1.0], dtype=np.float32),
        "command": {"vx": 0.6, "vy": 0.0, "wz": 0.0},
        "joint_pos": {name: 0.0 for name in je.JOINT_ORDER},
        "joint_vel": {name: 0.0 for name in je.JOINT_ORDER},
    }
    result = {
        "proprio_frame": frame,
        "proprio_hist": np.zeros((1, 450), dtype=np.float32),
        "depth_stack": np.zeros((1, 2, 25, 60), dtype=np.float32),
        "feature": np.full((1, 512), 0.5, dtype=np.float32),
        "hidden": np.full((1, 512), 0.25, dtype=np.float32),
        "actions": np.zeros(12, dtype=np.float32),
        "joint_targets": {name: 1.0 for name in je.JOINT_ORDER},
        "joint_targets_array": np.ones(12, dtype=np.float32),
        "estimator_ran": True,
    }
    depth = np.full((25, 60), 0.5, dtype=np.float32)
    dump = jvic.observation_dump(
        obs, result, depth_image=depth, depth_for_policy=depth,
        scales=scales, depth_normalisation="jeplo",
    )
    text = json.dumps(dump)
    assert len(text) > 100
    assert len(dump["proprio_frame_45"]) == 45
    assert len(dump["proprio_frame_labels"]) == 45
    assert len(dump["proprio_hist_1x450"]) == 450
    assert len(dump["feature_512"]) == 512
    assert len(dump["actions_12"]) == 12
    assert len(dump["joint_targets_by_name"]) == 12
    assert dump["depth_published_normalised_shape"] == [25, 60]
    assert len(dump["depth_published_normalised_sha256"]) == 64
    assert dump["normalisation"]["depth_normalisation"] == "jeplo"
    assert dump["normalisation"]["obs_scales"]["ang_vel"] == pytest.approx(0.25)
    assert dump["estimator_ran"] is True


def test_simulator_imports_are_lazy_at_module_level():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    banned = ("torch", "isaaclab", "isaacsim", "onnxruntime", "gymnasium")
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(banned), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(banned), node.module


def test_flat_task_terrain_and_conditional_measured_label(monkeypatch):
    class _T:
        def __init__(self, row, col):
            self._row, self._col = row, col

        def detach(self):
            return self

        def cpu(self):
            return self

        def reshape(self, *_):
            return self

        def __len__(self):
            return 1

        def __getitem__(self, _):
            return self

        def item(self):
            return self._row

    # terrain config type + runtime row/col (fake tensors)
    cfg = type("Cfg", (), {"scene": type("Scene", (), {"terrain": type("Terrain", (), {"terrain_type": "plane"})()})()})()
    raw = type("Raw", (), {"scene": type("S", (), {"terrain": type("RT", (), {"terrain_levels": _T(0, 0), "terrain_types": _T(0, 0)})()})()})()
    info = jvic.collect_terrain_info(cfg, raw)
    assert info["terrain_type"] == "plane" and info["is_flat_plane"] is True
    assert info["terrain_level_row"] == 0 and info["terrain_type_column"] == 0

    # rough/generator type is not flat plane; row/col are still reported
    cfg_rough = type("Cfg", (), {"scene": type("Scene", (), {"terrain": type("Terrain", (), {"terrain_type": "generator"})()})()})()
    raw_rough = type("Raw", (), {"scene": type("S", (), {"terrain": type("RT", (), {"terrain_levels": _T(3, 3), "terrain_types": _T(2, 2)})()})()})()
    rough = jvic.collect_terrain_info(cfg_rough, raw_rough)
    assert rough["terrain_type"] == "generator" and rough["is_flat_plane"] is False
    assert rough["terrain_level_row"] == 3 and rough["terrain_type_column"] == 2

    assert jvic.run_label_for(0).startswith("NOT RUN")
    assert jvic.run_label_for(1).startswith("MEASURED")
    assert "half-bin" in jvic.build_parser().format_help()
    source = SCRIPT.read_text(encoding="utf-8")
    assert "flat_play_task_id" in source and '"/World/ground"' in source
    assert 'run_label_for(completed)' in source

    monkeypatch.setenv("CERBERUS_QUAT_CONVENTION", "xyzw")
    versions = jvic.runtime_versions_info()
    assert versions["quaternion_convention_detected"] == "xyzw"
    assert set(versions["framework_versions"]) == {"isaaclab", "isaacsim"}


def test_depth_delay_argument_default_and_override():
    assert jvic.build_parser().parse_args(["--out", "o.json"]).depth_delay_frames == 0
    assert jvic.build_parser().parse_args(["--out", "o.json", "--depth-delay-frames", "1"]).depth_delay_frames == 1
