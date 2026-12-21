"""CPU tests for the camera teacher rollout recorder: plan/args, predicate, HDF5 writer, manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)
from scripts.box_g import record_teacher_rollouts as rec


def _state(i: int = 0) -> dict:
    robot_jp = np.arange(20, dtype=np.float32) * 0.01 + i
    return {
        "root_pos": np.array([0.0, 0.0, 0.335], dtype=np.float64),
        "root_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "root_lin": np.zeros(3),
        "root_ang": np.zeros(3),
        "robot_jp": robot_jp,
        "robot_jv": np.zeros(20),
        "cab_root_pos": np.array([0.8, 0.0, 0.4], dtype=np.float64),
        "cab_root_quat": np.array([0.0, 0.0, 1.0, 0.0]),
        "cab_lin": np.zeros(3),
        "cab_ang": np.zeros(3),
        "cab_jp": np.array([0.0, 0.0, 0.0, 0.01 * i], dtype=np.float32),
        "cab_jv": np.zeros(4),
        "arm_q": robot_jp[[8, 13, 14, 15, 16, 17]],
        "grip_q": robot_jp[[18, 19]],
        "ee_pos": np.array([0.3, 0.0, 0.5]),
        "ee_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "handle_pos": np.array([0.4435, 0.0, 0.7272]),
        "handle_quat": np.array([0.5, 0.5, 0.5, 0.5]),
        "drawer_joint_pos": float(0.01 * i),
    }


def _payload(T: int = 4) -> dict:
    actions_full = np.arange(T * 10, dtype=np.float32).reshape(T, 10)
    obs_rows = [rec.obs_row(_state(i)) for i in range(T)]
    states = [_state(i) for i in range(T)]
    frames = {
        "wrist_cam_rgb": [np.full((224, 224, 3), i, dtype=np.uint8) for i in range(T)],
        "global_cam_rgb": [np.full((224, 224, 3), i + 50, dtype=np.uint8) for i in range(T)],
    }
    return rec.build_episode_payload(
        actions_full=actions_full,
        obs_rows=obs_rows,
        camera_frames=frames,
        state_rows=states,
        initial_state=states[0],
    )


def test_parser_accepts_headless_and_enable_cameras_and_dry_run_plan(capsys, tmp_path):
    parser = rec.build_parser(add_launcher=False)
    args = parser.parse_args([
        "--checkpoint", "model_98.pt",
        "--out", str(tmp_path / "drawer_500.hdf5"),
        "--headless", "--enable_cameras", "--num-rollouts", "7", "--seed", "3",
    ])
    assert args.headless is True and args.enable_cameras is True
    assert args.num_envs == 0  # auto camera-memory candidates
    plan = rec.build_plan(args)
    assert plan["num_rollouts"] == 7 and plan["max_attempts"] == 14
    assert plan["num_envs_candidates"] == [16, 8, 4]
    assert plan["camera_keys"] == ["wrist_cam_rgb", "global_cam_rgb"]
    assert plan["camera_sensors"] == {
        "wrist_cam_rgb": "wrist_cam", "global_cam_rgb": "global_cam"
    }
    assert plan["predicate_version"] == "articulated_open_strict_v1"
    assert plan["manifest_path"].endswith("manifest.yaml")
    assert plan["teacher_config_overrides"] == {
        "recipe.cameras": True,
        "recipe.switches.start_open_curriculum": False,
    }
    assert rec._num_env_candidates(0) == [16, 8, 4]
    assert rec._num_env_candidates(8) == [8]

    # --dry-run works without Isaac Lab and ignores the absent checkpoint file.
    rc = rec.main([
        "--dry-run", "--headless", "--enable_cameras", "--checkpoint", "missing.pt",
        "--out", str(tmp_path / "out.hdf5"), "--num-rollouts", "5",
    ])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "DRY_RUN" and printed["num_rollouts"] == 5
    assert printed["label"] == "UNTESTED IN SIMULATOR"
    assert not (tmp_path / "out.hdf5").exists()


def test_prepare_effective_teacher_config_forces_cameras_and_closed_start(tmp_path):
    src = tmp_path / "teacher.yaml"
    src.write_text(
        yaml.safe_dump(
            {
                "recipe": {
                    "name": "lab",
                    "cameras": False,
                    "switches": {"start_open_curriculum": True, "success_termination": True},
                },
                "tasks": {"drawer": {"skill": "articulated_open"}},
            }
        ),
        encoding="utf-8",
    )
    out, cfg = rec.prepare_effective_teacher_config(src, tmp_path / "eff.yaml")
    assert out.is_file()
    loaded = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert loaded == cfg
    assert loaded["recipe"]["cameras"] is True
    assert loaded["recipe"]["switches"]["start_open_curriculum"] is False
    assert loaded["recipe"]["switches"]["success_termination"] is True
    assert loaded["tasks"]["drawer"]["skill"] == "articulated_open"
    with pytest.raises(FileNotFoundError):
        rec.prepare_effective_teacher_config(tmp_path / "missing.yaml", tmp_path / "x.yaml")


def test_predicate_filter_requires_1s_held_and_stores_max_fraction():
    dt, lower, upper = 0.05, 0.0, 0.4
    open_q = 0.24  # 60% of range
    success_traj = [0.0] * 3 + [open_q] * 21  # 21 samples = (21-1)*0.05 = 1.0 s
    ok = rec.evaluate_episode_predicate(
        success_traj, joint_lower=lower, joint_upper=upper, control_dt=dt
    )
    assert ok["success"] is True and ok["reason"] == "ok"
    assert ok["max_fraction"] == pytest.approx(0.6)
    assert ok["held_s"] == pytest.approx(1.0)
    assert ok["reached_75"] is False

    deep = [0.0] * 3 + [0.32] * 21  # 80% of range
    deep_ok = rec.evaluate_episode_predicate(
        deep, joint_lower=lower, joint_upper=upper, control_dt=dt
    )
    assert deep_ok["success"] is True and deep_ok["reached_75"] is True
    assert deep_ok["max_fraction"] == pytest.approx(0.8)

    short = [0.0] * 3 + [open_q] * 20  # 0.95 s held
    short_res = rec.evaluate_episode_predicate(
        short, joint_lower=lower, joint_upper=upper, control_dt=dt
    )
    assert short_res["success"] is False and "held" in short_res["reason"]

    already_open = [open_q] * 21
    started = rec.evaluate_episode_predicate(
        already_open, joint_lower=lower, joint_upper=upper, control_dt=dt
    )
    assert started["success"] is False and "started in the target state" in started["reason"]

    low = [0.0, 0.1, 0.12, 0.12, 0.12]
    low_res = rec.evaluate_episode_predicate(
        low, joint_lower=lower, joint_upper=upper, control_dt=dt
    )
    assert low_res["success"] is False and low_res["max_fraction"] == pytest.approx(0.3)


def test_hdf5_writer_layout_fake_backend():
    payload = _payload(T=4)
    assert payload["actions"].shape == (4, 7)
    assert payload["actions_full"].shape == (4, 10)
    np.testing.assert_allclose(payload["actions"], payload["actions_full"][:, :7])
    assert set(payload["obs"]) == set(rec.OBS_KEYS)
    assert payload["camera_obs"]["wrist_cam_rgb"].dtype == np.uint8
    assert payload["camera_obs"]["global_cam_rgb"].shape == (4, 224, 224, 3)
    assert payload["states"]["articulation"]["robot"]["joint_position"].shape == (4, 20)
    assert payload["states"]["articulation"]["cabinet"]["joint_position"].shape == (4, 4)
    assert payload["initial_state"]["articulation"]["robot"]["root_pose"].shape == (1, 7)
    assert payload["drawer_joint_pos"].shape == (4, 1)

    open_h5 = make_open_h5()
    path = Path("/tmp/fake_drawer_rl_teacher.hdf5")
    with open_h5(path, "w") as f:
        info = rec.write_episode_group(
            f, "demo_0", payload, attrs={
                "max_fraction": 0.62, "teacher_checkpoint": "/ckpt/model_98.pt",
                "control_rate_hz": 20.0, "env_id": rec.TASK_ID_DRAWER, "env_index": 3,
            }
        )
    assert info["episode_key"] == "demo_0" and info["num_samples"] == 4
    ep = open_h5.store[str(path)]["data"]["demo_0"]
    assert ep.attrs["data_source"] == "rl_teacher"
    assert ep.attrs["predicate_version"] == "articulated_open_strict_v1"
    assert ep.attrs["success"] is True and ep.attrs["strict_success"] is True
    assert ep.attrs["max_fraction"] == pytest.approx(0.62)
    assert ep.attrs["teacher_checkpoint"] == "/ckpt/model_98.pt"
    assert ep.attrs["control_rate_hz"] == 20.0
    assert ep.attrs["env_id"] == rec.TASK_ID_DRAWER
    assert ep.attrs["task"] == "drawer"
    assert ep.attrs["camera_keys"] == ["wrist_cam_rgb", "global_cam_rgb"]
    assert ep["actions"].data.dtype == np.float32
    assert ep["actions"].shape == (4, 7)
    assert ep["actions_full"].shape == (4, 10)
    assert np.array_equal(ep["actions"].data, ep["actions_full"].data[:, :7])
    assert sorted(ep["obs"].keys()) == sorted(rec.OBS_KEYS)
    assert ep["obs"]["joint_pos"].shape == (4, 20)
    assert ep["obs"]["joint_vel"].shape == (4, 20)
    assert ep["obs"]["eef_pos"].shape == (4, 3)
    assert ep["obs"]["eef_quat"].shape == (4, 4)
    assert ep["obs"]["gripper_pos"].shape == (4, 2)
    assert ep["camera_obs"]["wrist_cam_rgb"].shape == (4, 224, 224, 3)
    assert ep["camera_obs"]["global_cam_rgb"].shape == (4, 224, 224, 3)
    assert ep["camera_obs"]["wrist_cam_rgb"].dtype == np.uint8
    assert ep["camera_obs"]["global_cam_rgb"].dtype == np.uint8
    assert ep["initial_state"]["articulation"]["robot"]["root_pose"].shape == (1, 7)
    assert ep["initial_state"]["articulation"]["cabinet"]["joint_position"].shape == (1, 4)
    assert ep["states"]["articulation"]["robot"]["joint_position"].shape == (4, 20)
    assert ep["states"]["articulation"]["cabinet"]["root_velocity"].shape == (4, 6)
    assert ep["states"]["drawer_joint_pos"].shape == (4, 1)
    assert ep["states"]["drawer_joint_pos"].dtype == np.float32
    np.testing.assert_allclose(
        ep["states"]["drawer_joint_pos"].data[:, 0],
        [row["drawer_joint_pos"] for row in [_state(i) for i in range(4)]],
    )


def test_writer_validates_shapes_and_rejects_wrong_dtype():
    payload = _payload(T=3)
    open_h5 = make_open_h5()
    f = open_h5(Path("/tmp/fake_bad.hdf5"), "w")
    for mutate, match in (
        (lambda p: p.__setitem__("actions", np.zeros((3, 6), np.float32)), "actions must be"),
        (lambda p: p["camera_obs"].__setitem__("wrist_cam_rgb", np.zeros((3, 224, 224, 3), np.float32)), "uint8"),
        (lambda p: p["camera_obs"].__setitem__("global_cam_rgb", np.zeros((3, 128, 128, 3), np.uint8)), "224"),
        (lambda p: p["obs"].pop("eef_quat"), "missing required key"),
    ):
        bad = {**payload, "obs": dict(payload["obs"]), "camera_obs": dict(payload["camera_obs"])}
        mutate(bad)
        with pytest.raises(ValueError, match=match):
            rec.write_episode_group(f, "demo_bad", bad)
    with pytest.raises(ValueError, match="data_source"):
        rec.write_episode_group(f, "demo_bad", payload, data_source="scripted")


def test_manifest_written_next_to_hdf5(tmp_path):
    path = rec.write_manifest(
        tmp_path / "manifest.yaml",
        n_episodes=5,
        attempts=9,
        successes_observed=6,
        num_envs=8,
        num_envs_history=[16, 8],
        seed=42,
        checkpoint="/workspace/model_98.pt",
        hdf5_path=tmp_path / "drawer_500.hdf5",
    )
    assert path == tmp_path / "manifest.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["data_source"] == "rl_teacher"
    assert raw["skill"] == "articulated_open" and raw["task"] == "drawer"
    assert raw["n_episodes"] == 5
    assert raw["camera_keys"] == ["wrist_cam_rgb", "global_cam_rgb"]
    assert raw["image_shape"] == [224, 224, 3]
    assert raw["action_dim"] == 7 and raw["actions_full_dim"] == 10
    assert raw["fps"] == 20.0 and raw["success_only"] is True
    assert raw["predicate_version"] == "articulated_open_strict_v1"
    assert raw["attempts"] == 9 and raw["successes_observed"] == 6
    assert raw["success_fraction_attempts"] == pytest.approx(6 / 9)
    assert raw["num_envs_history"] == [16, 8]
    assert raw["hdf5_file"] == "drawer_500.hdf5"
    from policy.manipulation.datasets.schema import load_manifest
    manifest = load_manifest(path)
    assert manifest.n_episodes == 5 and manifest.action_dim == 7
