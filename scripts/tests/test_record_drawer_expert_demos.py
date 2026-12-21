"""CPU tests for scripts/record_drawer_expert_demos.py (config, dry-run plan, HDF5 writer layout)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import record_drawer_expert_demos as rd

from policy.manipulation.demo_collection.sources.tests.fake_h5_backend import (
    make_open_h5,
)


def _payload(T=4, res=224, n_robot=20, n_cab=4):
    obs = {
        "joint_pos": np.zeros((T, n_robot), dtype=np.float32),
        "joint_vel": np.zeros((T, n_robot), dtype=np.float32),
        "gripper_pos": np.zeros((T, 2), dtype=np.float32),
        "eef_pos": np.zeros((T, 3), dtype=np.float32),
        "eef_quat": np.tile(np.asarray([0, 0, 0, 1], np.float32), (T, 1)),
        "arm_joint_pos": np.zeros((T, 6), dtype=np.float32),
        "cabinet_joint_pos": np.zeros((T, 1), dtype=np.float32),
        "rel_ee_drawer_distance": np.zeros((T, 1), dtype=np.float32),
    }
    cams = {
        "wrist_cam_rgb": np.zeros((T, res, res, 3), dtype=np.uint8),
        "wrist_cam_depth": np.ones((T, res, res, 1), dtype=np.float32),
        "global_cam_rgb": np.zeros((T, res, res, 3), dtype=np.uint8),
    }
    initial_state = {
        "articulation": {
            "robot": {
                "root_pose": np.zeros((1, 7), dtype=np.float32),
                "root_velocity": np.zeros((1, 6), dtype=np.float32),
                "joint_position": np.zeros((1, n_robot), dtype=np.float32),
                "joint_velocity": np.zeros((1, n_robot), dtype=np.float32),
            },
            "cabinet": {
                "root_pose": np.zeros((1, 7), dtype=np.float32),
                "root_velocity": np.zeros((1, 6), dtype=np.float32),
                "joint_position": np.zeros((1, n_cab), dtype=np.float32),
                "joint_velocity": np.zeros((1, n_cab), dtype=np.float32),
            },
        }
    }
    states = {
        "articulation": {
            "robot": {
                "root_pose": np.zeros((T, 7), dtype=np.float32),
                "root_velocity": np.zeros((T, 6), dtype=np.float32),
                "joint_position": np.zeros((T, n_robot), dtype=np.float32),
                "joint_velocity": np.zeros((T, n_robot), dtype=np.float32),
            },
            "cabinet": {
                "root_pose": np.zeros((T, 7), dtype=np.float32),
                "root_velocity": np.zeros((T, 6), dtype=np.float32),
                "joint_position": np.zeros((T, n_cab), dtype=np.float32),
                "joint_velocity": np.zeros((T, n_cab), dtype=np.float32),
            },
        }
    }
    return {
        "actions": np.zeros((T, 10), dtype=np.float32),
        "obs": obs,
        "camera_obs": cams,
        "initial_state": initial_state,
        "states": states,
    }


def test_load_config_committed_and_validation(tmp_path):
    cfg = rd.load_config()
    assert cfg.expert.pull_target_fraction == pytest.approx(0.50)
    assert cfg.recording["check_episodes"] == 10
    assert cfg.recording["check_min_strict"] == 8
    assert cfg.recording["record_min_strict"] == 100
    assert cfg.recording["recorder_keys"] == ["wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb"]

    doc = rd._load_yaml(rd.DEFAULT_CONFIG)
    doc["status"] = "MEASURED"
    bad = tmp_path / "bad.yaml"
    bad.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="UNTESTED_IN_SIMULATOR"):
        rd.load_config(bad)
    doc = rd._load_yaml(rd.DEFAULT_CONFIG)
    doc["recording"]["check_min_strict"] = 11
    bad.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="check_min_strict"):
        rd.load_config(bad)
    doc = rd._load_yaml(rd.DEFAULT_CONFIG)
    doc["recording"]["recorder_keys"] = ["wrist_cam_rgb", "nope"]
    bad.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="unknown keys"):
        rd.load_config(bad)


def test_dry_run_plan_check_and_record(capsys, tmp_path):
    cfg = rd.load_config()
    parser = rd.build_parser()
    plan_check = rd.build_plan(parser.parse_args(["--mode", "check"]), cfg)
    assert plan_check["target_strict_episodes"] == 10
    assert plan_check["min_strict_required"] == 8
    assert plan_check["status"] == "UNTESTED_IN_SIMULATOR"
    assert set(plan_check["recorder_keys"]) == {"wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb"}

    plan_record = rd.build_plan(
        parser.parse_args(["--mode", "record", "--out-dir", str(tmp_path / "out")]),
        cfg,
    )
    assert plan_record["target_strict_episodes"] == 100
    assert plan_record["min_strict_required"] == 100
    assert plan_record["max_attempts"] == 300
    assert plan_record["dataset_path"].endswith("drawer_scripted.hdf5")

    rc = rd.main(["--dry-run", "--mode", "record", "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["mode"] == "record" and printed["target_strict_episodes"] == 100


def test_write_episode_group_hdf5_layout_and_attrs():
    payload = _payload(T=4)
    open_h5 = make_open_h5()
    path = Path("/tmp/fake_drawer.hdf5")
    with open_h5(path, "a") as f:
        info = rd.write_episode_group(
            f,
            "demo_0",
            payload,
            data_source="scripted",
            predicate_version="articulated_open_strict_v1",
            task="open the top drawer",
            image_shape=(224, 224, 3),
            camera_keys=["wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb"],
        )
    assert info["episode_key"] == "demo_0" and info["num_samples"] == 4
    fobj = open_h5.store[str(path)]
    ep = fobj["data"]["demo_0"]
    assert ep.attrs["data_source"] == "scripted"
    assert ep.attrs["success"] is True and ep.attrs["strict_success"] is True
    assert ep.attrs["predicate_version"] == "articulated_open_strict_v1"
    assert ep["actions"].shape == (4, 10)
    assert sorted(ep["obs"].keys()) == sorted(payload["obs"])
    assert ep["camera_obs"]["wrist_cam_rgb"].shape == (4, 224, 224, 3)
    assert ep["camera_obs"]["wrist_cam_depth"].dtype == np.float32
    assert ep["states"]["articulation"]["robot"]["joint_position"].shape == (4, 20)
    assert ep["states"]["articulation"]["cabinet"]["joint_position"].shape == (4, 4)
    assert ep["initial_state"]["articulation"]["robot"]["root_pose"].shape == (1, 7)
    assert rd.next_demo_index(fobj) == 1


def test_write_episode_group_refuses_bad_data():
    payload = _payload(T=4)
    open_h5 = make_open_h5()
    fobj = open_h5(Path("/tmp/x.hdf5"), "a")
    with pytest.raises(ValueError, match="data_source"):
        rd.write_episode_group(
            fobj, "demo_0", payload, data_source="human", predicate_version="p",
            task="t", image_shape=(224, 224, 3), camera_keys=["wrist_cam_rgb"],
        )
    bad = _payload(T=4)
    bad["actions"] = np.zeros((4, 7), dtype=np.float32)
    with pytest.raises(ValueError, match="actions must be"):
        rd.write_episode_group(
            fobj, "demo_0", bad, data_source="scripted", predicate_version="p",
            task="t", image_shape=(224, 224, 3), camera_keys=["wrist_cam_rgb"],
        )
    missing = _payload(T=4)
    del missing["obs"]["eef_pos"]
    with pytest.raises(ValueError, match="missing required key"):
        rd.write_episode_group(
            fobj, "demo_0", missing, data_source="scripted", predicate_version="p",
            task="t", image_shape=(224, 224, 3), camera_keys=["wrist_cam_rgb"],
        )
    badcam = _payload(T=4)
    badcam["camera_obs"]["wrist_cam_rgb"] = np.zeros((4, 128, 128, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="resolution"):
        rd.write_episode_group(
            fobj, "demo_0", badcam, data_source="scripted", predicate_version="p",
            task="t", image_shape=(224, 224, 3), camera_keys=["wrist_cam_rgb"],
        )


def test_assemble_payload_shapes_match_actions():
    T = 3
    states = []
    obs_rows = []
    for i in range(T):
        state = {
            "root_pos": np.zeros(3) + i,
            "root_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "root_lin": np.zeros(3),
            "root_ang": np.zeros(3),
            "robot_jp": np.zeros(20),
            "robot_jv": np.zeros(20),
            "cab_root_pos": np.zeros(3),
            "cab_root_quat": np.array([0.0, 0.0, 1.0, 0.0]),
            "cab_lin": np.zeros(3),
            "cab_ang": np.zeros(3),
            "cab_jp": np.zeros(4) + i * 0.01,
            "cab_jv": np.zeros(4),
            "arm_q": np.zeros(6),
            "grip_q": np.zeros(2),
            "ee_pos": np.zeros(3),
            "ee_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "handle_pos": np.array([0.5, 0.0, 0.4]),
            "handle_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "joint_fraction": 0.0,
            "drawer_joint_pos": float(i) * 0.01,
        }
        states.append(state)
        obs_rows.append(rd._obs_row(state))
    cameras = {
        "wrist_cam_rgb": [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(T)],
        "wrist_cam_depth": [np.zeros((224, 224, 1), dtype=np.float32) for _ in range(T)],
        "global_cam_rgb": [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(T)],
    }
    payload = rd._assemble_payload(
        actions=[np.zeros(10, dtype=np.float32) for _ in range(T)],
        obs_rows=obs_rows,
        camera_frames=cameras,
        state_rows=states,
        initial_state=states[0],
    )
    assert payload["actions"].shape == (T, 10)
    assert payload["obs"]["joint_pos"].shape == (T, 20)
    assert payload["states"]["articulation"]["robot"]["root_pose"].shape == (T, 7)
    assert payload["states"]["articulation"]["cabinet"]["joint_position"].shape == (T, 4)
    assert payload["initial_state"]["articulation"]["robot"]["joint_position"].shape == (1, 20)
    assert payload["camera_obs"]["wrist_cam_depth"].shape == (T, 224, 224, 1)


def test_manifest_records_drawer_action_and_obs_dims(tmp_path):
    from policy.manipulation.datasets.schema import load_manifest

    cfg = rd.load_config()
    path = rd.write_manifest(tmp_path, cfg, 10)
    m = load_manifest(path)
    assert m.data_source == "scripted" and m.skill == "articulated_open" and m.task == "drawer"
    assert m.n_episodes == 10 and m.action_dim == 10 and m.obs_dim == 57
    assert m.camera_keys == ("wrist_cam_rgb", "wrist_cam_depth", "global_cam_rgb")
    assert m.image_shape == (224, 224, 3) and m.fps == 20.0
    with pytest.raises(ValueError, match="n_episodes"):
        rd.write_manifest(tmp_path, cfg, 0)
