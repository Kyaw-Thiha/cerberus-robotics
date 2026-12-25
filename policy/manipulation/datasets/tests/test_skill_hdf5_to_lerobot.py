"""CPU test: skill HDF5 (real writer) -> LeRobot v3 -> tiny ACT train step -> eval call."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytest.importorskip("h5py")

from policy.manipulation.datasets import hdf5_to_lerobot
from policy.manipulation.datasets.obs_spec import load_observation_spec, selected_camera_resolution
from policy.manipulation.demo_collection import skill_runner
from policy.manipulation.eval import contract, obs_builder


def _write_skill_hdf5(path: Path, skill: str = "floor_pick") -> None:
    import h5py

    res = selected_camera_resolution()
    spec = load_observation_spec(skill=skill)
    n = 4
    joint_pos = np.zeros((n, 20), dtype=np.float32)
    joint_pos[:, spec["runtime_joint_order"].index("joint2")] = 1.4
    payload = {
        "actions": np.zeros((n, 7), dtype=np.float32),
        "actions_full": np.zeros((n, 10), dtype=np.float32),
        "obs": {
            "joint_pos": joint_pos,
            "joint_vel": np.zeros((n, 20), dtype=np.float32),
            "eef_pos": np.zeros((n, 3), dtype=np.float32),
            "eef_quat": np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 1)),
            "gripper_pos": np.full((n, 2), 0.044, dtype=np.float32),
        },
        "camera_obs": {"wrist_cam_rgb": np.zeros((n, res, res, 3), dtype=np.uint8)},
        "initial_state": {"articulation": {"robot": {
            "root_pose": np.array([[0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        }}},
        "states": {"articulation": {"robot": {
            "joint_position": joint_pos,
            "joint_velocity": np.zeros((n, 20), dtype=np.float32),
        }}},
        "predicate_version": f"{skill}_v1",
        "skill": skill,
    }
    with h5py.File(path, "w") as f:
        f.attrs["skill"] = skill
        f.attrs["label"] = skill_runner.LABEL
        f.attrs["study_data"] = False
        skill_runner.write_episode_group(
            f, "demo_0", payload, seed=7, env_id=f"cerberus_{skill}_v1", control_dt_s=0.04
        )


def test_convert_skill_hdf5_loads_in_lerobot_and_trains_tiny_act(tmp_path):
    import torch
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    h5 = tmp_path / "floor_pick.hdf5"
    _write_skill_hdf5(h5)
    root = tmp_path / "lerobot"
    summary = hdf5_to_lerobot.convert_skill_hdf5_to_lerobot(
        h5, root, repo_id="local/skill_timing_test", skill="floor_pick", repeat_to=2,
        video_backend="pyav",
    )
    res = selected_camera_resolution()
    assert summary["label"] == "timing only"
    assert summary["image_resolution"] == [res, res]
    assert summary["episodes"] == 2
    contract_doc = json.loads((root / "meta" / "cerberus_contract.json").read_text())
    assert contract_doc["label"] == "timing only"
    assert contract_doc["data_role"] == "timing only"
    assert contract_doc["command_spec"] == "precise_body_command"
    assert contract_doc["body_state_source"] == ["initial_state_constant"]
    assert contract_doc["image_resolution"] == [res, res]
    # The converted dataset loads through the eval contract at its recorded size.
    loaded = contract.load_dataset_contract(root, skill="floor_pick")
    assert loaded["image_resolution"] == [res, res]
    assert loaded["action_dim"] == 13 and loaded["state_dim"] == 13

    ds = LeRobotDataset(repo_id="local/skill_timing_test", root=str(root))
    assert ds.num_episodes == 2 and ds.num_frames == 8
    item = ds[0]
    assert tuple(item["observation.images.wrist"].shape) == (3, res, res)
    assert tuple(item["observation.state"].shape) == (13,)
    assert tuple(item["action"].shape) == (13,)

    # One training step of a tiny ACT on a batch from the dataset.
    features = {
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, res, res)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(13,)),
    }
    out_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(13,))}
    cfg = ACTConfig(
        input_features=features, output_features=out_features, chunk_size=4, n_action_steps=2,
        dim_model=32, n_heads=2, dim_feedforward=64, n_encoder_layers=1, n_decoder_layers=1,
        use_vae=True, latent_dim=4, vision_backbone="resnet18",
    )
    cfg.validate_features()
    policy = ACTPolicy(cfg)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    batch = {
        "observation.images.wrist": torch.stack([ds[0]["observation.images.wrist"],
                                                 ds[1]["observation.images.wrist"]]).float(),
        "observation.state": torch.stack([ds[0]["observation.state"], ds[1]["observation.state"]]),
        "action": torch.zeros(2, 4, 13),
        "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
    }
    loss, _info = policy(batch)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)

    # One evaluation call through the eval observation builder and the policy.
    raw = {
        "joint_pos": np.zeros((1, 20), dtype=np.float32),
        "gripper": np.ones((1, 1), dtype=np.float32),
        "body_roll": np.zeros((1, 1), dtype=np.float32),
        "body_pitch": np.zeros((1, 1), dtype=np.float32),
        "body_height": np.full((1, 1), 0.30, dtype=np.float32),
        "base_lin_vel": np.zeros((1, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((1, 1), dtype=np.float32),
        "wrist_cam_rgb": np.zeros((1, res, res, 3), dtype=np.uint8),
    }
    spec = load_observation_spec(skill="floor_pick")
    obs = obs_builder.build_eval_observation_batch(raw, spec=spec, obs_variant="vision")
    assert obs["observation.state"].shape == (1, 13)
    assert obs["observation.images.wrist"].shape == (1, 3, res, res)
    policy.eval()
    with torch.no_grad():
        chunk = policy.predict_action_chunk({
            "observation.images.wrist": torch.as_tensor(obs["observation.images.wrist"]),
            "observation.state": torch.as_tensor(obs["observation.state"]),
        })
    assert tuple(chunk.shape) == (1, 4, 13)
    assert torch.isfinite(chunk).all()


def test_old_224_dataset_loads_at_recorded_size_and_runtime_mismatch_raises(tmp_path):
    """An old 224 px dataset stays loadable; an env at 384 px raises a contract mismatch."""
    h5 = tmp_path / "old.hdf5"
    _write_skill_hdf5(h5)
    root = tmp_path / "old_lerobot"
    hdf5_to_lerobot.convert_skill_hdf5_to_lerobot(
        h5, root, repo_id="local/old_test", skill="floor_pick", repeat_to=1,
        target_resolution=224, video_backend="pyav",
    )
    loaded = contract.load_dataset_contract(root, skill="floor_pick")
    assert loaded["image_resolution"] == [224, 224]
    runtime_384 = {
        "env_id": loaded["env_id"], "scene": loaded["scene"], "camera_mode": "arm",
        "camera_sensors": {"wrist": "wrist_cam"}, "image_resolution": [384, 384],
        "control_rate_hz": 25.0, "control_dt_s": 0.04,
    }
    with pytest.raises(contract.EvalContractError, match="image_resolution"):
        contract.assert_runtime_contract(loaded, runtime_384)
    runtime_224 = dict(runtime_384, image_resolution=[224, 224])
    contract.assert_runtime_contract(loaded, runtime_224)


def test_control_rate_mismatch_fails_converter_and_contract(tmp_path):
    """Rate is taken from the file and must equal the skill spec (25 Hz, dt 0.04)."""
    import h5py

    h5 = tmp_path / "wrong_rate.hdf5"
    _write_skill_hdf5(h5)
    with h5py.File(h5, "a") as f:
        for key in ("control_dt_s", "control_rate_hz"):
            if key in f["data/demo_0"].attrs:
                del f["data/demo_0"].attrs[key]
        f["data/demo_0"].attrs["control_dt_s"] = 0.05
        f["data/demo_0"].attrs["control_rate_hz"] = 20.0
    with pytest.raises(ValueError, match="recorded control rate"):
        hdf5_to_lerobot.convert_skill_hdf5_to_lerobot(
            h5, tmp_path / "bad", repo_id="local/bad_rate", skill="floor_pick", repeat_to=1,
            video_backend="pyav",
        )
    # A dataset contract whose rate differs from the skill spec fails the contract check.
    good = tmp_path / "good"
    h5_good = tmp_path / "good.hdf5"
    _write_skill_hdf5(h5_good)
    with h5py.File(h5_good, "a") as f:
        for key in ("control_dt_s", "control_rate_hz"):
            if key in f["data/demo_0"].attrs:
                del f["data/demo_0"].attrs[key]
        f["data/demo_0"].attrs["control_dt_s"] = 0.04
        f["data/demo_0"].attrs["control_rate_hz"] = 25.0
    hdf5_to_lerobot.convert_skill_hdf5_to_lerobot(
        h5_good, good, repo_id="local/good_rate", skill="floor_pick", repeat_to=1,
        video_backend="pyav",
    )
    contract_path = good / "meta" / "cerberus_contract.json"
    data = json.loads(contract_path.read_text())
    assert data["control_rate_hz"] == 25.0 and data["control_dt_s"] == 0.04
    assert data["scene"] == "flat_open_floor"
    data["control_rate_hz"] = 20.0
    data["control_dt_s"] = 0.05
    contract_path.write_text(json.dumps(data))
    with pytest.raises(contract.EvalContractError, match="control rate"):
        contract.load_dataset_contract(good, skill="floor_pick")
