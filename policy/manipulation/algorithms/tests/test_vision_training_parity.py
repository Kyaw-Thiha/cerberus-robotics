"""CPU contract/parity tests for the vision training configs and LeRobot 0.7.1 train/eval pipeline.

The heavy train/load parity test needs torch + lerobot (0.7.1) and is skipped in the default laptop CPU env.
It trains 2 steps on a tiny synthetic dataset, saves, loads in the eval wrapper and compares train-side and
eval-side preprocessing within 1e-6.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from policy.manipulation.algorithms import training_configs as tc
from policy.manipulation.datasets import obs_spec, vision_dataset
from policy.manipulation.datasets.obs_spec import (
    quat_conjugate,
    quat_mul,
    quat_rotate,
)
from policy.manipulation.datasets.tests.synthetic_hdf5 import (
    write_synthetic_drawer_hdf5,
    write_synthetic_hdf5,
)
from policy.manipulation.eval import obs_builder, policy_loader

ROOT = Path(__file__).resolve().parents[4]
EXPECTED_WEIGHTS = "ResNet18_Weights.IMAGENET1K_V1"


def test_training_configs_only_allowlisted_changes():
    defaults = tc.load_defaults()
    for path in tc.CONFIG_PATHS:
        cfg = tc.load_training_config(path, defaults=defaults)
        resolved = tc.resolved_config(cfg, defaults)
        assert resolved["train"]["steps"] == 100000
        assert resolved["train"]["batch_size"] == 8  # untouched default
        assert resolved["train"]["log_freq"] == 200
        assert resolved["dataset"]["use_imagenet_stats"] is True
        if cfg["algo"] == "act":
            assert resolved["policy"]["chunk_size"] == 40
            assert resolved["policy"]["n_action_steps"] == 40
            assert resolved["policy"]["dim_model"] == 512
            assert resolved["policy"]["vision_backbone"] == "resnet18"
            assert resolved["policy"]["pretrained_backbone_weights"] == EXPECTED_WEIGHTS
        else:
            assert resolved["policy"]["n_action_steps"] == 40
            assert resolved["policy"]["horizon"] == 64  # untouched default
            assert resolved["policy"]["n_obs_steps"] == 2
            assert resolved["policy"]["down_dims"] == [512, 1024, 2048]
            assert resolved["policy"]["pretrained_backbone_weights"] == EXPECTED_WEIGHTS
        assert cfg["dataset"]["episodes"] == list(range(100))


def test_training_config_validator_rejects_non_allowlisted_changes(tmp_path):
    defaults = tc.load_defaults()
    cfg = tc.load_training_config(tc.CONFIG_PATHS[0], defaults=defaults)
    bad = json.loads(json.dumps(cfg))
    bad["policy"]["dim_model"] = 256
    with pytest.raises(tc.TrainingConfigError, match="outside allowlist"):
        tc.validate_training_config(bad, defaults)
    bad = json.loads(json.dumps(cfg))
    bad["steps"] = 20000
    with pytest.raises(tc.TrainingConfigError, match="steps"):
        tc.validate_training_config(bad, defaults)
    bad = json.loads(json.dumps(cfg))
    bad["policy"]["n_action_steps"] = 100
    bad["policy"]["chunk_size"] = 40
    with pytest.raises(tc.TrainingConfigError, match="chunk_size"):
        tc.validate_training_config(bad, defaults)
    bad = json.loads(json.dumps(cfg))
    bad["policy"].pop("n_action_steps")
    with pytest.raises(tc.TrainingConfigError, match="n_action_steps"):
        tc.validate_training_config(bad, defaults)
    bad = json.loads(json.dumps(cfg))
    bad["dataset"]["episodes"] = list(range(99))
    with pytest.raises(tc.TrainingConfigError):
        tc.validate_training_config(bad, defaults)
    bad = json.loads(json.dumps(cfg))
    bad["policy"]["input_features"]["observation.images.wrist"]["shape"] = [224, 224, 3]
    with pytest.raises(tc.TrainingConfigError, match="input_features"):
        tc.validate_training_config(bad, defaults)


def test_policy_config_kwargs_features_match_obs_spec():
    spec = obs_spec.load_observation_spec()
    for path in tc.CONFIG_PATHS:
        cfg = tc.load_training_config(path)
        kwargs = tc.policy_config_kwargs(cfg)
        variant = obs_spec.resolve_variant(spec, cfg["obs_variant"])
        expected_inputs, expected_outputs = tc.expected_features(cfg["obs_variant"], spec)
        assert kwargs["input_features"] == expected_inputs
        assert kwargs["output_features"] == expected_outputs
        if cfg["obs_variant"] == "vision":
            assert set(kwargs["input_features"]) == {
                "observation.images.wrist", "observation.state"
            }
            res = obs_spec.selected_camera_resolution()
            assert kwargs["input_features"]["observation.images.wrist"]["shape"] == [3, res, res]
        else:
            assert set(kwargs["input_features"]) == {
                "observation.state", "observation.environment_state"
            }
        assert kwargs["output_features"]["action"]["shape"] == [7]


def _need_lerobot():
    for mod in ("torch", "lerobot", "h5py", "pyarrow"):
        if importlib.util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed in this env")
    if importlib.util.find_spec("torchvision") is None:
        pytest.skip("torchvision not installed")


def _raw_from_dataset_item(item: dict, obs_variant: str, spec: dict) -> dict:
    """Invert dataset tensors back to a raw env observation for the eval-side observation builder."""
    state = np.asarray(item["observation.state"])
    joint_pos = np.zeros((1, 20), dtype=np.float32)
    joint_pos[0, obs_spec.arm_joint_indices(spec)] = state[:6]
    raw: dict = {
        "joint_pos": joint_pos,
        "gripper_pos": state[6:8][None].astype(np.float32),
        "eef_pos": state[8:11][None].astype(np.float32),
        "eef_quat": state[11:15][None].astype(np.float32),
    }
    if obs_variant == "vision":
        images = {}
        for key, cam_key in (("observation.images.wrist", "wrist_cam_rgb"),):
            chw = np.asarray(item[key])
            hwc = np.transpose(chw, (1, 2, 0))
            images[cam_key] = np.clip(np.rint(hwc * 255.0), 0, 255).astype(np.uint8)[None]
        raw["images"] = images
    else:
        env_state = np.asarray(item["observation.environment_state"])
        frame = spec["base_frame"]
        inv_quat = quat_conjugate(np.asarray(frame["robot_base_quat"]))
        cp = quat_rotate(np.asarray(frame["robot_base_quat"]), env_state[0:3]) + np.asarray(frame["robot_base_pos"])
        cq = quat_mul(np.asarray(frame["robot_base_quat"]), env_state[3:7])
        pp = quat_rotate(np.asarray(frame["robot_base_quat"]), env_state[7:10]) + np.asarray(frame["robot_base_pos"])
        pq = quat_mul(np.asarray(frame["robot_base_quat"]), env_state[10:14])
        raw["cube_pose"] = np.concatenate([cp, cq])[None].astype(np.float32)
        raw["plate_pose"] = np.concatenate([pp, pq])[None].astype(np.float32)
        del inv_quat
    return raw


def _compare_preprocessed(a: dict, b: dict, tol: float = 1e-6) -> None:
    import torch

    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            continue
        if torch.is_tensor(va) and torch.is_tensor(vb):
            assert va.shape == vb.shape, key
            assert float((va.float() - vb.float()).abs().max()) <= tol, key


def _make_dataset(tmp_path: Path, obs_variant: str) -> tuple[Path, dict]:
    hdf5 = write_synthetic_hdf5(tmp_path / f"demos_{obs_variant}.hdf5", counts=(12,))
    root = tmp_path / f"ds_{obs_variant}"
    eps = vision_dataset.iter_hdf5_episodes(hdf5, obs_variant=obs_variant)
    vision_dataset.write_vision_dataset(
        eps, root, repo_id=f"pick_place_{obs_variant}", obs_variant=obs_variant, fps=20.0,
        video_codec="mpeg4", source_hdf5=str(hdf5),
    )
    return root, {"hdf5": str(hdf5)}


def _train_two_steps(cfg_path: Path, dataset_root: Path, out_dir: Path, log_path: Path, torch_home: Path):
    cfg = tc.load_training_config(cfg_path)
    algo = cfg["algo"]
    policy_type = tc.POLICY_TYPE[algo]
    env = os.environ.copy()
    env["TORCH_HOME"] = str(torch_home)
    cmd = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        f"--dataset.root={dataset_root}",
        "--dataset.repo_id=local/go2_arx5",
        "--dataset.episodes=[0]",  # tiny synthetic dataset has one episode; config list is 0..99
        f"--output_dir={out_dir}",
        f"--policy.type={policy_type}",
        f"--policy.n_action_steps={cfg['policy']['n_action_steps']}",
        "--policy.device=cpu",
        "--policy.push_to_hub=false",
        "--steps=2", "--batch_size=2", "--num_workers=0", "--save_freq=2", "--log_freq=1",
        "--trackio.enable=false", "--env_eval_freq=0",
    ]
    if algo == "act":
        cmd.append(f"--policy.chunk_size={cfg['policy']['chunk_size']}")
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT, timeout=600, check=False)
    assert proc.returncode == 0, log_path.read_text()[-2000:]
    return out_dir / "checkpoints" / "000002" / "pretrained_model"


@pytest.fixture(scope="module")
def _torch_home(tmp_path_factory):
    return tmp_path_factory.mktemp("torch_home")


def test_train_2_steps_save_load_select_action_and_preprocessing_parity(tmp_path, _torch_home):
    _need_lerobot()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.processor import load_pretrained_policy_processors

    spec = obs_spec.load_observation_spec()
    # ACT vision (J1 config)
    vis_root, _ = _make_dataset(tmp_path, "vision")
    ckpt = _train_two_steps(tc.CONFIG_PATHS[0], vis_root, tmp_path / "train_act_vision",
                            tmp_path / "train_act_vision.log", _torch_home)
    log_check = policy_loader.check_pretrained_backbone_log(tmp_path / "train_act_vision.log")
    assert log_check["loaded"] is True
    assert log_check["predicted_backbone"] == EXPECTED_WEIGHTS
    assert policy_loader.checkpoint_pretrained_backbone_loaded(ckpt) is True
    dataset = LeRobotDataset("local/go2_arx5", root=vis_root)
    item = dataset[0]
    raw = _raw_from_dataset_item(item, "vision", spec)
    eval_obs = obs_builder.build_eval_observation_batch(raw, spec=spec, obs_variant="vision")
    assert obs_builder.assert_eval_observation(eval_obs, spec=spec, obs_variant="vision") == []
    # train-side dataset item vs eval-side observation builder within 1e-6 (RGB order, dtype/range)
    assert np.max(np.abs(np.asarray(item["observation.images.wrist"])[None] - eval_obs["observation.images.wrist"])) <= 1e-6
    assert "observation.images.global" not in eval_obs
    assert np.max(np.abs(np.asarray(item["observation.state"])[None] - eval_obs["observation.state"])) <= 1e-6
    assert eval_obs["observation.images.wrist"].dtype == np.float32
    assert 0.0 <= float(eval_obs["observation.images.wrist"].min()) <= float(eval_obs["observation.images.wrist"].max()) <= 1.0
    pre, _post = load_pretrained_policy_processors(ckpt)
    import torch

    train_batch = {
        k: torch.as_tensor(np.asarray(v))[None] for k, v in item.items()
        if k.startswith("observation.") and not isinstance(v, str)
    }
    train_batch = {k: v.float() if v.is_floating_point() else v for k, v in train_batch.items()}
    eval_batch = {k: torch.as_tensor(v) for k, v in eval_obs.items()}
    _compare_preprocessed(pre(train_batch), pre(eval_batch), tol=1e-6)
    wrapper = policy_loader.LeRobotEvalPolicy(ckpt, "vision", device="cpu")
    action = wrapper.select_action(eval_obs)
    assert action.shape == (1, 7) and np.all(np.isfinite(action))
    chunk = wrapper.predict_action_chunk(eval_obs)
    assert chunk.shape == (1, 40, 7) and np.all(np.isfinite(chunk))

    # ACT privileged (J2 config): no images; env_state + state
    priv_root, _ = _make_dataset(tmp_path, "privileged")
    ckpt_p = _train_two_steps(tc.CONFIG_PATHS[1], priv_root, tmp_path / "train_act_privileged",
                             tmp_path / "train_act_privileged.log", _torch_home)
    dataset_p = LeRobotDataset("local/go2_arx5", root=priv_root)
    item_p = dataset_p[0]
    assert "observation.environment_state" in item_p
    raw_p = _raw_from_dataset_item(item_p, "privileged", spec)
    eval_p = obs_builder.build_eval_observation_batch(raw_p, spec=spec, obs_variant="privileged")
    assert np.max(np.abs(np.asarray(item_p["observation.environment_state"])[None] - eval_p["observation.environment_state"])) <= 1e-5
    wrapper_p = policy_loader.LeRobotEvalPolicy(ckpt_p, "privileged", device="cpu")
    action_p = wrapper_p.select_action(eval_p)
    assert action_p.shape == (1, 7) and np.all(np.isfinite(action_p))

    # DP vision: instantiate config from our config, train 2 steps, save, load in wrapper, select_action
    from policy.manipulation.algorithms import training_configs

    dp_cfg_obj = training_configs.make_lerobot_policy_config(tc.load_training_config(tc.CONFIG_PATHS[2]))
    assert dp_cfg_obj.horizon == 64 and dp_cfg_obj.n_action_steps == 40 and dp_cfg_obj.n_obs_steps == 2
    ckpt_dp = _train_two_steps(tc.CONFIG_PATHS[2], vis_root, tmp_path / "train_dp_vision",
                               tmp_path / "train_dp_vision.log", _torch_home)
    assert policy_loader.checkpoint_pretrained_backbone_loaded(ckpt_dp) is True
    log_dp = policy_loader.check_pretrained_backbone_log(tmp_path / "train_dp_vision.log")
    assert log_dp["loaded"] is True
    wrapper_dp = policy_loader.LeRobotEvalPolicy(ckpt_dp, "vision", device="cpu")
    action_dp = wrapper_dp.select_action(eval_obs)
    assert action_dp.shape == (1, 7) and np.all(np.isfinite(action_dp))
    chunk_dp = wrapper_dp.predict_action_chunk(eval_obs)
    assert chunk_dp.shape == (1, 40, 7) and np.all(np.isfinite(chunk_dp))
    # DP privileged config instantiates too
    dp_priv = training_configs.make_lerobot_policy_config(tc.load_training_config(tc.CONFIG_PATHS[3]))
    assert dp_priv.n_action_steps == 40 and "observation.environment_state" in dp_priv.input_features


def test_drawer_act_vision_config_uses_unchanged_allowlist_and_drawer_spec():
    defaults = tc.load_defaults()
    cfg = tc.load_training_config(tc.DRAWER_ACT_CONFIG_PATH, defaults=defaults)
    assert cfg["name"] == "drawer_act_vision"
    assert cfg["algo"] == "act" and cfg["obs_variant"] == "vision"
    assert cfg["n_demos"] == 500 and cfg["steps"] == 100000
    assert cfg["dataset"]["episodes"] == list(range(500))
    assert set(cfg) <= tc.ALLOWED_TOP_KEYS
    assert set(cfg["policy"]) <= tc.ALLOWED_POLICY_KEYS["act"]
    assert cfg["policy"]["chunk_size"] == 40 and cfg["policy"]["n_action_steps"] == 40
    drawer_spec = obs_spec.load_observation_spec(skill="articulated_open")
    inputs, outputs = tc.expected_features("vision", drawer_spec)
    got_inputs, got_outputs = tc._resolve_policy_features(cfg["policy"], drawer_spec)
    assert got_inputs == inputs
    assert got_outputs == outputs
    assert inputs["observation.state"] == {"type": "STATE", "shape": [15]}
    assert set(inputs) == {
        "observation.images.wrist", "observation.state"
    }
    assert outputs == {"action": {"type": "ACTION", "shape": [7]}}
    resolved = tc.resolved_config(cfg, defaults)
    assert resolved["policy"]["vision_backbone"] == "resnet18"
    assert resolved["policy"]["pretrained_backbone_weights"] == EXPECTED_WEIGHTS
    # allowlist unchanged: no drawer-only keys allowed
    bad = json.loads(json.dumps(cfg))
    bad["skill"] = "articulated_open"
    with pytest.raises(tc.TrainingConfigError, match="outside allowlist"):
        tc.validate_training_config(bad, defaults)
    bad2 = json.loads(json.dumps(cfg))
    bad2["policy"]["n_action_steps"] = 101
    with pytest.raises(tc.TrainingConfigError, match="chunk_size"):
        tc.validate_training_config(bad2, defaults)


def test_drawer_act_train_2_steps_load_and_select_action(tmp_path, _torch_home):
    _need_lerobot()
    from lerobot.datasets.io_utils import load_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    spec = obs_spec.load_observation_spec(skill="articulated_open")
    hdf5 = write_synthetic_drawer_hdf5(tmp_path / "drawer.hdf5", counts=(12,))
    root = tmp_path / "drawer_ds"
    vision_dataset.write_vision_dataset(
        vision_dataset.iter_hdf5_episodes(hdf5, spec=spec, obs_variant="vision"),
        root, repo_id="drawer_rl_teacher", obs_variant="vision", spec=spec, fps=20.0,
        video_codec="mpeg4", source_hdf5=str(hdf5), subset_counts=[1],
    )
    stats = load_stats(root)
    assert stats["observation.state"]["std"].shape == (15,)
    assert stats["action"]["std"].shape == (7,)
    assert stats["observation.images.wrist"]["std"].shape == (3, 1, 1)
    dataset = LeRobotDataset("local/drawer_rl_teacher", root=root)
    assert len(dataset) == 12
    item = dataset[0]
    assert tuple(item["action"].shape) == (7,)
    assert tuple(item["observation.state"].shape) == (15,)
    res = obs_spec.selected_camera_resolution()
    assert tuple(item["observation.images.wrist"].shape) == (3, res, res)
    ckpt = _train_two_steps(
        tc.DRAWER_ACT_CONFIG_PATH, root, tmp_path / "train_drawer_act",
        tmp_path / "train_drawer_act.log", _torch_home,
    )
    assert policy_loader.checkpoint_pretrained_backbone_loaded(ckpt) is True
    log_check = policy_loader.check_pretrained_backbone_log(tmp_path / "train_drawer_act.log")
    assert log_check["loaded"] is True and log_check["predicted_backbone"] == EXPECTED_WEIGHTS
    raw = {
        "joint_pos": np.zeros((1, 20), dtype=np.float32),
        "gripper_pos": np.zeros((1, 2), dtype=np.float32),
        "eef_pos": np.zeros((1, 3), dtype=np.float32),
        "eef_quat": np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        "images": {
            "wrist_cam_rgb": np.full((1, obs_spec.selected_camera_resolution(), obs_spec.selected_camera_resolution(), 3), 120, dtype=np.uint8),
        },
    }
    eval_obs = obs_builder.build_eval_observation_batch(raw, spec=spec, obs_variant="vision")
    assert obs_builder.assert_eval_observation(eval_obs, spec=spec, obs_variant="vision") == []
    wrapper = policy_loader.LeRobotEvalPolicy(ckpt, "vision", device="cpu", task="drawer")
    action = wrapper.select_action(eval_obs)
    assert action.shape == (1, 7) and np.all(np.isfinite(action))
    chunk = wrapper.predict_action_chunk(eval_obs)
    assert chunk.shape == (1, 40, 7) and np.all(np.isfinite(chunk))
