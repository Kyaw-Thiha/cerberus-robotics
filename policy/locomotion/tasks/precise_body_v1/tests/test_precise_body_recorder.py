"""CPU tests for the precise-body recorder on the shared eval FakeEnv."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from policy.locomotion.tasks.precise_body_v1 import dataset, recorder


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fake_env_src = _load(
    "_precise_body_fake_env_src",
    _REPO / "policy/locomotion/eval/tests/test_body_fake_env.py",
)
common = fake_env_src.common


def _quat_from_roll_pitch(roll: float, pitch: float) -> list[float]:
    cr, sr = np.cos(roll / 2.0), np.sin(roll / 2.0)
    cp, sp = np.cos(pitch / 2.0), np.sin(pitch / 2.0)
    # q = qy * qx (yaw 0), xyzw
    return [
        cp * sr,
        sp * cr,
        -sp * sr,
        cp * cr,
    ]


def test_record_rollout_captures_full_transitions_and_writes_metadata(tmp_path):
    body_name = "go2_arx5_joint_body_v1"
    card = common.load_card(body_name)
    raw = fake_env_src.FakeEnv(2, card, fall_envs=(1,), fall_from_step=1)
    env = fake_env_src.Wrapper(raw)
    body = common.load_body_backend(body_name, checkpoint=None, device="cpu", random_init=True)

    def command_fn(step, raw_env):
        out = torch.zeros(raw_env.num_envs, 6)
        raw_env.set_arm_joint_targets(out)
        for env_id in range(raw_env.num_envs):
            raw_env._root_pos_w[env_id] = torch.tensor([0.0, 0.0, 0.38 + 0.01 * step])
        raw_env._root_quat_w[:] = torch.tensor(_quat_from_roll_pitch(0.10, -0.05))
        raw_env.set_command(
            torch.tensor([[0.5, 0.0, 0.2]]).expand(raw_env.num_envs, 3),
            torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(raw_env.num_envs, 4),
            torch.tensor([[0.2 + 0.05 * step, -0.1]]).expand(raw_env.num_envs, 2),
            torch.tensor([[0.1]]).expand(raw_env.num_envs, 1),
        )

    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"checkpoint-bytes")
    rollout = recorder.record_rollout(
        body,
        env,
        steps=5,
        body_name=body_name,
        checkpoint_path=ckpt,
        config_hash="abc123def456",
        rate_hz=50.0,
        command_fn=command_fn,
        seed=3,
    )
    arrays = rollout["arrays"]
    assert arrays["arm_joint_pos"].shape == (5, 2, 6)
    assert arrays["body_roll"].shape == (5, 2)
    assert arrays["body_pitch"].shape == (5, 2)
    assert arrays["body_height"].shape == (5, 2)
    assert arrays["base_lin_vel"].shape == (5, 2, 2)
    assert arrays["base_yaw_rate"].shape == (5, 2)
    assert arrays["command"].shape == (5, 2, 10)
    assert arrays["fall"].shape == (5, 2) and arrays["fall"].dtype == bool
    assert arrays["episode_id"].shape == (5, 2)
    # Full transitions: every step is recorded, not only the last pose.
    np.testing.assert_allclose(arrays["body_height"][:, 0], 0.38 + 0.01 * np.arange(5), atol=1e-5)
    assert np.ptp(arrays["command"][:, 0, 7]) > 0.1
    np.testing.assert_allclose(arrays["command"][0, 0, 0:3], [0.5, 0.0, 0.2])
    np.testing.assert_allclose(arrays["body_roll"][:, 0], 0.10, atol=2e-3)
    np.testing.assert_allclose(arrays["body_pitch"][:, 0], -0.05, atol=2e-3)
    assert not bool(arrays["fall"][:, 0].any())
    assert bool(arrays["fall"][-1, 1])
    assert arrays["episode_id"].shape == arrays["done"].shape

    npz_path, yaml_path = recorder.write_shard(tmp_path / "shards", "rollout_00000", rollout)
    assert npz_path.is_file() and yaml_path.is_file()
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert meta["body"] == body_name
    assert meta["checkpoint_sha256"] == recorder._sha256(ckpt)
    assert meta["config_hash"] == "abc123def456"
    assert meta["rate_hz"] == 50.0
    assert meta["joint_names"] == list(recorder.ARM_JOINT_NAMES)
    assert meta["units"]["body_height"] == "m"
    assert meta["arrays"]["command"] == [5, 2, 10]

    cfg = dataset.load_dataset_config()
    cfg = {**cfg, "sampler": {**cfg["sampler"], "val_fraction": 0.0}}
    loaded = dataset.load_dataset([npz_path], cfg)
    assert loaded["n_episodes"] == 1 and loaded["dropped_falls"] == 1
    ep = loaded["episodes"][0]
    # Short episodes are left unfiltered (filter transient).
    np.testing.assert_allclose(ep["body_height"], arrays["body_height"][:, 0], atol=1e-6)


def test_env_moves_to_the_joint_targets_the_body_asked_for():
    body_name = "go2_arx5_joint_body_v1"
    raw = fake_env_src.FakeEnv(2, common.load_card(body_name))
    mapping = common.action_mapping()
    target = torch.as_tensor(mapping["offset"], dtype=torch.float32).repeat(2, 1)
    target[:, 12:] += torch.tensor([0.1, 0.2, 0.3, -0.1, -0.2, 0.1])

    class FixedBody:
        def reset(self, env_ids=None):
            pass

        def act(self, obs, command):
            return target.clone()

    recorder.record_rollout(FixedBody(), fake_env_src.Wrapper(raw), steps=1, body_name=body_name)
    np.testing.assert_allclose(torch.cat([raw.leg_target, raw.arm_target], dim=-1), target, atol=1e-5)


def test_write_shard_rejects_missing_or_bad_arrays(tmp_path):
    rollout = {
        "arrays": {
            "arm_joint_pos": np.zeros((2, 1, 6), dtype=np.float32),
            "body_roll": np.zeros((2, 1), dtype=np.float32),
            "body_pitch": np.zeros((2, 1), dtype=np.float32),
            "body_height": np.zeros((2, 1), dtype=np.float32),
            "base_lin_vel": np.zeros((2, 1, 2), dtype=np.float32),
            "base_yaw_rate": np.zeros((2, 1), dtype=np.float32),
            "command": np.zeros((2, 1, 10), dtype=np.float32),
            "fall": np.zeros((2, 1), dtype=bool),
            "episode_id": np.zeros((2, 1), dtype=np.int32),
            "done": np.zeros((2, 1), dtype=bool),
        },
        "metadata": {
            "body": "b",
            "checkpoint_sha256": None,
            "config_hash": "h",
            "rate_hz": 50.0,
            "joint_names": list(recorder.ARM_JOINT_NAMES),
            "units": {},
        },
    }
    recorder.write_shard(tmp_path, "ok", rollout)
    bad = {"arrays": dict(rollout["arrays"]), "metadata": rollout["metadata"]}
    del bad["arrays"]["body_height"]
    with pytest.raises(ValueError, match="missing arrays"):
        recorder.write_shard(tmp_path, "bad", bad)
    bad = {"arrays": {**rollout["arrays"]}, "metadata": rollout["metadata"]}
    bad["arrays"]["body_roll"] = np.full((2, 1), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        recorder.write_shard(tmp_path, "bad", bad)
    bad = {"arrays": rollout["arrays"], "metadata": {k: v for k, v in rollout["metadata"].items() if k != "body"}}
    with pytest.raises(ValueError, match="metadata missing"):
        recorder.write_shard(tmp_path, "bad", bad)
