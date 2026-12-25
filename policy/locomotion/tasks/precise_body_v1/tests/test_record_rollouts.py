"""CPU tests for the flat rollout recorder CLI (dry run, resume, shard writes) and realised joints."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from policy.locomotion.tasks.precise_body_v1 import recorder, record_rollouts


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fake_env_src = _load("_record_rollouts_fake_env", _REPO / "policy/locomotion/eval/tests/test_body_fake_env.py")
common = fake_env_src.common


def _args(**overrides):
    parser = record_rollouts.build_parser()
    values = {
        "body": "go2_arx5_joint_body_v3",
        "checkpoint": None,
        "config": "joint_body_v3",
        "config_yaml": "policy/locomotion/tasks/whole_body_v1/configs/joint_body_v3.yaml",
        "stage": "full",
        "dataset_config": "dataset_v1",
        "out": "/tmp/rollouts",
        "num_envs_per_shard": 512,
        "shards": 4,
        "seconds": 60.0,
        "rate_hz": 50.0,
        "seed": 20261225,
        "resume": False,
        "dry_run": True,
        "device": None,
        "headless": False,
    }
    values.update(overrides)
    parser.parse_args(["--out", values["out"], "--dry-run"])
    return SimpleNamespace(**values)


def test_dry_run_plan_is_flat_training_pool_and_no_test_seeds(capsys):
    assert record_rollouts.main(["--out", "/tmp/rollouts", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["flat_ground"] is True
    assert plan["robots"] == 2048 and plan["robot_steps"] == 2048 * 3000
    assert plan["families"]["standing"] == {"reachable": 0.35, "low": 0.3333, "floor": 0.1667, "high": 0.15}
    assert plan["families"]["moving"] == {"stowed": 0.5, "look": 0.25, "reachable": 0.25}
    assert plan["target_pool"] == "outputs/whole_body_v3/target_pool.npz"
    proof = plan["seed_proof"]
    assert proof["disjoint"] is True
    assert 201 in proof["test_scenario_seeds"] and 301 in proof["test_scenario_seeds"]
    assert not set(plan["seeds"]) & set(proof["test_scenario_seeds"])
    assert plan["under_3gb_uncompressed"] is True


def test_dry_run_rejects_a_test_scenario_seed():
    with pytest.raises(ValueError, match="collide with body_test scenario seeds"):
        record_rollouts.main(["--out", "/tmp/rollouts", "--seed", "301", "--dry-run"])


def test_dry_run_rejects_too_little_simulation():
    with pytest.raises(ValueError, match="2048 robots x 60 s"):
        record_rollouts.main(["--out", "/tmp/rollouts", "--shards", "2", "--dry-run"])


def test_write_shard_atomic_resume_detection_and_manifest(tmp_path):
    plan = {"out": str(tmp_path), "steps_per_shard": 3, "shards": 1}
    body_name = "go2_arx5_joint_body_v1"
    card = common.load_card(body_name)
    raw = fake_env_src.FakeEnv(2, card)
    env = fake_env_src.Wrapper(raw)
    body = common.load_body_backend(body_name, checkpoint=None, device="cpu", random_init=True)
    rollout = recorder.record_rollout(body, env, steps=3, body_name=body_name, seed=11)
    record_rollouts._write_shard_atomic(tmp_path, 0, rollout)
    assert record_rollouts._shard_complete(tmp_path, 0, steps=3, envs=2) is True
    assert record_rollouts._shard_complete(tmp_path, 1, steps=3, envs=2) is False
    assert record_rollouts._shard_complete(tmp_path, 0, steps=4, envs=2) is False
    manifest = record_rollouts._write_manifest(tmp_path, plan, [0])
    assert manifest["completed_shards"] == [0] and manifest["total_bytes"] > 0
    assert manifest["under_3gb"] is True
    meta = yaml.safe_load((tmp_path / "rollout_shard_000.yaml").read_text(encoding="utf-8"))
    assert meta["steps"] == 3 and meta["num_envs"] == 2


def test_recorder_stores_realised_arm_joints_not_targets():
    body_name = "go2_arx5_joint_body_v1"
    card = common.load_card(body_name)
    raw = fake_env_src.FakeEnv(2, card)
    env = fake_env_src.Wrapper(raw)
    body = common.load_body_backend(body_name, checkpoint=None, device="cpu", random_init=True)
    realised = torch.tensor([[0.2, 1.1, 0.9, 0.1, -0.1, 0.3], [-0.2, 1.4, 1.2, -0.1, 0.2, -0.3]])
    targets = torch.tensor([[0.9, 2.2, 2.0, 0.8, 0.8, 0.8], [-0.9, 2.5, 2.4, -0.8, -0.8, -0.8]])

    def command_fn(step, raw_env):
        raw_env.arm_q[:] = realised
        raw_env.set_arm_joint_targets(targets)

    rollout = recorder.record_rollout(
        body, env, steps=2, body_name=body_name, command_fn=command_fn, seed=5
    )
    recorded = rollout["arrays"]["arm_joint_pos"]
    for step in range(2):
        np.testing.assert_allclose(recorded[step], realised.numpy(), atol=1e-6)
        assert not np.allclose(recorded[step], targets.numpy())
    np.testing.assert_allclose(raw.override.numpy(), targets.numpy(), atol=1e-6)
