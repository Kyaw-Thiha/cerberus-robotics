"""CPU tests for the precise trainer: config, critic-only warm start, clean stop and GPU cap."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_ROOT = Path(__file__).resolve().parents[1]
_REPO = _ROOT.parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


algo_tests = _load(
    "_precise_runner_algo_tests",
    _REPO / "policy/locomotion/plugins/jeplo_lab3/rl/tests/test_whole_body_algorithm.py",
)
trainer = _load(
    "_precise_runner_trainer",
    _REPO / "policy/locomotion/plugins/jeplo_lab3/rl/train_precise_body.py",
)


def _small_cfg() -> dict:
    cfg = trainer.load_training_config("precise_practice_v1")
    cfg["training"].update(
        {
            "num_envs": 8,
            "num_steps_per_env": 4,
            "iterations": 3,
            "save_interval": 100,
            "export_onnx_on_save": False,
        }
    )
    cfg["algorithm"].update(
        {"num_learning_epochs": 2, "num_mini_batches": 2, "critic_only_updates": 2, "schedule": "fixed"}
    )
    cfg["policy"].update(
        {"actor_hidden_dims": [32, 16], "critic_trunk_dims": [32, 16], "critic_branch_dims": [16]}
    )
    cfg["estimator"].update({"sigreg_num_slices": 32, "num_learning_epochs": 1, "num_mini_batches": 1})
    cfg["run"]["quick_test_minutes"] = 100000
    cfg["_smoke"] = True
    return cfg


def _runner(tmp_path, cfg=None):
    from policy.locomotion.jeplo_layout.whole_body_layout import joint_body_layout
    from policy.locomotion.plugins.jeplo_lab3.rl.precise_runner import PreciseRunner

    task_cfg = trainer.load_task_config("precise_practice_v1")
    layout = joint_body_layout(history_length=task_cfg["observation"]["history_length"])
    raw = algo_tests.FakeWholeBodyEnv(8, layout, seed=0)
    raw.done_every = 4
    env = algo_tests.EnvWrapper(raw)
    runner = PreciseRunner(
        env,
        cfg or _small_cfg(),
        task_cfg,
        log_dir=str(tmp_path / "log"),
        device="cpu",
        stage="short",
    )
    return runner, env, task_cfg


def test_precise_practice_config_and_dry_run(capsys):
    task = trainer.load_task_config("precise_practice_v1")
    assert task["name"] == "precise_practice_v1"
    assert task["ground"]["hard_share"] == 0.0
    assert task["switches"]["arm_driver"] == "replay"
    from common.cerberus_description import go2_arx5_spec as spec

    assert spec.arm_gravity_compensation_active(task) is True
    cfg = trainer.load_training_config("precise_practice_v1")
    assert cfg["task_config"] == "precise_practice_v1"
    assert cfg["training"]["num_envs"] == 2048
    assert cfg["algorithm"]["critic_only_updates"] == 10
    assert cfg["run"]["time_save_interval_s"] == 240.0
    assert cfg["run"]["max_gpu_memory_gb"] == 15.0
    assert trainer.main(
        [
            "--config", "precise_practice_v1", "--stage", "long",
            "--dataset", str(_REPO / "outputs/s25_status/next/rollouts"),
            "--init", "/tmp/missing_v3.pt", "--out", "/tmp/out", "--dry-run",
        ]
    ) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "DRY_RUN" and plan["flat_ground"] is True
    assert plan["num_envs"] == 2048 and plan["task_extends"] == "precise_body_v1"
    assert plan["critic_only_updates"] == 10 and plan["time_save_interval_s"] == 240.0
    assert plan["max_gpu_memory_gb"] == 15.0


def test_stop_before_loop_saves_checkpoint_and_returns_cleanly(tmp_path):
    runner, _env, _task = _runner(tmp_path)
    runner._stop_requested = True
    result = runner.learn(5)
    assert result["updates_run"] == 0 and runner.stopped_by_signal is True
    assert runner.last_checkpoint is not None and Path(runner.last_checkpoint).is_file()


def test_gpu_memory_cap_stops_after_an_update_and_saves(tmp_path):
    cfg = _small_cfg()
    cfg["run"]["max_gpu_memory_gb"] = -1.0  # CPU peak 0 GB already exceeds the cap
    runner, _env, _task = _runner(tmp_path, cfg)
    result = runner.learn(3)
    assert result["updates_run"] == 1
    assert runner.stopped_by_memory is True
    assert runner.last_checkpoint is not None and Path(runner.last_checkpoint).is_file()


def test_after_update_time_save_runs_between_intervals(tmp_path, capsys):
    cfg = _small_cfg()
    cfg["run"]["time_save_interval_s"] = 0.0
    runner, _env, _task = _runner(tmp_path, cfg)
    result = runner.learn(2)
    assert result["updates_run"] == 2
    assert runner.stopped_by_signal is False and runner.stopped_by_memory is False
    assert "time save" in capsys.readouterr().out


def test_init_warm_start_sets_critic_only_window(tmp_path):
    runner, _env, _task = _runner(tmp_path)
    runner.load_optimizer = None
    runner._save_checkpoint("init.pt", export_onnx=False)
    ckpt = Path(tmp_path / "log" / "init.pt")
    assert ckpt.is_file()
    warm = algo_tests._make_runner(tmp_path / "warm", "jeplo_cts")
    warm[0].load(str(ckpt), load_optimizer=False)
    before = int(warm[0].alg.updates_done)
    # Mirrors train_precise_body.run_training's init handling.
    warm[0].alg.restart_critic_only()
    assert warm[0].alg.critic_only_until == before + int(warm[0].alg.critic_only_updates)
