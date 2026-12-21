"""CPU tests for the articulated_open teacher training entry point (dry-run + preconditions)."""

from __future__ import annotations

import json

import pytest
import train_articulated_open_teacher as teacher_cli


def _plan(tmp_path, extra=()):
    rc = teacher_cli.main(
        [
            "--dry_run",
            "--task",
            "drawer",
            "--num_envs",
            "2",
            "--max_iterations",
            "4",
            "--epoch_iterations",
            "2",
            "--seed",
            "7",
            "--out_dir",
            str(tmp_path),
            *extra,
        ]
    )
    assert rc == 0
    plan = json.loads((tmp_path / "dry_run_plan.json").read_text())
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    return plan, metrics


def test_dry_run_writes_plan_and_synthetic_metrics(tmp_path):
    plan, metrics = _plan(tmp_path)
    assert plan["schema"] == "cerberus.articulated_open_teacher.plan/1"
    assert plan["status"] == "DRY_RUN" and plan["label"] == "NOT RUN"
    assert plan["task"] == "drawer" and plan["task_id"] == "Cerberus-Go2Arx5-ArticulatedOpen-v0"
    assert plan["action_spec"]["dim"] == 10
    assert plan["action_spec"]["names"][:6] == [f"joint{i}" for i in range(1, 7)]
    assert plan["action_spec"]["names"][6:] == ["gripper", "vx", "vy", "wz"]
    assert plan["stages"] == ["approach_handle", "grasp_handle", "pull_to_33pct", "hold_1s"]
    assert plan["staged_reset_buffer_capacity"] == 100
    assert plan["reward_weights_ready"] is True
    assert plan["reward_weights_placeholders"] == []
    assert plan["epoch_result_pattern"].endswith("results/epoch_<iteration>.json")
    assert plan["leg_models"]["exists"] is False
    assert plan["recipe"]["name"] == "lab"
    assert plan["recipe_label"] == "LAB baseline"
    assert plan["switches"] == {
        "success_termination": False,
        "stage_gating": False,
        "staged_reset_buffer": False,
        "start_open_curriculum": False,
        "push_or_hook": False,
    }
    assert plan["lab_reward_weights"]["open_drawer_bonus"] == 7.5
    assert plan["lab_reward_weights"]["action_rate_l2"] == -0.05
    assert plan["only_gpu_confirms"]
    assert len(plan["synthetic_stage_resets"]) == 2
    # synthetic metrics: half the envs held 33% for >= 1 s; one reached 75%
    assert metrics["schema"] == "cerberus.articulated_open_teacher.metrics/1"
    assert metrics["status"] == "DRY_RUN"
    assert metrics["episodes_completed"] == 2
    assert metrics["success_rate_33"] == pytest.approx(0.5)
    assert metrics["success_rate_75"] == pytest.approx(0.5)
    assert metrics["iterations_per_sec"] is None
    assert "pull_to_33pct" in metrics["per_stage_reach_rate"]


def test_dry_run_door_variant(tmp_path):
    rc = teacher_cli.main(
        [
            "--dry_run",
            "--task",
            "door",
            "--num_envs",
            "2",
            "--max_iterations",
            "1",
            "--out_dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    plan = json.loads((tmp_path / "dry_run_plan.json").read_text())
    assert plan["task_id"] == "Cerberus-Go2Arx5-ArticulatedOpen-Door-v0"
    assert plan["stages"] == [
        "approach",
        "grasp_handle",
        "unlatch_turn",
        "swing_to_33pct",
        "hold_1s",
    ]


def test_gpu_preconditions_pinned_base_needs_no_leg_models_and_refuses_placeholders(monkeypatch):
    from policy.manipulation.skills.articulated_open import env_cfg, teacher_env

    # Lab recipe pins the base, so the frozen leg ONNX pair is not required.
    args = teacher_cli.build_parser().parse_args([])
    assert teacher_cli.check_gpu_preconditions(args) == []

    # Floating-base recipe still refuses missing leg models.
    unpinned = dict(env_cfg.recipe_config())
    unpinned["pin_base"] = False
    monkeypatch.setattr(env_cfg, "recipe_config", lambda cfg=None: unpinned)
    with pytest.raises(SystemExit, match="leg_models"):
        teacher_cli.check_gpu_preconditions(args)
    monkeypatch.undo()

    # A reverted teacher.yaml with TODO_TUNE placeholders is refused (simulated via monkeypatch).
    monkeypatch.setattr(
        teacher_env,
        "reward_weights_placeholders",
        lambda cfg=None: ["drawer.approach_handle.approach_ee_handle"],
    )
    with pytest.raises(SystemExit, match="TODO_TUNE"):
        teacher_cli.check_gpu_preconditions(args)


def test_ppo_config_keeps_lab_hyperparameters_except_max_iterations():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "train_articulated_open_teacher.py").read_text()
    assert "agent_cfg.max_iterations = int(args.max_iterations)" in source
    assert "agent_cfg.save_interval" not in source
    assert "agent_cfg.num_steps_per_env" not in source
    assert "agent_cfg.experiment_name" not in source
    assert "agent_cfg.num_learning_epochs" not in source
    assert "agent_cfg.learning_rate" not in source


def test_bad_args_rejected(tmp_path):
    with pytest.raises(ValueError, match="num_envs"):
        teacher_cli.main(["--dry_run", "--num_envs", "0", "--out_dir", str(tmp_path)])
    with pytest.raises(ValueError, match="max_iterations"):
        teacher_cli.main(["--dry_run", "--max_iterations", "0", "--out_dir", str(tmp_path)])


def test_runbook_documents_dry_run_smoke_full_and_epoch_results():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "docs/articulated_open_teacher_runbook.md").read_text()
    assert "scripts/train_articulated_open_teacher.py" in text
    assert "--dry_run" in text
    assert "--max_iterations 20" in text
    assert "--num_envs 4096 --max_iterations 3000" in text
    assert "results/epoch_<iteration>.json" in text
    assert "rsync" in text
