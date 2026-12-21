"""CPU tests for the drawer teacher continuation helpers, Python entry and shell dry-run."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from policy.manipulation.skills.articulated_open.teacher_continue import (
    describe_checkpoint_dict,
    resume_plan,
)

_ROOT = Path(__file__).resolve().parents[5]
_CONTINUE_PY = _ROOT / "scripts/drawer_teacher_continue.py"
_CONTINUE_SH = _ROOT / "scripts/drawer_teacher_continue.sh"
_TEACHER_YAML = _ROOT / "policy/manipulation/skills/articulated_open/teacher.yaml"
_CKPT = "/workspace/cerberus-data/box_g/drawer_chain2/train/s19_articulated_open_teacher/2026-12-21_12-21-29_drawer_L0_lab/model_98.pt"


def test_resume_plan_from_model_98_to_400_total():
    plan = resume_plan(98, max_iterations=400, save_interval=50)
    assert plan["loaded_iter"] == 98
    assert plan["max_iterations"] == 400
    assert plan["iterations_remaining"] == 302
    assert plan["last_iteration_index"] == 399
    assert plan["periodic_saves"] == [100, 150, 200, 250, 300, 350]
    assert plan["final_save"] == "model_399.pt"
    assert plan["final_alias"] == "model_400.pt"
    assert [t["iteration"] for t in plan["eval_targets"]] == [200, 300, 400]
    assert [t["checkpoint"] for t in plan["eval_targets"]] == [
        "model_200.pt",
        "model_300.pt",
        "model_400.pt",
    ]
    for target in plan["eval_targets"]:
        assert target["source"]

    with pytest.raises(ValueError, match="must exceed"):
        resume_plan(400, max_iterations=400)
    with pytest.raises(ValueError, match="non-negative int"):
        resume_plan(-1)
    with pytest.raises(ValueError, match="non-negative int"):
        resume_plan(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="save_interval"):
        resume_plan(98, save_interval=0)
    with pytest.raises(ValueError, match="eval_iterations"):
        resume_plan(98, eval_iterations=(200, 333))
    with pytest.raises(ValueError, match="eval_iterations"):
        resume_plan(98, eval_iterations=(50,))


def test_describe_checkpoint_dict_reports_split_rsl_rl_state():
    loaded = {
        "actor_state_dict": {
            "distribution.std_param": [0.5] * 10,
            "mlp.0.weight": [0.0],
            "obs_normalizer.mean": [0.0],
        },
        "critic_state_dict": {"mlp.0.weight": [0.0]},
        "optimizer_state_dict": {"state": {0: {"step": 1}}, "param_groups": [{"lr": 5e-4}]},
        "iter": 98,
        "infos": None,
    }
    meta = describe_checkpoint_dict(loaded)
    assert meta["iter"] == 98
    assert meta["has_actor_state_dict"] is True
    assert meta["has_critic_state_dict"] is True
    assert meta["has_optimizer_state_dict"] is True
    assert meta["optimizer_state_entries"] == 1
    assert meta["optimizer_param_groups"] == 1
    assert meta["actor_has_distribution_std_param"] is True
    assert meta["obs_normalizer_keys"] == ["obs_normalizer.mean"]
    assert meta["has_rnd_state"] is False
    assert meta["infos_present"] is False
    assert "distribution.std_param" in meta["actor_state_keys"]

    minimal = describe_checkpoint_dict({"actor_state_dict": {}, "critic_state_dict": {}})
    assert minimal["iter"] is None
    assert minimal["has_optimizer_state_dict"] is False
    assert minimal["actor_has_distribution_std_param"] is False


def test_continue_python_dry_run_plan_json():
    proc = subprocess.run(
        [sys.executable, str(_CONTINUE_PY), "--dry_run", "--resume_from", _CKPT],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "cerberus.articulated_open_teacher.continue_plan/1"
    assert payload["status"] == "DRY_RUN"
    assert payload["task"] == "drawer"
    assert payload["num_envs"] == 1024
    assert payload["seed"] == 42
    assert payload["max_iterations"] == 400
    assert payload["epoch_iterations"] == 50
    assert payload["save_interval"] == 50
    assert payload["loaded_iter"] == 98
    plan = payload["resume_plan"]
    assert plan["iterations_remaining"] == 302
    assert plan["periodic_saves"] == [100, 150, 200, 250, 300, 350]
    assert [t["iteration"] for t in plan["eval_targets"]] == [200, 300, 400]
    assert payload["recipe"]["pin_base"] is True
    assert payload["recipe"]["arm_joint_velocity_limit"] == pytest.approx(0.3)
    assert payload["recipe"]["cameras"] is False
    assert payload["recipe"]["switches"] == {
        "success_termination": False,
        "stage_gating": False,
        "staged_reset_buffer": False,
        "start_open_curriculum": False,
        "push_or_hook": False,
    }
    assert payload["restores"]["actor"] and "distribution.std_param" in payload["restores"]["actor"]
    assert "optimizer_state_dict" in payload["restores"]["optimizer"]

    bad = subprocess.run(
        [
            sys.executable,
            str(_CONTINUE_PY),
            "--dry_run",
            "--resume_from",
            _CKPT,
            "--num_envs",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "--num_envs must be > 0" in bad.stderr


def test_continue_shell_dry_run_builds_train_and_eval_arguments():
    proc = subprocess.run(
        [
            "bash",
            str(_CONTINUE_SH),
            "--dry-run",
            "--checkpoint",
            _CKPT,
            "--leg-models",
            "/workspace/cerberus-data/leg_v2",
            "--eval-out-root",
            "/workspace/cerberus-data/box_g/drawer_chain2/eval/L0_lab_continue",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = proc.stdout.splitlines()
    assert len(lines) == 4
    train = lines[0]
    assert train.startswith("[train] ")
    assert "scripts/drawer_teacher_continue.py" in train
    for token in (
        f"--resume_from {_CKPT}",
        "--task drawer",
        "--num_envs 1024",
        "--max_iterations 400",
        "--epoch_iterations 50",
        "--save_interval 50",
        "--seed 42",
        f"--teacher_config {_TEACHER_YAML}",
        "--leg_models /workspace/cerberus-data/leg_v2",
    ):
        assert token in train, token
    run_dir = _CKPT.rsplit("/", 1)[0]
    for idx, iteration in enumerate((200, 300, 400), start=1):
        line = lines[idx]
        assert line.startswith(f"[eval:{iteration}] ")
        assert f"--teacher-config {_TEACHER_YAML}" in line
        for token in (
            "scripts/box_g/teacher_variant_entry.py",
            " eval ",
            f"--teacher-config {_TEACHER_YAML}",
            f"--checkpoint {run_dir}/model_{iteration}.pt",
            "--task drawer",
            "--num_envs 256",
            "--steps 600",
            "--seed 42",
            "--mode deterministic",
            f"--out_dir /workspace/cerberus-data/box_g/drawer_chain2/eval/L0_lab_continue/it{iteration}",
            "--leg_models /workspace/cerberus-data/leg_v2",
            "--no_video",
            "--headless",
        ):
            assert token in line, (iteration, token)

    custom_cfg = "/workspace/cerberus-data/box_g/drawer_chain2/variants/L0_lab.yaml"
    custom = subprocess.run(
        [
            "bash",
            str(_CONTINUE_SH),
            "--dry-run",
            "--checkpoint",
            _CKPT,
            "--teacher-config",
            custom_cfg,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert len(custom) == 4
    for line in custom[1:]:
        assert f"--teacher-config {custom_cfg}" in line

    source = _CONTINUE_SH.read_text(encoding="utf-8")
    for upload in ("rclone", "curl", "wget", "scp", "aws s3"):
        assert upload not in source

    help_proc = subprocess.run(
        ["bash", str(_CONTINUE_SH), "--help"], capture_output=True, text=True, check=True
    )
    assert "--checkpoint" in help_proc.stdout
    missing = subprocess.run(
        ["bash", str(_CONTINUE_SH), "--dry-run"], capture_output=True, text=True, check=False
    )
    assert missing.returncode == 2
    assert "--checkpoint is required" in missing.stderr
