"""CPU tests for the Box K v2.1 retrain launcher, schedule sizing and K0c asset fetch."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

_BOXK = Path(__file__).resolve().parent.parent
_REPO = _BOXK.parents[1]
TRAIN = _BOXK / "train_v21.sh"
SCHEDULE = _BOXK / "v21_schedule.py"
RUN_BOX_K = _BOXK / "run_box_k.sh"


def _load_schedule():
    spec = importlib.util.spec_from_file_location("_v21_schedule_test", SCHEDULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _dry(*extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(TRAIN), "--dry-run", *extra],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def test_v21_dry_run_plan_and_required_commands(tmp_path):
    work = tmp_path / "v21work"
    proc = _dry("--work-dir", str(work))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    # Candidate naming is the only output name; no *_final output name is produced.
    assert "go2_arx5_locomotion_v2_1_candidate" in out
    assert "candidate_final" not in out and "locomotion_v2_1_final" not in out
    for needle in (
        "deadline_hours=6.5",
        "save_interval=100",
        "upload_interval=30m",
        "model_18965.pt",
        "arm_aware_v2_1.yaml",
        "widened_sampler.py",
        "carry",
        "CERBERUS_ARM_SAMPLER=v21",
        "scripts/box_k/v21_schedule.py",
        "scripts/p3b_training_env_eval.py",
        "--num-episodes 256",
        "cond1_scripted_joint_targets",
        "cond2_random_arm_commands",
        "eval_jeplo_lab3.py",
        "--num-episodes 4096",
        "s20/box_k/v21/logs",
        "s20/box_k/v21/checkpoints/<run>",
        "every 30m",
        "--save-interval 100",
        "--max-minutes 5",
        "throughput_probe.json",
        "iterations = floor(env_steps_per_second / (num_envs * num_steps_per_env)",
        "bash scripts/host/vm_container.sh",
        "scripts/host/kit_retry.sh",
        "go2_arx5_locomotion_v2_1_candidate",
    ):
        assert needle in out, needle
    for script in ("scripts/box_k/v21_schedule.py", "scripts/p3b_training_env_eval.py",
                   "policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py",
                   "scripts/box_a/make_phase0_baseline.py",
                   "scripts/host/kit_retry.sh", "scripts/box_a/r2_transfer.py"):
        assert (_REPO / script).exists(), script
        assert script in out
    # dry-run creates no work directory / log / pid files
    assert not work.exists()


def test_v21_deadline_and_options_are_reflected_and_validated(tmp_path):
    work = tmp_path / "v21work2"
    proc = _dry("--work-dir", str(work), "--deadline-hours", "3", "--save-interval", "7",
                "--upload-minutes", "15", "--measure-minutes", "4", "--num-envs", "1024")
    assert proc.returncode == 0, proc.stderr
    assert "deadline_hours=3" in proc.stdout
    assert "save_interval=7" in proc.stdout
    assert "upload_interval=15m" in proc.stdout
    assert "measure_minutes=4" in proc.stdout
    assert "num_envs=1024" in proc.stdout
    for bad in (["--deadline-hours", "0"], ["--save-interval", "0"],
                ["--upload-minutes", "nan"], ["--num-envs", "0"]):
        p = _dry(*bad)
        assert p.returncode == 2, (bad, p.returncode)
    assert not work.exists()


def test_schedule_sizes_iterations_from_throughput_and_deadline():
    sched = _load_schedule()
    payload = {"env_steps_per_second": 4096 * 24 * 0.1, "num_envs": 4096}
    out = sched.compute_schedule(
        payload,
        deadline_hours=1.0,
        eval_reserve_minutes=10.0,
        elapsed_s=300.0,
        num_steps_per_env=24,
        restart_reserve_s=180.0,
    )
    assert out["iterations_per_second"] == pytest.approx(0.1)
    assert out["remaining_budget_s"] == pytest.approx(2520.0)
    assert out["iterations"] == 252
    assert out["max_minutes"] == pytest.approx(42.0)
    with pytest.raises(ValueError, match="budget"):
        sched.compute_schedule(
            payload, deadline_hours=0.05, eval_reserve_minutes=10.0,
            elapsed_s=100.0, num_steps_per_env=24, restart_reserve_s=180.0,
        )
    with pytest.raises(ValueError, match="positive"):
        sched.compute_schedule(
            {"env_steps_per_second": 0.0, "num_envs": 4096},
            deadline_hours=1.0, eval_reserve_minutes=0.0, elapsed_s=0.0,
            num_steps_per_env=24,
        )


def test_schedule_cli_writes_json_and_prints_pair(tmp_path):
    payload = {"env_steps_per_second": 4096 * 24 * 0.2, "num_envs": 4096}
    tp = tmp_path / "throughput_probe.json"
    tp.write_text(json.dumps(payload), encoding="utf-8")
    out_json = tmp_path / "sizing.json"
    proc = subprocess.run(
        [sys.executable, str(SCHEDULE), "--throughput-json", str(tp), "--deadline-hours", "2",
         "--eval-reserve-minutes", "10", "--elapsed-s", "300", "--num-steps-per-env", "24",
         "--restart-reserve-s", "180", "--out-json", str(out_json)],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    iters, max_min = proc.stdout.split()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    # budget = 7200 - 600 - 300 - 180 = 6120 s; rate 0.2 it/s -> 1224 iterations
    assert int(iters) == 1224 and data["iterations"] == 1224
    assert float(max_min) == pytest.approx(102.0)


def test_save_interval_cli_override_in_plugin_config():
    cfg_path = _REPO / "policy/locomotion/plugins/jeplo_lab3/rl/config.py"
    spec = importlib.util.spec_from_file_location("_jeplo_rl_cfg_v21_test", cfg_path)
    cfg_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cfg_mod
    spec.loader.exec_module(cfg_mod)
    cfg = cfg_mod.load_config()
    out = cfg_mod.apply_cli_overrides(cfg, save_interval=7)
    assert out["training"]["save_interval"] == 7
    assert cfg["training"]["save_interval"] == 250
    with pytest.raises(ValueError, match="save_interval"):
        cfg_mod.apply_cli_overrides(cfg, save_interval=0)
    train_src = (_REPO / "policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py").read_text(encoding="utf-8")
    assert "--save-interval" in train_src


def _boxk_dry(*extra: str) -> str:
    proc = subprocess.run(
        ["bash", str(RUN_BOX_K), "--dry-run", *extra],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_k0c_fetches_v21_assets_with_md5_and_is_in_k0_all():
    out = _boxk_dry("--phase", "K0c")
    for needle in (
        "s18/box_a2/reachable_pose_set.npz",
        "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz",
        "s20/worktree_salvage/cerberus-q2/data/assets/go2_arx5/go2_arx5_padboxes.usd",
        "data/assets/go2_arx5/go2_arx5_padboxes.usd",
        "54ff359dc7b03235abf98e22434606e8",
        "md5sum",
        "rclone lsf",
        "rclone copyto",
        "rclone check --one-way --size-only",
        "[dry-run] item K0c",
    ):
        assert needle in out, needle
    for phase in ("K0", "all"):
        out2 = _boxk_dry("--phase", phase)
        assert "go2_arx5_padboxes.usd" in out2
        assert "54ff359dc7b03235abf98e22434606e8" in out2
    cmd_lines = [ln for ln in out.splitlines() if ln.startswith("[cmd]")]
    for line in cmd_lines:
        for rel in re.findall(r"(?:scripts|policy)/[A-Za-z0-9_./-]+\.(?:py|sh)", line):
            assert (_REPO / rel).exists(), f"missing script in command: {rel}"
