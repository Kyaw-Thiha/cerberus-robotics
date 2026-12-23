"""CPU tests for the thin job-script CLIs, result JSON schema and queue.yaml wiring."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
_BOX = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from policy.manipulation.eval.harness import wilson_interval
from scripts.box import job_common as jc
from scripts.box import queue_runner as qr

JOBS = ["build_bank", "smoke_all", "T0", "T1", "T2", "T3", "T4", "T5", "T9", "gate_eval_legs"]
SCRIPT_RE = re.compile(r"(?:scripts|policy)/[A-Za-z0-9_./-]+\.py")


def _run(job: str, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_BOX / f"{job}.py"), *extra],
        cwd=str(_REPO), capture_output=True, text=True, check=False, timeout=60,
    )


@pytest.mark.parametrize("job", JOBS)
def test_dry_run_writes_result_prints_hash_commit_and_references_existing_scripts(tmp_path, job):
    out = tmp_path / f"{job}.json"
    proc = _run(job, "--work-dir", str(tmp_path / "work"), "--out", str(out))
    assert proc.returncode == 0, proc.stderr
    assert "config_hash=" in proc.stdout and "git_commit=" in proc.stdout
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema"] == jc.RESULT_SCHEMA
    assert doc["job"] == job and doc["status"] == "NOT_RUN" and doc["label"] == "NOT RUN"
    assert re.fullmatch(r"[0-9a-f]{16}", doc["config_hash"])
    assert doc["git_commit"] and len(doc["git_commit"]) >= 7
    assert doc["commands"] and all(cmd["argv"] for cmd in doc["commands"])
    assert isinstance(doc["rates"], dict) and doc["rates"] == {}
    for cmd in doc["commands"]:
        joined = " ".join(str(a) for a in cmd["argv"])
        refs = SCRIPT_RE.findall(joined)
        if job == "build_bank":
            assert "policy.locomotion.arm_trajectory_bank" in joined
            assert (_REPO / "policy/locomotion/arm_trajectory_bank/__main__.py").is_file()
        else:
            assert refs, f"{job}:{cmd['name']} references no repo script"
        for rel in refs:
            assert (_REPO / rel).exists(), f"{job} references missing script {rel}"
    for cfg in doc["config_files"]:
        assert (_REPO / cfg["path"]).exists(), f"{job} config file missing: {cfg['path']}"


def test_metrics_json_attaches_rates_with_n_and_wilson_bounds(tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"cells": {
        "carry": {"successes": 60, "n": 64},
        "replay": {"successes": 240, "n": 256},
    }}))
    out = tmp_path / "T0.json"
    proc = _run("T0", "--work-dir", str(tmp_path / "work"), "--out", str(out),
                "--metrics-json", str(metrics))
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(out.read_text())
    assert doc["status"] == "MEASURED"
    for name, k, n in (("carry", 60, 64), ("replay", 240, 256)):
        entry = doc["rates"][name]
        lo, hi = wilson_interval(k, n)
        assert entry["n"] == n and entry["successes"] == k
        assert entry["wilson_lo"] == pytest.approx(lo)
        assert entry["wilson_hi"] == pytest.approx(hi)
    assert "config_hash=" in proc.stdout and "git_commit=" in proc.stdout


def test_job_specific_parameters_are_in_plans(tmp_path):
    def plan(job: str) -> dict:
        out = tmp_path / f"{job}.json"
        proc = _run(job, "--work-dir", str(tmp_path / "work"), "--out", str(out))
        assert proc.returncode == 0, proc.stderr
        return json.loads(out.read_text())

    t0 = json.dumps(plan("T0"))
    for needle in ("4096", "256", "64", "50", "carry_test.py", "p3b_training_env_eval.py",
                   "eval_drawer_il.py", "eval_jeplo_lab3.py"):
        assert needle in t0
    t1 = json.dumps(plan("T1"))
    assert "CERBERUS_ARM_SPEED_CLAMP_RAD_S" in t1 and "0.3" in t1
    assert "CERBERUS_REPLAY_TIME_STRETCH" in t1 and "128" in t1 and "v2_1" in t1
    t2 = plan("T2")
    assert t2["parameters"] == {"poses": 20, "episodes_per_pose": 128,
                                "commands": ["zero_cmd_10s", "0.5_mps"]}
    t3 = json.dumps(plan("T3"))
    assert "T3_pinned_s19_drawer_student_50" in t3 and "1000" in t3 and "pinned" in t3
    t4 = json.dumps(plan("T4"))
    assert "4242" in t4 and "256" in t4 and "50" in t4 and "teacher_variant_entry.py" in t4
    t5 = json.dumps(plan("T5"))
    assert "--temporal-ensemble-coeff" in t5 and "0.01" in t5 and "10" in t5
    t9 = json.dumps(plan("T9"))
    assert "scripted_expert" in t9 and "free" in t9 and "v2_1" in t9
    gate = json.dumps(plan("gate_eval_legs"))
    assert "make_phase0_baseline.py" in gate and "arm_motion_stability_eval.py" in gate


def test_smoke_one_reduces_episode_counts(tmp_path):
    out = tmp_path / "T1s.json"
    proc = _run("T1", "--smoke-one", "--work-dir", str(tmp_path / "w"), "--out", str(out))
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(out.read_text())
    for cmd in doc["commands"]:
        joined = " ".join(str(a) for a in cmd["argv"])
        assert "--num-episodes 1" in joined and "--num-episodes 128" not in joined


def test_collect_rates_parses_native_eval_shapes():
    root = Path(_REPO) / "outputs" / "s21_status" / "queue" / "_unused"
    assert jc.collect_rates(root) == {}
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "eval_teacher.json").write_text(json.dumps({
            "predicate_33": {"successes_33": 100, "episodes_completed": 256},
        }))
        (root / "p3b.json").write_text(json.dumps({
            "condition": "cond1", "env_episodes": 256, "no_fall_rate": 0.75,
        }))
        (root / "carry.json").write_text(json.dumps({
            "rows": [{"speed_name": "min", "no_fall": {"successes": 60, "n": 64}}],
        }))
        rates = jc.collect_rates(root)
        assert any(v["n"] == 256 and v["successes"] == 100 for v in rates.values())
        assert any(v["n"] == 256 and v["successes"] == 192 for v in rates.values())
        assert any(v["n"] == 64 and v["successes"] == 60 for v in rates.values())
        for entry in rates.values():
            lo, hi = wilson_interval(entry["successes"], entry["n"])
            assert entry["wilson_lo"] == pytest.approx(lo)
            assert entry["wilson_hi"] == pytest.approx(hi)


def test_repo_queue_yaml_valid_and_all_job_clis_present():
    spec = qr.load_queue(_BOX / "queue.yaml")
    ids = [j.id for j in spec.jobs]
    assert set(JOBS) <= set(ids)
    assert len(ids) == len(set(ids))
    results = [j.result for j in spec.jobs]
    assert len(results) == len(set(results))
    for job in spec.jobs:
        m = re.match(r"^python3 (scripts/box/[A-Za-z0-9_]+\.py)", job.cmd)
        assert m and (_REPO / m.group(1)).is_file(), job.cmd
        if job.heavy:
            assert job.smoke_cmd and "smoke" in job.smoke_cmd
        if job.on_fail not in ("continue", "abort_lane"):
            raise AssertionError(job.on_fail)
