"""Scoring tests: exact match, validity rate, rejection precision, CLI for table and recorded llm fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from planning.task_orchestrator.planner.core.scoring import score_planner
from planning.task_orchestrator.planner.core.table_backend import TablePlanner

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / "scripts" / "score_planner.py"


def _run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)


def test_score_table_core_stats(planner_cfg, scene, skills, entries):
    planner = TablePlanner(planner_cfg)
    summary = score_planner(planner, entries, scene, skills, backend="table", max_steps=planner_cfg["max_steps"])
    assert summary.n_total == 30 and summary.n_valid == 20 and summary.n_reject == 10
    assert summary.valid_exact == 20 and summary.overall_exact == 30
    assert summary.exact_match_valid == 1.0 and summary.exact_match_valid >= 0.9
    assert summary.exact_match_overall == 1.0
    assert summary.validity_rate == 1.0 and summary.validity_count == 30
    assert summary.flagged_outputs == 10 and summary.true_reject_flags == 10
    assert summary.rejection_precision == 1.0 and summary.rejection_recall == 1.0
    payload = summary.to_dict(include_cases=True)
    assert len(payload["cases"]) == 30
    assert "cases" not in summary.to_dict()
    case = next(c for c in payload["cases"] if c["id"] == "R09")
    assert case["expected_rejected"] is True and case["rejected"] is True and case["exact"] is True


def test_score_planner_cli_table():
    proc = _run_cli("--backend", "table", "--details")
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["backend"] == "table"
    assert data["n_total"] == 30 and data["n_valid"] == 20 and data["n_reject"] == 10
    assert data["valid_exact"] == 20
    assert data["exact_match_valid"] >= 0.9
    assert data["exact_match_overall"] == 1.0
    assert data["validity_rate"] == 1.0
    assert data["rejection_precision"] == 1.0 and data["rejection_recall"] == 1.0
    assert len(data["cases"]) == 30
    summary_proc = _run_cli("--backend", "table")
    assert summary_proc.returncode == 0 and "cases" not in json.loads(summary_proc.stdout)


def test_score_planner_cli_llm_fixtures(fixtures_dir):
    proc = _run_cli("--backend", "llm", "--fixtures", str(fixtures_dir / "llm" / "recorded_outputs.json"))
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["backend"] == "llm"
    assert data["n_total"] == 6 and data["n_valid"] == 5 and data["n_reject"] == 1
    assert data["valid_exact"] == 2 and data["overall_exact"] == 3
    assert data["exact_match_valid"] == pytest.approx(2 / 5)
    assert data["exact_match_overall"] == pytest.approx(3 / 6)
    assert data["validity_count"] == 3 and data["validity_rate"] == pytest.approx(3 / 6)
    assert data["flagged_outputs"] == 4 and data["true_reject_flags"] == 1
    assert data["rejection_precision"] == pytest.approx(0.25)
    assert data["rejection_recall"] == 1.0


def test_score_planner_cli_llm_requires_fixtures():
    proc = _run_cli("--backend", "llm")
    assert proc.returncode != 0
    assert "--fixtures" in proc.stderr
