"""Tests for support-matrix generation: validation rule, golden file, determinism, CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from policy.manipulation.eval import support_matrix as sm

ROOT = Path(__file__).resolve().parents[4]
GOLDEN = Path(__file__).with_name("golden_support_matrix.md")

MEASURED_ACT = {
    "algorithm": "act",
    "data_source": "scripted",
    "n_demos": 10,
    "n_eval_episodes": 5,
    "successes": 4,
    "success_rate": 0.8,
    "wilson_ci_95": [0.3755, 0.9637],
    "label": "MEASURED",
    "config_hash": "hash-act",
}
MEASURED_BC = {
    "algorithm": "bc",
    "data_source": "scripted",
    "n_demos": 10,
    "n_eval_episodes": 10,
    "successes": 9,
    "success_rate": 0.9,
    "wilson_ci_95": [0.5956, 0.9822],
    "label": "MEASURED",
    "config_hash": "hash-bc",
}
MEASURED_LEG = {
    "algorithm": "leg_policy_v2",
    "data_source": "-",
    "n_demos": 1,
    "n_eval_episodes": 10,
    "successes": 9,
    "success_rate": 0.9,
    "wilson_ci_95": [0.5956, 0.9822],
    "label": "MEASURED",
    "config_hash": "hash-leg",
}
NOT_RUN_CELL = {
    "algorithm": "bc",
    "data_source": "external",
    "n_demos": 10,
    "n_eval_episodes": 10,
    "successes": None,
    "success_rate": None,
    "wilson_ci_95": None,
    "label": "NOT RUN",
    "config_hash": None,
}


def write_cell(directory: Path, cell: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{cell['algorithm']}__{cell['data_source']}__n{cell['n_demos']}__e{cell['n_eval_episodes']}.json"
    (directory / name).write_text(json.dumps(cell, indent=2, sort_keys=True) + "\n")


@pytest.fixture
def synthetic_results(tmp_path):
    results = tmp_path / "results"
    write_cell(results, MEASURED_ACT)
    write_cell(results, MEASURED_BC)
    write_cell(results, MEASURED_LEG)
    write_cell(results, NOT_RUN_CELL)
    contract_flags = tmp_path / "contract.json"
    contract_flags.write_text(json.dumps({"act": True, "bc": False, "leg_policy_v2": True}))
    pinned = tmp_path / "pinned.json"
    pinned.write_text(json.dumps({"act": "hash-act", "bc": "hash-bc", "leg_policy_v2": "hash-leg"}))
    return results, contract_flags, pinned


def test_cell_is_validated_requires_all_three_conditions():
    assert sm.cell_is_validated(MEASURED_BC, contract_passed=True, pinned_config_hash="hash-bc")
    assert not sm.cell_is_validated(MEASURED_BC, contract_passed=False, pinned_config_hash="hash-bc")
    assert not sm.cell_is_validated(NOT_RUN_CELL, contract_passed=True, pinned_config_hash="hash-bc")
    assert not sm.cell_is_validated(MEASURED_BC, contract_passed=True, pinned_config_hash=None)
    assert not sm.cell_is_validated(MEASURED_BC, contract_passed=True, pinned_config_hash="other")
    no_hash = {**MEASURED_BC, "config_hash": None}
    assert not sm.cell_is_validated(no_hash, contract_passed=True, pinned_config_hash="hash-bc")
    bad_counts = dict(MEASURED_BC, successes=11)
    assert not sm.cell_is_validated(bad_counts, contract_passed=True, pinned_config_hash="hash-bc")


def test_initial_matrix_all_not_run_without_results(tmp_path):
    rows = sm.build_matrix_rows(
        skills=["pick_place", "articulated_open"],
        algorithms=["act", "bc"],
        results_dir=tmp_path / "empty",
    )
    assert len(rows) == 2 * 2 * 5 + 2
    assert all(row["status"] == sm.NOT_RUN for row in rows)
    assert {row["component"] for row in rows} >= {"pick_place", "articulated_open", "leg_policy_v2", "place"}


def test_golden_matrix_on_synthetic_results(synthetic_results):
    results, contract_flags, pinned = synthetic_results
    text = sm.render_support_matrix(
        skills=["pick_place", "articulated_open"],
        algorithms=["act", "bc"],
        results_dir=results,
        data_sources=["scripted", "external"],
        contract_flags=contract_flags,
        pinned_configs=pinned,
    )
    assert text == GOLDEN.read_text()


def test_matrix_is_deterministic_under_input_order(synthetic_results):
    results, contract_flags, pinned = synthetic_results
    kwargs = {
        "results_dir": results,
        "data_sources": ["external", "scripted"],
        "contract_flags": contract_flags,
        "pinned_configs": pinned,
    }
    text1 = sm.render_support_matrix(skills=["pick_place", "articulated_open"], algorithms=["act", "bc"], **kwargs)
    text2 = sm.render_support_matrix(skills=["articulated_open", "pick_place"], algorithms=["bc", "act"], **kwargs)
    assert text1 == text2


def test_plain_skill_list_works_without_registry():
    names = sm.load_skill_names(explicit=["pick_place", {"name": "articulated_open"}])
    assert names == ["pick_place", "articulated_open"]


def test_registry_discovery_lists_real_skills():
    names = sm.load_skill_names(skills_root=ROOT / "policy/manipulation/skills")
    assert names == ["articulated_open", "pick_place"]


def test_gen_support_matrix_cli_is_deterministic(synthetic_results, tmp_path):
    results, contract_flags, pinned = synthetic_results
    out = tmp_path / "matrix.md"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "gen_support_matrix.py"),
        "--skills",
        "pick_place",
        "articulated_open",
        "--algorithms",
        "act",
        "bc",
        "--data-sources",
        "scripted",
        "external",
        "--results-dir",
        str(results),
        "--contract-flags",
        str(contract_flags),
        "--pinned-configs",
        str(pinned),
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    first = out.read_text()
    subprocess.run(cmd, check=True, cwd=ROOT)
    assert out.read_text() == first
    assert first == GOLDEN.read_text()


def test_repo_initial_support_matrix_matches_generator():
    # docs/support_matrix.md in the repo is the no-results output (all NOT RUN).
    text = sm.render_support_matrix(
        skills=["articulated_open", "pick_place"],
        algorithms=[
            "act",
            "bc",
            "dagger_student",
            "diffusion_policy",
            "groot",
            "ppo_teacher",
        ],
        results_dir=ROOT / "outputs" / "does_not_exist",
    )
    assert (ROOT / "docs" / "support_matrix.md").read_text() == text
