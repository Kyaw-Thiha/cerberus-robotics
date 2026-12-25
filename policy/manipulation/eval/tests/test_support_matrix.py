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
    # combos only (no YAML pending/measured evidence): every row NOT RUN
    config = sm.load_combinations_config(ROOT / "policy" / "manipulation" / "eval" / "support_matrix.yaml")
    combos_only = {"combinations": config["combinations"]}
    rows = sm.build_matrix_rows(
        skills=["pick_place", "articulated_open"],
        algorithms=["act", "bc", "diffusion_policy", "groot", "ppo_teacher", "dagger_student"],
        results_dir=tmp_path / "empty",
        combinations_config=combos_only,
    )
    # pick_place x 4 (bc/act/dp/groot) x 5 + articulated_open x 2 (ppo/dagger) x 5 + 2 extra
    assert len(rows) == 32
    assert all(row["status"] == sm.NOT_RUN for row in rows)
    assert {row["component"] for row in rows} >= {"pick_place", "articulated_open", "leg_policy_v2", "place"}
    assert not any(r["component"] == "articulated_open" and r["algorithm"] == "act" for r in rows)
    assert not any(r["component"] == "pick_place" and r["algorithm"] == "ppo_teacher" for r in rows)
    all_rows = sm.build_matrix_rows(
        skills=["pick_place", "articulated_open"],
        algorithms=["act", "bc"],
        results_dir=tmp_path / "empty",
        combinations_config=None,
    )
    assert len(all_rows) == 2 * 2 * 5 + 2


def test_repo_config_records_s19_measured_and_not_solved_rows(tmp_path):
    rows = sm.build_matrix_rows(
        skills=["pick_place", "articulated_open"],
        algorithms=["act", "bc", "diffusion_policy", "groot", "ppo_teacher", "dagger_student"],
        results_dir=tmp_path / "empty",
    )
    assert len(rows) == 49
    by_key = {
        (row["component"], row["algorithm"], row["data_source"], row["variant"]): row for row in rows
    }
    variants = {(r["component"], r["algorithm"], r["variant"]) for r in rows if r["variant"] != "-"}
    assert variants == {
        ("pick_place", "act", "obs_variant=vision"),
        ("pick_place", "act", "obs_variant=privileged"),
        ("pick_place", "diffusion_policy", "obs_variant=vision"),
        ("pick_place", "diffusion_policy", "obs_variant=privileged"),
        ("articulated_open", "ppo_teacher", "recipe=lab"),
        ("articulated_open", "act", "obs_variant=vision"),
        ("articulated_open", "scripted_expert", "drawer_expert"),
        ("articulated_open", "ppo_teacher", "recipe=lab,checkpoint=it300"),
        ("articulated_open", "ppo_teacher", "recipe=lab,base_mode=free"),
        ("articulated_open", "act", "obs_variant=vision,teacher=it300"),
        ("articulated_open", "act", "obs_variant=vision,base_mode=free,leg=v2.1"),
        ("carry_test", "-", "attached_cube,v2_legs"),
        ("pick_place", "act", "temporal_ensemble_coeff=0.01"),
        ("pick_place", "act", "dart_noise=0.005"),
        ("pick_place", "act", "base_mode=free"),
    }
    assert all(row["status"] != sm.VALIDATED for row in rows)
    assert by_key[("pick_place", "act", "scripted", "-")]["status"] == "SUPERSEDED"
    assert by_key[("pick_place", "diffusion_policy", "scripted", "-")]["status"] == "SUPERSEDED"
    assert by_key[("pick_place", "act", "scripted", "obs_variant=vision")]["status"] == "MEASURED"
    assert "13/50" in by_key[("pick_place", "act", "scripted", "obs_variant=vision")]["evidence"]
    assert "pre-settle" in by_key[("pick_place", "act", "scripted", "obs_variant=vision")]["evidence"]
    assert by_key[("pick_place", "act", "scripted", "obs_variant=privileged")]["status"] == "MEASURED"
    assert "22/50" in by_key[("pick_place", "act", "scripted", "obs_variant=privileged")]["evidence"]
    assert by_key[("pick_place", "diffusion_policy", "scripted", "obs_variant=vision")]["status"] == sm.NOT_RUN
    assert by_key[("articulated_open", "ppo_teacher", "scripted", "recipe=lab")]["status"] == "MEASURED"
    assert "184/256" in by_key[("articulated_open", "ppo_teacher", "scripted", "recipe=lab")]["evidence"]
    assert "110 logged iterations" in by_key[("articulated_open", "ppo_teacher", "scripted", "recipe=lab")]["evidence"]
    teacher_it300 = by_key[("articulated_open", "ppo_teacher", "scripted", "recipe=lab,checkpoint=it300")]
    assert teacher_it300["status"] == "MEASURED"
    assert "256/256" in teacher_it300["evidence"] and "selection-biased" in teacher_it300["evidence"]
    assert "fresh seeds NOT RUN" in teacher_it300["evidence"]
    student = by_key[("articulated_open", "act", "rl_teacher", "obs_variant=vision")]
    assert student["status"] == "MEASURED"
    assert "25/50" in student["evidence"] and "42/50" in student["evidence"]
    assert "UNEXPLAINED" in student["evidence"]
    student_it300 = by_key[("articulated_open", "act", "rl_teacher", "obs_variant=vision,teacher=it300")]
    assert student_it300["status"] == "MEASURED"
    assert "14/50" in student_it300["evidence"] and "19/50" in student_it300["evidence"]
    assert by_key[("articulated_open", "scripted_expert", "scripted", "drawer_expert")]["status"] == "NOT SOLVED"
    assert "0/11" in by_key[("articulated_open", "scripted_expert", "scripted", "drawer_expert")]["evidence"]
    leg = by_key[("leg_policy_v2", "-", "-", "-")]
    assert leg["status"] == "FAILED"
    assert "190/256" in leg["evidence"] and "184/256" in leg["evidence"] and "52/64" in leg["evidence"]
    v21 = by_key[("leg_policy_v2_1_candidate", "-", "-", "-")]
    assert v21["status"] == "NOT ACCEPTED"
    assert "196/256" in v21["evidence"] and "190/256" in v21["evidence"]
    assert "v2 stays candidate" in v21["evidence"]
    carry = by_key[("carry_test", "-", "-", "attached_cube,v2_legs")]
    assert carry["status"] == "NOT VALIDATED" and "0.812" in carry["evidence"]
    temporal = by_key[("pick_place", "act", "scripted", "temporal_ensemble_coeff=0.01")]
    assert temporal["status"] == "NOT VALID" and "0/50" in temporal["evidence"]
    dart = by_key[("pick_place", "act", "scripted", "dart_noise=0.005")]
    assert dart["status"] == sm.NOT_RUN and "demos recorded" in dart["evidence"]
    assert by_key[("pick_place", "act", "scripted", "base_mode=free")]["status"] == sm.NOT_RUN
    integrated = by_key[("articulated_open", "act", "rl_teacher", "obs_variant=vision,base_mode=free,leg=v2.1")]
    assert integrated["status"] == sm.NOT_RUN


def test_golden_matrix_on_synthetic_results(synthetic_results):
    results, contract_flags, pinned = synthetic_results
    text = sm.render_support_matrix(
        skills=["pick_place", "articulated_open"],
        algorithms=["act", "bc"],
        results_dir=results,
        data_sources=["scripted", "external"],
        contract_flags=contract_flags,
        pinned_configs=pinned,
        combinations_config=None,
    )
    assert text == GOLDEN.read_text()


def test_matrix_is_deterministic_under_input_order(synthetic_results):
    results, contract_flags, pinned = synthetic_results
    kwargs = {
        "results_dir": results,
        "data_sources": ["external", "scripted"],
        "contract_flags": contract_flags,
        "pinned_configs": pinned,
        "combinations_config": None,
    }
    text1 = sm.render_support_matrix(skills=["pick_place", "articulated_open"], algorithms=["act", "bc"], **kwargs)
    text2 = sm.render_support_matrix(skills=["articulated_open", "pick_place"], algorithms=["bc", "act"], **kwargs)
    assert text1 == text2


def test_plain_skill_list_works_without_registry():
    names = sm.load_skill_names(explicit=["pick_place", {"name": "articulated_open"}])
    assert names == ["pick_place", "articulated_open"]


def test_registry_discovery_lists_real_skills():
    names = sm.load_skill_names(skills_root=ROOT / "policy/manipulation/skills")
    assert names == ["articulated_open", "counter_pick", "floor_pick", "pick_place"]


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
        "--all-combos",
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    first = out.read_text()
    subprocess.run(cmd, check=True, cwd=ROOT)
    assert out.read_text() == first
    assert first == GOLDEN.read_text()


def test_repo_initial_support_matrix_matches_generator():
    # docs/support_matrix.md in the repo is the no-results output (all NOT RUN) with adapter contract
    # checks fed in, so it says "no MEASURED reference run; no pinned config hash" (never "contract test not passed").
    algorithms = [
        "act",
        "bc",
        "dagger_student",
        "diffusion_policy",
        "groot",
        "ppo_teacher",
    ]
    text = sm.render_support_matrix(
        skills=["articulated_open", "pick_place"],
        algorithms=algorithms,
        results_dir=ROOT / "outputs" / "does_not_exist",
        contract_flags=sm.adapter_contract_checks(algorithms),
    )
    assert (ROOT / "docs" / "support_matrix.md").read_text() == text


def test_allowed_combinations_config_filters_noise():
    config = sm.load_combinations_config(ROOT / "policy" / "manipulation" / "eval" / "support_matrix.yaml")
    combos = sm.allowed_combinations(config)
    assert ("pick_place", "act", "scripted") in combos
    assert ("pick_place", "groot", "mimic") in combos
    assert ("articulated_open", "ppo_teacher", "scripted") in combos
    assert ("articulated_open", "dagger_student", "external") in combos
    assert ("articulated_open", "act", "scripted") not in combos
    assert ("pick_place", "ppo_teacher", "scripted") not in combos
    assert len(combos) == 4 * 5 + 2 * 5
    filtered = sm.allowed_combinations(config, skills=["pick_place"], algorithms=["bc", "groot"], data_sources=["scripted"])
    assert filtered == [
        ("pick_place", "bc", "scripted"),
        ("pick_place", "groot", "scripted"),
    ]


def test_combinations_config_rejects_unknown_algorithm_or_source(tmp_path):
    with pytest.raises(ValueError, match="unknown algorithm"):
        sm.load_combinations_config(
            {"combinations": [{"skills": ["pick_place"], "algorithms": ["nope"], "data_sources": ["scripted"]}]}
        )
    with pytest.raises(ValueError, match="unknown data_source"):
        sm.load_combinations_config(
            {"combinations": [{"skills": ["pick_place"], "algorithms": ["act"], "data_sources": ["bogus"]}]}
        )
    with pytest.raises(ValueError, match="combinations"):
        sm.load_combinations_config({"nope": []})
    with pytest.raises(ValueError, match="pending_rows"):
        sm.load_combinations_config(
            {
                "combinations": [{"skills": ["pick_place"], "algorithms": ["act"], "data_sources": ["scripted"]}],
                "pending_rows": [{"component": "pick_place", "algorithm": "act"}],
            }
        )


JUNIT_XML = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" tests="5" failures="1" errors="1" skipped="1">
  <testcase classname="policy.manipulation.algorithms.tests.test_algorithm_contract" name="test_x[act]"/>
  <testcase classname="policy.manipulation.algorithms.act.tests.test_act_package" name="test_act_package"/>
  <testcase classname="policy.manipulation.algorithms.tests.test_algorithm_contract" name="test_x[bc]">
    <failure message="boom">trace</failure>
  </testcase>
  <testcase classname="policy.manipulation.algorithms.diffusion_policy.tests.test_diffusion_policy_package" name="test_dp">
    <error message="err">trace</error>
  </testcase>
  <testcase classname="policy.manipulation.algorithms.tests.test_algorithm_contract" name="test_x[groot]">
    <skipped message="skip"/>
  </testcase>
</testsuite></testsuites>
"""


def test_junitxml_contract_flags(tmp_path):
    xml = tmp_path / "junit.xml"
    xml.write_text(JUNIT_XML)
    cases = sm.parse_pytest_junitxml(xml)
    assert len(cases) == 5
    assert [c["outcome"] for c in cases] == ["passed", "passed", "failed", "error", "skipped"]
    flags = sm.contract_flags_from_junitxml(xml, ["act", "bc", "diffusion_policy", "groot", "ppo_teacher"])
    assert flags == {
        "act": True,
        "bc": False,
        "diffusion_policy": False,
        "groot": False,
        "ppo_teacher": False,
    }
    assert sm.load_contract_flags(xml, algorithms=["act", "bc"]) == {"act": True, "bc": False}


def test_adapter_contract_checks_pass_for_all_builtins():
    flags = sm.adapter_contract_checks()
    assert set(flags) == set(sm.available_algorithms())
    assert all(flags.values()), flags


def test_cli_feeds_contract_flags_and_filters_combos(tmp_path):
    xml = tmp_path / "junit.xml"
    xml.write_text(JUNIT_XML)
    results = tmp_path / "results"
    write_cell(results, MEASURED_ACT)
    out = tmp_path / "matrix.md"
    config = sm.load_combinations_config(ROOT / "policy" / "manipulation" / "eval" / "support_matrix.yaml")
    combos_cfg = tmp_path / "combos.yaml"
    combos_cfg.write_text(json.dumps({"combinations": config["combinations"]}))
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "gen_support_matrix.py"),
        "--skills",
        "pick_place",
        "articulated_open",
        "--algorithms",
        "act",
        "bc",
        "ppo_teacher",
        "--data-sources",
        "scripted",
        "--contract-flags",
        str(xml),
        "--results-dir",
        str(results),
        "--combinations-config",
        str(combos_cfg),
        "--out",
        str(out),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)
    text = out.read_text()
    # act passed the contract check -> no "contract test not passed" on act rows
    act_row = next(line for line in text.splitlines() if line.startswith("| pick_place | act | scripted |"))
    assert "contract test not passed" not in act_row
    assert "no pinned config hash" in act_row
    # bc failed in XML
    bc_row = next(line for line in text.splitlines() if line.startswith("| pick_place | bc | scripted |"))
    assert "contract test not passed" in bc_row
    # ppo_teacher is allowed only for articulated_open, not pick_place
    assert "| pick_place | ppo_teacher |" not in text
    assert "| articulated_open | ppo_teacher | scripted |" in text
    assert "| articulated_open | act |" not in text
