"""Table backend tests: 30-instruction test set, templates/regex, step limit, rejection."""

from __future__ import annotations

import json

from planning.task_orchestrator.planner.core.table_backend import (
    TablePlanner,
    split_clauses,
)
from planning.task_orchestrator.planner.core.types import LanguagePlanner


def _steps_dict(result):
    return [{"skill": s.skill, "params": s.params} for s in result.steps]


def test_is_language_planner_protocol(planner_cfg):
    planner = TablePlanner(planner_cfg)
    assert isinstance(planner, LanguagePlanner)
    assert planner.name == "table"


def test_valid_20_instructions_exact_match(planner_cfg, scene, skills, entries):
    planner = TablePlanner(planner_cfg)
    valid = [e for e in entries if not e["expected"]["rejected"]]
    rejected = [e for e in entries if e["expected"]["rejected"]]
    assert len(valid) == 20 and len(rejected) == 10
    assert sum(1 for e in valid if e["category"] == "chain_a") == 10
    assert sum(1 for e in valid if e["category"] == "chain_b") == 10
    exact = 0
    for entry in valid:
        result = planner.plan(entry["instruction"], scene, skills)
        assert not result.rejected, (entry["id"], result.reasons)
        assert result.reasons == ()
        assert _steps_dict(result) == entry["expected"]["steps"], entry["id"]
        exact += 1
    assert exact / len(valid) == 1.0
    assert exact / len(valid) >= 0.9


def test_invalid_10_instructions_rejected_with_reasons(planner_cfg, scene, skills, entries):
    planner = TablePlanner(planner_cfg)
    invalid = [e for e in entries if e["expected"]["rejected"]]
    for entry in invalid:
        result = planner.plan(entry["instruction"], scene, skills)
        assert result.rejected, entry["id"]
        reasons_text = " ".join(result.reasons)
        needle = entry["expected"]["reason_contains"]
        assert needle in reasons_text, (entry["id"], needle, result.reasons)


def test_split_clauses_filler_and_punctuation():
    clauses = split_clauses("First go to the counter. Next pick the cube; then move to the table, finally place the cube on the plate.")
    assert clauses == [
        "go to the counter", "pick the cube", "move to the table", "place the cube on the plate",
    ]
    assert split_clauses("Please go to the drawer and open the drawer, then open the drawer please") == [
        "go to the drawer", "open the drawer", "open the drawer",
    ]
    assert split_clauses(" , . ; ") == []


def test_empty_and_unrecognized_clause_rejected(planner_cfg, scene, skills):
    planner = TablePlanner(planner_cfg)
    for instruction in ("", "   "):
        result = planner.plan(instruction, scene, skills)
        assert result.rejected and any("empty instruction" in r for r in result.reasons)
    result = planner.plan("Do a backflip at the counter.", scene, skills)
    assert result.rejected
    assert any("unrecognized clause" in r for r in result.reasons)


def test_unknown_object_place_emitted_then_validated(planner_cfg, scene, skills):
    planner = TablePlanner(planner_cfg)
    result = planner.plan("Navigate to the balcony and pick up the wrench.", scene, skills)
    assert result.rejected
    text = " ".join(result.reasons)
    assert "unknown place id 'balcony'" in text
    assert "unknown object id 'wrench'" in text
    assert [s.skill for s in result.steps] == ["navigate", "pick"]


def test_step_limit_from_config(planner_cfg, scene, skills, entries):
    cfg = dict(planner_cfg, max_steps=3)
    planner = TablePlanner(cfg)
    chain_a = next(e for e in entries if e["id"] == "A01")
    result = planner.plan(chain_a["instruction"], scene, skills)
    assert result.rejected and any("exceeds max_steps 3" in r for r in result.reasons)
    planner_ok = TablePlanner(dict(planner_cfg, max_steps=4))
    assert not planner_ok.plan(chain_a["instruction"], scene, skills).rejected


def test_clause_order_matters_for_place_before_pick(planner_cfg, scene, skills):
    planner = TablePlanner(planner_cfg)
    result = planner.plan("Place the cube on the plate, then pick up the cube.", scene, skills)
    assert result.rejected and any("place before pick" in r for r in result.reasons)
    result = planner.plan("Pick up the cube, then place the cube on the plate.", scene, skills)
    assert not result.rejected, result.reasons
    assert [s.skill for s in result.steps] == ["pick", "place"]


def test_table_trace_does_not_require_ros(planner_cfg, scene, skills):
    result = TablePlanner(planner_cfg).plan("Pick up the sponge.", scene, skills)
    assert result.rejected and any("container 'drawer' is closed" in r for r in result.reasons)
    assert json.loads(json.dumps(result.to_dict()))["rejected"] is True
