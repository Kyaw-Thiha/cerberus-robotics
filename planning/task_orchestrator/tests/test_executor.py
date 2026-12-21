"""Executor tests with mock skills and world state: retries, failure classes, recovery, JSONL."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from planning.task_orchestrator.core.skills import (
    FAILURE_CLASSES,
    RECOVERY_ACTIONS,
    ParamValidationError,
    SkillRegistry,
    UnknownSkillError,
    load_registry,
)
from planning.task_orchestrator.executor import (
    LOG_RECORD_FIELDS,
    PreconditionError,
    SkillResult,
    SkillStep,
    TaskExecutor,
)

DEFAULT_CONDITIONS = {
    "robot_upright": True,
    "gripper_empty": True,
    "object_present": True,
    "holding_object": True,
    "object_dropped": False,
    "unreachable": False,
}


class MockWorld:
    def __init__(self, conditions=None, predicate_ok=True):
        self.conditions = {**DEFAULT_CONDITIONS, **(conditions or {})}
        self.predicate_ok = predicate_ok
        self.checked = []
        self.verified = []

    def check(self, condition, **params):
        self.checked.append((condition, params))
        return bool(self.conditions.get(condition, False))

    def verify_predicate(self, name, version, *, step):
        self.verified.append((name, version, step.label))
        if callable(self.predicate_ok):
            return bool(self.predicate_ok(name, version, step))
        return bool(self.predicate_ok)


class MockSkill:
    def __init__(self, name, outcomes=None):
        self.name = name
        self.outcomes = list(outcomes) if outcomes is not None else []
        self.calls = []
        self.recoveries = []

    def run(self, step, world):
        self.calls.append(step)
        if not self.outcomes:
            return SkillResult(True)
        return self.outcomes[min(len(self.calls) - 1, len(self.outcomes) - 1)]

    def recover(self, action, step, world):
        self.recoveries.append((action, step.label))


def chain_steps():
    return [
        SkillStep(stage="navigate_to_counter", skill="navigate", params={"target_id": "counter"}),
        SkillStep(stage="pick_cube", skill="pick", params={"object_id": "cube", "target_id": "counter"}),
        SkillStep(stage="navigate_to_table", skill="navigate", params={"target_id": "table"}),
        SkillStep(stage="place_cube", skill="place", params={"object_id": "cube", "target_id": "plate"}),
    ]


def make_skills(names=("navigate", "pick", "place", "articulated_open"), outcomes=None):
    outcomes = outcomes or {}
    return {n: MockSkill(n, outcomes.get(n)) for n in names}


def test_perfect_skills_give_chain_success_one():
    reg = load_registry()
    skills = make_skills()
    executor = TaskExecutor(reg, skills, MockWorld())
    result = executor.run(chain_steps())
    assert result.success and result.failed_stage is None
    assert [s.success for s in result.stages] == [True, True, True, True]
    assert [s.attempts for s in result.stages] == [1, 1, 1, 1]
    assert len(result.log) == 4
    assert all(r["outcome"] == "success" and r["recovery"] == "none" for r in result.log)
    assert result.stages[0].stage == "navigate_to_counter"


def test_retry_formula_matches_binomial_bound():
    base = load_registry()
    n = 10_000
    rng = np.random.default_rng(20261221)
    for p, retries in ((0.7, 1), (0.5, 2), (0.9, 0)):
        spec = replace(
            base["pick"],
            max_retries=retries,
            timeout_s=1e9,
            preconditions=(),
            recoverable_failures=("timeout",),
        )
        reg = SkillRegistry({"pick": spec})

        class BernoulliSkill:
            name = "pick"

            def run(self, step, world, p=p):
                ok = rng.random() < p
                return SkillResult(ok, failure_class=None if ok else "timeout")

        executor = TaskExecutor(reg, {"pick": BernoulliSkill()}, MockWorld())
        step = [SkillStep(stage="pick", skill="pick", params={"object_id": "cube", "target_id": "plate"})]
        successes = sum(1 for _ in range(n) if executor.run(step).success)
        expected = 1.0 - (1.0 - p) ** (retries + 1)
        std = math.sqrt(expected * (1.0 - expected) / n)
        assert abs(successes / n - expected) <= 3.0 * std


def test_fall_aborts_without_retry(tmp_path):
    reg = load_registry()
    skills = make_skills(outcomes={"pick": [SkillResult(False, failure_class="fall")]})
    log_path = tmp_path / "attempts.jsonl"
    result = TaskExecutor(reg, skills, MockWorld(), log_path=log_path).run(chain_steps()[1:2])
    assert not result.success and result.failed_stage == "pick_cube"
    assert result.failure_class == "fall"
    assert skills["pick"].calls and len(skills["pick"].calls) == 1
    assert skills["pick"].recoveries == []
    assert result.log[-1]["failure_class"] == "fall" and result.log[-1]["recovery"] == "abort"
    assert len(log_path.read_text().splitlines()) == 1


def test_fall_retries_when_marked_recoverable():
    base = load_registry()
    spec = replace(base["pick"], recoverable_failures=(*base["pick"].recoverable_failures, "fall"))
    reg = SkillRegistry({"pick": spec})
    skills = make_skills(("pick",), outcomes={"pick": [
        SkillResult(False, failure_class="fall"), SkillResult(True),
    ]})
    step = [SkillStep(stage="pick_cube", skill="pick", params={"object_id": "cube", "target_id": "counter"})]
    result = TaskExecutor(reg, skills, MockWorld()).run(step)
    assert result.success and result.stages[0].attempts == 2
    assert skills["pick"].recoveries == [("retry_reapproach", "pick_cube")]
    assert result.log[0]["failure_class"] == "fall" and result.log[0]["recovery"] == "retry_reapproach"


def test_timeout_retries_and_recovers():
    reg = load_registry()
    skills = make_skills(outcomes={"pick": [
        SkillResult(False, timed_out=True), SkillResult(True),
    ]})
    step = [SkillStep(stage="pick_cube", skill="pick", params={"object_id": "cube", "target_id": "counter"})]
    result = TaskExecutor(reg, skills, MockWorld()).run(step)
    assert result.success and result.stages[0].attempts == 2
    assert [r["failure_class"] for r in result.log] == ["timeout", None]
    assert result.log[0]["recovery"] == "retry_reapproach"
    assert skills["pick"].recoveries == [("retry_reapproach", "pick_cube")]


def test_timeout_error_exception_classifies_as_timeout():
    reg = load_registry()

    class SlowSkill(MockSkill):
        def run(self, step, world):
            self.calls.append(step)
            if len(self.calls) == 1:
                raise TimeoutError("exceeded")
            return SkillResult(True)

    skills = {"pick": SlowSkill("pick")}
    step = [SkillStep(stage="pick_cube", skill="pick", params={"object_id": "cube", "target_id": "counter"})]
    result = TaskExecutor(reg, skills, MockWorld()).run(step)
    assert result.success and result.stages[0].attempts == 2
    assert result.log[0]["failure_class"] == "timeout"


def test_duration_over_timeout_is_a_timeout_attempt():
    reg = load_registry()
    ticks = iter([0.0, 31.0, 31.0, 32.0])
    skills = make_skills(outcomes={"pick": [SkillResult(True), SkillResult(True)]})
    step = [SkillStep(stage="pick_cube", skill="pick", params={"object_id": "cube", "target_id": "counter"})]
    result = TaskExecutor(reg, skills, MockWorld(), clock=lambda: next(ticks)).run(step)
    assert result.success and result.stages[0].attempts == 2
    assert result.log[0]["failure_class"] == "timeout" and result.log[0]["duration_s"] == 31.0


def test_navigation_unreachable_replans_then_retries():
    reg = load_registry()
    skills = make_skills(outcomes={"navigate": [
        SkillResult(False, failure_class="unreachable"), SkillResult(True),
    ]})
    step = [SkillStep(stage="navigate_to_table", skill="navigate", params={"target_id": "table"})]
    result = TaskExecutor(reg, skills, MockWorld()).run(step)
    assert result.success and result.stages[0].attempts == 2
    assert result.log[0]["recovery"] == "replan_navigation"
    assert skills["navigate"].recoveries == [("replan_navigation", "navigate_to_table")]


def test_postcondition_failure_is_classified_and_predicate_is_checked():
    reg = load_registry()
    world = MockWorld(predicate_ok=False)
    skills = make_skills(outcomes={"pick": [SkillResult(True), SkillResult(True)]})
    step = [SkillStep(stage="pick_cube", skill="pick", params={"object_id": "cube", "target_id": "counter"})]
    result = TaskExecutor(reg, skills, world).run(step)
    assert not result.success
    assert result.failure_class == "partial"
    assert result.stages[0].attempts == 2
    assert world.verified[0] == ("pick_place_success", "pick_place_strict_v1", "pick_cube")


def test_unknown_skill_and_bad_params_rejected_before_execution(tmp_path):
    reg = load_registry()
    log_path = tmp_path / "attempts.jsonl"
    skills = make_skills()
    world = MockWorld()
    executor = TaskExecutor(reg, skills, world, log_path=log_path)
    with pytest.raises(UnknownSkillError):
        executor.run([SkillStep(skill="teleport", params={})])
    with pytest.raises(ParamValidationError):
        executor.run([SkillStep(skill="pick", params={"target_id": "counter"})])
    assert all(not s.calls for s in skills.values())
    assert not log_path.exists()


def test_unmet_precondition_rejected_before_execution(tmp_path):
    reg = load_registry()
    log_path = tmp_path / "attempts.jsonl"
    skills = make_skills()
    world = MockWorld(conditions={"gripper_empty": False})
    executor = TaskExecutor(reg, skills, world, log_path=log_path)
    step = [SkillStep(stage="pick_cube", skill="pick", params={"object_id": "cube", "target_id": "counter"})]
    with pytest.raises(PreconditionError, match="gripper_empty"):
        executor.run(step)
    assert skills["pick"].calls == []
    assert ("object_present", {"object_id": "cube"}) not in world.checked
    assert not log_path.exists()


def test_jsonl_log_schema_is_stable(tmp_path):
    reg = load_registry()
    skills = make_skills(outcomes={"navigate": [SkillResult(False, failure_class="timeout"), SkillResult(True)]})
    log_path = tmp_path / "attempts.jsonl"
    result = TaskExecutor(reg, skills, MockWorld(), log_path=log_path).run(chain_steps())
    assert result.success
    lines = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert lines == result.log and len(lines) == 5
    for record in lines:
        assert set(record) == LOG_RECORD_FIELDS
        assert isinstance(record["stage"], str) and record["stage"]
        assert isinstance(record["skill"], str) and record["skill"]
        assert isinstance(record["attempt"], int) and record["attempt"] >= 1
        assert record["outcome"] in ("success", "failure")
        assert record["failure_class"] is None or record["failure_class"] in FAILURE_CLASSES
        assert isinstance(record["duration_s"], float) and record["duration_s"] >= 0.0
        assert record["recovery"] in ("none", *RECOVERY_ACTIONS)
    assert lines[0]["attempt"] == 1 and lines[0]["outcome"] == "failure"
    assert lines[1]["attempt"] == 2 and lines[1]["outcome"] == "success"
