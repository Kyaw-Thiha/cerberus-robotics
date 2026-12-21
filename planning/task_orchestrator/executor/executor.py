"""Execute chain steps with precondition checks, retries, failure classification and a JSONL log.

Skills are objects implementing the ``Skill`` protocol (mocks in tests, simulator-backed adapters on the box);
the world is a ``WorldState`` object exposing precondition checks and strict-predicate verification.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from planning.task_orchestrator.core.skills import (
    FAILURE_CLASSES,
    SkillRegistry,
    SkillSpec,
    UnknownSkillError,
    validate_params,
)

LOG_RECORD_FIELDS: frozenset[str] = frozenset({
    "stage", "skill", "attempt", "outcome", "failure_class", "duration_s", "recovery",
})


class PreconditionError(RuntimeError):
    """A step's precondition is false in the current world state; rejected before running the skill."""


class WorldState(Protocol):
    """World-state interface: precondition checks and strict success predicates."""

    def check(self, condition: str, **params: Any) -> bool: ...

    def verify_predicate(self, name: str, version: str, *, step: SkillStep) -> bool: ...


@dataclass(frozen=True)
class SkillStep:
    """One stage of a chain: registry skill name, validated params and a log stage label."""

    skill: str
    params: dict[str, Any] = field(default_factory=dict)
    stage: str | None = None

    @property
    def label(self) -> str:
        return self.stage or self.skill


@dataclass
class SkillResult:
    """Outcome returned by a skill attempt; failure_class is set explicitly or inferred by the executor."""

    success: bool
    failure_class: str | None = None
    timed_out: bool = False
    started: bool = True
    detail: str = ""

    def __post_init__(self) -> None:
        if self.failure_class is not None and self.failure_class not in FAILURE_CLASSES:
            raise ValueError(f"unknown failure class {self.failure_class!r}; allowed: {list(FAILURE_CLASSES)}")


class Skill(Protocol):
    """Skill object: ``run`` attempts the step; optional ``recover`` applies the registry recovery action."""

    name: str

    def run(self, step: SkillStep, world: WorldState) -> SkillResult: ...


@dataclass
class StageResult:
    stage: str
    skill: str
    success: bool
    attempts: int
    failure_class: str | None
    recovery: str | None


@dataclass
class ExecutionResult:
    success: bool
    stages: list[StageResult] = field(default_factory=list)
    failed_stage: str | None = None
    failure_class: str | None = None
    log: list[dict[str, Any]] = field(default_factory=list)


def resolve_precondition_params(params: Mapping[str, Any], step: SkillStep) -> dict[str, Any]:
    """Substitute ``$name`` placeholders in precondition params from the step params."""
    out = {}
    for key, value in params.items():
        if isinstance(value, str) and value.startswith("$"):
            out[key] = step.params.get(value[1:])
        else:
            out[key] = value
    return out


def classify_failure(result: SkillResult, world: WorldState, step: SkillStep) -> str:
    """Map a failed attempt onto one of the six pre-registered failure classes."""
    if result.failure_class is not None:
        return result.failure_class
    if result.timed_out:
        return "timeout"
    if not result.started:
        return "not_started"
    if not world.check("robot_upright"):
        return "fall"
    object_id = step.params.get("object_id")
    if world.check("object_dropped", object_id=object_id):
        return "dropped_object"
    if world.check("unreachable", target_id=step.params.get("target_id"), pose=step.params.get("pose")):
        return "unreachable"
    return "partial"


def _postconditions_hold(spec: SkillSpec, step: SkillStep, world: WorldState) -> bool:
    return all(world.verify_predicate(p.name, p.version, step=step) for p in spec.postconditions)


def _recovery_action(spec: SkillSpec, step: SkillStep, failure_class: str) -> str:
    if failure_class == "fall" and "fall" not in spec.recoverable_failures:
        return "abort"
    if failure_class not in spec.recoverable_failures:
        return "abort"
    if spec.max_retries == 0:
        return "abort"
    if step.skill == "navigate":
        return "replan_navigation"
    return "retry_reapproach"


class TaskExecutor:
    """Runs an ordered step list; stops at the first stage whose retries are exhausted or aborted."""

    def __init__(self, registry: SkillRegistry, skills: Mapping[str, Skill], world: WorldState,
                 log_path: str | Path | None = None, clock: Callable[[], float] | None = None):
        self.registry = registry
        self.skills = skills
        self.world = world
        self.log_path = Path(log_path) if log_path is not None else None
        self.clock = clock or time.perf_counter

    def _write_log(self, record: dict[str, Any], handle: Any | None) -> None:
        line = json.dumps(record, sort_keys=True)
        if handle is not None:
            handle.write(line + "\n")
            handle.flush()

    def _validate_steps(self, steps: Sequence[SkillStep]) -> list[SkillSpec]:
        specs: list[SkillSpec] = []
        for step in steps:
            spec = self.registry[step.skill]
            validate_params(spec.params, step.params)
            if step.skill not in self.skills:
                raise UnknownSkillError(f"no skill object registered for {step.skill!r}")
            specs.append(spec)
        return specs

    def _check_preconditions(self, spec: SkillSpec, step: SkillStep) -> None:
        for pre in spec.preconditions:
            if not self.world.check(pre.name, **resolve_precondition_params(pre.params, step)):
                raise PreconditionError(
                    f"stage {step.label!r}: precondition {pre.name!r} is not satisfied in the world state"
                )

    def run(self, steps: Sequence[SkillStep]) -> ExecutionResult:
        specs = self._validate_steps(steps)
        result = ExecutionResult(success=True)
        handle: Any | None = None

        def log(record: dict[str, Any]) -> None:
            nonlocal handle
            result.log.append(record)
            if self.log_path is not None:
                if handle is None:
                    handle = self.log_path.open("a", encoding="utf-8")
                self._write_log(record, handle)

        try:
            for step, spec in zip(steps, specs):
                self._check_preconditions(spec, step)
                skill = self.skills[step.skill]
                stage = StageResult(stage=step.label, skill=step.skill, success=False, attempts=0,
                                    failure_class=None, recovery=None)
                result.stages.append(stage)
                max_attempts = spec.max_retries + 1
                for attempt in range(1, max_attempts + 1):
                    stage.attempts = attempt
                    start = self.clock()
                    try:
                        outcome = skill.run(step, self.world)
                    except TimeoutError as exc:
                        outcome = SkillResult(False, failure_class="timeout", timed_out=True, detail=str(exc))
                    duration = round(max(0.0, self.clock() - start), 6)
                    timed_out = duration > spec.timeout_s
                    if timed_out and outcome.success:
                        outcome = SkillResult(False, failure_class="timeout", timed_out=True,
                                              detail=f"duration {duration}s > timeout_s {spec.timeout_s}")
                    ok = bool(outcome.success) and _postconditions_hold(spec, step, self.world)
                    if ok:
                        record = {
                            "stage": step.label, "skill": step.skill, "attempt": attempt,
                            "outcome": "success", "failure_class": None, "duration_s": duration,
                            "recovery": "none",
                        }
                        log(record)
                        stage.success = True
                        stage.failure_class = None
                        stage.recovery = None
                        break
                    failure_class = "timeout" if timed_out else classify_failure(outcome, self.world, step)
                    if attempt < max_attempts:
                        recovery = _recovery_action(spec, step, failure_class)
                    else:
                        recovery = "abort"
                    record = {
                        "stage": step.label, "skill": step.skill, "attempt": attempt,
                        "outcome": "failure", "failure_class": failure_class, "duration_s": duration,
                        "recovery": recovery,
                    }
                    log(record)
                    stage.failure_class = failure_class
                    stage.recovery = recovery
                    if recovery != "abort" and attempt < max_attempts:
                        recover = getattr(skill, "recover", None)
                        if callable(recover):
                            recover(recovery, step, self.world)
                        continue
                    result.success = False
                    result.failed_stage = step.label
                    result.failure_class = failure_class
                    return result
        finally:
            if handle is not None:
                handle.close()
        return result
