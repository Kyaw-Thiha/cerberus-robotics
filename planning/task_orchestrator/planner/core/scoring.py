"""Planner scoring: exact match, validity rate and rejection precision over an instruction test set."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from planning.task_orchestrator.core.skills import SkillRegistry
from planning.task_orchestrator.planner.core.scene import SceneGraph
from planning.task_orchestrator.planner.core.types import StepList
from planning.task_orchestrator.planner.core.validator import StepListValidator


@dataclass(frozen=True)
class CaseScore:
    id: str
    category: str
    expected_rejected: bool
    rejected: bool
    flagged: bool
    exact: bool
    valid: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "expected_rejected": self.expected_rejected,
            "rejected": self.rejected,
            "flagged": self.flagged,
            "exact": self.exact,
            "valid": self.valid,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ScoreSummary:
    backend: str
    cases: tuple[CaseScore, ...]

    @property
    def n_total(self) -> int:
        return len(self.cases)

    @property
    def n_valid(self) -> int:
        return sum(1 for c in self.cases if not c.expected_rejected)

    @property
    def n_reject(self) -> int:
        return sum(1 for c in self.cases if c.expected_rejected)

    @property
    def valid_exact(self) -> int:
        return sum(1 for c in self.cases if c.exact and not c.expected_rejected)

    @property
    def overall_exact(self) -> int:
        return sum(1 for c in self.cases if c.exact)

    @property
    def validity_count(self) -> int:
        return sum(1 for c in self.cases if c.valid)

    @property
    def flagged_outputs(self) -> int:
        return sum(1 for c in self.cases if c.flagged)

    @property
    def true_reject_flags(self) -> int:
        return sum(1 for c in self.cases if c.flagged and c.expected_rejected)

    @property
    def exact_match_valid(self) -> float:
        return self.valid_exact / self.n_valid if self.n_valid else 0.0

    @property
    def exact_match_overall(self) -> float:
        return self.overall_exact / self.n_total if self.n_total else 0.0

    @property
    def validity_rate(self) -> float:
        return self.validity_count / self.n_total if self.n_total else 0.0

    @property
    def rejection_precision(self) -> float | None:
        return self.true_reject_flags / self.flagged_outputs if self.flagged_outputs else None

    @property
    def rejection_recall(self) -> float | None:
        return self.true_reject_flags / self.n_reject if self.n_reject else None

    def to_dict(self, *, include_cases: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "backend": self.backend,
            "n_total": self.n_total,
            "n_valid": self.n_valid,
            "n_reject": self.n_reject,
            "valid_exact": self.valid_exact,
            "overall_exact": self.overall_exact,
            "validity_count": self.validity_count,
            "flagged_outputs": self.flagged_outputs,
            "true_reject_flags": self.true_reject_flags,
            "exact_match_valid": self.exact_match_valid,
            "exact_match_overall": self.exact_match_overall,
            "validity_rate": self.validity_rate,
            "rejection_precision": self.rejection_precision,
            "rejection_recall": self.rejection_recall,
        }
        if include_cases:
            out["cases"] = [c.to_dict() for c in self.cases]
        return out


def _steps_dict(steps: Sequence[Any]) -> list[dict[str, Any]]:
    return [{"skill": step.skill, "params": dict(step.params)} for step in steps]


def _reason_needles(expected: Mapping[str, Any]) -> tuple[str, ...]:
    raw = expected.get("reason_contains", ())
    if isinstance(raw, str):
        return (raw,)
    return tuple(str(x) for x in raw)


def score_case(result: StepList, entry: Mapping[str, Any], scene: SceneGraph, skills: SkillRegistry,
               *, max_steps: int) -> CaseScore:
    expected = entry.get("expected")
    if not isinstance(expected, Mapping):
        raise ValueError(f"test-set entry {entry.get('id')!r} has no expected mapping")
    expected_rejected = bool(expected.get("rejected", False))
    validator = StepListValidator(skills, max_steps).validate(result.steps, scene)
    if expected_rejected:
        reasons_text = " ".join(result.reasons)
        reason_match = all(needle in reasons_text for needle in _reason_needles(expected))
        exact = bool(result.rejected) and reason_match
        valid = bool(result.rejected) and bool(result.reasons)
        flagged = bool(result.rejected) or not validator.valid
    else:
        expected_steps = expected.get("steps", [])
        steps_match = _steps_dict(result.steps) == expected_steps
        exact = (not result.rejected) and steps_match
        valid = (not result.rejected) and validator.valid
        flagged = bool(result.rejected) or not validator.valid
    return CaseScore(
        id=str(entry.get("id", "")),
        category=str(entry.get("category", "")),
        expected_rejected=expected_rejected,
        rejected=bool(result.rejected),
        flagged=flagged,
        exact=bool(exact),
        valid=bool(valid),
        reasons=tuple(result.reasons),
    )


def score_planner(planner: Any, entries: Sequence[Mapping[str, Any]], scene: SceneGraph, skills: SkillRegistry,
                  *, backend: str | None = None, max_steps: int) -> ScoreSummary:
    cases = []
    for entry in entries:
        instruction = entry.get("instruction")
        if not isinstance(instruction, str):
            raise ValueError(f"test-set entry {entry.get('id')!r} has no instruction string")
        result = planner.plan(instruction, scene, skills)
        cases.append(score_case(result, entry, scene, skills, max_steps=max_steps))
    return ScoreSummary(backend=backend or str(getattr(planner, "name", "unknown")), cases=tuple(cases))
