"""Language planner protocol types: the ordered step list returned by every backend."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from planning.task_orchestrator.core.skills import SkillRegistry
from planning.task_orchestrator.executor import SkillStep


@dataclass(frozen=True)
class StepList:
    """Executor-ready steps plus the rejection flag and reasons for a refused instruction."""

    steps: tuple[SkillStep, ...] = ()
    rejected: bool = False
    reasons: tuple[str, ...] = ()

    @classmethod
    def from_steps(cls, steps: Sequence[SkillStep], *, rejected: bool = False,
                   reasons: Sequence[str] = ()) -> StepList:
        return cls(tuple(steps), rejected, tuple(reasons))

    @classmethod
    def rejection(cls, *reasons: str) -> StepList:
        return cls((), True, tuple(reasons))

    def to_skill_steps(self) -> list[SkillStep]:
        return list(self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [{"skill": s.skill, "params": dict(s.params)} for s in self.steps],
            "rejected": self.rejected,
            "reasons": list(self.reasons),
        }


@runtime_checkable
class LanguagePlanner(Protocol):
    """Instruction + scene + skill registry -> ordered steps."""

    name: str

    def plan(self, instruction: str, scene: Any, skills: SkillRegistry) -> StepList: ...
