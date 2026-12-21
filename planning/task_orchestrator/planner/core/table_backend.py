"""Table backend: instruction templates + regular expressions, validated against the scene graph."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from planning.task_orchestrator.core.skills import SkillRegistry
from planning.task_orchestrator.executor import SkillStep
from planning.task_orchestrator.planner.core.config import load_planner_config
from planning.task_orchestrator.planner.core.scene import SceneGraph
from planning.task_orchestrator.planner.core.types import StepList
from planning.task_orchestrator.planner.core.validator import StepListValidator

_CLAUSE_SPLIT = re.compile(r"\s*(?:,|\band\s+then\b|\bthen\b|\band\b)\s*")
_PUNCT = re.compile(r"[.!?;]")
_LEADING_FILLER = re.compile(r"^(?:(?:please|now|first|next|finally|also)\b[\s,]*)+")
_TRAILING_PLEASE = re.compile(r"\s+please\b")
_NAVIGATE = re.compile(
    r"^(?:navigate|go|walk|move|head|drive)(?:\s+(?:over|back|straight))?\s+to\s+(?:the\s+)?"
    r"(?P<target>[a-z][a-z0-9_]*)\b"
)
_PICK = re.compile(
    r"^(?:pick(?:\s+up)?|grab|lift|take|collect)\s+(?:the\s+)?(?P<object>[a-z][a-z0-9_]*)\b"
)
_PLACE = re.compile(
    r"^(?:place|put|set|drop|lay|deposit)\s+(?:the\s+)?(?P<object>[a-z][a-z0-9_]*)(?:\s+down)?\s+"
    r"(?:onto|into|on|in|at)\s+(?:the\s+)?(?P<target>[a-z][a-z0-9_]*)\b"
)
_OPEN = re.compile(r"^(?:open|pull\s+open|unlatch)\s+(?:the\s+)?(?P<object>[a-z][a-z0-9_]*)\b")
_CLOSE = re.compile(r"^(?:close|shut|push\s+close(?:d)?)\s+(?:the\s+)?(?P<object>[a-z][a-z0-9_]*)\b")


def split_clauses(instruction: str) -> list[str]:
    """Split an instruction into ordered action clauses, dropping separators and filler words."""
    text = _PUNCT.sub(",", instruction.strip().lower())
    clauses: list[str] = []
    for raw in _CLAUSE_SPLIT.split(text):
        part = raw.strip()
        while True:
            cleaned = _LEADING_FILLER.sub("", part, count=1).strip()
            if cleaned == part:
                break
            part = cleaned
        part = _TRAILING_PLEASE.sub("", part).strip()
        if part:
            clauses.append(part)
    return clauses


def _parse_clause(clause: str, scene: SceneGraph) -> tuple[SkillStep | None, str | None]:
    match = _NAVIGATE.match(clause)
    if match:
        return SkillStep("navigate", {"target_id": match.group("target")}), None
    match = _PICK.match(clause)
    if match:
        obj = match.group("object")
        params: dict[str, Any] = {"object_id": obj}
        location = scene.objects[obj].location if obj in scene.objects else None
        if location is not None:
            params["target_id"] = location
        return SkillStep("pick", params), None
    match = _PLACE.match(clause)
    if match:
        return SkillStep("place", {"object_id": match.group("object"), "target_id": match.group("target")}), None
    for action, pattern in (("open", _OPEN), ("close", _CLOSE)):
        match = pattern.match(clause)
        if match:
            obj = match.group("object")
            return SkillStep("articulated_open", {"object_id": obj, "target_id": obj, "action": action}), None
    return None, f"unrecognized clause: {clause!r}"


class TablePlanner:
    """Template + regex baseline: parse verbs and ids, then run the shared plan validator."""

    name = "table"

    def __init__(self, config: Mapping[str, Any] | None = None):
        cfg = dict(config) if config is not None else load_planner_config()
        self.max_steps = int(cfg["max_steps"])

    def parse(self, instruction: str, scene: SceneGraph) -> tuple[list[SkillStep], list[str]]:
        clauses = split_clauses(instruction)
        if not clauses:
            return [], ["empty instruction"]
        steps: list[SkillStep] = []
        reasons: list[str] = []
        for clause in clauses:
            step, reason = _parse_clause(clause, scene)
            if reason is not None:
                reasons.append(reason)
            else:
                steps.append(step)
        return steps, reasons

    def plan(self, instruction: str, scene: SceneGraph, skills: SkillRegistry) -> StepList:
        if not isinstance(instruction, str) or not instruction.strip():
            return StepList.rejection("empty instruction")
        steps, parse_reasons = self.parse(instruction, scene)
        validation = StepListValidator(skills, self.max_steps).validate(steps, scene)
        reasons = tuple(parse_reasons) + validation.reasons
        if reasons:
            return StepList.from_steps(steps, rejected=True, reasons=reasons)
        return StepList.from_steps(steps)
