"""LLM backend: ModelClient + prompt file with tool definitions, strict JSON-only parse (never repaired)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from planning.task_orchestrator.core.skills import REPO_ROOT, SkillRegistry
from planning.task_orchestrator.executor import SkillStep
from planning.task_orchestrator.planner.core.config import load_planner_config
from planning.task_orchestrator.planner.core.prompt import (
    DEFAULT_PROMPT_PATH,
    load_prompt_template,
    render_prompt,
)
from planning.task_orchestrator.planner.core.scene import SceneGraph
from planning.task_orchestrator.planner.core.types import StepList
from planning.task_orchestrator.planner.core.validator import StepListValidator


class ModelClient(Protocol):
    """Model call boundary; ``complete`` returns the raw model text for one prompt."""

    def complete(self, prompt: str, *, temperature: float = 0.0,
                 max_tokens: int | None = None) -> str: ...


def _parse_steps(raw: Any) -> tuple[tuple[SkillStep, ...], str | None]:
    if not isinstance(raw, str):
        return (), "invalid JSON: model client returned a non-string"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return (), f"invalid JSON: {exc}"
    if not isinstance(data, Mapping):
        return (), "invalid plan JSON: top level must be an object"
    unknown = set(data) - {"steps"}
    if unknown:
        return (), f"invalid plan JSON: unexpected top-level keys {sorted(unknown)}"
    if "steps" not in data:
        return (), "invalid plan JSON: missing 'steps'"
    raw_steps = data["steps"]
    if not isinstance(raw_steps, list):
        return (), "invalid plan JSON: 'steps' must be a list"
    steps: list[SkillStep] = []
    for index, item in enumerate(raw_steps, 1):
        if not isinstance(item, Mapping):
            return (), f"invalid plan JSON: step {index} must be an object"
        extra = set(item) - {"skill", "params"}
        missing = {"skill", "params"} - set(item)
        if extra or missing:
            return (), f"invalid plan JSON: step {index} keys missing={sorted(missing)} unknown={sorted(extra)}"
        skill, params = item["skill"], item["params"]
        if not isinstance(skill, str) or not skill.strip():
            return (), f"invalid plan JSON: step {index} skill must be a non-empty string"
        if not isinstance(params, Mapping):
            return (), f"invalid plan JSON: step {index} params must be an object"
        steps.append(SkillStep(skill, dict(params)))
    return tuple(steps), None


class LLMPlanner:
    """ModelClient backend: renders the tool-definition prompt, requires JSON-only output at temperature 0."""

    name = "llm"

    def __init__(self, client: ModelClient, config: Mapping[str, Any] | None = None):
        cfg = dict(config) if config is not None else load_planner_config()
        llm_cfg = cfg.get("llm")
        if not isinstance(llm_cfg, Mapping):
            raise ValueError("llm planner config needs an 'llm' mapping")
        temperature = float(llm_cfg.get("temperature", 0.0))
        if temperature != 0.0:
            raise ValueError(f"llm planner requires temperature 0.0, got {temperature!r}")
        max_tokens = llm_cfg.get("max_tokens")
        if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1):
            raise ValueError(f"llm.max_tokens must be a positive integer or null, got {max_tokens!r}")
        self.client = client
        self.max_steps = int(cfg["max_steps"])
        self.temperature = 0.0
        self.max_tokens = max_tokens
        prompt_path = Path(llm_cfg.get("prompt_path", str(DEFAULT_PROMPT_PATH)))
        if not prompt_path.is_absolute():
            prompt_path = REPO_ROOT / prompt_path
        self.template = load_prompt_template(prompt_path)

    def plan(self, instruction: str, scene: SceneGraph, skills: SkillRegistry) -> StepList:
        if not isinstance(instruction, str) or not instruction.strip():
            return StepList.rejection("empty instruction")
        prompt = render_prompt(self.template, instruction, scene, skills)
        raw = self.client.complete(prompt, temperature=self.temperature, max_tokens=self.max_tokens)
        steps, parse_reason = _parse_steps(raw)
        if parse_reason is not None:
            return StepList.rejection(parse_reason)
        validation = StepListValidator(skills, self.max_steps).validate(steps, scene)
        if not validation.valid:
            return StepList.from_steps(steps, rejected=True, reasons=validation.reasons)
        return StepList.from_steps(steps)
