"""Render the LLM planner prompt: prompt file + skill registry as tool definitions + scene + instruction."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from planning.task_orchestrator.core.skills import REPO_ROOT, SkillRegistry, SkillSpec

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "planner_prompt.txt"
TOOL_DEFINITIONS_TOKEN = "{{TOOL_DEFINITIONS}}"
SCENE_GRAPH_TOKEN = "{{SCENE_GRAPH}}"
INSTRUCTION_TOKEN = "{{INSTRUCTION}}"
_TOKENS = (TOOL_DEFINITIONS_TOKEN, SCENE_GRAPH_TOKEN, INSTRUCTION_TOKEN)


class PromptError(ValueError):
    """Prompt file cannot be read or lacks a required placeholder."""


def load_prompt_template(path: str | Path | None = None) -> str:
    p = Path(path) if path is not None else DEFAULT_PROMPT_PATH
    if not p.is_absolute():
        p = REPO_ROOT / p
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise PromptError(f"cannot read planner prompt {p}: {exc}") from exc
    missing = [token for token in _TOKENS if token not in text]
    if missing:
        raise PromptError(f"{p}: missing placeholder(s) {missing}")
    return text


def render_tool_definitions(skills: SkillRegistry) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in skills.names():
        spec: SkillSpec = skills[name]
        preconditions = [{"name": p.name, "params": p.params} for p in spec.preconditions]
        postconditions = [{"name": p.name, "version": p.version} for p in spec.postconditions]
        start_region = None
        if spec.start_region is not None:
            start_region = {"loader": spec.start_region.loader, "path": spec.start_region.path}
        out.append({
            "name": spec.name,
            "description": f"{spec.name} chain skill",
            "parameters": spec.params,
            "preconditions": preconditions,
            "postconditions": postconditions,
            "start_region": start_region,
            "max_retries": spec.max_retries,
            "timeout_s": spec.timeout_s,
            "recoverable_failures": list(spec.recoverable_failures),
        })
    return out


def render_prompt(template: str, instruction: str, scene: Any, skills: SkillRegistry) -> str:
    missing = [token for token in _TOKENS if token not in template]
    if missing:
        raise PromptError(f"prompt template missing placeholder(s) {missing}")
    scene_data = scene.to_dict() if hasattr(scene, "to_dict") else scene
    if not isinstance(scene_data, Mapping):
        raise PromptError("scene must expose to_dict() or be a mapping")
    return (
        template.replace(TOOL_DEFINITIONS_TOKEN, json.dumps(render_tool_definitions(skills), indent=2, sort_keys=True))
        .replace(SCENE_GRAPH_TOKEN, json.dumps(scene_data, indent=2, sort_keys=True))
        .replace(INSTRUCTION_TOKEN, instruction.strip())
    )
