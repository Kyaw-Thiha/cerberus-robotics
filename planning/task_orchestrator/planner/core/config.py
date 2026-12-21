"""Language planner config (configs/planning/planner.yaml): backend name, step limit, LLM prompt settings."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from planning.task_orchestrator.core.skills import REPO_ROOT

DEFAULT_PLANNER_CONFIG = REPO_ROOT / "configs" / "planning" / "planner.yaml"


def load_planner_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_PLANNER_CONFIG
    if not p.is_absolute():
        p = REPO_ROOT / p
    try:
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"cannot read language planner config {p}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"{p}: planner config must be a mapping")
    cfg = copy.deepcopy(cfg)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    for key in ("language_planner", "max_steps"):
        if key not in cfg:
            raise ValueError(f"{p}: missing required key {key!r}")
    if not isinstance(cfg["max_steps"], int) or isinstance(cfg["max_steps"], bool) or cfg["max_steps"] < 1:
        raise ValueError(f"{p}: max_steps must be an integer >= 1, got {cfg['max_steps']!r}")
    if not isinstance(cfg["language_planner"], str) or not cfg["language_planner"].strip():
        raise ValueError(f"{p}: language_planner must be a non-empty string")
    return cfg
