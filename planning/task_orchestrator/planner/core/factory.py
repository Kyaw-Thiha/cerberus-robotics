"""Build the configured language planner backend from configs/planning/planner.yaml."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from planning.task_orchestrator.planner.core.config import load_planner_config
from planning.task_orchestrator.planner.core.registry import LANGUAGE_PLANNERS


def build_language_planner(cfg: Mapping[str, Any] | None = None, name: str | None = None,
                           client: Any = None) -> Any:
    config = dict(cfg) if cfg is not None else load_planner_config()
    backend = name or str(config["language_planner"])
    if backend == "llm":
        if client is None:
            raise ValueError("llm language planner needs a ModelClient (no live model route configured)")
        return LANGUAGE_PLANNERS.create("llm", client=client, config=config)
    return LANGUAGE_PLANNERS.create(backend, config=config)
