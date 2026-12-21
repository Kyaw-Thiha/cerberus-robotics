"""Lazy name -> language planner backend registry, chosen by config like GLOBAL_PLANNERS."""

from __future__ import annotations

from planning.interfaces.registry import Registry

LANGUAGE_PLANNERS = Registry("language planner", {
    "table": "planning.task_orchestrator.planner.core.table_backend:TablePlanner",
    "llm": "planning.task_orchestrator.planner.core.llm_backend:LLMPlanner",
})
