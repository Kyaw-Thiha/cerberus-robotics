"""Shared fixtures for language planner tests (CPU only, no ROS/simulator)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from planning.task_orchestrator.core.skills import SkillRegistry, load_registry
from planning.task_orchestrator.planner.core.config import load_planner_config
from planning.task_orchestrator.planner.core.scene import SceneGraph, load_scene_graph

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def scene() -> SceneGraph:
    return load_scene_graph(FIXTURES / "scene_kitchen.json")


@pytest.fixture(scope="session")
def skills() -> SkillRegistry:
    return load_registry()


@pytest.fixture(scope="session")
def entries() -> list[dict]:
    return json.loads((FIXTURES / "instructions.json").read_text(encoding="utf-8"))["instructions"]


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def planner_cfg() -> dict:
    return load_planner_config()
