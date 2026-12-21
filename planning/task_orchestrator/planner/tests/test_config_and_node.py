"""Config, registry/factory selection and thin node import tests."""

from __future__ import annotations

import json

import pytest

from planning.task_orchestrator.core.skills import load_registry
from planning.task_orchestrator.planner.core.config import load_planner_config
from planning.task_orchestrator.planner.core.factory import build_language_planner
from planning.task_orchestrator.planner.core.llm_backend import LLMPlanner
from planning.task_orchestrator.planner.core.registry import LANGUAGE_PLANNERS
from planning.task_orchestrator.planner.core.table_backend import TablePlanner


def test_config_and_registry_select_backend_by_name(planner_cfg):
    assert planner_cfg["language_planner"] == "table"
    assert planner_cfg["max_steps"] == 12
    assert planner_cfg["llm"]["temperature"] == 0.0
    assert LANGUAGE_PLANNERS.available() == ["llm", "table"]
    planner = build_language_planner(planner_cfg)
    assert isinstance(planner, TablePlanner) and planner.name == "table"
    assert isinstance(build_language_planner(dict(planner_cfg, language_planner="llm"), client=object()), LLMPlanner)
    assert isinstance(build_language_planner(planner_cfg, name="llm", client=object()), LLMPlanner)


def test_llm_requires_client_and_unknown_backend_errors(planner_cfg):
    with pytest.raises(ValueError):
        build_language_planner(dict(planner_cfg, language_planner="llm"))
    with pytest.raises(KeyError):
        build_language_planner(dict(planner_cfg, language_planner="regex_magic"))


def test_config_overrides_and_validation(tmp_path):
    cfg = load_planner_config(overrides={"max_steps": 5})
    assert cfg["max_steps"] == 5
    bad = tmp_path / "bad.yaml"
    bad.write_text("language_planner: table\nmax_steps: 0\n")
    with pytest.raises(ValueError):
        load_planner_config(bad)
    bad.write_text("language_planner: table\n")
    with pytest.raises(ValueError):
        load_planner_config(bad)
    with pytest.raises(ValueError):
        load_planner_config(tmp_path / "absent.yaml")


def test_planner_node_module_imports_under_ros2():
    pytest.importorskip("rclpy")
    import importlib

    module = importlib.import_module("planning.task_orchestrator.planner.node")
    assert hasattr(module, "LanguagePlannerNode")


def test_llm_prompt_file_shape_from_default_config(planner_cfg, scene, skills):
    raw = json.dumps({"steps": [{"skill": "navigate", "params": {"target_id": "counter"}}]})

    class Client:
        def complete(self, prompt, *, temperature=0.0, max_tokens=None):
            assert temperature == 0.0
            assert '"name": "navigate"' in prompt and '"parameters": {' in prompt
            assert '"target_id"' in prompt and '"pose"' in prompt
            return raw

    result = LLMPlanner(Client(), planner_cfg).plan("Go to the counter.", scene, skills)
    assert not result.rejected, result.reasons
    assert load_registry().names() == skills.names()
