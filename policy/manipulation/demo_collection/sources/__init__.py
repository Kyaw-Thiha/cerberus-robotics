"""Demo source adapters (scripted, rl_teacher, mimic, external, human_teleop slot)."""

from __future__ import annotations

import importlib

_SOURCE_PACKAGES: dict[str, str] = {
    "scripted": "policy.manipulation.demo_collection.sources.scripted:ScriptedSource",
    "rl_teacher": "policy.manipulation.demo_collection.sources.rl_teacher:RlTeacherSource",
    "mimic": "policy.manipulation.demo_collection.sources.mimic:MimicSource",
    "external": "policy.manipulation.demo_collection.sources.external:ExternalSource",
    "human_teleop": "policy.manipulation.demo_collection.sources.human_teleop:HumanTeleopSource",
}


def available_sources() -> list[str]:
    return sorted(_SOURCE_PACKAGES)


def get_source(name: str):
    """Resolve a demo source explicitly by name; unknown/missing raises ValueError (no silent default)."""
    if not isinstance(name, str) or not name or name not in _SOURCE_PACKAGES:
        raise ValueError(f"unknown demo source {name!r}; available: {available_sources()}")
    module_name, _, attr = _SOURCE_PACKAGES[name].partition(":")
    return getattr(importlib.import_module(module_name), attr)()
