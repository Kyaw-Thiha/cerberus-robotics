"""Skill registry and strict skill.yaml validation.

Registering skills by name deliberately has no silent default: an unknown or missing name raises
``ValueError`` listing the available skills, mirroring ``common/cerberus_policies/registry.py``.
The module is pure Python + PyYAML and never imports torch or isaaclab.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REQUIRED_FIELDS: tuple[str, ...] = (
    "name",
    "family",
    "description",
    "success_predicate_ref",
    "strict_success",
    "randomization_profile_ref",
    "experts",
    "env_task_id",
    "observation_modes",
    "version",
)
OPTIONAL_FIELDS: tuple[str, ...] = ("tasks",)
ALLOWED_FIELDS: frozenset[str] = frozenset(REQUIRED_FIELDS) | frozenset(OPTIONAL_FIELDS)
ALLOWED_EXPERTS: tuple[str, ...] = ("scripted", "rl_teacher", "mimic", "external")
ALLOWED_TASK_FIELDS: frozenset[str] = frozenset({"env_task_id", "description", "mode"})


@dataclass(frozen=True)
class SkillSpec:
    """One skill definition loaded from ``skill.yaml``."""

    name: str
    family: str
    description: str
    success_predicate_ref: str
    strict_success: dict[str, Any]
    randomization_profile_ref: str
    experts: tuple[str, ...]
    env_task_id: str
    observation_modes: tuple[str, ...]
    version: str
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)


def _nonempty_str(value: Any, key: str, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: field {key!r} must be a non-empty string, got {value!r}")
    return value.strip()


def _string_list(value: Any, key: str, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where}: field {key!r} must be a non-empty list of strings")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{where}: field {key!r} must contain non-empty strings, got {item!r}")
        out.append(item.strip())
    return tuple(out)


def _validate_tasks(value: Any, where: str) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where}: field 'tasks' must be a mapping of task name -> task entry")
    out: dict[str, dict[str, Any]] = {}
    for task_name, entry in value.items():
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError(f"{where}: task names must be non-empty strings, got {task_name!r}")
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where}: task {task_name!r} must be a mapping")
        unknown = sorted(set(entry) - ALLOWED_TASK_FIELDS)
        if unknown:
            raise ValueError(f"{where}: task {task_name!r} has unknown keys {unknown}")
        if "env_task_id" not in entry:
            raise ValueError(f"{where}: task {task_name!r} is missing required key 'env_task_id'")
        task = {"env_task_id": _nonempty_str(entry["env_task_id"], "env_task_id", f"{where} task {task_name!r}")}
        if "description" in entry:
            task["description"] = _nonempty_str(entry["description"], "description", f"{where} task {task_name!r}")
        if "mode" in entry:
            mode = _nonempty_str(entry["mode"], "mode", f"{where} task {task_name!r}")
            if mode not in ("open", "close"):
                raise ValueError(f"{where}: task {task_name!r} mode must be 'open' or 'close', got {mode!r}")
            task["mode"] = mode
        out[task_name.strip()] = task
    return out


def validate_skill_dict(data: Any, source: str = "<skill>") -> SkillSpec:
    """Validate a parsed skill.yaml mapping and return a ``SkillSpec``.

    Missing required keys and unknown keys are rejected with a message naming both sets.
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"{source}: skill.yaml must be a mapping, got {type(data).__name__}")
    keys = set(data)
    missing = sorted(set(REQUIRED_FIELDS) - keys)
    unknown = sorted(keys - ALLOWED_FIELDS)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing keys {missing}")
        if unknown:
            parts.append(f"unknown keys {unknown}")
        raise ValueError(f"{source}: invalid skill.yaml: {'; '.join(parts)}")

    where = source
    name = _nonempty_str(data["name"], "name", where)
    family = _nonempty_str(data["family"], "family", where)
    description = _nonempty_str(data["description"], "description", where)
    ref = _nonempty_str(data["success_predicate_ref"], "success_predicate_ref", where)
    if ":" not in ref or not all(part.strip() for part in ref.split(":", 1)):
        raise ValueError(
            f"{where}: field 'success_predicate_ref' must be 'module:function', got {ref!r}"
        )
    strict_success = data["strict_success"]
    if not isinstance(strict_success, Mapping):
        raise ValueError(f"{where}: field 'strict_success' must be a mapping")
    randomization_ref = _nonempty_str(data["randomization_profile_ref"], "randomization_profile_ref", where)
    experts = _string_list(data["experts"], "experts", where)
    bad_experts = [e for e in experts if e not in ALLOWED_EXPERTS]
    if bad_experts:
        raise ValueError(
            f"{where}: unknown expert names {bad_experts}; allowed: {list(ALLOWED_EXPERTS)}"
        )
    env_task_id = _nonempty_str(data["env_task_id"], "env_task_id", where)
    observation_modes = _string_list(data["observation_modes"], "observation_modes", where)
    version = _nonempty_str(data["version"], "version", where)
    tasks: dict[str, dict[str, Any]] = {}
    if "tasks" in data:
        tasks = _validate_tasks(data["tasks"], where)
    return SkillSpec(
        name=name,
        family=family,
        description=description,
        success_predicate_ref=ref,
        strict_success=dict(strict_success),
        randomization_profile_ref=randomization_ref,
        experts=experts,
        env_task_id=env_task_id,
        observation_modes=observation_modes,
        version=version,
        tasks=tasks,
    )


def load_skill(path: str | Path) -> SkillSpec:
    """Load and strictly validate a skill from a skill directory or yaml file."""
    p = Path(path)
    if p.is_dir():
        p = p / "skill.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"skill.yaml not found at {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{p}: malformed YAML: {exc}") from exc
    return validate_skill_dict(data, source=str(p))


def discover_skills(root: str | Path) -> list[SkillSpec]:
    """Load every skill package below ``root`` (skipping ``_template``, tests and hidden dirs)."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"skills root not found at {base}")
    if (base / "skill.yaml").is_file():
        return [load_skill(base)]
    skills: list[SkillSpec] = []
    for child in sorted(base.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        if child.name.startswith(("_", ".")) or child.name in ("tests", "__pycache__"):
            continue
        if (child / "skill.yaml").is_file():
            skills.append(load_skill(child))
    return skills


_SKILLS: dict[str, SkillSpec] = {}


def register_skill(spec: SkillSpec) -> SkillSpec:
    """Register a validated skill by name. Duplicate registration is an error."""
    if not isinstance(spec, SkillSpec):
        raise TypeError(f"expected SkillSpec, got {type(spec).__name__}")
    if not spec.name:
        raise ValueError("skill name must be non-empty")
    if spec.name in _SKILLS:
        raise ValueError(f"Skill {spec.name!r} is already registered.")
    _SKILLS[spec.name] = spec
    return spec


def register_skill_path(path: str | Path) -> SkillSpec:
    return register_skill(load_skill(path))


def register_discovered_skills(root: str | Path) -> list[SkillSpec]:
    specs = discover_skills(root)
    for spec in specs:
        register_skill(spec)
    return specs


def available_skills() -> list[str]:
    return sorted(_SKILLS)


def get_skill(name: str) -> SkillSpec:
    """Look up a registered skill by explicit name; there is no silent default."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            f"No skill selected: pass a name. Available skills: {available_skills()}"
        )
    key = name.strip()
    if key not in _SKILLS:
        raise ValueError(f"Unknown skill {key!r}. Available skills: {available_skills()}")
    return _SKILLS[key]


def _reset_for_tests() -> None:
    _SKILLS.clear()
