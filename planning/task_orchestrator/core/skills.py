"""Chain skill registry schema: params JSON-schema checks, strict predicates, start regions.

Plain-Python core (dataclasses, JSON); no ROS or simulator imports so the planner and executor share it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[1] / "skill_registry.json"

FAILURE_CLASSES: tuple[str, ...] = (
    "not_started",
    "partial",
    "dropped_object",
    "fall",
    "timeout",
    "unreachable",
)
RECOVERY_ACTIONS: tuple[str, ...] = ("retry_reapproach", "replan_navigation", "abort")
START_REGION_LOADERS: tuple[str, ...] = ("start_region_json",)
_SKILL_FIELDS: frozenset[str] = frozenset({
    "name", "params", "preconditions", "postconditions", "start_region",
    "max_retries", "timeout_s", "recoverable_failures",
})
_TOP_FIELDS: frozenset[str] = frozenset({"schema", "skills"})


class RegistryError(ValueError):
    """Invalid registry document or start-region reference."""


class UnknownSkillError(ValueError):
    """Step names a skill absent from the registry."""


class ParamValidationError(ValueError):
    """Step params do not satisfy the skill's JSON schema."""


@dataclass(frozen=True)
class PredicateRef:
    """Pre-registered strict success predicate, referenced by name and version."""

    name: str
    version: str


@dataclass(frozen=True)
class Precondition:
    """World-state check run before a skill; ``$param`` strings resolve from the step params."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StartRegionRef:
    """Registry reference to a start-region JSON file and its loader name."""

    path: str
    loader: str = "start_region_json"


@dataclass(frozen=True)
class SkillSpec:
    name: str
    params: dict[str, Any]
    preconditions: tuple[Precondition, ...]
    postconditions: tuple[PredicateRef, ...]
    start_region: StartRegionRef | None
    max_retries: int
    timeout_s: float
    recoverable_failures: tuple[str, ...]


@dataclass(frozen=True)
class SkillRegistry:
    skills: dict[str, SkillSpec]

    def __getitem__(self, name: str) -> SkillSpec:
        try:
            return self.skills[name]
        except KeyError as exc:
            raise UnknownSkillError(f"unknown skill {name!r}; available: {sorted(self.skills)}") from exc

    def get(self, name: str) -> SkillSpec:
        return self[name]

    def __contains__(self, name: object) -> bool:
        return name in self.skills

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self.skills))


@dataclass(frozen=True)
class StartRegion:
    """Normalized start-region bounds loaded from ``skill_start_region_*.json``."""

    skill: str
    kind: str
    bounds: dict[str, tuple[float, float]]
    n: int | None
    raw: dict[str, Any]


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RegistryError(f"{where} must be a non-empty string, got {value!r}")
    return value.strip()


def _match_errors(schema: Mapping[str, Any], value: Any, path: str) -> list[str]:
    """Collect JSON-schema-subset errors for one value (empty list = valid)."""
    errors: list[str] = []
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum {schema['enum']!r}")
    if "anyOf" in schema and not any(not _match_errors(sub, value, path) for sub in schema["anyOf"]):
        errors.append(f"{path}: does not match anyOf")
    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if not _match_errors(sub, value, path))
        if matches != 1:
            errors.append(f"{path}: must match exactly one oneOf branch, matched {matches}")
    expected = schema.get("type")
    if expected is not None:
        allowed = expected if isinstance(expected, list) else [expected]
        if not any(_is_type(value, t) for t in allowed):
            return errors + [f"{path}: expected type {expected!r}, got {type(value).__name__}"]
    if isinstance(value, Mapping):
        required = schema.get("required", [])
        for key in required:
            if key not in value:
                errors.append(f"{path}: missing required property {key!r}")
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in value:
                errors.extend(_match_errors(sub, value[key], f"{path}.{key}"))
        extra = schema.get("additionalProperties", True)
        for key in value:
            if key in props:
                continue
            if extra is False:
                errors.append(f"{path}: unexpected property {key!r}")
            elif isinstance(extra, Mapping):
                errors.extend(_match_errors(extra, value[key], f"{path}.{key}"))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if isinstance(schema.get("items"), Mapping):
            for idx, item in enumerate(value):
                errors.extend(_match_errors(schema["items"], item, f"{path}[{idx}]"))
    if isinstance(value, str) and "minLength" in schema and len(value) < schema["minLength"]:
        errors.append(f"{path}: shorter than {schema['minLength']} chars")
    if _is_type(value, "number") and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: above maximum {schema['maximum']}")
    return errors


def _is_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def validate_params(schema: Mapping[str, Any], params: Any, where: str = "params") -> None:
    """Validate step params against a skill's JSON-schema subset; raises ParamValidationError."""
    errors = _match_errors(schema, params, where)
    if errors:
        raise ParamValidationError("; ".join(errors))


def _validate_preconditions(value: Any, where: str) -> tuple[Precondition, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise RegistryError(f"{where}: preconditions must be a list")
    out = []
    for idx, entry in enumerate(value):
        loc = f"{where}.preconditions[{idx}]"
        if not isinstance(entry, Mapping):
            raise RegistryError(f"{loc} must be a mapping")
        unknown = set(entry) - {"name", "params"}
        if unknown:
            raise RegistryError(f"{loc}: unknown keys {sorted(unknown)}")
        name = _nonempty_str(entry.get("name"), f"{loc}.name")
        params = entry.get("params", {})
        if not isinstance(params, Mapping):
            raise RegistryError(f"{loc}.params must be a mapping")
        out.append(Precondition(name=name, params=dict(params)))
    return tuple(out)


def _validate_postconditions(value: Any, where: str) -> tuple[PredicateRef, ...]:
    if not isinstance(value, list) or not value:
        raise RegistryError(f"{where}: postconditions must be a non-empty list")
    out = []
    for idx, entry in enumerate(value):
        loc = f"{where}.postconditions[{idx}]"
        if not isinstance(entry, Mapping):
            raise RegistryError(f"{loc} must be a mapping")
        unknown = set(entry) - {"name", "version"}
        if unknown:
            raise RegistryError(f"{loc}: unknown keys {sorted(unknown)}")
        out.append(PredicateRef(
            name=_nonempty_str(entry.get("name"), f"{loc}.name"),
            version=_nonempty_str(entry.get("version"), f"{loc}.version"),
        ))
    return tuple(out)


def _validate_start_region(value: Any, where: str) -> StartRegionRef | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise RegistryError(f"{where}.start_region must be a mapping or null")
    unknown = set(value) - {"path", "loader"}
    if unknown:
        raise RegistryError(f"{where}.start_region: unknown keys {sorted(unknown)}")
    loader = _nonempty_str(value.get("loader", "start_region_json"), f"{where}.start_region.loader")
    if loader not in START_REGION_LOADERS:
        raise RegistryError(f"{where}.start_region: unknown loader {loader!r}; allowed: {list(START_REGION_LOADERS)}")
    path = _nonempty_str(value.get("path"), f"{where}.start_region.path")
    return StartRegionRef(path=path, loader=loader)


def validate_registry_dict(data: Any, source: str = "<registry>") -> SkillRegistry:
    """Validate a parsed registry mapping and return a ``SkillRegistry``."""
    if not isinstance(data, Mapping):
        raise RegistryError(f"{source}: registry must be a mapping")
    unknown = set(data) - _TOP_FIELDS
    missing = _TOP_FIELDS - set(data)
    if unknown or missing:
        raise RegistryError(f"{source}: top-level keys missing={sorted(missing)} unknown={sorted(unknown)}")
    _nonempty_str(data["schema"], f"{source}.schema")
    if not str(data["schema"]).startswith("cerberus.chain.skill_registry/"):
        raise RegistryError(f"{source}.schema must start with 'cerberus.chain.skill_registry/'")
    skills_raw = data["skills"]
    if not isinstance(skills_raw, Mapping) or not skills_raw:
        raise RegistryError(f"{source}.skills must be a non-empty mapping")
    skills: dict[str, SkillSpec] = {}
    for key, raw in skills_raw.items():
        where = f"{source}.skills.{key}"
        if not isinstance(raw, Mapping):
            raise RegistryError(f"{where} must be a mapping")
        extra = set(raw) - _SKILL_FIELDS
        missing_fields = _SKILL_FIELDS - set(raw)
        if extra or missing_fields:
            raise RegistryError(f"{where}: fields missing={sorted(missing_fields)} unknown={sorted(extra)}")
        name = _nonempty_str(raw["name"], f"{where}.name")
        if name != key:
            raise RegistryError(f"{where}: name {name!r} does not match key {key!r}")
        params = raw["params"]
        if not isinstance(params, Mapping) or params.get("type") != "object":
            raise RegistryError(f"{where}.params must be a JSON schema mapping with type 'object'")
        max_retries = raw["max_retries"]
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 0:
            raise RegistryError(f"{where}.max_retries must be an integer >= 0")
        timeout_s = raw["timeout_s"]
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise RegistryError(f"{where}.timeout_s must be a positive number")
        recoverable = raw["recoverable_failures"]
        if not isinstance(recoverable, list) or any(not isinstance(x, str) or x not in FAILURE_CLASSES for x in recoverable):
            raise RegistryError(f"{where}.recoverable_failures must be a list of {list(FAILURE_CLASSES)}")
        skills[name] = SkillSpec(
            name=name,
            params=dict(params),
            preconditions=_validate_preconditions(raw["preconditions"], where),
            postconditions=_validate_postconditions(raw["postconditions"], where),
            start_region=_validate_start_region(raw["start_region"], where),
            max_retries=max_retries,
            timeout_s=float(timeout_s),
            recoverable_failures=tuple(recoverable),
        )
    return SkillRegistry(skills)


def load_registry(path: str | Path | None = None) -> SkillRegistry:
    """Load and validate a registry JSON file (default: the bundled chain registry)."""
    p = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegistryError(f"{p}: malformed JSON: {exc}") from exc
    return validate_registry_dict(data, source=str(p))


def _load_start_region_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegistryError(f"{path}: malformed JSON: {exc}") from exc
    if not isinstance(data, Mapping):
        raise RegistryError(f"{path}: start-region file must be a mapping")
    return dict(data)


def _normalize_start_region(data: Mapping[str, Any], source: str) -> StartRegion:
    skill = _nonempty_str(data.get("skill"), f"{source}.skill")
    raw_bounds = data.get("bounds")
    if raw_bounds is None and isinstance(data.get("base_to_handle"), Mapping):
        raw_bounds = data["base_to_handle"].get("bounds")
    if raw_bounds is not None:
        if not isinstance(raw_bounds, Mapping):
            raise RegistryError(f"{source}.bounds must be a mapping")
        bounds = {}
        for key, pair in raw_bounds.items():
            if isinstance(pair, list) and len(pair) == 2 and all(isinstance(v, (int, float)) for v in pair):
                bounds[str(key)] = (float(pair[0]), float(pair[1]))
        if not bounds:
            raise RegistryError(f"{source}.bounds has no numeric [lo, hi] ranges")
        kind = "point" if data.get("single_point") is True else "distribution"
        n = data.get("n")
        n = int(n) if isinstance(n, int) and not isinstance(n, bool) else None
        return StartRegion(skill=skill, kind=kind, bounds=bounds, n=n, raw=dict(data))
    # Sample-derived layouts carry a 95% box plus offsets instead of normalized bounds.
    box = data.get("box_covering_95pct")
    offsets = data.get("offsets")
    if not isinstance(box, Mapping) or not isinstance(offsets, Mapping):
        raise RegistryError(f"{source}: start region needs 'bounds' or 'box_covering_95pct' + 'offsets'")
    bounds = {}
    for axis in ("x", "y"):
        lo, hi = box.get(f"{axis}_min"), box.get(f"{axis}_max")
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            bounds[f"{axis}_m"] = (float(lo), float(hi))
    yaw = offsets.get("yaw_deg")
    if isinstance(yaw, Mapping) and isinstance(yaw.get("min"), (int, float)) and isinstance(yaw.get("max"), (int, float)):
        bounds["yaw_deg"] = (float(yaw["min"]), float(yaw["max"]))
    if "x_m" not in bounds or "y_m" not in bounds:
        raise RegistryError(f"{source}.box_covering_95pct lacks x/y bounds")
    n_total = box.get("n_total")
    n = int(n_total) if isinstance(n_total, int) and not isinstance(n_total, bool) else None
    return StartRegion(skill=skill, kind="distribution", bounds=bounds, n=n, raw=dict(data))


def load_start_region(ref: StartRegionRef | str | Path, base_dir: str | Path | None = None) -> StartRegion:
    """Load a registry-referenced start region; relative paths resolve against ``base_dir`` (repo root)."""
    if isinstance(ref, StartRegionRef):
        loader, path_text = ref.loader, ref.path
    else:
        loader, path_text = "start_region_json", str(ref)
    if loader not in START_REGION_LOADERS:
        raise RegistryError(f"unknown start-region loader {loader!r}")
    path = Path(path_text)
    if not path.is_absolute():
        path = Path(base_dir if base_dir is not None else REPO_ROOT) / path
    if not path.is_file():
        raise RegistryError(f"start-region file not found: {path}")
    return _normalize_start_region(_load_start_region_json(path), source=str(path))
