"""Data model and JSON schema for ``articulation_audit.json`` (plain Python, no pxr/Isaac imports).

One audit document describes one USD target: either a standalone articulated model ``instance.usd`` or a GRScenes
interaction scene (resolved through its ``interactive_obj_list.json`` + ``metadata.json`` model references). Every
object carries joints with normalised limits, drive/friction/mass/collider facts, a moving-link guess, handle
geometry from name heuristics, and a CPU verdict. Only a GPU run (``merge_gpu_results``) can promote a CPU
``candidate_openable`` to ``openable_by_drive`` / ``openable_by_contact``.

Units are recorded, never assumed: revolute limits are authored in degrees by UsdPhysics and normalised to radians
(degrees kept alongside); prismatic limits are authored in stage units and normalised to metres using the stage
``metersPerUnit``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1
TOOL_NAME = "cerberus.articulation_audit"

VERDICT_CANDIDATE = "candidate_openable"
VERDICT_DRIVE = "openable_by_drive"
VERDICT_CONTACT = "openable_by_contact"
VERDICT_NOT_OPENABLE = "not_openable"
VERDICTS: tuple[str, ...] = (
    VERDICT_CANDIDATE,
    VERDICT_DRIVE,
    VERDICT_CONTACT,
    VERDICT_NOT_OPENABLE,
)

REASONS: tuple[str, ...] = (
    "no_joint",
    "fixed_joint",
    "zero_range",
    "locked_limits",
    "handle_too_large",
    "no_collider",
    "collider_missing_in_model_file",
    "joint_disabled_in_asset",
    "unresolved_references",
    "not_checked_on_gpu",
    "asset_not_local",
    # GPU-stage failure reasons (only produced by merge_gpu_results)
    "gpu_stall",
    "gpu_insufficient_opening",
    "gpu_penetration",
    "gpu_error",
)

STAGE_CPU = "CPU INFERRED"
STAGE_GPU = "GPU MEASURED"
STAGE_NOT_RUN = "NOT RUN"
STAGES: tuple[str, ...] = (STAGE_CPU, STAGE_GPU, STAGE_NOT_RUN)

JOINT_TYPES: tuple[str, ...] = ("revolute", "prismatic", "fixed", "other")


@dataclass
class HandleGeometry:
    """Bounding box of a handle candidate, in metres.

    ``source`` is ``"name_tokens"`` for the original prim-name heuristic, or
    ``"protruding_submesh_proxy"`` for the INFERRED moving-link geometry proxy (smallest cross-section of a
    protruding sub-mesh; see ``handle_proxy`` in config.yaml).
    """

    prim_path: str
    tokens_matched: list[str] = field(default_factory=list)
    bbox_min_m: list[float] | None = None
    bbox_max_m: list[float] | None = None
    size_m: list[float] | None = None
    grasp_dimension_m: float | None = None
    fits_gripper: bool | None = None
    source: str = "name_tokens"
    label: str | None = None
    protrusion_m: float | None = None
    moving_link_extent_along_pull_m: float | None = None
    pull_direction_world: list[float] | None = None
    protruding_submesh_count: int | None = None


@dataclass
class JointAudit:
    """One UsdPhysics joint (or one unresolved object placeholder with no joint)."""

    prim_path: str
    joint_type: str = "other"                  # revolute | prismatic | fixed | other
    axis: str | None = None
    lower_raw: float | None = None
    upper_raw: float | None = None
    raw_units: str | None = None               # degrees (revolute) | stage_units (prismatic)
    lower: float | None = None
    upper: float | None = None
    normalized_units: str | None = None        # radians | metres
    range: float | None = None
    joint_enabled: bool | None = None
    drive: dict[str, Any] = field(default_factory=dict)
    friction: dict[str, Any] = field(default_factory=dict)
    body0: str | None = None
    body1: str | None = None
    moving_link: str | None = None
    moving_link_source: str = "unknown"
    handle: HandleGeometry | None = None
    handle_proxy_status: str | None = None       # protruding_graspable | protruding_too_large | no_protruding_part
    moving_link_extent_along_pull_m: float | None = None
    pull_direction_world: list[float] | None = None
    # INFERRED handle-pull opening direction: "lower" | "upper" | None (unknown). It tells the
    # pre-registered articulated_open predicate whether opening moves toward the joint's lower limit
    # (a v1.1 predicate measuring from the initial pose toward the farther limit would be needed).
    opening_direction: str | None = None
    opening_direction_source: str | None = None


@dataclass
class LinkInfo:
    """One link/body candidate of an object, with the geometry the overlay mass formula needs."""

    prim_path: str
    role: str = "other"                        # moving | base | other
    bbox_size_m: list[float] | None = None
    max_dimension_m: float | None = None
    volume_m3: float | None = None
    has_mass: bool = False
    has_damping: bool = False


@dataclass
class ObjectAudit:
    """One articulated object (model instance, or a scene-listed object whose reference did not resolve)."""

    object_id: str
    object_kind: str = "unknown"
    object_path: str | None = None
    source_usd: str = ""
    source_asset: str | None = None
    joints: list[JointAudit] = field(default_factory=list)
    links: list[LinkInfo] = field(default_factory=list)
    colliders: int = 0
    rigid_bodies: int = 0
    mass_api_count: int = 0
    mass_present: bool = False
    damping_present: bool = False
    missing_physics: list[str] = field(default_factory=list)
    verdict: str = VERDICT_NOT_OPENABLE
    reason: str | None = None
    all_reasons: list[str] = field(default_factory=list)
    needs_enable: bool = False
    stage: str = STAGE_CPU
    gpu_status: str = "not_checked_on_gpu"
    gpu_result: dict[str, Any] | None = None
    cpu_verdict: str | None = None
    cpu_reason: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectAudit:
        raw = dict(data)
        raw["joints"] = [_joint_from_dict(j) for j in (raw.get("joints") or [])]
        raw["links"] = [LinkInfo(**ln) for ln in (raw.get("links") or [])]
        return cls(**raw)


@dataclass
class AuditDocument:
    """The root of ``articulation_audit.json``."""

    source_usd: str
    object_set: str = "unlabelled"
    generated_utc: str = ""
    schema_version: int = SCHEMA_VERSION
    tool: str = TOOL_NAME
    gripper_opening: dict[str, Any] = field(
        default_factory=lambda: {
            "max_opening_m": None,
            "status": "UNKNOWN",
            "source": "unset",
            "margin_m": None,
        }
    )
    thresholds: dict[str, Any] = field(default_factory=dict)
    heuristics_log: list[dict[str, Any]] = field(default_factory=list)
    objects: list[ObjectAudit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tool": self.tool,
            "generated_utc": self.generated_utc,
            "source_usd": self.source_usd,
            "object_set": self.object_set,
            "gripper_opening": self.gripper_opening,
            "thresholds": self.thresholds,
            "heuristics_log": self.heuristics_log,
            "objects": [o.to_dict() for o in self.objects],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AuditDocument:
        return cls(
            source_usd=str(data.get("source_usd", "")),
            object_set=str(data.get("object_set", "unlabelled")),
            generated_utc=str(data.get("generated_utc", "")),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            tool=str(data.get("tool", TOOL_NAME)),
            gripper_opening=dict(data.get("gripper_opening") or {}),
            thresholds=dict(data.get("thresholds") or {}),
            heuristics_log=list(data.get("heuristics_log") or []),
            objects=[ObjectAudit.from_dict(o) for o in (data.get("objects") or [])],
        )


def _joint_from_dict(data: dict[str, Any]) -> JointAudit:
    raw = dict(data)
    handle = raw.get("handle")
    if isinstance(handle, dict):
        raw["handle"] = HandleGeometry(**handle)
    return JointAudit(**raw)


# ---------------------------------------------------------------------------------------------------------
# JSON schema (draft 2020-12 subset; every dataclass field is required in the emitted document)
# ---------------------------------------------------------------------------------------------------------
_NULLABLE_NUMBER = {"type": ["number", "null"]}
_NULLABLE_STRING = {"type": ["string", "null"]}
_VEC3 = {
    "type": ["array", "null"],
    "items": {"type": "number"},
    "minItems": 3,
    "maxItems": 3,
}

JOINT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "prim_path", "joint_type", "axis", "lower_raw", "upper_raw", "raw_units", "lower", "upper",
        "normalized_units", "range", "joint_enabled", "drive", "friction", "body0", "body1",
        "moving_link", "moving_link_source", "handle", "handle_proxy_status",
        "moving_link_extent_along_pull_m", "pull_direction_world",
    ],
    "properties": {
        "prim_path": {"type": "string"},
        "joint_type": {"type": "string", "enum": list(JOINT_TYPES)},
        "axis": _NULLABLE_STRING,
        "lower_raw": _NULLABLE_NUMBER,
        "upper_raw": _NULLABLE_NUMBER,
        "raw_units": _NULLABLE_STRING,
        "lower": _NULLABLE_NUMBER,
        "upper": _NULLABLE_NUMBER,
        "normalized_units": _NULLABLE_STRING,
        "range": _NULLABLE_NUMBER,
        "joint_enabled": {"type": ["boolean", "null"]},
        "drive": {"type": "object"},
        "friction": {"type": "object"},
        "body0": _NULLABLE_STRING,
        "body1": _NULLABLE_STRING,
        "moving_link": _NULLABLE_STRING,
        "moving_link_source": {"type": "string"},
        "handle": {
            "oneOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "required": [
                        "prim_path", "tokens_matched", "bbox_min_m", "bbox_max_m", "size_m",
                        "grasp_dimension_m", "fits_gripper", "source", "label", "protrusion_m",
                        "moving_link_extent_along_pull_m", "pull_direction_world", "protruding_submesh_count",
                    ],
                    "properties": {
                        "prim_path": {"type": "string"},
                        "tokens_matched": {"type": "array", "items": {"type": "string"}},
                        "bbox_min_m": _VEC3,
                        "bbox_max_m": _VEC3,
                        "size_m": _VEC3,
                        "grasp_dimension_m": _NULLABLE_NUMBER,
                        "fits_gripper": {"type": ["boolean", "null"]},
                        "source": {"type": "string"},
                        "label": _NULLABLE_STRING,
                        "protrusion_m": _NULLABLE_NUMBER,
                        "moving_link_extent_along_pull_m": _NULLABLE_NUMBER,
                        "pull_direction_world": _VEC3,
                        "protruding_submesh_count": {"type": ["integer", "null"]},
                    },
                },
            ]
        },
        "handle_proxy_status": {
            "type": ["string", "null"],
            "enum": ["protruding_graspable", "protruding_too_large", "protruding_fit_unknown",
                     "no_protruding_part", "no_moving_link", "no_submeshes", None],
        },
        "moving_link_extent_along_pull_m": _NULLABLE_NUMBER,
        "pull_direction_world": _VEC3,
        "opening_direction": {"type": ["string", "null"], "enum": ["lower", "upper", None]},
        "opening_direction_source": _NULLABLE_STRING,
    },
}

LINK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "prim_path", "role", "bbox_size_m", "max_dimension_m", "volume_m3", "has_mass", "has_damping",
    ],
    "properties": {
        "prim_path": {"type": "string"},
        "role": {"type": "string", "enum": ["moving", "base", "other"]},
        "bbox_size_m": _VEC3,
        "max_dimension_m": _NULLABLE_NUMBER,
        "volume_m3": _NULLABLE_NUMBER,
        "has_mass": {"type": "boolean"},
        "has_damping": {"type": "boolean"},
    },
}

OBJECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "object_id", "object_kind", "object_path", "source_usd", "source_asset", "joints", "links",
        "colliders", "rigid_bodies", "mass_api_count", "mass_present", "damping_present", "missing_physics",
        "verdict", "reason", "all_reasons", "needs_enable", "stage", "gpu_status", "gpu_result", "cpu_verdict",
        "cpu_reason", "notes",
    ],
    "properties": {
        "object_id": {"type": "string"},
        "object_kind": {"type": "string"},
        "object_path": _NULLABLE_STRING,
        "source_usd": {"type": "string"},
        "source_asset": _NULLABLE_STRING,
        "joints": {"type": "array", "items": JOINT_SCHEMA},
        "links": {"type": "array", "items": LINK_SCHEMA},
        "colliders": {"type": "integer", "minimum": 0},
        "rigid_bodies": {"type": "integer", "minimum": 0},
        "mass_api_count": {"type": "integer", "minimum": 0},
        "mass_present": {"type": "boolean"},
        "damping_present": {"type": "boolean"},
        "missing_physics": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "reason": {"type": ["string", "null"], "enum": [*REASONS, None]},
        "all_reasons": {"type": "array", "items": {"type": "string", "enum": list(REASONS)}},
        "needs_enable": {"type": "boolean"},
        "stage": {"type": "string", "enum": list(STAGES)},
        "gpu_status": {"type": "string"},
        "gpu_result": {"type": ["object", "null"]},
        "cpu_verdict": {"type": ["string", "null"]},
        "cpu_reason": {"type": ["string", "null"]},
        "notes": {"type": "array", "items": {"type": "string"}},
    },
}

JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "articulation_audit.schema.json",
    "title": "Cerberus articulation audit",
    "type": "object",
    "required": [
        "schema_version", "tool", "generated_utc", "source_usd", "object_set", "gripper_opening",
        "thresholds", "heuristics_log", "objects",
    ],
    "properties": {
        "schema_version": {"type": "integer", "const": SCHEMA_VERSION},
        "tool": {"type": "string"},
        "generated_utc": {"type": "string"},
        "source_usd": {"type": "string"},
        "object_set": {"type": "string"},
        "gripper_opening": {
            "type": "object",
            "required": ["max_opening_m", "status", "source"],
            "properties": {
                "max_opening_m": _NULLABLE_NUMBER,
                "status": {"type": "string", "enum": ["known", "UNKNOWN"]},
                "source": {"type": "string"},
                "margin_m": _NULLABLE_NUMBER,
            },
        },
        "thresholds": {"type": "object"},
        "heuristics_log": {"type": "array", "items": {"type": "object"}},
        "objects": {"type": "array", "items": OBJECT_SCHEMA},
    },
}


def validate_document(data: dict[str, Any]) -> list[str]:
    """Small validator for the emitted document (no ``jsonschema`` dependency on the laptop).

    Returns a list of human-readable errors; empty means valid against the emitted schema contract.
    """
    errors: list[str] = []
    for key in JSON_SCHEMA["required"]:
        if key not in data:
            errors.append(f"missing root key {key!r}")
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    gripper = data.get("gripper_opening")
    if isinstance(gripper, dict):
        if gripper.get("status") not in ("known", "UNKNOWN"):
            errors.append("gripper_opening.status must be known or UNKNOWN")
        if gripper.get("status") == "UNKNOWN" and gripper.get("max_opening_m") is not None:
            errors.append("gripper_opening UNKNOWN must have max_opening_m null")
        if gripper.get("status") == "known" and not isinstance(gripper.get("max_opening_m"), int | float):
            errors.append("gripper_opening known needs a numeric max_opening_m")
    else:
        errors.append("gripper_opening must be an object")
    objects = data.get("objects")
    if not isinstance(objects, list):
        errors.append("objects must be a list")
        return errors
    for i, obj in enumerate(objects):
        if not isinstance(obj, dict):
            errors.append(f"objects[{i}] is not an object")
            continue
        for key in OBJECT_SCHEMA["required"]:
            if key not in obj:
                errors.append(f"objects[{i}] missing {key!r}")
        if obj.get("verdict") not in VERDICTS:
            errors.append(f"objects[{i}].verdict {obj.get('verdict')!r} not in enum")
        reason = obj.get("reason")
        if reason is not None and reason not in REASONS:
            errors.append(f"objects[{i}].reason {reason!r} not in enum")
        if obj.get("stage") not in STAGES:
            errors.append(f"objects[{i}].stage {obj.get('stage')!r} not in enum")
        for j, joint in enumerate(obj.get("joints") or []):
            if joint.get("joint_type") not in JOINT_TYPES:
                errors.append(f"objects[{i}].joints[{j}].joint_type invalid")
            if joint.get("joint_type") != "fixed" and joint.get("raw_units") not in (
                None, "degrees", "stage_units"
            ):
                errors.append(f"objects[{i}].joints[{j}].raw_units invalid")
            direction = joint.get("opening_direction")
            if direction not in (None, "lower", "upper"):
                errors.append(f"objects[{i}].joints[{j}].opening_direction {direction!r} not in lower/upper/null")
    return errors
