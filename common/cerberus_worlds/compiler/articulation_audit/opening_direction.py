"""Pure opening-direction helpers for articulation audit JSON documents.

The audit records, per movable joint, whether the handle pull opens the joint toward its LOWER or
UPPER authored limit (``JointAudit.opening_direction``). This module only reads audit documents
(AuditDocument or raw dicts / lists of them) and counts openable joints opening toward the lower or
upper limit; it never opens USD or imports Isaac/torch.

Why this matters: the pre-registered articulated_open predicate (``skill.yaml``, unchanged here)
measures opening toward the farther limit; if any openable audited joint opens toward its LOWER
limit, that predicate may need a v1.1 measured from the initial pose toward the farther limit.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .schema import (
    VERDICT_CANDIDATE,
    VERDICT_CONTACT,
    VERDICT_DRIVE,
    AuditDocument,
    JointAudit,
    ObjectAudit,
)

OPENABLE_VERDICTS: tuple[str, ...] = (VERDICT_CANDIDATE, VERDICT_DRIVE, VERDICT_CONTACT)
OPENING_LOWER = "lower"
OPENING_UPPER = "upper"
MOVABLE_JOINT_TYPES: tuple[str, ...] = ("revolute", "prismatic")


def _documents(source: Any) -> list[AuditDocument | Mapping[str, Any]]:
    if source is None:
        return []
    if isinstance(source, (AuditDocument, Mapping)):
        return [source]
    if isinstance(source, (str, bytes)):
        raise TypeError("opening_direction helpers take audit documents/dicts, not a path")
    return list(source) if isinstance(source, Iterable) else [source]


def _object_value(obj: ObjectAudit | Mapping[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _joint_value(joint: JointAudit | Mapping[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(joint, Mapping):
        return joint.get(key, default)
    return getattr(joint, key, default)


def _is_openable_joint(obj: ObjectAudit | Mapping[str, Any], joint: JointAudit | Mapping[str, Any]) -> bool:
    if _object_value(obj, "verdict") not in OPENABLE_VERDICTS:
        return False
    if _joint_value(joint, "joint_type") not in MOVABLE_JOINT_TYPES:
        return False
    lower = _joint_value(joint, "lower")
    upper = _joint_value(joint, "upper")
    rng = _joint_value(joint, "range")
    if not all(isinstance(v, int | float) for v in (lower, upper)):
        return False
    if isinstance(rng, int | float):
        return rng > 1e-9
    return abs(float(upper) - float(lower)) > 1e-9


def opening_direction_counts(source: Any) -> dict[str, int]:
    """Count openable joints by recorded opening direction (lower / upper / unknown).

    ``source`` is an AuditDocument, a raw audit dict, or an iterable/list of either. Only movable
    joints of openable objects (verdict candidate_openable / openable_by_drive / openable_by_contact)
    with a non-zero range are counted; not_openable objects and fixed joints are ignored.
    """
    counts = {
        "openable_joints": 0,
        OPENING_LOWER: 0,
        OPENING_UPPER: 0,
        "unknown": 0,
        "openable_joints_opening_to_lower": 0,
    }
    for doc in _documents(source):
        objects = doc.get("objects") if isinstance(doc, Mapping) else getattr(doc, "objects", None)
        for obj in objects or []:
            joints = _object_value(obj, "joints") or []
            for joint in joints:
                if not _is_openable_joint(obj, joint):
                    continue
                counts["openable_joints"] += 1
                direction = _joint_value(joint, "opening_direction")
                if direction == OPENING_LOWER:
                    counts[OPENING_LOWER] += 1
                elif direction == OPENING_UPPER:
                    counts[OPENING_UPPER] += 1
                else:
                    counts["unknown"] += 1
    counts["openable_joints_opening_to_lower"] = counts[OPENING_LOWER]
    return counts


def count_openable_joints_opening_to_lower(source: Any) -> int:
    """Small pure counter: openable joints whose recorded opening direction is LOWER."""
    return int(opening_direction_counts(source)["openable_joints_opening_to_lower"])
