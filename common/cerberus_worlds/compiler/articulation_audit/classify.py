"""CPU-stage verdict classifier: ``candidate_openable`` or ``not_openable(reason)``.

Nothing can be ``openable_by_drive`` / ``openable_by_contact`` from CPU alone (that requires the Isaac Lab GPU
stage). The CPU classifier only rejects what USD already proves cannot work and leaves the rest as candidates for
Box A. The reason enum and precedence live here so every caller (CLI, compiler stage, table renderer) agrees.
"""

from __future__ import annotations

import math
from typing import Any

from .schema import (
    REASONS,
    VERDICT_CANDIDATE,
    VERDICT_NOT_OPENABLE,
    JointAudit,
)

#: Primary-reason precedence. ``unresolved_references`` dominates because nothing inside an unresolved asset could be
#: inspected; after that the order follows the task's enum (fixed/zero/locked/handle/collider).
REASON_PRECEDENCE: tuple[str, ...] = (
    "unresolved_references",
    "no_joint",
    "fixed_joint",
    "zero_range",
    "locked_limits",
    "no_collider",
    "handle_too_large",
    "not_checked_on_gpu",
)

MOVABLE_JOINT_TYPES = frozenset({"revolute", "prismatic"})


def _min_range(joint_type: str, thresholds: dict[str, Any]) -> float:
    """Minimum movable range in the joint's normalised units (radians or metres)."""
    if joint_type == "revolute":
        return math.radians(float(thresholds.get("min_range_revolute_deg", 5.0)))
    return float(thresholds.get("min_range_prismatic_m", 0.02))


def joint_reasons(joint: JointAudit, thresholds: dict[str, Any]) -> list[str]:
    """Every CPU blocker on one joint (empty when the joint is a candidate)."""
    reasons: list[str] = []
    if joint.joint_type not in MOVABLE_JOINT_TYPES:
        return reasons
    eps = float(thresholds.get("range_epsilon", 1.0e-6))
    rng = joint.range
    if rng is None:
        # Limits not authored at all: USD defaults are 0..0, so an unverified joint cannot open.
        reasons.append("locked_limits")
    elif abs(rng) <= eps:
        reasons.append("zero_range")
    elif rng < _min_range(joint.joint_type, thresholds):
        reasons.append("locked_limits")
    if joint.joint_enabled is False:
        reasons.append("locked_limits")
    handle = joint.handle
    if handle is not None and handle.fits_gripper is False:
        reasons.append("handle_too_large")
    # keep deterministic order, deduplicated
    return [r for r in REASON_PRECEDENCE if r in reasons]


def collect_reasons(
    joints: list[JointAudit],
    *,
    colliders: int,
    thresholds: dict[str, Any],
    unresolved: bool = False,
) -> list[str]:
    """All CPU blockers for one object, in primary-reason precedence order."""
    found: set[str] = set()
    if unresolved:
        found.add("unresolved_references")
    movable = [j for j in joints if j.joint_type in MOVABLE_JOINT_TYPES]
    if not joints and not unresolved:
        found.add("no_joint")
    elif joints and not movable and not unresolved:
        # Only fixed/other joints: nothing to open.
        found.add("fixed_joint")
    for joint in movable:
        found.update(joint_reasons(joint, thresholds))
    if colliders <= 0 and not unresolved:
        found.add("no_collider")
    return [r for r in REASON_PRECEDENCE if r in found]


def verdict_for(
    joints: list[JointAudit],
    *,
    colliders: int,
    thresholds: dict[str, Any],
    unresolved: bool = False,
) -> tuple[str, str | None, list[str]]:
    """Return ``(verdict, primary_reason, all_reasons)`` for the CPU stage."""
    reasons = collect_reasons(joints, colliders=colliders, thresholds=thresholds, unresolved=unresolved)
    if reasons:
        return VERDICT_NOT_OPENABLE, reasons[0], reasons
    return VERDICT_CANDIDATE, None, []


def is_known_reason(reason: str | None) -> bool:
    return reason is None or reason in REASONS
