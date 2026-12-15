"""Articulation audit: CPU USD inspection, verdict classification, overlay plan, GPU-stage merge and table render.

Only audited-openable objects may enter training scenes. CPU verdicts are ``candidate_openable`` or
``not_openable(reason)``; the Isaac Lab GPU stage (UNRUN on CPU) promotes candidates to ``openable_by_drive`` /
``openable_by_contact`` or rejects them.
"""

from .schema import (
    JSON_SCHEMA,
    STAGE_CPU,
    STAGE_GPU,
    STAGE_NOT_RUN,
    VERDICT_CANDIDATE,
    VERDICT_CONTACT,
    VERDICT_DRIVE,
    VERDICT_NOT_OPENABLE,
    AuditDocument,
    HandleGeometry,
    JointAudit,
    LinkInfo,
    ObjectAudit,
    validate_document,
)

__all__ = [
    "JSON_SCHEMA",
    "STAGE_CPU",
    "STAGE_GPU",
    "STAGE_NOT_RUN",
    "VERDICT_CANDIDATE",
    "VERDICT_CONTACT",
    "VERDICT_DRIVE",
    "VERDICT_NOT_OPENABLE",
    "AuditDocument",
    "HandleGeometry",
    "JointAudit",
    "LinkInfo",
    "ObjectAudit",
    "validate_document",
]
