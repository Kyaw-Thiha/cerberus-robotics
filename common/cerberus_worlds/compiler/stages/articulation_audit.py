"""Stage ``articulation_audit``: opt-in filter keeping only audited-openable articulated objects.

Default OFF (``profile.articulation_audit.enabled: false``): the stage returns ``skipped`` with an ``opt-in:``
reason (an expected skip, not a degraded package) and writes no product. When enabled it reads the audit JSON
named by the profile (``audit_json``) and the scene's ``interactive_obj_list.json``, and writes
``articulated_openable.yaml`` listing:

* ``allowed`` -- scene-listed articulated object paths whose audit verdict is in ``accept_verdicts``;
* ``blocked`` -- every other listed path with its audit reason (or ``not_in_audit``).

Only audited-openable objects may enter training scenes. A CPU-only ``candidate_openable`` is not accepted unless
the profile explicitly puts it in ``accept_verdicts``; the default accepts only GPU-promoted verdicts
(``openable_by_drive`` / ``openable_by_contact``).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from common.cerberus_worlds.compiler.articulation_audit.schema import AuditDocument
from common.cerberus_worlds.compiler.types import repo_root

NAME = "articulation_audit"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("fetch_check",)
PRODUCT = "articulated_openable.yaml"
DEFAULT_ACCEPT = ("openable_by_drive", "openable_by_contact")


def _resolve_audit_path(ref: str) -> Path:
    path = Path(ref).expanduser()
    return path if path.is_absolute() else repo_root() / path


def _scene_articulated_paths(folder: Path) -> list[str]:
    listing = folder / "interactive_obj_list.json"
    if not listing.is_file():
        return []
    try:
        data = json.loads(listing.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(p) for p in (data.get("articulated") or [])]


def run(ctx) -> dict[str, Any]:
    cfg = ctx.profile.articulation_audit
    if not cfg.get("enabled", False):
        return {
            "status": "skipped",
            "reason": "opt-in: articulation_audit disabled by profile (default off)",
            "enabled": False,
        }
    audit_ref = cfg.get("audit_json")
    if not audit_ref:
        raise RuntimeError("articulation_audit.enabled is true but profile has no articulation_audit.audit_json")
    audit_path = _resolve_audit_path(str(audit_ref))
    if not audit_path.is_file():
        raise RuntimeError(f"articulation_audit audit_json not found: {audit_path}")
    doc = AuditDocument.from_dict(json.loads(audit_path.read_text(encoding="utf-8")))
    accept = tuple(cfg.get("accept_verdicts") or DEFAULT_ACCEPT)
    by_id = {obj.object_id: obj for obj in doc.objects}
    scene_paths = _scene_articulated_paths(ctx.source.folder)
    allowed: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for path in scene_paths:
        audit_obj = by_id.get(path)
        if audit_obj is None:
            blocked.append({"object_path": path, "reason": "not_in_audit"})
            continue
        if audit_obj.verdict in accept:
            allowed.append({
                "object_path": path,
                "object_kind": audit_obj.object_kind,
                "verdict": audit_obj.verdict,
                "stage": audit_obj.stage,
            })
        else:
            blocked.append({
                "object_path": path,
                "object_kind": audit_obj.object_kind,
                "verdict": audit_obj.verdict,
                "reason": audit_obj.reason or audit_obj.gpu_status,
                "stage": audit_obj.stage,
            })
    product = {
        "schema_version": 1,
        "source_audit": str(audit_ref),
        "audit_object_set": doc.object_set,
        "accept_verdicts": list(accept),
        "scene_listed_objects": len(scene_paths),
        "allowed_count": len(allowed),
        "blocked_count": len(blocked),
        "allowed": allowed,
        "blocked": blocked,
        "note": ("Only audited-openable objects may enter training scenes; CPU candidates are not accepted unless "
                 "the profile lists them in accept_verdicts."),
    }
    out = ctx.path(PRODUCT)
    out.write_text(yaml.safe_dump(product, sort_keys=False), encoding="utf-8")
    reasons = Counter(str(entry.get("reason")) for entry in blocked)
    ctx.log(f"articulation_audit: {len(allowed)} allowed / {len(blocked)} blocked "
            f"of {len(scene_paths)} scene-listed articulated objects")
    return {
        "status": "ok",
        "enabled": True,
        "product": PRODUCT,
        "scene_listed_objects": len(scene_paths),
        "allowed": len(allowed),
        "blocked": len(blocked),
        "blocked_reasons": dict(sorted(reasons.items())),
        "accept_verdicts": list(accept),
        "audit_object_set": doc.object_set,
    }
