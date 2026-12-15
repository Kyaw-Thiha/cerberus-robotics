"""Overlay plan for objects that have no mass/damping in their source USD.

This module NEVER edits a source USD and never writes GRScenes content into git: it only turns audit facts into an
OVERLAY PLAN (JSON) with one assigned mass and damping entry per link. Every generated value is labelled
``assigned`` (not measured) and the formula/range lives in ``config.yaml`` (``overlay`` section). Applying the plan is
a separate, explicit GPU/offline step (see docs/articulation_audit_runbook.md) that writes a new layer, never the
dataset USD.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .schema import AuditDocument
from .usd_inspect import load_config, utc_now

TOOL_NAME = "cerberus.articulation_audit.assign_missing_physics"


def _assigned(value: float, formula: str, source: str = "config.yaml:overlay") -> dict[str, Any]:
    return {
        "value": round(float(value), 6),
        "label": "assigned",
        "measured": False,
        "formula": formula,
        "source": source,
    }


def assigned_mass(max_dimension_m: float | None, mass_cfg: dict[str, Any]) -> float:
    coeff = float(mass_cfg.get("coeff_kg_per_m2", 3.0))
    lo = float(mass_cfg.get("min_kg", 0.05))
    hi = float(mass_cfg.get("max_kg", 8.0))
    if max_dimension_m is None:
        value = float(mass_cfg.get("default_kg_if_bbox_unknown", 0.5))
    else:
        value = coeff * float(max_dimension_m) ** 2
    return min(max(value, lo), hi)


def plan_overlay(document: AuditDocument | dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the overlay plan for every object whose ``missing_physics`` contains mass or damping."""
    cfg = cfg or load_config()
    doc = document if isinstance(document, AuditDocument) else AuditDocument.from_dict(document)
    overlay_cfg = dict(cfg.get("overlay") or {})
    mass_cfg = dict(overlay_cfg.get("mass") or {})
    damping_cfg = dict(overlay_cfg.get("damping") or {})
    mass_formula = str(mass_cfg.get("formula", "clamp(coeff_kg_per_m2 * max_dimension_m**2, min_kg, max_kg)"))
    linear_damping = min(max(float(damping_cfg.get("linear_damping", 0.05)),
                             float(damping_cfg.get("min", 0.01))),
                         float(damping_cfg.get("max", 1.0)))
    angular_damping = min(max(float(damping_cfg.get("angular_damping", 0.10)),
                              float(damping_cfg.get("min", 0.01))),
                          float(damping_cfg.get("max", 1.0)))
    damping_formula = (f"within config [min={damping_cfg.get('min')}, max={damping_cfg.get('max')}]: "
                       "static assigned values")
    planned: list[dict[str, Any]] = []
    skipped = 0
    for obj in doc.objects:
        missing = list(obj.missing_physics)
        if "mass" not in missing and "damping" not in missing:
            skipped += 1
            continue
        links = obj.links
        if not links:
            links = []
        link_entries: list[dict[str, Any]] = []
        for link in links:
            mass = assigned_mass(link.max_dimension_m, mass_cfg)
            link_entries.append({
                "prim_path": link.prim_path,
                "role": link.role,
                "bbox_size_m": link.bbox_size_m,
                "max_dimension_m": link.max_dimension_m,
                "mass_kg": _assigned(mass, mass_formula),
                "linear_damping": _assigned(linear_damping, damping_formula),
                "angular_damping": _assigned(angular_damping, damping_formula),
            })
        if not link_entries:
            # No link geometry was measurable: still plan an entry for the object root so nothing is silently dropped.
            fallback_path = obj.object_path or obj.object_id
            link_entries.append({
                "prim_path": fallback_path,
                "role": "other",
                "bbox_size_m": None,
                "max_dimension_m": None,
                "mass_kg": _assigned(assigned_mass(None, mass_cfg), mass_formula),
                "linear_damping": _assigned(linear_damping, damping_formula),
                "angular_damping": _assigned(angular_damping, damping_formula),
            })
        planned.append({
            "object_id": obj.object_id,
            "object_kind": obj.object_kind,
            "object_path": obj.object_path,
            "source_usd": obj.source_usd,
            "source_asset": obj.source_asset,
            "missing_physics": missing,
            "links": link_entries,
        })
    return {
        "schema_version": 1,
        "tool": TOOL_NAME,
        "generated_utc": utc_now(),
        "plan_type": "OVERLAY_PLAN_NOT_APPLIED",
        "note": ("OVERLAY PLAN ONLY: every value is assigned (not measured). The source USD is never modified in "
                 "place; applying this plan writes a new overlay layer. Do not commit GRScenes data into git."),
        "source_usd": doc.source_usd,
        "object_set": doc.object_set,
        "formula": {
            "mass": mass_cfg,
            "damping": damping_cfg,
            "mass_formula": mass_formula,
            "damping_formula": damping_formula,
        },
        "objects_considered": len(doc.objects),
        "objects_needing_overlay": len(planned),
        "objects_skipped_already_have_mass_and_damping": skipped,
        "objects": planned,
    }


def write_overlay_plan(plan: dict[str, Any], path: str | Path) -> Path:
    import json

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return out
