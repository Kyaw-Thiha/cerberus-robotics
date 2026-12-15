"""Render ``docs/articulation_audit.md`` (one table per object set) and a sanitized summary JSON.

Honesty: every row carries the stage that produced it (``CPU INFERRED`` / ``GPU MEASURED`` / ``NOT RUN``). The
committed Markdown/JSON never carry hashes, source paths, USD or mesh data: GRScenes is CC BY-NC-SA 4.0, so only
object kinds and joint numbers are emitted here (full per-asset audit JSONs stay outside git in the status dir).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import (
    STAGE_CPU,
    STAGE_NOT_RUN,
    AuditDocument,
    JointAudit,
    ObjectAudit,
)

#: Fixed section order and the NOT RUN placeholders for object sets that are not local on the CPU laptop.
FIXED_SECTIONS: tuple[str, ...] = (
    "Isaac Lab cabinet",
    "Arena Lightwheel kitchen fixtures",
    "GRScenes interaction home",
    "GRScenes interaction restaurant",
    "GRScenes retail",
)
PLACEHOLDER_ROWS: dict[str, list[dict[str, str]]] = {
    "Isaac Lab cabinet": [
        {"object": "cabinet (Isaac-Open-Drawer-Franka-v0)", "kind": "cabinet",
         "reason": "asset_not_local", "note": "Isaac Lab cabinet USD not present locally; no download (CPU-only)"},
    ],
    "Arena Lightwheel kitchen fixtures": [
        {"object": "cabinet", "kind": "cabinet", "reason": "asset_not_local",
         "note": "Lightwheel/Arena kitchen asset cache not present locally; no multi-GB download"},
        {"object": "drawer", "kind": "drawer", "reason": "asset_not_local",
         "note": "Lightwheel/Arena kitchen asset cache not present locally; no multi-GB download"},
        {"object": "fridge", "kind": "fridge", "reason": "asset_not_local",
         "note": "Lightwheel/Arena kitchen asset cache not present locally; no multi-GB download"},
        {"object": "microwave", "kind": "microwave", "reason": "asset_not_local",
         "note": "Lightwheel/Arena kitchen asset cache not present locally; no multi-GB download"},
    ],
    "GRScenes interaction home": [],
    "GRScenes interaction restaurant": [],
    "GRScenes retail": [
        {"object": "retail (not audited locally)", "kind": "retail",
         "reason": "asset_not_local",
         "note": "no retail scene audit produced locally"},
    ],
}


def _as_doc(item: AuditDocument | dict[str, Any]) -> AuditDocument:
    return item if isinstance(item, AuditDocument) else AuditDocument.from_dict(item)


def _fmt_limits(joint: JointAudit) -> str:
    if joint.joint_type not in ("revolute", "prismatic"):
        return f"{joint.joint_type}"
    unit = joint.normalized_units or ""
    raw_unit = joint.raw_units or ""
    lo = "-" if joint.lower is None else f"{joint.lower:.3f}"
    hi = "-" if joint.upper is None else f"{joint.upper:.3f}"
    rlo = "-" if joint.lower_raw is None else f"{joint.lower_raw:g}"
    rhi = "-" if joint.upper_raw is None else f"{joint.upper_raw:g}"
    enabled = "?" if joint.joint_enabled is None else str(bool(joint.joint_enabled)).lower()
    return f"{joint.joint_type} {lo}..{hi} {unit} (raw {rlo}..{rhi} {raw_unit}); enabled={enabled}"


def _joints_cell(obj: ObjectAudit) -> str:
    if not obj.joints:
        return "none"
    parts: list[str] = []
    for joint in obj.joints[:3]:
        parts.append(_fmt_limits(joint))
    if len(obj.joints) > 3:
        parts.append(f"(+{len(obj.joints) - 3} more)")
    return "; ".join(parts)


def _drive_cell(obj: ObjectAudit) -> str:
    present = [j.drive for j in obj.joints if (j.drive or {}).get("present")]
    if not present:
        return "none"
    first = present[0]
    return (f"{first.get('type') or 'drive'}(stiff={first.get('stiffness')}, "
            f"damp={first.get('damping')}, maxF={first.get('max_force')})")


def _handle_cell(obj: ObjectAudit) -> str:
    handles = [j.handle for j in obj.joints if j.handle is not None]
    if not handles:
        return "no prim"
    handle = handles[0]
    fit = "UNKNOWN" if handle.fits_gripper is None else ("fits" if handle.fits_gripper else "too_large")
    size = "-" if handle.grasp_dimension_m is None else f"{handle.grasp_dimension_m:.3f} m"
    return f"{fit} ({size})"


def _reason_cell(obj: ObjectAudit) -> str:
    if obj.reason is None:
        return "-"
    extra = [r for r in obj.all_reasons if r != obj.reason]
    return obj.reason + (f" (+{','.join(extra)})" if extra else "")


def _object_row(obj: ObjectAudit, label: str) -> str:
    kind = obj.object_kind or "unknown"
    cells = [
        label,
        kind,
        _joints_cell(obj),
        _drive_cell(obj),
        str(obj.colliders),
        "yes" if obj.mass_present else "missing",
        _handle_cell(obj),
        obj.verdict,
        _reason_cell(obj),
        obj.stage,
    ]
    return "| " + " | ".join(cells) + " |"


def _table_header() -> list[str]:
    return [
        "| object | kind | joints / limits | drive | colliders | mass | handle fit | verdict | reason | stage |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]


def _placeholder_rows(rows: list[dict[str, str]]) -> list[str]:
    lines: list[str] = []
    for row in rows:
        cells = [
            row["object"], row["kind"], "-", "-", "0", "missing", "no prim",
            "NOT RUN", row["reason"], STAGE_NOT_RUN,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _rows_for_doc(doc: AuditDocument, title: str) -> list[str]:
    """Table body rows for one audit document (no header; the renderer emits one header per object set)."""
    objects = doc.objects
    resolved = [o for o in objects if o.reason != "unresolved_references"]
    unresolved = [o for o in objects if o.reason == "unresolved_references"]
    lines: list[str] = []
    if unresolved:
        cells = [
            f"unresolved scene refs ({len(unresolved)} objects)", "multiple", "-", "-", "0", "missing",
            "no prim", "not_openable", "unresolved_references", STAGE_CPU,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if resolved:
        counters: dict[str, int] = Counter()
        for obj in resolved:
            kind = obj.object_kind or "unknown"
            counters[kind] += 1
            lines.append(_object_row(obj, f"{kind}#{counters[kind]}"))
    return lines


def render_markdown(
    documents: list[AuditDocument | dict[str, Any]],
    out_path: str | Path,
    *,
    title: str = "Articulation audit",
    include_placeholders: bool = True,
) -> Path:
    """Write one Markdown table per object set; unknown sets are appended after the fixed sections."""
    docs = [_as_doc(d) for d in documents]
    by_set: dict[str, list[AuditDocument]] = {}
    for doc in docs:
        by_set.setdefault(doc.object_set, []).append(doc)
    order = list(FIXED_SECTIONS)
    for name in sorted(by_set):
        if name not in order:
            order.append(name)

    lines: list[str] = [f"# {title}", ""]
    lines.append("Generated by `python -m common.cerberus_worlds.compiler.articulation_audit.cli`. "
                 "Labels: **CPU INFERRED** = `usd-core` inspection on CPU, never a simulator; "
                 "**GPU MEASURED** = Box A Isaac Lab run (not run in this CPU stage); "
                 "**NOT RUN** = asset not present locally or target not exercised.")
    lines.append("")
    grippers = {json.dumps(d.gripper_opening, sort_keys=True) for d in docs if d.gripper_opening}
    if grippers:
        first = next(iter(sorted(grippers)))
        lines.append(f"Gripper opening record: `{first}` (INFERRED from the embodiment spec, not measured in sim).")
        lines.append("")
    lines.append("License note: GRScenes is CC BY-NC-SA 4.0. This table carries only object kinds and joint numbers, "
                 "no scene data, no USD, no mesh data and no model hashes; full per-asset audit JSONs stay outside "
                 "git in the status directory.")
    lines.append("")

    for name in order:
        rows: list[str] = []
        set_docs = by_set.get(name, [])
        if set_docs:
            for doc in set_docs:
                rows.extend(_rows_for_doc(doc, name))
            if not rows:
                rows.append("_No audit objects in this set (NOT RUN on CPU)._")
        elif include_placeholders and name in PLACEHOLDER_ROWS:
            placeholders = PLACEHOLDER_ROWS[name]
            if placeholders:
                rows.extend(_placeholder_rows(placeholders))
            else:
                rows.append("_No local audit rows for this object set (NOT RUN on CPU)._")
        if not rows:
            continue
        lines.append(f"## {name}")
        lines.append("")
        lines.extend(_table_header())
        lines.extend(rows)
        lines.append("")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out


def summarize_documents(documents: list[AuditDocument | dict[str, Any]]) -> dict[str, Any]:
    """Sanitized aggregate summary (no paths, hashes, object paths or mesh data)."""
    docs = [_as_doc(d) for d in documents]
    sets: dict[str, dict[str, Any]] = {}
    for doc in docs:
        bucket = sets.setdefault(doc.object_set, {
            "documents": 0, "objects": 0, "resolved": 0, "unresolved": 0,
            "kinds": Counter(), "verdicts": Counter(), "reasons": Counter(),
            "joint_types": Counter(), "joints_enabled_false": 0, "joints_enabled_true": 0,
            "joints_enabled_unknown": 0, "drives_present": 0, "friction_present": 0,
            "mass_present": 0, "colliders_present": 0, "rigid_bodies_present": 0,
            "handle_matches": 0, "handle_too_large": 0,
            "limits": {"revolute_deg": {"min": None, "max": None, "count": 0},
                       "prismatic_m": {"min": None, "max": None, "count": 0}},
        })
        bucket["documents"] += 1
        for obj in doc.objects:
            bucket["objects"] += 1
            if obj.reason == "unresolved_references":
                bucket["unresolved"] += 1
            else:
                bucket["resolved"] += 1
            bucket["kinds"][obj.object_kind or "unknown"] += 1
            bucket["verdicts"][obj.verdict] += 1
            bucket["reasons"][obj.reason or "none"] += 1
            if obj.mass_present:
                bucket["mass_present"] += 1
            if obj.colliders > 0:
                bucket["colliders_present"] += 1
            if obj.rigid_bodies > 0:
                bucket["rigid_bodies_present"] += 1
            for joint in obj.joints:
                bucket["joint_types"][joint.joint_type] += 1
                if joint.joint_enabled is False:
                    bucket["joints_enabled_false"] += 1
                elif joint.joint_enabled is True:
                    bucket["joints_enabled_true"] += 1
                else:
                    bucket["joints_enabled_unknown"] += 1
                if (joint.drive or {}).get("present"):
                    bucket["drives_present"] += 1
                if (joint.friction or {}).get("present"):
                    bucket["friction_present"] += 1
                if joint.handle is not None:
                    bucket["handle_matches"] += 1
                    if joint.handle.fits_gripper is False:
                        bucket["handle_too_large"] += 1
                if joint.joint_type == "revolute" and joint.lower_raw is not None and joint.upper_raw is not None:
                    key = "revolute_deg"
                    lo, hi = joint.lower_raw, joint.upper_raw
                elif joint.joint_type == "prismatic" and joint.lower is not None and joint.upper is not None:
                    key = "prismatic_m"
                    lo, hi = joint.lower, joint.upper
                else:
                    continue
                lim = bucket["limits"][key]
                lim["count"] += 1
                lim["min"] = lo if lim["min"] is None else min(lim["min"], lo)
                lim["max"] = hi if lim["max"] is None else max(lim["max"], hi)
    out_sets: dict[str, Any] = {}
    for name, data in sorted(sets.items()):
        clean = {}
        for key, value in data.items():
            if isinstance(value, Counter):
                clean[key] = dict(sorted(value.items()))
            else:
                clean[key] = value
        for lim in clean["limits"].values():
            if lim["min"] is not None:
                lim["min"] = round(lim["min"], 6)
                lim["max"] = round(lim["max"], 6)
        out_sets[name] = clean
    return {
        "schema_version": 1,
        "label": ("INFERRED (CPU usd-core inspection, never run in a simulator) unless a row says GPU MEASURED / "
                  "NOT RUN"),
        "objects_sets": out_sets,
    }


def write_summary(documents: list[AuditDocument | dict[str, Any]], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summarize_documents(documents), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
