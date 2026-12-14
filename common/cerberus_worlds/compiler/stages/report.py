"""Stage ``report``: ``report.json`` and ``report.md`` -- every check with pass/fail and the measured reason.

This stage runs LAST and it runs even when an earlier stage failed: the report is the evidence a coordinator or a future
session reads, and "it died in band_geometry after 41 s at 9.2 GiB on prim /World/.../shelf_0123" is far more useful
than a package directory with some files in it.

``report.json`` carries the machine-readable form (per-stage status/time/peak memory, every check, and one flat
``catalogue`` row), ``report.md`` the human form (a stage table, the check table, and the headline measurements).
Nothing here computes a new number: it formats what the stages measured, so the report cannot disagree with the manifest.
"""

from __future__ import annotations

import json
from typing import Any

NAME = "report"
KIND = "cpu"
NEEDS: tuple[str, ...] = ("validate",)


def catalogue_row(ctx) -> dict[str, Any]:
    """The flat row the catalogue is built from. One row per compiled scene."""
    m = ctx.manifest
    occ = ctx.detail("occupancy", "metrics") or {}
    insp = m.result("inspect")
    band = m.result("band_geometry")
    prox = m.result("proxies")
    doors = ctx.detail("doors_rooms", "doors") or {}
    rooms = ctx.detail("doors_rooms", "rooms") or {}
    val = m.result("validate")
    tour = m.result("tour_candidates")
    mat = ctx.detail("materials", "counts") or {}
    depth = (prox.detail.get("depth_proxy") if prox else {}) or {}
    coll = (prox.detail.get("collision_proxy") if prox else {}) or {}
    peaks = [float((v or {}).get("peak_mib") or 0.0) for v in m.stages.values()]
    feasible = occ.get("footprint_feasible") or {}
    return {
        "scene_id": m.scene.scene_id,
        "source": m.scene.source,
        "category": m.scene.category,
        "profile": m.profile_name,
        "profile_hash": m.profile_hash,
        "tier": m.tier,
        "status": m.status,
        "reason": m.first_note(),
        "assets_present": m.detail("fetch_check", "assets_present"),
        "triangles": m.detail("inspect", "triangles"),
        "mesh_prims": m.detail("inspect", "mesh_prims"),
        "empty_meshes": m.detail("inspect", "empty_meshes"),
        "meters_per_unit": m.detail("inspect", "meters_per_unit"),
        "floor_z": m.detail("inspect", "floor_z"),
        "band_faces": band.detail.get("faces_out") if band else None,
        "depth_proxy_faces": depth.get("faces_out"),
        "collision_boxes": coll.get("boxes"),
        "free_fraction": occ.get("free_fraction"),
        "free_area_m2": occ.get("free_area_m2"),
        "largest_area_m2": occ.get("largest_area_m2"),
        "n_areas_ge_5m2": occ.get("n_areas_ge_min"),
        "aisle_p50_m": occ.get("aisle_p50_m"),
        "aisle_p90_m": occ.get("aisle_p90_m"),
        "open_span_m": occ.get("open_span_m"),
        "sightline_max_m": occ.get("sightline_max_m"),
        "footprint_feasible_m2": feasible.get("feasible_area_m2"),
        "doors": doors.get("count"),
        "passable_doors": doors.get("passable"),
        "door_provider": doors.get("provider"),
        "rooms": rooms.get("count"),
        "rooms_fragmented": rooms.get("fragmented"),
        "materials": mat.get("materials"),
        "materials_textured": mat.get("materials_with_texture"),
        "peak_mib": round(max(peaks), 1) if peaks else 0.0,
        "validate_passes": bool((val.detail.get("passes") if val else False)),
        "tour_reachable": (tour.detail.get("reachable") if tour else None),
        "tour_attempted": (tour.detail.get("attempted") if tour else None),
        "report": "report.json",
        "manifest": "manifest.json",
    }


def _md(ctx, row: dict[str, Any]) -> str:
    m = ctx.manifest
    lines = [
        f"# Compiled scene `{m.scene.label}`",
        "",
        f"* profile `{m.profile_name}` (`{m.profile_hash}`), compiler {m.compiler_version}, tier {m.tier}",
        f"* status **{m.status}**" + (f" -- {m.blocking_failure()}" if m.blocking_failure() else ""),
        f"* source `{m.source_usd}` (hash `{m.source_hash}`)",
        f"* started {m.started_utc}, finished {m.finished_utc or 'not finished'}",
        "",
        "## Stages",
        "",
        "| stage | status | time (s) | peak (MiB) | note |",
        "|---|---|---|---|---|",
    ]
    for name in m.stages:
        data = m.stages[name]
        note = data.get("error") or (data.get("detail") or {}).get("reason") or ""
        lines.append(f"| {name} | {data.get('status')} | {data.get('seconds')} | {data.get('peak_mib')} | "
                     f"{str(note)[:120]} |")
    lines += ["", "## Measurements", ""]
    for key in ("triangles", "mesh_prims", "empty_meshes", "free_fraction", "largest_area_m2", "aisle_p50_m",
                "aisle_p90_m", "open_span_m", "footprint_feasible_m2", "band_faces", "depth_proxy_faces",
                "collision_boxes", "doors", "passable_doors", "rooms", "peak_mib"):
        lines.append(f"* **{key}**: {row.get(key)}")
    val = m.result("validate")
    if val is not None:
        lines += ["", "## Checks", "", "| check | pass | detail |", "|---|---|---|"]
        for name, data in (val.detail.get("checks") or {}).items():
            if not isinstance(data, dict):
                continue
            detail = {k: v for k, v in data.items() if k not in ("pass",) and not isinstance(v, dict)}
            lines.append(f"| {name} | {data.get('pass')} | {json.dumps(detail, default=str)[:240]} |")
    lines += ["", ("_A ground-truth-derived package: the occupancy grid is rasterised from the scene's own meshes, not "
                   "from a sensor. Harness routes are labelled as harness, not simulator._"), ""]
    return "\n".join(lines)


def run(ctx) -> dict[str, Any]:
    row = catalogue_row(ctx)
    doc = {
        "schema_version": 1,
        "manifest": ctx.manifest.to_dict(),
        "catalogue": row,
        "checks": (ctx.detail("validate", "checks") or {}),
        "problems": (ctx.detail("validate", "problems") or []),
        "notes": (ctx.detail("validate", "notes") or []),
    }
    ctx.path("report.json").write_text(json.dumps(doc, indent=2, default=str) + "\n", encoding="utf-8")
    ctx.path("report.md").write_text(_md(ctx, row), encoding="utf-8")
    return {"catalogue": row, "report_md": "report.md", "status_note": ctx.manifest.status}
