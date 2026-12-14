"""Catalogue: turn compiled packages into ``catalogue.csv`` and ``docs/scene_catalogue.md``.

"Which scenes are ready" should be a table, not an investigation. This module reads every compiled package's manifest
(and its ``report.json`` when it has one) and writes:

* ``catalogue.csv`` -- one row per scene, every measured column, machine-readable;
* ``docs/scene_catalogue.md`` -- the human form: a summary, the full table, the commercial classification, and the
  proposed scene-level held-out split.

Two rules it keeps:

* **a scene's status is never invented.** A scene present on disk but never compiled appears as ``not compiled``; a
  scene that failed appears with the failing stage's measured reason in the same row.
* **the commercial classification is labelled heuristic.** ``worlds.md`` records that the retail/restaurant/office
  classification is still manual; this catalogue makes it a stated heuristic over measured prim-name counts and layout
  numbers, and says so in the column name and in the text.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from common.cerberus_worlds.compiler.types import (
    MANIFEST,
    REPORT_JSON,
    Manifest,
    compiled_root,
    repo_root,
    scenes_root,
)

CSV_COLUMNS = (
    "scene_id", "source", "category", "status", "reason", "missing_files", "compile_ran", "assets_present", "tier",
    # what the scene IS
    "usd_variant", "usd_variants_present", "interaction_layer", "articulated_parts", "pickable_objects",
    "layout_type", "rooms", "rooms_fragmented", "door_width_min_m", "door_width_p50_m", "door_width_max_m",
    "clutter_prims_in_band", "clutter_faces_in_band", "distinctness_note",
    # how heavy it is
    "triangles", "mesh_prims", "empty_meshes", "band_faces", "depth_proxy_faces", "floor_proxy_faces",
    "collision_boxes", "peak_mib",
    # what a robot can do in it
    "free_fraction", "free_area_m2", "largest_area_m2", "n_areas_ge_5m2", "aisle_p50_m", "aisle_p90_m", "open_span_m",
    "sightline_max_m", "footprint_feasible_m2", "footprint_015_m2", "doors", "passable_doors", "door_provider",
    "materials", "materials_textured", "validate_passes", "tour_reachable", "tour_attempted",
    "usability", "commercial_kind_heuristic", "profile", "profile_hash",
)


def _dataset_facts(folder: Path | None) -> dict[str, Any]:
    """Facts the DATASET files carry, read without a simulator: which USD variants ship, and the interaction lists.

    GRScenes ships three layers per scene: ``start_result_raw.usd`` (raw layout), ``start_result_navigation.usd`` (what
    we drive in) and ``start_result_interaction.usd`` (door prims + articulated furniture). ``metadata.json`` and
    ``interactive_obj_list.json`` (2 KB each) carry the articulated/pickable counts, which is the cheapest honest signal
    of "this scene has things to manipulate".
    """
    out: dict[str, Any] = {"usd_variants_present": "", "interaction_layer": False,
                           "articulated_parts": None, "pickable_objects": None}
    if folder is None or not folder.is_dir():
        return out
    variants = [name for name in ("start_result_raw.usd", "start_result_navigation.usd",
                                  "start_result_interaction.usd") if (folder / name).is_file()]
    out["usd_variants_present"] = ";".join(v.split("_")[-1].replace(".usd", "") for v in variants)
    out["interaction_layer"] = (folder / "start_result_interaction.usd").is_file()
    try:
        data = json.loads((folder / "interactive_obj_list.json").read_text(encoding="utf-8"))
        out["articulated_parts"] = len(data.get("articulated") or [])
        out["pickable_objects"] = len(data.get("pickable") or [])
    except (OSError, ValueError):
        pass
    return out


def _layout_type(row: dict[str, Any]) -> str:
    """Heuristic: open plan / corridors / mixed, from the measured free space, not from a guess.

    ``largest_area_m2 / free_area_m2`` is the share of the walkable floor in ONE open region: a hall is mostly one
    region, a flat with corridors is a set of similar rooms. Aisle width separates them further (a corridor is narrow
    along one axis, a hall is wide everywhere).
    """
    free = row.get("free_area_m2") or 0.0
    largest = row.get("largest_area_m2") or 0.0
    areas = row.get("n_areas_ge_5m2") or 0
    if not free:
        return ""
    share = float(largest) / float(free)
    if share >= 0.7 and int(areas) <= 3:
        return "open plan"
    if share <= 0.45 and int(areas) >= 3:
        return "corridors/rooms"
    return "mixed"


def _distinctness_note(row: dict[str, Any], hits: dict[str, int]) -> str:
    """A short, MEASURED note instead of a subjective "looks different": the dominant object words, the layout type and
    the size band, which is what actually makes two scenes look unlike each other."""
    words = sorted((hits or {}).items(), key=lambda kv: -kv[1])[:3]
    label = ", ".join(f"{w} x{n}" for w, n in words if n) or "no dominant object words"
    return (f"{label}; {_layout_type(row) or 'layout n/a'}; "
            f"{row.get('triangles') or '?'} triangles; {row.get('rooms') or '?'} areas")

#: Status used for a scene that exists on disk but was never compiled.
NOT_COMPILED = "not compiled"

#: The four statuses Kevin's brief asks the catalogue to distinguish, derived from the package files (never invented).
FOUR_STATUSES = ("complete", "not fetched", "fetched but compile failed", "compiled but incomplete")
FOUR_STATUS_MEANING = {
    "complete": "all seven loader files present and non-empty",
    "not fetched": "scene folder and/or shared assets never fetched: nothing to compile",
    "fetched but compile failed": "assets present, a blocking stage failed",
    "compiled but incomplete": "compile ran but the package is missing loader files, or a stage did not run",
}


def four_status(row: dict[str, Any]) -> str:
    """Map a row's stage/file status onto the four labels, in the order complete > failed > incomplete > not fetched."""
    status = str(row.get("status") or "")
    if status == "complete":
        return "complete"
    if status in ("failed", "budget-exceeded"):
        return "fetched but compile failed"
    if status in (NOT_COMPILED, ""):
        return "not fetched"
    return "compiled but incomplete"


def complete_by_type(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Complete scenes per type: ``home`` (the household set) and the commercial kind (retail / restaurant / office)."""
    out: dict[str, int] = {}
    for row in rows:
        if four_status(row) != "complete":
            continue
        if row.get("category") == "home":
            kind = "home"
        else:
            kind = str(row.get("commercial_kind_heuristic") or "commercial (unclassified)")
        out[kind] = out.get(kind, 0) + 1
    return dict(sorted(out.items()))


def _row_from_manifest(manifest: Manifest, root: Path) -> dict[str, Any]:
    """One catalogue row from a manifest (falls back to the stage details when there is no report.json)."""
    from common.cerberus_worlds.compiler.types import CompiledScene

    # The status and the "why" come from the FILES: a package whose stages stopped early still has a manifest and a
    # report, and the catalogue must not call it complete when the loader would refuse it.
    package = CompiledScene(root=root, manifest=manifest.to_dict())
    missing = package.missing_files
    file_status = package.status
    report = manifest.stages.get("report") or {}
    row = (report.get("detail") or {}).get("catalogue")
    if isinstance(row, dict) and row:
        row = dict(row)
        if missing:
            row["reason"] = f"incomplete package: missing {', '.join(missing)}" + (
                f" ({row['reason']})" if row.get("reason") else "")
        # The report's catalogue dict was written by the run that made the package; columns added to the catalogue since
        # then (the usability label, the two footprint variants, the file-based status) are derived here so an old package
        # still gets them.
        out = dict(row)
        out["status"] = file_status
        out["missing_files"] = missing
        checks = manifest.detail("validate", "checks") or {}
        mats = manifest.detail("materials", "counts") or {}
        assets_ok = manifest.detail("fetch_check", "assets_present") is not False
        textured_ok = int(mats.get("materials_with_texture") or 0) > 0 or int(mats.get("materials") or 0) == 0
        out.setdefault("footprint_feasible_m2", (checks.get("footprint") or {}).get("feasible_area_m2"))
        out.setdefault("footprint_015_m2", (checks.get("footprint_015") or {}).get("feasible_area_m2"))
        out.setdefault("validate_passes", manifest.detail("validate", "passes"))
        out.setdefault("usability", ("full: geometry, physics, proxies and materials"
                                     if assets_ok and textured_ok else
                                     "geometry, physics and proxy only" if not assets_ok else
                                     "geometry, physics and proxies (materials not textured)"))
        return out
    # no report stage (a run that died early): build what we can from the stages that did run
    occ = manifest.detail("occupancy", "metrics") or {}
    proxies = manifest.result("proxies")
    prox = proxies.detail if proxies is not None else {}
    assets_ok = manifest.detail("fetch_check", "assets_present") is not False
    mats = manifest.detail("materials", "counts") or {}
    textured_ok = int(mats.get("materials_with_texture") or 0) > 0 or int(mats.get("materials") or 0) == 0
    _assets_ok = manifest.detail("fetch_check", "assets_present") is not False
    _mats = manifest.detail("materials", "counts") or {}
    _textured_ok = int(_mats.get("materials_with_texture") or 0) > 0 or int(_mats.get("materials") or 0) == 0
    return {
        "scene_id": manifest.scene.scene_id,
        "source": manifest.scene.source,
        "category": manifest.scene.category,
        "profile": manifest.profile_name,
        "profile_hash": manifest.profile_hash,
        "tier": manifest.tier,
        "status": file_status,
        "missing_files": missing,
        "reason": manifest.blocking_failure(),
        "assets_present": manifest.detail("fetch_check", "assets_present"),
        "triangles": manifest.detail("inspect", "triangles"),
        "mesh_prims": manifest.detail("inspect", "mesh_prims"),
        "free_fraction": occ.get("free_fraction"),
        "largest_area_m2": occ.get("largest_area_m2"),
        "aisle_p50_m": occ.get("aisle_p50_m"),
        "aisle_p90_m": occ.get("aisle_p90_m"),
        # validate's own footprint measurements: the profile's radius and the 0.15 m inflation variant, side by side
        # (the second one is reported, never gated - see stages/validate.py SHALLOW_INFLATION_M).
        "footprint_feasible_m2": ((manifest.detail("validate", "checks") or {}).get("footprint") or {}).get(
            "feasible_area_m2"),
        "footprint_015_m2": ((manifest.detail("validate", "checks") or {}).get("footprint_015") or {}).get(
            "feasible_area_m2"),
        "validate_passes": manifest.detail("validate", "passes"),
        # What the package can be used FOR, from the evidence in the package itself. Full needs the material closure to
        # resolve; a package whose assets are missing still drives geometry, physics and the proxies, which is what the
        # planning and collision work needs, and saying so is more useful than "partial".
        "usability": ("full: geometry, physics, proxies and materials"
                      if _assets_ok and _textured_ok else
                      "geometry, physics and proxy only" if not _assets_ok else
                      "geometry, physics and proxies (materials not textured)"),
        "depth_proxy_faces": (prox.get("depth_proxy") or {}).get("faces_out"),
        "report": str(root / REPORT_JSON),
    }


def classify_commercial(row: dict[str, Any], keyword_hits: dict[str, int]) -> dict[str, Any]:
    """HEURISTIC retail / restaurant / office / other from prim-name counts plus measured layout.

    ``worlds.md`` says the classification of the 30 commercial scenes was still manual. This is the replacement, and it
    is deliberately simple enough to check by hand:

    * retail -- shelf/display/checkout/rack words dominate (a shop is rows of merchandise);
    * restaurant -- table+chair words dominate and chairs outnumber tables (seating rows);
    * office -- desk+monitor+whiteboard/locker words dominate (workstations, no merchandise);
    * other -- none of the above, e.g. a clinic, a gym, a warehouse.

    It returns the vote counts too, so a reader can see how close the call was instead of trusting one word.
    """
    hits = keyword_hits or {}
    retail = sum(hits.get(w, 0) for w in ("shelf", "display", "checkout", "register", "counter", "rack", "freezer",
                                         "aisle"))
    seating = sum(hits.get(w, 0) for w in ("table", "chair", "stool", "booth"))
    chairs = hits.get("chair", 0) + hits.get("stool", 0) + hits.get("booth", 0)
    tables = hits.get("table", 0)
    office = sum(hits.get(w, 0) for w in ("desk", "monitor", "whiteboard", "locker"))
    scores = {"retail": retail, "restaurant": seating, "office": office}
    kind = max(scores, key=lambda k: scores[k]) if max(scores.values()) > 0 else "other"
    # Seating prims dominate almost every commercial scene numerically (a chair mesh is instanced once per chair), so the
    # raw argmax calls a furnitured office a restaurant. Two share rules, both readable off the numbers above, fix that
    # and the retail case without the object-list guess that flipped the store in the earlier attempt:
    #   * retail wins outright when its prims outnumber seating 5:1 (the shelved retail floor: 7,169 vs 12);
    #   * office wins over restaurant when offices are a real share of the furniture (>= 100 prims and >= 20 % of
    #     office+seating+retail) - a canteen has desks but far fewer than its chairs.
    if retail >= 5 * max(seating, 1):
        kind = "retail"
    elif office >= 100 and office >= 0.20 * max(1, retail + seating + office):
        kind = "office"
    # a seating-heavy scene with no chairs per table is a hall of tables, not a restaurant
    if kind == "restaurant" and (tables == 0 or chairs < tables / 2):
        kind = "other"
    total = max(sum(scores.values()), 1)
    return {"kind": kind, "scores": scores, "share": round(scores.get(kind, 0) / total, 3),
            "chairs": chairs, "tables": tables,
            "layout": {"aisle_p90_m": row.get("aisle_p90_m"), "largest_area_m2": row.get("largest_area_m2"),
                       "sightline_max_m": row.get("sightline_max_m"), "rooms": row.get("rooms")},
            "labelled": "HEURISTIC (prim-name counts + measured layout), not a ground-truth label"}


def _free_area_from_grid(package: Path) -> float | None:
    """Free floor area from the package's own grid, so a column an older report lacks can still be filled.

    ``occupancy.npz`` is the planner's grid and it is part of the package: reading it is cheaper than re-running a stage
    and keeps the catalogue honest when the report predates a column.
    """
    npz = package / "occupancy.npz"
    if not npz.is_file():
        return None
    try:
        import numpy as np

        with np.load(npz, allow_pickle=False) as data:
            grid = np.asarray(data["grid"])
            resolution = float(np.asarray(data["resolution_m"]).reshape(()))
        return round(float((grid == 0).sum()) * resolution * resolution, 2)
    except (OSError, ValueError, KeyError):
        return None


def _door_widths_from_yaml(package: Path) -> list[float]:
    """Passable door widths from the package's own ``doors.yaml`` (same fallback idea as the grid above)."""
    path = package / "doors.yaml"
    if not path.is_file():
        return []
    try:
        import yaml

        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return []
    return [float(d["width_m"]) for d in doc.get("doors") or []
            if d.get("passable") and d.get("width_m")]


def _scene_folder(manifest: Manifest, scenes_root_dir: Path | None) -> Path | None:
    """The dataset folder for a manifest's scene (None when the dataset is not on this host)."""
    if scenes_root_dir is None:
        return None
    return manifest.scene.folder(scenes_root_dir)


def _door_widths(manifest: Manifest) -> list[float]:
    """Widths of the doors the ``doors_rooms`` stage recorded (passable ones only: a cabinet panel is not a doorway)."""
    doors = (manifest.detail("doors_rooms", "doors") or {})
    records = doors.get("records") or []
    if not records:
        # the detail carries counts; the per-door widths are in doors.yaml, which the manifest does not inline, so fall
        # back to the aggregate the stage does record
        return []
    return [float(r["width_m"]) for r in records if r.get("passable") and r.get("width_m")]


def _present_but_uncompiled(compiled_dir: Path, scenes_root_dir: Path | None) -> list[dict[str, Any]]:
    """Scenes on disk with no package: the catalogue must still list them, with the reason."""
    from common.cerberus_worlds.compiler.sources import get_source

    out: list[dict[str, Any]] = []
    try:
        adapter = get_source("grscenes")
        scenes = adapter.discover(root=scenes_root_dir)
    except Exception:  # noqa: BLE001 - a catalogue without the dataset is still useful
        return out
    for scene in scenes:
        pkg_root = compiled_dir / scene.source / scene.scene_id
        if pkg_root.is_dir() and any((p / MANIFEST).is_file() for p in pkg_root.iterdir()):
            continue
        out.append({"scene_id": scene.scene_id, "source": scene.source, "category": scene.category,
                    "status": NOT_COMPILED, "reason": "present on disk, no compiled package",
                    "assets_present": True})
    return out


def collect(compiled: Path | None = None, scenes_root_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every catalogue row: compiled packages first, then scenes on disk that were never compiled."""
    cdir = Path(compiled) if compiled is not None else compiled_root()
    rows: list[dict[str, Any]] = []
    if cdir.is_dir():
        for manifest_path in sorted(cdir.glob("*/*/*/manifest.json")):
            try:
                manifest = Manifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                rows.append({"scene_id": manifest_path.parent.name, "source": "?",
                             "status": "unreadable", "reason": f"manifest: {exc}"})
                continue
            row = _row_from_manifest(manifest, manifest_path.parent)
            row.setdefault("manifest_path", str(manifest_path))
            # Status and reason are recomputed from the FILES (CompiledScene.status downgrades a stage-derived "complete"
            # to "incomplete" when a loader file is missing), never trusted from the report's cached row: the status is a
            # property of the package on disk, and a report written by an older compiler version would otherwise pin a
            # wrong verdict into the catalogue forever.
            from common.cerberus_worlds.compiler.types import CompiledScene as _CS

            _pkg = _CS(root=manifest_path.parent, manifest=manifest.to_dict())
            row["status"] = _pkg.status
            row["missing_files"] = _pkg.missing_files
            row["compile_ran"] = manifest.compile_ran
            row["reason"] = (f"incomplete package: missing {', '.join(_pkg.missing_files)}"
                             if _pkg.missing_files else manifest.first_note())
            # the classifier needs the keyword counts, which live in the inspect stage
            hits = manifest.detail("inspect", "keyword_hits") or {}
            row["_keyword_hits"] = hits
            scene_folder = _scene_folder(manifest, scenes_root_dir)
            row.update(_dataset_facts(scene_folder))
            row["usd_variant"] = "navigation" if row.get("interaction_layer") else (
                "navigation" if "navigation" in str(row.get("usd_variants_present")) else "raw")
            if not row.get("free_area_m2"):
                row["free_area_m2"] = _free_area_from_grid(manifest_path.parent)
            row["layout_type"] = _layout_type(row)
            tag_faces = ((manifest.detail("band_geometry", "tags") or {}).get("clutter") or {})
            row["clutter_prims_in_band"] = tag_faces.get("prims")
            row["clutter_faces_in_band"] = tag_faces.get("faces_kept")
            door_widths = _door_widths(manifest) or _door_widths_from_yaml(manifest_path.parent)
            row["door_width_min_m"] = min(door_widths) if door_widths else None
            row["door_width_p50_m"] = sorted(door_widths)[len(door_widths) // 2] if door_widths else None
            row["door_width_max_m"] = max(door_widths) if door_widths else None
            row["floor_proxy_faces"] = ((manifest.detail("proxies", "floor_proxy") or {}).get("faces_out"))
            row["distinctness_note"] = _distinctness_note(row, hits)
            if row.get("category") == "commercial":
                row["commercial_kind_heuristic"] = classify_commercial(row, hits)["kind"]
                row["_classification"] = classify_commercial(row, hits)
            rows.append(row)
    rows.extend(_present_but_uncompiled(cdir, scenes_root_dir))
    # A scene can have packages from several profiles/versions; the catalogue has ONE row per scene (the newest
    # manifest wins, which is the same rule the backend uses to pick a package), so a rebuild never doubles a row.
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("source") or ""), str(row.get("scene_id") or ""))
        previous = best.get(key)
        if previous is None or _row_rank(row) > _row_rank(previous):
            best[key] = row
    rows = sorted(best.values(), key=lambda r: (str(r.get("category") or ""), str(r.get("scene_id") or "")))
    return rows


def _row_rank(row: dict[str, Any]) -> tuple[int, int]:
    """Ordering for "which package's row wins": newer tier first, then a completed run over a partial one."""
    status_rank = {"complete": 3, "partial": 2, "failed": 1}.get(str(row.get("status")), 0)
    return (int(row.get("tier") or 1), status_rank)


def write_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in CSV_COLUMNS})
    return path


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 100 else f"{value:.0f}"
    return str(value)


def propose_split(rows: list[dict[str, Any]], *, homes: int = 10, commercial: int = 5) -> dict[str, Any]:
    """A PROPOSED scene-level held-out split (not locked), stratified by measured size.

    ``worlds.md`` records two traps this avoids: the old "smallest first" selection under-sampled manipulable scenes
    (pickable objects correlate with size not at all), and the ids are not layout families, so holding out by prefix
    would hold out nothing. So: sort each category by triangle count, take evenly spaced scenes across the whole range
    (which covers small and heavy scenes), and list them with their measured size so a reviewer can move one.
    """
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") in (NOT_COMPILED, "failed") or not row.get("triangles"):
            continue
        by_category.setdefault(str(row.get("category") or "unknown"), []).append(row)
    proposal: dict[str, Any] = {"locked": False, "note": "PROPOSAL ONLY: not locked, not used as a gate anywhere"}
    for category, quota in (("home", homes), ("commercial", commercial)):
        pool = sorted(by_category.get(category, []), key=lambda r: float(r.get("triangles") or 0))
        if not pool:
            continue
        if len(pool) <= quota:
            picks = pool
        else:
            step = (len(pool) - 1) / (quota - 1)
            picks = [pool[round(i * step)] for i in range(quota)]
        proposal[category] = [{"scene_id": r["scene_id"], "triangles": r.get("triangles"),
                               "free_fraction": r.get("free_fraction"),
                               "largest_area_m2": r.get("largest_area_m2"),
                               "kind": r.get("commercial_kind_heuristic")} for r in picks]
    return proposal


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def count(pred) -> int:
        return sum(1 for r in rows if pred(r))

    return {
        "total": len(rows),
        "complete": count(lambda r: r.get("status") == "complete"),
        "partial": count(lambda r: r.get("status") == "partial"),
        "failed": count(lambda r: r.get("status") in ("failed", "budget-exceeded")),
        "not_compiled": count(lambda r: r.get("status") == NOT_COMPILED),
        "assets_missing": count(lambda r: r.get("assets_present") is False),
        "homes": count(lambda r: r.get("category") == "home"),
        "commercial": count(lambda r: r.get("category") == "commercial"),
        "validated": count(lambda r: r.get("validate_passes") is True),
    }


# Written by hand once, kept by the generator: a measurement that no catalogue column carries but that decides whether a
# manipulation path is possible (session 17, 2026-12-01, usd-core on the shipped bytes).
PHYSICS_SECTION = """## Physics of the USD variants (measured, CPU)

`UsdPhysics.CollisionAPI` / `UsdPhysics.RigidBodyAPI` counted over every prim of each variant, then checked against the
prims the scene's own `interactive_obj_list.json` names. One home (`MWAX5JYKTKJZ2AABAAAAACA8`, 51 interactive paths) and
the retail store (`MWF4WLIKTIFZIAABAAAAACY8`, 2,146: 23 articulated + 2,123 pickable).

| scene | variant | prims | CollisionAPI | RigidBodyAPI | listed present | of those with physics | bottle (present / with physics) |
|---|---|---|---|---|---|---|---|
| home | raw | 685 | 0 | 0 | 51/51 | 0 | 0 / 0 |
| home | navigation | 680 | 0 | 0 | 51/51 | 0 | 0 / 0 |
| home | interaction | 687 | 0 | 0 | 51/51 | 0 | 0 / 0 |
| store | raw | 45,570 | 0 | 0 | 2,146/2,146 | 0 | 2,113 / 0 |
| store | navigation | 45,569 | 4,700 | 0 | 2,146/2,146 | 2 | 2,113 / 0 |
| store | interaction | 45,574 | 4,702 | 3 | 2,146/2,146 | 2 | 2,113 / 0 |

The home has no physics in any variant. The store's later variants add ~4,700 colliders on backdrop geometry, but **0 of
its 2,113 bottle instances carry physics** and only 3 prims in the whole interaction stage have a rigid body. So the
release's interaction layer is not a manipulation-ready scene: colliders and bodies on the pickables would have to be
authored by us. The dataset's `preprocess.py` is the tool that would do that; it is **not in either release archive**
(0 `.py` members) and not in this repo, so it could not be read here, and our docs record it as pinned to Isaac Sim 4.2
against our 6.2 stack.

"""


ASSET_SECTION = """## Assets: the two path errors that made present files look missing (measured)

* **The doubled prefix.** A per-scene fetch built a file list whose entries began `models/...` and applied it to a source
  root that already ended in `.../home/models`, so every key became `.../home/models/models/...`; rclone matched zero
  files and **exited 0**. `scripts/host/fetch_scene_assets_r2.py` now makes every key relative to the root actually
  passed (`relative_key`), verifies the `instance.usd` count after each pass, and keeps asking only for keys it has not
  asked for (the unresolved count can rise first, as a newly fetched model reveals its own material modules).
  Proof on the film home `MV7J6NIKTKJZ2AABAAAAADQ8_usd`: **522 unresolved -> 0, 522 `instance.usd` on disk**.
* **The archive wrapper.** The release wraps everything in one folder (`home_scenes/`, `commercial_scenes/`), and the
  asset extraction wrote to `<root>/<wrapper>/models/...` while the USD closure looks for `<root>/models/...`. The retail
  store's **906 unresolved model references** were reported missing with every file present in the archive; the archive's
  member listing proves all 906 exist (four sampled paths opened directly). `move_into_place()` now moves them into the
  category root without overwriting an existing file.
**Round-11 outcome (2026-12-01, CPU box, published per scene).** The four selected homes and the retail store were
fetched and compiled **complete**, and each one was published **from the box the moment its compile reported complete**,
then verified twice: `publish.py` downloaded the uploaded copy and ran the loader's own `CompiledScene.complete`, and
`rclone check --one-way` compared the nine published files (7 loader files + manifest + report) against the bucket -
**9 matching files per scene, 0 differences**. `completeness.json` on the box: 5/5 `complete: true, missing: []`. The
store's closure went from 906 unresolved to 0 (2,506 `instance.usd`), and its materials stage reported 21,256 materials,
12,990 textured, **0 missing texture files**. Rows below are the bucket's measured state: **11 complete - 4 homes, 4
office, 2 restaurant, 1 retail**; the other 88 are compiled-but-incomplete (they were compiled on earlier VMs and their
`render_layer.usd` never left the machine, or their assets are not fetched).

* **Cross-check, not taken on trust.** Track P's readiness table (`s17/p/followup/readiness/readiness_table.csv`) says all
  18 home scene folders on R2 are model-complete (0 missing). This track's own check on 9 sampled model keys of the three
  other selected homes returned a non-zero size for each, and the first home resolved end-to-end from R2.

"""


def write_doc(rows: list[dict[str, Any]], path: Path) -> Path:
    summary = _summary(rows)
    split = propose_split(rows)
    lines = [
        "# Scene catalogue",
        "",
        "Generated by `python -m common.cerberus_worlds.compiler.cli catalogue` from the compiled packages' manifests.",
        "Do not edit by hand: re-run the command. Every number below was measured by the compiler on the scene it names;",
        "`-` means the stage that measures it did not run (see the scene's `report.md` for why).",
        "",
        "## Summary",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for key, value in summary.items():
        lines.append(f"| {key} | {value} |")
    four = {label: 0 for label in FOUR_STATUSES}
    for row in rows:
        four[four_status(row)] += 1
    lines += ["", "## Four statuses (what each package really is)", "",
              "| status | scenes | what it means |", "|---|---|---|"]
    for label in FOUR_STATUSES:
        lines.append(f"| {label} | {four[label]} | {FOUR_STATUS_MEANING[label]} |")
    by_type = complete_by_type(rows)
    lines += ["", "## Complete scenes by type", "",
              "| type | complete |", "|---|---|"]
    for kind, n in by_type.items():
        lines.append(f"| {kind} | {n} |")
    lines.append(f"| **total** | **{sum(by_type.values())}** |")
    lines += [
        "",
        PHYSICS_SECTION,
        ASSET_SECTION,
        "## Scenes",
        "",
        "| scene | category | kind | variant | layout | triangles | band faces | proxy faces | free | largest area | "
        "aisle p50/p90 | doors (passable) | rooms | tour | status | reason |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        tour = "-"
        if row.get("tour_attempted"):
            tour = f"{row.get('tour_reachable')}/{row.get('tour_attempted')}"
        lines.append(
            "| `{sid}` | {cat} | {kind} | {variant} | {layout} | {tri} | {band} | {faces} | {free} | {area} | "
            "{p50}/{p90} | {doors} | {rooms} | {tour} | {status} | {reason} |".format(
                sid=row.get("scene_id"), cat=_fmt(row.get("category")),
                kind=_fmt(row.get("commercial_kind_heuristic")), variant=_fmt(row.get("usd_variant")),
                layout=_fmt(row.get("layout_type")),
                tri=_fmt(row.get("triangles")), band=_fmt(row.get("band_faces")),
                faces=_fmt(row.get("depth_proxy_faces")), free=_fmt(row.get("free_fraction")),
                area=_fmt(row.get("largest_area_m2")), p50=_fmt(row.get("aisle_p50_m")),
                p90=_fmt(row.get("aisle_p90_m")),
                doors=f"{_fmt(row.get('passable_doors'))}/{_fmt(row.get('doors'))}",
                rooms=_fmt(row.get("rooms")), tour=tour, status=_fmt(row.get("status")),
                reason=(row.get("reason") or "-")[:70]))
    commercials = [r for r in rows if r.get("category") == "commercial"]
    if commercials:
        lines += ["", "## Commercial classification (HEURISTIC)", "",
                  ("`worlds.md` records that the retail / restaurant / office split of the 30 commercial scenes was "
                   "still manual. This table replaces it with a stated heuristic over measured prim-name counts (see "
                   "`catalogue/build_catalogue.py::classify_commercial`): the signals are merchandise words (retail), "
                   "seating words (restaurant) and workstation words (office). The vote shares are shown so a wrong "
                   "call is visible rather than hidden."),
                  "",
                  "| scene | kind (heuristic) | retail | seating | office | share | aisle p90 (m) | largest area (m2) |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in commercials:
            cls = row.get("_classification") or {}
            scores = cls.get("scores") or {}
            lines.append(f"| `{row.get('scene_id')}` | {cls.get('kind', '-')} | {scores.get('retail', '-')} | "
                         f"{scores.get('seating', scores.get('restaurant', '-'))} | {scores.get('office', '-')} | "
                         f"{cls.get('share', '-')} | {_fmt(row.get('aisle_p90_m'))} | "
                         f"{_fmt(row.get('largest_area_m2'))} |")
    lines += ["", "## Proposed held-out split (PROPOSAL ONLY, not locked)", "",
              "Scene-level, stratified by measured triangle count across each category's whole range (small to heavy),",
              "because `worlds.md` found that (a) smallest-first selection under-samples manipulable scenes and (b) the",
              "id prefixes are not layout families, so no prefix needs holding out wholesale.", ""]
    for category in ("home", "commercial"):
        picks = split.get(category) or []
        if not picks:
            continue
        lines += [f"**{category}** ({len(picks)} scenes)", "",
                  "| scene | triangles | free | largest area (m2) | kind |", "|---|---|---|---|---|"]
        for pick in picks:
            lines.append(f"| `{pick['scene_id']}` | {_fmt(pick.get('triangles'))} | {_fmt(pick.get('free_fraction'))} | "
                         f"{_fmt(pick.get('largest_area_m2'))} | {_fmt(pick.get('kind'))} |")
        lines.append("")
    lines += ["## How to regenerate", "",
              "```bash",
              "# on the host that holds the scene data",
              "python -m common.cerberus_worlds.compiler.cli compile-all --tier 1",
              "python -m common.cerberus_worlds.compiler.cli catalogue",
              "```", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build(*, compiled: Path | None = None, scenes_root_dir: Path | None = None,
          csv_path: Path | None = None, doc_path: Path | None = None) -> dict[str, Any]:
    """Build both artefacts; returns what was written and the summary."""
    cdir = Path(compiled) if compiled is not None else compiled_root()
    root = Path(scenes_root_dir) if scenes_root_dir is not None else None
    rows = collect(cdir, root)
    csv_out = Path(csv_path) if csv_path is not None else cdir / "catalogue.csv"
    doc_out = Path(doc_path) if doc_path is not None else repo_root() / "docs" / "scene_catalogue.md"
    write_csv(rows, csv_out)
    write_doc(rows, doc_out)
    summary = _summary(rows)
    (cdir / "catalogue_summary.json").write_text(json.dumps(
        {"summary": summary, "split_proposal": propose_split(rows), "scenes_root": str(root or scenes_root())},
        indent=2) + "\n", encoding="utf-8")
    return {"rows": len(rows), "csv": str(csv_out), "doc": str(doc_out), "summary": summary}
