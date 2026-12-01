"""Readiness table over the scenes whose interaction variant and models are already on R2 (read-only cache).

The question is not "what is in E's catalogue" but "what can be measured from bytes that already exist on R2, without
fetching scene trees". This module answers it in three steps, without touching the network:

1. **Index** — every object key under the cache prefix with its size (from ``rclone lsf -R --format "p;s"``).
2. **Closure** — parse each scene folder's USD references (no composition needed: a model ``instance.usd`` carries no
   references of its own, measured in step 1 of the audit) and check each referenced key against the index.
3. **Plan** — the scenes whose interaction variant exists and whose closure is entirely present, sorted smallest-first,
   are fetched until the byte budget is spent. Everything else is written as "not run" with the exact reason.

The table is the deliverable; the measured counts come from ``physics_audit stage`` JSON files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from pxr import Sdf


def load_index(path: str | Path) -> dict[str, int]:
    """``{relative key: bytes}`` from a TSV produced by ``rclone lsf -R --files-only --format "p;s"``."""
    index: dict[str, int] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            separator = "\t" if "\t" in line else ";"
            key, _, size = line.rpartition(separator)
            if not key:
                key, size = line, "0"
            try:
                index[key.strip("/")] = int(size)
            except ValueError:
                continue
    return index


def _iter_specs(layer: Sdf.Layer, path: Sdf.Path = Sdf.Path.absoluteRootPath):
    spec = layer.GetPrimAtPath(path)
    if spec is None:
        return
    for child in spec.nameChildren:
        yield child
        yield from _iter_specs(layer, child.path)


def scene_references(scene_usd: str | Path) -> list[str]:
    """Every reference/payload asset path authored in a scene layer, absolute on the local filesystem."""
    layer = Sdf.Layer.FindOrOpen(str(scene_usd))
    if layer is None:
        return []
    refs: list[str] = []
    for spec in _iter_specs(layer):
        for list_op in (spec.referenceList, spec.payloadList):
            for attr in ("prependedItems", "appendedItems", "explicitItems", "addedItems"):
                try:
                    items = list(getattr(list_op, attr))
                except Exception:  # noqa: BLE001
                    continue
                for item in items:
                    asset = str(getattr(item, "assetPath", "") or "")
                    if not asset:
                        continue
                    anchored = layer.ComputeAbsolutePath(asset)
                    if not anchored or not os.path.isabs(anchored):
                        base = os.path.dirname(layer.identifier) if layer.identifier else ""
                        anchored = os.path.normpath(os.path.join(base, asset))
                    refs.append(anchored)
    return refs


def closure(scene_usd: str | Path, scene_root: str | Path, index: dict[str, int]) -> dict:
    """Which referenced model files exist in the R2 index, and how many bytes the closure is."""
    scene_root = Path(os.path.realpath(scene_root))
    present, missing, total = [], [], 0
    for asset in scene_references(scene_usd):
        # A scene folder reaches the shared tree through `models`/`Materials` symlinks; realpath resolves them so the
        # key is the R2 key, not the symlink path.
        relative = os.path.relpath(Path(os.path.realpath(asset)), scene_root).replace(os.sep, "/")
        key = relative.lstrip("./")
        if key in index:
            present.append(key)
            total += index[key]
        else:
            missing.append(key)
    return {
        "references": len(present) + len(missing),
        "present": len(present),
        "missing": missing,
        "missing_count": len(missing),
        "bytes": total,
    }


def plan_fetch(closures: dict[str, dict], measured: set[str], budget_gb: float) -> list[dict]:
    candidates = [
        {"scene_id": scene_id, "bytes": info["bytes"]}
        for scene_id, info in closures.items()
        if scene_id not in measured and info["missing_count"] == 0
    ]
    candidates.sort(key=lambda row: (row["bytes"], row["scene_id"]))
    chosen, used = [], 0
    budget = budget_gb * 1024 ** 3
    for row in candidates:
        if used + row["bytes"] <= budget:
            chosen.append(row)
            used += row["bytes"]
    return chosen


def measured_counts(path: str | Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    counts = report.get("counts", {})
    interactive = report.get("interactive", {})
    return {
        "prims": counts.get("prims"),
        "colliders": counts.get("collision"),
        "rigid_bodies": counts.get("rigid_body"),
        "joints": counts.get("joint"),
        "unresolved": report.get("resolution", {}).get("unresolved"),
        "references": report.get("resolution", {}).get("references_considered"),
        "pickables_present": interactive.get("pickable", {}).get("present"),
        "pickables_with_physics": interactive.get("pickable", {}).get("with_any_physics"),
        "pickables_listed": interactive.get("pickable", {}).get("listed"),
        "articulated_present": interactive.get("articulated", {}).get("present"),
        "articulated_with_physics": interactive.get("articulated", {}).get("with_any_physics"),
        "articulated_listed": interactive.get("articulated", {}).get("listed"),
    }


def build_rows(
    catalogue_path: str | Path,
    index: dict[str, int],
    scene_roots: dict[str, Path],
    closures: dict[str, dict],
    measured: dict[str, dict],
    fetch_plan: list[dict] | None,
    budget_gb: float,
    stop_note: str = "",
) -> list[dict]:
    planned = {row["scene_id"] for row in (fetch_plan or [])}
    rows = []
    with open(catalogue_path, newline="", encoding="utf-8") as handle:
        for entry in csv.DictReader(handle):
            scene_id = entry.get("scene_id", "")
            category = entry.get("category", "")
            variant_key = f"scenes/{scene_id}/start_result_interaction.usd"
            variant_on_r2 = any(key.startswith(variant_key) for key in index) or variant_key in index
            info = closures.get(scene_id)
            row = {
                "scene_id": scene_id,
                "category": category,
                "nav_ready": str(entry.get("status", "")).strip().lower() == "complete",
                "variant_on_r2": variant_on_r2,
                "models_complete": bool(info and info["missing_count"] == 0) if info else False,
                "closure_gb": round(info["bytes"] / 1024 ** 3, 3) if info else "",
                "missing_models": info["missing_count"] if info else "",
                "status": "",
                "prims": "",
                "colliders": "",
                "rigid_bodies": "",
                "joints": "",
                "pickables_listed": "",
                "pickables_present": "",
                "pickables_with_physics": "",
                "articulated_listed": "",
                "articulated_with_physics": "",
                "unresolved": "",
            }
            if scene_id in measured and not variant_on_r2:
                row.update(measured[scene_id])
                row["status"] = "measured (tree fetched separately; not in E's R2 cache)"
            elif not variant_on_r2:
                row["status"] = "not run: variant not available"
            elif info is None:
                row["status"] = "not run: scene folder not downloaded"
            elif info["missing_count"]:
                row["status"] = f"not run: models missing on R2 ({info['missing_count']} of {info['references']})"
            elif scene_id in measured:
                row.update(measured[scene_id])
                row["status"] = "measured"
            elif scene_id in planned:
                row["status"] = "planned but not measured"
            elif fetch_plan is None:
                row["status"] = f"not run: {stop_note or f'fetch budget {budget_gb:g} GB exhausted'}"
            else:
                row["status"] = f"not run: closure exceeds the {budget_gb:g} GB fetch budget"
            rows.append(row)
    return rows


def write_table(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "scene_id", "category", "nav_ready", "variant_on_r2", "models_complete", "closure_gb", "missing_models",
        "status", "prims", "colliders", "rigid_bodies", "joints",
        "pickables_listed", "pickables_present", "pickables_with_physics",
        "articulated_listed", "articulated_with_physics", "unresolved",
    ]
    with open(out_dir / "readiness_table.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(f, "")) for f in fields) + " |")
    (out_dir / "readiness_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--index", required=True, help="TSV from rclone lsf -R --format \"p;s\"")
    parser.add_argument("--catalogue", required=True)
    parser.add_argument("--scene-root", action="append", required=True, help="category=path")
    parser.add_argument("--measured", default=None, help="dir of <scene>_interaction.json audit reports")
    parser.add_argument("--out", required=True)
    parser.add_argument("--budget-gb", type=float, default=3.0)
    parser.add_argument("--emit-plan", default=None, help="write the fetch plan as JSON")
    parser.add_argument("--stop-note", default=None,
                        help="with no planning: why the remaining complete scenes were not fetched")
    args = parser.parse_args(argv)

    index = load_index(args.index)
    roots = {}
    for entry in args.scene_root:
        category, _, path = entry.partition("=")
        roots[category] = Path(path)
    closures: dict[str, dict] = {}
    for category, root in roots.items():
        scenes = root / "scenes"
        if not scenes.is_dir():
            continue
        for scene_dir in sorted(scenes.iterdir()):
            if not scene_dir.is_dir():
                continue
            stage = scene_dir / "start_result_interaction.usd"
            if stage.is_file():
                closures[scene_dir.name] = closure(stage, root, index)
    measured = {}
    if args.measured:
        for report in sorted(Path(args.measured).glob("*_interaction.json")):
            scene_id = report.name[: -len("_interaction.json")]
            measured[scene_id] = measured_counts(report)
    plan = None if args.stop_note else plan_fetch(closures, set(measured), args.budget_gb)
    if args.emit_plan:
        Path(args.emit_plan).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    rows = build_rows(args.catalogue, index, roots, closures, measured, plan, args.budget_gb,
                      stop_note=args.stop_note or "")
    write_table(rows, Path(args.out))
    summary = {
        "scenes": len(rows),
        "variant_on_r2": sum(1 for r in rows if r["variant_on_r2"]),
        "models_complete": sum(1 for r in rows if r["models_complete"]),
        "measured": sum(1 for r in rows if r["status"] == "measured"),
        "planned": len(plan or []),
        "plan_gb": round(sum(row["bytes"] for row in (plan or [])) / 1024 ** 3, 3),
    }
    (Path(args.out) / "readiness_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
