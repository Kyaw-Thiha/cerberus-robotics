#!/usr/bin/env python3
"""Batch binder: one overlay per scene plus the manipulation-readiness table.

    python3 -m common.cerberus_worlds.physics.batch \\
        --catalogue /path/catalogue.csv \\
        --scene-root home=/path/homes --scene-root commercial=/path/commercial \\
        --out /path/out

Scenes the catalogue lists but whose tree is not on this host are written as "not run: tree not available"; they are
never skipped silently. Variant preference is interaction > navigation > raw, because that is the order the dataset
adds physics in (measured in Step 1).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml
from pxr import Usd

from .adapters.grscenes import targets_from_interactive
from .physics_audit import unresolved_assets
from .core import overlay as overlay_mod
from .core import validate_cpu
from .core.targets import Limits, apply_limits
from .recipes import analyse_scene, build_recipe

VARIANTS = ("interaction", "navigation", "raw")


def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_catalogue(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def find_tree(roots: dict[str, Path], scene_id: str) -> tuple[Path | None, str | None, Path | None, Path | None]:
    for root in roots.values():
        base = Path(root) / "scenes" / scene_id
        if not base.is_dir():
            continue
        for variant in VARIANTS:
            stage = base / f"start_result_{variant}.usd"
            interactive = base / "interactive_obj_list.json"
            if stage.is_file() and interactive.is_file():
                return base, variant, stage, interactive
    return None, None, None, None


def _caps_text(report: dict) -> str:
    bits = []
    if report["dropped_by_category_cap"]:
        bits.append("category cap " + ", ".join(f"{k}:{v}" for k, v in sorted(report["dropped_by_category_cap"].items())))
    if report["dropped_by_target_cap"]:
        bits.append(f"target cap -{report['dropped_by_target_cap']}")
    return "; ".join(bits) if bits else "none"


def run_scene(scene_id: str, category: str, nav_ready: bool, roots: dict[str, Path], out: Path, cfg: dict) -> dict:
    base, variant, stage_path, interactive = find_tree(roots, scene_id)
    row = {
        "scene_id": scene_id,
        "category": category,
        "nav_ready": bool(nav_ready),
        "physics_bound": False,
        "physics_validated": "not run",
        "recipe": "none",
        "pickables_total": "",
        "pickables_bound": "",
        "pickables_on_surface": "",
        "capped": "",
        "detail": "",
    }
    if base is None:
        row["detail"] = "not run: tree not available"
        return row

    targets, counts = targets_from_interactive(interactive)
    limits = Limits(
        max_targets=int(cfg["manipulation"]["collider_budget"]["max_targets_per_scene"]),
        max_colliders=int(cfg["manipulation"]["collider_budget"]["max_colliders_per_scene"]),
        per_category_cap={k: int(v) for k, v in cfg["manipulation"]["per_category_cap"].items() if k != "default"},
        default_category_cap=int(cfg["manipulation"]["per_category_cap"]["default"]),
    )
    targets, limit_report = apply_limits(targets, limits)
    stage = Usd.Stage.Open(str(stage_path))
    resolution = unresolved_assets(stage)
    if resolution["unresolved"] > 0:
        row["detail"] = (
            f"not run: tree incomplete, {resolution['unresolved']} of "
            f"{resolution['references_considered']} asset references do not resolve"
        )
        stage = None
        return row
    plan = overlay_mod.plan_scene(stage, targets, cfg["catalog"], cfg["manipulation"])
    overlay_path = out / "overlays" / scene_id / "physics_overlay.usda"
    written = overlay_mod.write_overlay(overlay_path, stage_path, plan, cfg["catalog"])
    validation = validate_cpu.validate(stage_path, overlay_path, plan, cfg["manipulation"])
    stage = None

    row["physics_bound"] = bool(validation["ok"]) and written["bindings"] > 0
    row["pickables_total"] = counts["pickable"]
    row["pickables_bound"] = written["bindings"]
    row["capped"] = _caps_text(limit_report)
    row["detail"] = (
        f"{variant}; {validation['bodies']} bodies, {validation['colliders']} colliders, "
        f"{len(validation['failures'])} validation failure(s)"
    )
    row["overlay"] = str(overlay_path.relative_to(out))

    # Recipe: re-open through the overlay so the geometry read is the bound scene.
    stage = overlay_mod.open_with_overlay(stage_path, overlay_path)
    analysis = analyse_scene(stage, plan.bindings, cfg["manipulation"])
    row["pickables_on_surface"] = analysis["on_any_surface"]
    recipe = build_recipe(scene_id, variant, str(stage_path), row["overlay"], analysis, cfg["manipulation"])
    if recipe:
        recipe_path = out / "recipes" / f"manip_{scene_id}.yaml"
        recipe_path.parent.mkdir(parents=True, exist_ok=True)
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
        row["recipe"] = str(recipe_path.relative_to(out))
        row["recipe_support"] = recipe["support"]["prim_path"]
        row["recipe_pickables"] = len(recipe["pickables"])
    else:
        row["recipe"] = "none: no horizontal surface with >= %d reachable pickables" % int(
            cfg["manipulation"]["recipe"]["min_pickables_on_surface"]
        )
    stage = None
    return row


def write_table(rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fields = [
        "scene_id",
        "category",
        "nav_ready",
        "physics_bound",
        "physics_validated",
        "recipe",
        "pickables_total",
        "pickables_bound",
        "pickables_on_surface",
        "capped",
        "detail",
    ]
    with open(out / "physics_table.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Physics / manipulation readiness",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "---|" * len(fields),
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(f, "")) for f in fields) + " |")
    (out / "physics_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--catalogue", required=True, help="catalogue.csv from the scene compiler")
    parser.add_argument("--scene-root", action="append", default=[], help="category=path (repeatable)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--catalog-config", default="configs/physics/physics_catalog.yaml")
    parser.add_argument("--manipulation-config", default="configs/physics/manipulation.yaml")
    parser.add_argument("--limit", type=int, default=0, help="only the first N scenes (debugging)")
    args = parser.parse_args(argv)

    roots = {}
    for entry in args.scene_root:
        category, _, path = entry.partition("=")
        roots[category] = Path(path)
    cfg = {
        "catalog": load_yaml(args.catalog_config),
        "manipulation": load_yaml(args.manipulation_config),
    }
    out = Path(args.out)
    rows = []
    catalogue = load_catalogue(args.catalogue)
    if args.limit:
        catalogue = catalogue[: args.limit]
    for entry in catalogue:
        scene_id = entry.get("scene_id", "")
        category = entry.get("category", "")
        if not scene_id:
            continue
        rows.append(
            run_scene(
                scene_id,
                category,
                str(entry.get("status", "")).strip().lower() == "complete",
                roots,
                out,
                cfg,
            )
        )
    write_table(rows, out)
    print(json.dumps({"scenes": len(rows), "out": str(out), "bound": sum(1 for r in rows if r["physics_bound"])}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
