#!/usr/bin/env python3
"""Measure the physics authored in composed USD stages (read-only, usd-core, no Isaac).

Why this exists: a scene USD mostly holds references to model USDs, so physics authored *inside a referenced model* is
invisible to a stage whose references did not load. A count of zero therefore means nothing until the stage's asset
references are shown to resolve. Every measurement this tool prints carries that resolution report, and a stage with
unresolved references is labelled ``incomplete`` and is not evidence of absence.

Counts are taken over the COMPOSED stage with references and payloads loaded and instance proxies traversed, which is
what a simulator would see. The tool never writes to the stage.

Subcommands:
  controls  positive, negative and reference controls in a temporary directory (run this before trusting any count)
  stage     measure one stage: prim/API counts, plus the prims named in an interactive_obj_list.json
  models    open model USDs directly (no scene composition) and report the APIs authored inside those files

Examples:
  python3 -m common.cerberus_worlds.physics.physics_audit controls --dir /tmp/audit_controls
  python3 -m common.cerberus_worlds.physics.physics_audit stage --stage scene.usd \
      --interactive interactive_obj_list.json --label home_raw --out home_raw.json
  python3 -m common.cerberus_worlds.physics.physics_audit models --dir models/object --limit 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from collections.abc import Iterable
from typing import Any

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

APIS = {
    "collision": UsdPhysics.CollisionAPI,
    "rigid_body": UsdPhysics.RigidBodyAPI,
    "mass": UsdPhysics.MassAPI,
    "articulation_root": UsdPhysics.ArticulationRootAPI,
}
JOINT_SCHEMA = getattr(UsdPhysics, "Joint", None)


# ------------------------------------------------------------------------------------------------------------- prims


def traverse(stage: Usd.Stage) -> Iterable[Usd.Prim]:
    """Every prim of the composed stage, instance proxies included (what the simulator sees)."""
    predicate = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
    return Usd.PrimRange.Stage(stage, predicate)


def prim_api_flags(prim: Usd.Prim) -> dict[str, bool]:
    flags = {name: bool(prim.HasAPI(api)) for name, api in APIS.items()}
    flags["joint"] = bool(JOINT_SCHEMA is not None and prim.IsA(JOINT_SCHEMA))
    return flags


def count_stage(stage: Usd.Stage) -> dict[str, Any]:
    counts = {name: 0 for name in APIS}
    counts["joint"] = 0
    prims = 0
    meshes = 0
    for prim in traverse(stage):
        prims += 1
        if prim.IsA(UsdGeom.Mesh):
            meshes += 1
        for name, flag in prim_api_flags(prim).items():
            if flag:
                counts[name] += 1
    counts["prims"] = prims
    counts["meshes"] = meshes
    return counts


# ------------------------------------------------------------------------------------------------ resolution


def _iter_specs(layer: Sdf.Layer, path: Sdf.Path = Sdf.Path.absoluteRootPath) -> Iterable[Sdf.PrimSpec]:
    spec = layer.GetPrimAtPath(path)
    if spec is None:
        return
    for child in spec.nameChildren:
        yield child
        yield from _iter_specs(layer, child.path)


def unresolved_assets(stage: Usd.Stage) -> dict[str, Any]:
    """Every reference/payload asset path in every used layer that does not exist on disk.

    This is the resolution report a zero count has to carry: physics inside a model that failed to load is invisible,
    not absent. ``preparedItems`` resolves the authored path against the layer's own directory.
    """
    missing: list[dict[str, str]] = []
    total = 0
    layers = list(stage.GetUsedLayers())
    root = stage.GetRootLayer()
    if root not in layers:
        layers.append(root)
    seen: set[str] = set()
    for layer in layers:
        if layer.identifier in seen:
            continue
        seen.add(layer.identifier)
        try:
            specs = list(_iter_specs(layer))
        except Exception:  # noqa: BLE001 - a layer we cannot walk is reported, not fatal
            missing.append({"layer": layer.identifier, "prim": "", "asset": "<layer unreadable>"})
            continue
        for spec in specs:
            for kind, list_op in (("reference", spec.referenceList), ("payload", spec.payloadList)):
                items = []
                for attr in ("prependedItems", "appendedItems", "addedItems", "explicitItems"):
                    try:
                        items.extend(list(getattr(list_op, attr)))
                    except Exception:  # noqa: BLE001 - an unreadable list is counted as no items
                        continue
                for item in items:
                    asset = str(getattr(item, "assetPath", "") or "")
                    if not asset:
                        continue
                    total += 1
                    absolute = layer.ComputeAbsolutePath(asset) if asset else ""
                    if not absolute or not os.path.exists(absolute):
                        missing.append(
                            {
                                "layer": layer.identifier,
                                "prim": str(spec.path),
                                "kind": kind,
                                "asset": asset,
                            }
                        )
    return {
        "references_considered": total,
        "unresolved": len(missing),
        "unresolved_examples": missing[:40],
    }


# -------------------------------------------------------------------------------------------- interactive list


def load_interactive(path: str | os.PathLike[str]) -> dict[str, list[str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for key, value in data.items():
        if isinstance(value, list):
            out[str(key)] = [str(item) for item in value]
        elif isinstance(value, dict):
            out[str(key)] = [str(item) for item in value]
    return out


def _physics_on_tree(prim: Usd.Prim) -> dict[str, Any]:
    """Physics anywhere on the prim, its ancestors, or its descendants (APIs sit on mesh descendants)."""
    flags = prim_api_flags(prim)
    ancestors = []
    parent = prim.GetParent()
    while parent and parent.IsValid():
        ancestor_flags = prim_api_flags(parent)
        if any(ancestor_flags.values()):
            ancestors.append({"prim": str(parent.GetPath()), **ancestor_flags})
        parent = parent.GetParent()
    descendants = []
    if prim.IsValid():
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
            if child == prim:
                continue
            child_flags = prim_api_flags(child)
            if any(child_flags.values()):
                descendants.append({"prim": str(child.GetPath()), **child_flags})
    collapsed = {key: bool(value) for key, value in flags.items()}
    for entry in ancestors + descendants:
        for key, value in collapsed.items():
            collapsed[key] = value or bool(entry.get(key))
    return {
        "self": flags,
        "ancestors": ancestors[:5],
        "descendants": descendants[:20],
        "descendant_count": len(descendants),
        "any_physics": any(collapsed.values()),
        "collapsed": collapsed,
    }


def measure_interactive(stage: Usd.Stage, groups: dict[str, list[str]]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for group, paths in groups.items():
        rows = []
        present = 0
        with_physics = 0
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            exists = bool(prim and prim.IsValid())
            present += int(exists)
            row = {"path": path, "present": exists}
            if exists:
                tree = _physics_on_tree(prim)
                row.update(tree)
                with_physics += int(tree["any_physics"])
            rows.append(row)
        report[group] = {
            "listed": len(paths),
            "present": present,
            "with_any_physics": with_physics,
            "rows": rows,
        }
    return report


# ---------------------------------------------------------------------------------------------------- controls


def control_mesh(with_physics: bool) -> str:
    """A 10 cm cube at the origin, optionally with a rigid body and a box collider."""
    model_apis = (
        ' (\n    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n)' if with_physics else ""
    )
    model_attrs = "\n    float physics:mass = 1.0" if with_physics else ""
    mesh_apis = (
        ' (\n        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]\n    )'
        if with_physics
        else ""
    )
    mesh_attrs = '\n        uniform token physics:approximation = "box"' if with_physics else ""
    return (
        '#usda 1.0\n(\n    defaultPrim = "Model"\n    metersPerUnit = 1\n)\n\n'
        'def Xform "Model"' + model_apis + "\n{" + model_attrs + "\n"
        '    def Mesh "body"' + mesh_apis + "\n    {" + mesh_attrs + "\n"
        "        float3[] extent = [(-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)]\n"
        "        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]\n"
        "        int[] faceVertexIndices = [0, 1, 2, 3, 4, 7, 6, 5, 0, 3, 7, 4, 1, 5, 6, 2, 0, 4, 5, 1, 3, 2, 6, 7]\n"
        "        point3f[] points = [(-0.05, -0.05, -0.05), (0.05, -0.05, -0.05), (0.05, 0.05, -0.05), (-0.05, 0.05, -0.05),\n"
        "                            (-0.05, -0.05, 0.05), (0.05, -0.05, 0.05), (0.05, 0.05, 0.05), (-0.05, 0.05, 0.05)]\n"
        "    }\n}\n"
    )


_SCENE_REF = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
)

def Xform "World"
{
    def Xform "item" (
        prepend references = @model.usda@
    )
    {
    }
}
"""


def _append(path: Path, text: str) -> None:
    path.write_text(path.read_text() + text)


def run_controls(directory: str | os.PathLike[str]) -> dict[str, Any]:
    """Positive, negative and reference controls. A count is trusted only if all three agree."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    positive = out / "positive.usda"
    positive.write_text(control_mesh(True))
    stage = Usd.Stage.Open(str(positive))
    counts = count_stage(stage)
    results["positive"] = {"expected": {"collision": 1, "rigid_body": 1}, "counts": counts,
                           "pass": counts["collision"] == 1 and counts["rigid_body"] == 1}
    stage = None

    negative = out / "negative.usda"
    negative.write_text(control_mesh(False))
    stage = Usd.Stage.Open(str(negative))
    counts = count_stage(stage)
    results["negative"] = {"expected": {"collision": 0, "rigid_body": 0}, "counts": counts,
                           "pass": counts["collision"] == 0 and counts["rigid_body"] == 0}
    stage = None

    model = out / "model.usda"
    model.write_text(control_mesh(True))
    scene = out / "scene_refs_model.usda"
    scene.write_text(_SCENE_REF)
    stage = Usd.Stage.Open(str(scene))
    counts = count_stage(stage)
    resolution = unresolved_assets(stage)
    composed_pass = counts["collision"] >= 1 and counts["rigid_body"] >= 1
    stage = None

    hidden = out / "model_hidden.usda"
    os.replace(model, hidden)
    try:
        stage = Usd.Stage.Open(str(scene))
        counts_missing = count_stage(stage)
        resolution_missing = unresolved_assets(stage)
    finally:
        os.replace(hidden, model)
        stage = None
    missing_pass = counts_missing["collision"] == 0 and counts_missing["rigid_body"] == 0
    results["reference"] = {
        "composed_counts": counts,
        "composed_resolution": resolution,
        "composed_pass": composed_pass,
        "missing_model_counts": counts_missing,
        "missing_model_resolution": resolution_missing,
        "missing_model_zero_pass": missing_pass and resolution_missing["unresolved"] > 0,
        "pass": composed_pass and missing_pass and resolution_missing["unresolved"] > 0,
    }
    results["all_pass"] = all(results[key].get("pass") for key in ("positive", "negative", "reference"))
    return results


# ------------------------------------------------------------------------------------------------------ stage


def measure_stage(stage_path: str, interactive: str | None, label: str | None) -> dict[str, Any]:
    stage = Usd.Stage.Open(stage_path)
    counts = count_stage(stage)
    resolution = unresolved_assets(stage)
    units = stage.GetMetadata("metersPerUnit")
    up_axis = stage.GetMetadata("upAxis")
    report: dict[str, Any] = {
        "label": label or Path(stage_path).name,
        "stage": str(stage_path),
        "meters_per_unit": units,
        "up_axis": str(up_axis) if up_axis is not None else None,
        "counts": counts,
        "resolution": resolution,
        "complete": resolution["unresolved"] == 0,
    }
    if interactive:
        groups = load_interactive(interactive)
        report["interactive"] = measure_interactive(stage, groups)
    return report


def measure_models(directory: str, limit: int) -> dict[str, Any]:
    root = Path(directory)
    files = sorted(p for p in root.rglob("*.usd") if p.is_file()) + sorted(
        p for p in root.rglob("*.usda") if p.is_file()
    )
    rows = []
    for path in files[:limit]:
        try:
            stage = Usd.Stage.Open(str(path))
            if stage is None:
                rows.append({"file": str(path), "error": "Usd.Stage.Open returned None"})
                continue
            counts = count_stage(stage)
            resolution = unresolved_assets(stage)
            rows.append(
                {
                    "file": str(path),
                    "meters_per_unit": stage.GetMetadata("metersPerUnit"),
                    "counts": counts,
                    "unresolved": resolution["unresolved"],
                    "references_considered": resolution["references_considered"],
                }
            )
            stage = None
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the survey
            rows.append({"file": str(path), "error": f"{type(exc).__name__}: {exc}"})
    return {"directory": str(root), "files_found": len(files), "opened": len(rows), "rows": rows}


# ------------------------------------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("controls", help="positive / negative / reference controls")
    p.add_argument("--dir", required=True)
    p.add_argument("--out", default=None)

    p = sub.add_parser("stage", help="measure one composed stage")
    p.add_argument("--stage", required=True)
    p.add_argument("--interactive", default=None)
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)

    p = sub.add_parser("models", help="open model USDs directly")
    p.add_argument("--dir", required=True)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "controls":
        report = run_controls(args.dir)
    elif args.cmd == "stage":
        report = measure_stage(args.stage, args.interactive, args.label)
    else:
        report = measure_models(args.dir, args.limit)

    text = json.dumps(report, indent=2, default=str)
    if getattr(args, "out", None):
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.cmd == "controls":
        return 0 if report["all_pass"] else 1
    if args.cmd == "stage":
        return 0 if report.get("complete") else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
