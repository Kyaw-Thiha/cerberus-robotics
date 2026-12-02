"""Stage ``fetch_check``: is the scene actually here, and does everything it references resolve?

This is the stage that exists because of the session-15 failure: the fetch silently skipped ``models/`` (20 GB of
instance USD), prep then built an empty occupancy grid (``free_fraction 0.0``), every render was a textureless box, and
nothing in the pipeline noticed, because the only check was "the scene folder exists".

Four layers, each reported with its numbers so the catalogue can say *why* a scene is "assets missing":

1. ``present`` -- the dataset's scene folder and its USD layer(s) (from the source adapter);
2. ``trees`` -- files and bytes of the scene folder and of the shared trees it references (``models/``, ``Materials/``);
3. ``closure`` -- ``UsdUtils.ComputeAllDependencies`` over the scene USD: layer/asset counts and every path that does not
   resolve, by extension;
4. ``stage`` -- ``metersPerUnit`` and up axis (GRScenes is centimetres and Z-up; a metre stage needs no wrapper, and
   anything but Z-up is refused by the occupancy rasters later, so it is better said here).

Never creates, fetches or repairs anything: a missing asset is a verdict, not a job.
"""

from __future__ import annotations

import time
from typing import Any

NAME = "fetch_check"
KIND = "cpu"
NEEDS: tuple[str, ...] = ()
#: A scene whose geometries or materials trees are empty can never compile; report it and stop.
REQUIRED_NONEMPTY = ("models", "materials")


def _tree(folder) -> dict[str, Any]:
    files = size = 0
    if folder is not None and folder.is_dir():
        for p in folder.rglob("*"):
            try:
                if p.is_file():
                    files += 1
                    size += p.stat().st_size
            except OSError:  # a broken symlink mid-scan is not fatal
                continue
    return {"path": str(folder) if folder else None, "files": files, "bytes": size,
            "exists": bool(folder is not None and folder.is_dir())}


def _closure(usd_path, guard, *, budget_s: float = 900.0) -> dict[str, Any]:
    """Layer/asset counts and unresolved references of one USD."""
    from pxr import UsdUtils

    guard.checkpoint(where=f"closure {usd_path}")
    t0 = time.perf_counter()
    deps = UsdUtils.ComputeAllDependencies(str(usd_path))
    # Two return shapes in the wild: a struct with `.unresolvedAssets` (Isaac Sim's bundled pxr, which
    # scripts/check_scene_assets.py was written against) and a plain 3-tuple (layers, assets, unresolved) in usd-core.
    layers, assets = deps[0], deps[1]
    raw_unresolved = getattr(deps, "unresolvedAssets", None)
    if raw_unresolved is None:
        raw_unresolved = deps[2] if len(deps) > 2 else []
    unresolved = [getattr(a, "path", str(a)) for a in raw_unresolved]
    by_ext: dict[str, int] = {}
    for p in unresolved:
        ext = ("." + p.rsplit(".", 1)[-1].lower()) if "." in p.rsplit("/", 1)[-1] else "<none>"
        by_ext[ext] = by_ext.get(ext, 0) + 1
    return {
        "usd": str(usd_path),
        "layers": len(layers),
        "assets": len(assets),
        "unresolved_count": len(unresolved),
        "unresolved_by_extension": dict(sorted(by_ext.items())),
        "unresolved_sample": sorted(unresolved)[:20],
        "closure_s": round(time.perf_counter() - t0, 1),
    }


def _stage_facts(usd_path) -> dict[str, Any]:
    """``metersPerUnit`` and up axis, from the layer metadata only (no point reads)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path), Usd.Stage.LoadNone)
    if stage is None:
        return {"opened": False}
    return {
        "opened": True,
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None,
        "needs_metric_wrapper": abs(float(UsdGeom.GetStageMetersPerUnit(stage)) - 1.0) > 1e-9,
    }


def run(ctx) -> dict[str, Any]:
    source = ctx.source
    guard = ctx.guard
    guard.set_where("adapter.resolve")

    problems: list[str] = []
    if not source.present:
        problems.append("scene folder or navigation USD is missing: " + (", ".join(source.missing) or "unknown"))

    trees = {"scene": _tree(source.folder)}
    for name, path in ctx.source_required_trees().items():
        trees[name] = _tree(path)
        if name in REQUIRED_NONEMPTY and trees[name]["files"] == 0:
            problems.append(f"{name}/ tree is EMPTY (the session-15 failure: the scene USD would reference nothing)")

    closure: list[dict[str, Any]] = []
    stage_facts: dict[str, Any] = {}
    if source.usd_path is not None:
        stage_facts = _stage_facts(source.usd_path)
        if not stage_facts.get("opened"):
            problems.append(f"cannot open {source.usd_path}")
        else:
            closure.append(_closure(source.usd_path, guard))
            if closure[-1]["unresolved_count"]:
                problems.append(f"{closure[-1]['unresolved_count']} USD asset path(s) do not resolve")
            if stage_facts.get("up_axis") != "Z":
                problems.append(f"up axis is {stage_facts.get('up_axis')!r}, the rasters need Z")

    if source.mdl_path is None:
        problems.append("no Materials tree found for MDL_SYSTEM_PATH (materials would render as placeholders)")

    preprocess = ctx.source_preprocess()
    return {
        "status": "ok",
        "assets_present": not problems,
        "problems": problems,
        "scene_folder": str(source.folder),
        "trees": trees,
        "closure": closure,
        "stage": stage_facts,
        "mdl_path": str(source.mdl_path) if source.mdl_path else None,
        "interaction_usd": str(source.interaction_usd) if source.interaction_usd else None,
        "units_hint": source.units_hint,
        "notes": list(source.notes),
        "preprocess": preprocess,
    }
