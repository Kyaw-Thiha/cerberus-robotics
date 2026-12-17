#!/usr/bin/env python3
"""Prove a GRScenes scene's ASSETS are on disk, not just its scene USD.

Session 15's fetch silently skipped ``models/`` (20 GB of instance USD), prep then built an empty occupancy grid
(``free_fraction 0.0``) and every render was a textureless box -- and nothing in the pipeline noticed, because the
only check was "the scene folder exists". This script checks what actually has to resolve, in three layers:

1. **Tree** -- file count and bytes of the ``models/`` and ``Materials/`` trees and of the scene folder itself.
2. **USD closure** -- ``UsdUtils.ComputeAllDependencies`` over the scene USD: every sublayer/reference/payload and
   every asset path a material binds (textures, ``.mdl`` files). Any path that does not resolve is listed.
3. **Occupancy sanity** -- when ``occupancy.npz`` exists next to the scene, its ``free_fraction`` (0.0 is the
   signature of the empty-model failure).

Exit codes: 0 all checks pass, 1 a check failed, 2 bad args. ``--dry-run`` resolves paths only (no pxr).

Needs ``pxr`` (``usd-core`` locally, or ``/isaac-sim/python.sh`` on a pod).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

MIN_FREE_FRACTION = 0.05  # a house/commercial floor plan is never 5% walkable only; 0.0 is the empty-cell signature
# Weight limits: a scene above these is not automatically broken, but it is HEAVY -- Isaac Lab's ray caster builds the
# proxy in RAM and the physics scene cooks every mesh prim, so a scene this size can stall or be OOM-killed on a 56 GB
# box (measured session 16: the retail floor's 155 M-face proxy was killed, and its merged 50 M-triangle mesh failed
# PhysX's BV4 tree build). Flagging it at screening time is cheaper than discovering it at the first render.
MAX_TRIANGLES = 10_000_000
MAX_PROXY_FACES = 10_000_000


def tree_summary(folder: Path) -> dict[str, Any]:
    """Recursive (symlink-following) file count and byte total under ``folder``; zeros when it does not exist."""
    files = 0
    size = 0
    if folder.is_dir():
        for p in folder.rglob("*"):
            if p.is_file():
                files += 1
                size += p.stat().st_size
    return {"path": str(folder), "files": files, "bytes": size}


def unresolved_reports(deps: Any) -> dict[str, Any]:
    """Summarise ``UsdUtils.ComputeAllDependencies``' unresolved asset paths.

    Unresolved entries are ``Sdf.AssetPath`` objects; only their authored path is reported (never the resolved
    search-path expansion), so the output stays readable and hash-stable. Accepts the Sim 6.2/usd-core
    3-tuple (layers, assets, unresolved), a plain unresolved list, or an object exposing ``.unresolvedAssets``.
    """
    raw = getattr(deps, "unresolvedAssets", None)
    if raw is None and isinstance(deps, (tuple, list)) and len(deps) == 3:
        raw = deps[2]
    if raw is None:
        raw = deps
    paths = [getattr(a, "path", str(a)) for a in raw]
    kinds: dict[str, int] = {}
    for p in paths:
        ext = Path(p).suffix.lower() or "<none>"
        kinds[ext] = kinds.get(ext, 0) + 1
    return {"count": len(paths), "by_extension": dict(sorted(kinds.items())), "sample": sorted(paths)[:20]}


def usd_closure(usd_path: Path) -> dict[str, Any]:
    """Layer and asset counts, unresolved paths, and the geometry weight of one USD."""
    from pxr import UsdUtils

    deps = UsdUtils.ComputeAllDependencies(str(usd_path))
    if hasattr(deps, "layers") and hasattr(deps, "assets"):
        layers, assets = deps.layers, deps.assets
    else:
        layers, assets = deps[0], deps[1]
    report = unresolved_reports(deps)
    weight = geometry_weight(usd_path)
    return {
        "usd": str(usd_path),
        "layers": len(layers),
        "assets": len(assets),
        "unresolved": report,
        **weight,
    }


def geometry_weight(usd_path: Path) -> dict[str, int]:
    """``mesh_prims`` and ``triangles`` the stage would hand to physics and to the ray caster."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return {"mesh_prims": 0, "triangles": 0}
    prims = 0
    triangles = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        prims += 1
        counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
        if counts:
            triangles += sum(max(0, int(c) - 2) for c in counts)
    return {"mesh_prims": prims, "triangles": triangles}


def proxy_faces(usd_path: Path) -> int:
    """Face count of a proxy mesh (0 when the file has no mesh)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return 0
    total = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
            total += len(counts) if counts else 0
    return total


def occupancy_summary(scene_folder: Path) -> dict[str, Any] | None:
    """``free_fraction`` of the scene's ``occupancy.npz`` when present (0.0 is the empty-model signature)."""
    npz = scene_folder / "occupancy.npz"
    if not npz.is_file():
        return None
    import numpy as np

    with np.load(npz, allow_pickle=False) as data:
        keys = list(data.keys())
        if "free_fraction" in keys:
            value = float(np.asarray(data["free_fraction"]).reshape(-1)[0])
        else:  # derive it when the npz only carries the grid
            grid = np.asarray(data["grid"] if "grid" in keys else data[keys[0]])
            value = float((grid == 0).mean())
        shape = list(np.asarray(data["grid"] if "grid" in keys else data[keys[0]]).shape)
    return {"path": str(npz), "free_fraction": round(value, 4), "shape": shape}


def check(args: argparse.Namespace) -> dict[str, Any]:
    from common.cerberus_worlds.arena_assets import find_scene

    scene = find_scene(args.scene, root=args.scenes_root)
    category_root = scene.folder.parent.parent  # <root>/<source>/<category>
    report: dict[str, Any] = {
        "scene_id": scene.scene_id,
        "category": scene.category,
        "folder": str(scene.folder),
        "trees": {
            "scene": tree_summary(scene.folder),
            "models": tree_summary(category_root / "models"),
            "materials": tree_summary(category_root / "Materials"),
        },
    }
    usds = [scene.usd_path]
    for extra in args.extra_usd:
        p = Path(extra) if Path(extra).is_absolute() else scene.folder / extra
        if p.is_file():
            usds.append(p)
    report["usd"] = [usd_closure(p) for p in usds]
    proxies = {}
    for name in ("scan_proxy.usd", "height_floor.usd"):
        path = scene.folder / name
        if path.is_file():
            proxies[name] = proxy_faces(path)
    report["proxies"] = proxies
    report["occupancy"] = occupancy_summary(scene.folder)

    problems = []
    trees = report["trees"]
    if trees["models"]["files"] == 0:
        problems.append("models/ tree is EMPTY (the session-15 failure: the scene USD references nothing)")
    if trees["materials"]["files"] == 0:
        problems.append("Materials/ tree is EMPTY (every material would render as a placeholder)")
    unresolved = sum(u["unresolved"]["count"] for u in report["usd"])
    if unresolved:
        problems.append(f"{unresolved} USD asset path(s) do not resolve")
    main = report["usd"][0] if report["usd"] else {}
    triangles = int(main.get("triangles", 0))
    mesh_prims = int(main.get("mesh_prims", 0))
    if triangles > args.max_triangles:
        problems.append(f"HEAVY: {triangles:,} triangles over the {args.max_triangles:,} limit "
                        f"({mesh_prims:,} mesh prims)")
    scan_faces = report["proxies"].get("scan_proxy.usd", 0)
    if scan_faces > args.max_proxy_faces:
        problems.append(f"HEAVY: scan proxy {scan_faces:,} faces over the {args.max_proxy_faces:,} limit")
    occ = report["occupancy"]
    if occ is not None and occ["free_fraction"] < MIN_FREE_FRACTION:
        problems.append(f"occupancy free_fraction {occ['free_fraction']} < {MIN_FREE_FRACTION} (empty geometry)")
    report["problems"] = problems
    report["passed"] = not problems
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scene", required=True, help="grscenes:<folder>")
    p.add_argument("--scenes-root", default=None, help="override $CERBERUS_SCENES_DIR")
    p.add_argument("--extra-usd", action="append", default=[], help="also check this USD (relative to the scene)")
    p.add_argument("--out", default=None, help="write the JSON report here (stdout when omitted)")
    p.add_argument("--dry-run", action="store_true", help="resolve the scene paths only (works without pxr)")
    p.add_argument("--max-triangles", type=int, default=MAX_TRIANGLES,
                   help=f"flag the scene as HEAVY above this triangle count (default {MAX_TRIANGLES:,})")
    p.add_argument("--max-proxy-faces", type=int, default=MAX_PROXY_FACES,
                   help=f"flag the scene as HEAVY above this scan-proxy face count (default {MAX_PROXY_FACES:,})")
    args = p.parse_args(argv)
    from common.cerberus_worlds.arena_assets import find_scene

    if args.dry_run:  # no pxr needed
        scene = find_scene(args.scene, root=args.scenes_root)
        print(json.dumps({"scene_id": scene.scene_id, "folder": str(scene.folder),
                          "usd_path": str(scene.usd_path)}, indent=2))
        return 0
    report = check(args)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
