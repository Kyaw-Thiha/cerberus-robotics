#!/usr/bin/env python3
"""Open every door in a GRScenes home by removing the door panels from a stronger USD layer.

The tour clips ended in front of a closed door because the doorways were blocked by their door meshes: the
occupancy grid, the colliders, the LiDAR and the render all see the same closed panels. Opening the door panels
BEFORE building the grid and the scan proxies is what makes those four agree (a door opened only in the render would
still be a wall to the planner, and a door opened only in the grid would still be a visual obstacle).

``--apply`` writes two files next to the input stage:

* ``doors_open.usda`` -- an override layer with ``over "<path>" ( active = false )`` for every door prim;
* ``scene_doors_open.usd`` -- a metre-scale wrapper that sublayers the override ABOVE the input stage, ready for
  ``CERBERUS_SCENE_USD_OVERRIDE`` (the same mechanism the materials preview uses).

Run it before ``build_occupancy`` / ``build_scan_proxy`` / the floor proxy so every derived asset sees the opening.

Usage:
  python3 scripts/host/open_doors.py --usd <scene>/scene_preview_metric.usd --dry-run
  python3 scripts/host/open_doors.py --usd <scene>/scene_preview_metric.usd --apply
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DOOR_PATTERN = re.compile(r"door", re.IGNORECASE)
# A door opening normally consists of the leaf/panel; frames are trim around the hole and carry no passage.
SKIP_NAME_PATTERN = re.compile(r"(handle|knob|hinge|peephole)", re.IGNORECASE)
DOOR_JOINT_TYPES = {"RevoluteJoint", "PrismaticJoint"}


def _door_score(prim) -> dict:
    from pxr import UsdGeom, UsdPhysics

    name = prim.GetName()
    type_name = prim.GetTypeName()
    size = None
    try:
        box = UsdGeom.Imageable(prim).ComputeWorldBound(0.0, UsdGeom.Tokens.default_)
        if box.GetBox() is not None:
            extent = box.GetBox().GetSize()
            size = [round(float(extent[i]), 3) for i in range(3)]
    except Exception:  # noqa: BLE001 - an unbounded prim is still reported
        size = None
    joints = []
    for child in prim.GetChildren():
        if child.GetTypeName() in DOOR_JOINT_TYPES:
            joints.append(str(child.GetPath()))
    return {
        "path": str(prim.GetPath()),
        "name": name,
        "type": str(type_name),
        "parent": str(prim.GetParent().GetPath()) if prim.GetParent() else None,
        "mesh": bool(prim.IsA(UsdGeom.Mesh)),
        "collider": bool(prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.MeshCollisionAPI)),
        "visible": bool(UsdGeom.Imageable(prim).ComputeVisibility(0.0) != UsdGeom.Tokens.invisible),
        "size_m": size,
        "joints": joints,
    }


def find_doors(stage) -> list[dict]:
    """The highest prim per door GROUP (a path containing "door"), with the facts needed to decide.

    GRScenes instantiates a door as ``.../BaseAnimation/door/model_<hash>_0``: the leaf prim name carries no "door",
    only its path does. Deactivating the leaf under an inactive parent would be redundant, so descendants of an
    already-selected ancestor are dropped; one override on the group removes the panel, its visual mesh and every
    collider authored under it.
    """
    matches = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "/cerberus_cameras" in path:
            continue
        # the materials preview names its generated materials after the door they belonged to; deactivating those
        # would strip the texture off whatever still uses them, and they are not geometry.
        if "__PreviewMaterials" in path or prim.GetTypeName() == "Material":
            continue
        if not DOOR_PATTERN.search(path) or SKIP_NAME_PATTERN.search(path):
            continue
        matches.append(prim)
    selected = []
    selected_paths: list[str] = []
    for prim in matches:
        path = str(prim.GetPath())
        if any(path.startswith(parent + "/") for parent in selected_paths):
            continue
        selected.append(prim)
        selected_paths.append(path)
    return [_door_score(prim) for prim in selected]


def _relative(from_file: Path, to_file: Path) -> str:
    import os

    return os.path.relpath(to_file, from_file.parent)


def write_open_layer(stage, doors: list[dict], out_dir: Path) -> tuple[Path, Path]:
    """Write the override layer and a wrapper that sublayers it above the stage; return (layer, wrapper)."""
    from pxr import Usd, UsdGeom

    out_dir.mkdir(parents=True, exist_ok=True)
    layer_path = out_dir / "doors_open.usda"
    if layer_path.exists():
        layer_path.unlink()
    # Author the overrides through the USD API: an explicit `over "/abs/path"` line at the root of a text layer is
    # rejected by this USD build, while OverridePrim authors the correct nested `over` block on the edit target.
    from pxr import Sdf

    overrides = Usd.Stage.Open(Sdf.Layer.CreateNew(str(layer_path)))
    if overrides is None:
        raise RuntimeError(f"cannot create {layer_path}")
    for door in doors:
        overrides.OverridePrim(door["path"]).SetActive(False)
    overrides.Save()

    root = stage.GetRootLayer()
    scene_path = Path(root.realPath).resolve()
    default_prim = stage.GetDefaultPrim()
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    up_axis = UsdGeom.GetStageUpAxis(stage)

    wrapper_path = out_dir / "scene_doors_open.usd"
    if wrapper_path.exists():
        wrapper_path.unlink()
    wrapper = Usd.Stage.CreateNew(str(wrapper_path))
    UsdGeom.SetStageMetersPerUnit(wrapper, mpu)
    UsdGeom.SetStageUpAxis(wrapper, up_axis)
    wrapper.GetRootLayer().subLayerPaths = [
        _relative(wrapper_path, layer_path),
        _relative(wrapper_path, scene_path),
    ]
    if default_prim and default_prim.IsValid():
        wrapper.GetRootLayer().defaultPrim = default_prim.GetName()
    wrapper.GetRootLayer().Save()
    return layer_path, wrapper_path


def main(argv: list[str] | None = None) -> int:
    from pxr import Usd

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--usd", required=True, help="the composed scene stage (e.g. scene_preview_metric.usd)")
    parser.add_argument("--apply", action="store_true", help="write the override layer and wrapper")
    parser.add_argument("--dry-run", action="store_true", help="list the doors and stop (default when --apply absent)")
    parser.add_argument("--out-dir", default=None, help="where the layer and wrapper go (default: beside --usd)")
    parser.add_argument("--json", default=None, help="write the report here")
    args = parser.parse_args(argv)

    stage = Usd.Stage.Open(str(Path(args.usd).expanduser().resolve()))
    if stage is None:
        print(f"open_doors: cannot open {args.usd}", file=sys.stderr)
        return 2
    doors = find_doors(stage)
    panels = list(doors)  # a door GROUP (Scope) is deactivated even when the leaf panels live in an instance
    report: dict = {
        "usd": str(args.usd),
        "doors_found": len(doors),
        "panels_selected": len(panels),
        "doors": doors,
    }
    # Deactivate the whole door group: a leaf parented under an Xform (with the joint on the Xform) must go with its
    # mesh, and a doorframe left in place would still narrow the opening. Handle/hinge trim is kept.
    if args.apply and doors:
        out_dir = Path(args.out_dir) if args.out_dir else Path(args.usd).resolve().parent
        layer, wrapper = write_open_layer(stage, doors, out_dir)
        report.update({"applied": True, "layer": str(layer), "wrapper": str(wrapper),
                       "override_env": f"CERBERUS_SCENE_USD_OVERRIDE={wrapper}"})
        print(f"[doors] deactivated {len(doors)} door group(s) in {layer}", flush=True)
        print(f"[doors] CERBERUS_SCENE_USD_OVERRIDE={wrapper}", flush=True)
    else:
        report["applied"] = False
    for door in doors:
        print(f"[doors] {'PANEL' if door in panels else 'trim '} {door['path']}  type={door['type']} "
              f"mesh={door['mesh']} collider={door['collider']} size={door['size_m']} joints={door['joints']}",
              flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    print(f"[doors] {len(doors)} prim(s), {len(panels)} with geometry/collider/joint", flush=True)
    return 0 if doors else 1


if __name__ == "__main__":
    raise SystemExit(main())
