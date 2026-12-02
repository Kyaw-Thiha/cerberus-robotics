"""Job Q3 (1)/(2), no Kit: measure the two USDs the kitchen env spawns, straight from the asset files.

  cube:  <Nucleus>/Props/Blocks/DexCube/dex_cube_instanceable.usd  (Arena's dex_cube, scale 0.8)
  scene: the Lightwheel kitchen USD the SDK caches

Prints the collision prims' local bbox, the declared xformOp:scale on the prim chain, the resulting world edge, the
contact/rest offsets and the material; and the counter's top surface z from the kitchen. Run with
/isaac-sim/python.sh (pxr only, no AppLauncher).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics


def report(path: str, want: str | None = None) -> dict:
    stage = Usd.Stage.Open(path)
    if stage is None:
        return {"path": path, "error": "cannot open"}
    out: dict = {"path": path, "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None}
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rows = []
    for p in stage.Traverse():
        if want and want not in str(p.GetPath()):
            continue
        if p.HasAPI(UsdPhysics.RigidBodyAPI) or p.HasAPI(UsdPhysics.CollisionAPI):
            r = cache.ComputeWorldBound(p).ComputeAlignedRange()
            scales = []
            q = p
            while q and q.GetPath() != stage.GetPseudoRoot().GetPath():
                op = q.GetAttribute("xformOp:scale")
                if op:
                    scales.append((str(q.GetPath()), [float(v) for v in op.Get()]))
                q = q.GetParent()
            row = {
                "path": str(p.GetPath()),
                "world_min": [round(float(v), 5) for v in r.GetMin()],
                "world_max": [round(float(v), 5) for v in r.GetMax()],
                "edge_m": [round(float(r.GetMax()[i] - r.GetMin()[i]), 5) for i in range(3)],
                "scales": scales[:4],
                "collision_api": p.HasAPI(UsdPhysics.CollisionAPI),
            }
            for rel in ("physics:contactOffset", "physics:restOffset"):
                a = p.GetAttribute(rel)
                if a:
                    row[rel] = a.Get()
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                row["approximation"] = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
            if p.HasAPI(UsdPhysics.MaterialAPI):
                m = UsdPhysics.MaterialAPI(p)
                row["material"] = {
                    "static_friction": float(m.GetStaticFrictionAttr().Get()),
                    "dynamic_friction": float(m.GetDynamicFrictionAttr().Get()),
                }
            rows.append(row)
    out["prims"] = rows[:20]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", required=True)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--scene-filter", default="top_geometry_right")
    ap.add_argument("--report", default="/workspace/cerberus-data/s17/q/asset_probe.json")
    a = ap.parse_args()
    rep = {"cube": report(a.cube)}
    if a.scene:
        rep["scene_counter"] = report(a.scene, want=a.scene_filter)
    Path(a.report).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep)[:2500])
    sys.exit(0)
