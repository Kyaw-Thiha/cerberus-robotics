#!/usr/bin/env python3
"""GPU drop test for a bound scene. WRITTEN HERE, NOT RUN HERE.

This script is for the GPU session; on this CPU box only ``--self-test`` runs (it imports, parses arguments and builds
the object list without Isaac). Nothing here has been executed in a simulator, so no collider behaviour is claimed.

For each object in a manipulation recipe (or an explicit list), the test:
  1. composes ``overlay`` over ``scene`` (the overlay is the STRONGER layer; the scene root layer authors explicit
     apiSchemas lists, so an overlay added as merely its strongest sublayer is silently ignored),
  2. spawns the object 0.20 m above its support surface,
  3. simulates 2 s of free fall and settle,
  4. passes when it rests within 2 cm of the expected height with speed below 0.05 m/s, no NaN/explosion and no pass
     through the support.

Usage (GPU box, Isaac Lab 3.0):
    python3 common/cerberus_worlds/physics/drop_test.py --scene /path/start_result_interaction.usd \\
        --overlay /path/physics_overlay.usda --recipe /path/manip_<scene>.yaml --out /path/drop_test --headless
Usage (CPU, no Isaac):
    python3 common/cerberus_worlds/physics/drop_test.py --scene ... --overlay ... --recipe ... --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

DROP_HEIGHT_M = 0.20
SETTLE_S = 2.0
PHYSICS_DT = 1.0 / 60.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", required=True, help="the scene's start_result_<variant>.usd")
    parser.add_argument("--overlay", required=True, help="physics_overlay.usda for that scene")
    parser.add_argument("--recipe", default=None, help="manip_<scene>.yaml; its pickables are the object list")
    parser.add_argument("--prim", action="append", default=[], help="explicit object prim path (repeatable)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--height", type=float, default=DROP_HEIGHT_M)
    parser.add_argument("--settle", type=float, default=SETTLE_S)
    parser.add_argument("--rest-tol", type=float, default=0.02)
    parser.add_argument("--speed-tol", type=float, default=0.05)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="build the object list and exit; no Isaac")
    return parser.parse_args(argv)


def object_list(args: argparse.Namespace) -> list[dict]:
    rows: list[dict] = []
    if args.recipe:
        recipe = yaml.safe_load(Path(args.recipe).read_text(encoding="utf-8")) or {}
        default_support = (recipe.get("support") or {}).get("top_z_m")
        for entry in recipe.get("pickables", []):
            rows.append(
                {
                    "prim_path": entry["prim_path"],
                    "body_path": entry.get("body_path", entry["prim_path"]),
                    "category": entry.get("category", "default"),
                    "mass_kg": entry.get("mass_kg"),
                    "support_z": entry.get("support_z_m", default_support),
                }
            )
    for prim in args.prim:
        rows.append({"prim_path": prim, "body_path": prim, "category": "explicit", "mass_kg": None, "support_z": None})
    return rows


def _compose(scene: str, overlay: str):
    """Same composition the CPU validator uses: overlay stronger than the scene ROOT layer."""
    from pxr import Sdf, Usd

    root = Sdf.Layer.CreateAnonymous("drop_test.usda")
    root.subLayerPaths = [str(Path(overlay).resolve()), str(Path(scene).resolve())]
    return Usd.Stage.Open(root)


def run_self_test(args: argparse.Namespace) -> int:
    objects = object_list(args)
    for obj in objects:
        print(f"{obj['category']:<12} {obj['prim_path']} (support_z={obj['support_z']})")
    print(f"self-test: {len(objects)} object(s); scene and overlay {'present' if Path(args.scene).is_file() and Path(args.overlay).is_file() else 'MISSING'}")
    if not Path(args.scene).is_file() or not Path(args.overlay).is_file():
        return 2
    if not objects:
        return 2
    return 0


def run_isaac(args: argparse.Namespace) -> int:  # pragma: no cover - GPU only
    """Not run in this session. The structure below follows the repo's Isaac Lab 3.0 entry points."""
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=args.headless)
    simulation_app = launcher.app
    try:
        import omni.timeline
        import omni.usd
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        objects = object_list(args)
        ctx = omni.usd.get_context()
        ctx.open_stage(str(Path(args.scene).resolve()))
        stage = ctx.get_stage()
        # The overlay is stronger than the scene root: insert it at the front of the sublayer stack of a wrapper.
        wrapper = ctx.get_stage().GetRootLayer()
        session = stage.GetSessionLayer()
        stage.SetEditTarget(Usd.EditTarget(session))
        session.subLayerPaths.insert(0, str(Path(args.overlay).resolve()))
        stage.SetEditTarget(stage.GetRootLayer())

        timeline = omni.timeline.get_timeline_interface()
        physx = None
        try:
            from omni.physx import get_physx_scene_query_interface
        except ImportError:
            physx = None

        results = []
        for obj in objects:
            body = stage.GetPrimAtPath(obj["body_path"])
            if not body or not body.IsValid():
                results.append({**obj, "pass": False, "reason": "body prim not found"})
                continue
            support_z = obj.get("support_z")
            if support_z is None:
                results.append({**obj, "pass": False, "reason": "no support_z in the recipe; cannot judge the rest"})
                continue
            xformable = UsdGeom.Xformable(body)
            start = Gf.Vec3d(0.0, 0.0, 0.0)
            bound = UsdGeom.Imageable(body).ComputeWorldBound(Usd.TimeCode.Default()).GetBox()
            if not bound.IsEmpty():
                centre = bound.GetMidpoint()
                start = Gf.Vec3d(centre[0], centre[1], float(support_z) + args.height)
            translate = xformable.MakeMatrixXform()
            current = xformable.GetLocalToWorldTransform(Usd.TimeCode.Default())
            translate.Set(Gf.Matrix4d(1.0).SetTranslateOnly(start) if current.ExtractTranslation() == Gf.Vec3d(0) else
                          Gf.Matrix4d(1.0).SetTranslateOnly(start - current.ExtractTranslation()) * current)

            timeline.play()
            steps = max(1, int(args.settle / PHYSICS_DT))
            for _ in range(steps):
                simulation_app.update()
            timeline.pause()

            matrix = xformable.GetLocalToWorldTransform(Usd.TimeCode.Default())
            z = matrix.ExtractTranslation()[2]
            from pxr import UsdPhysics as _P

            velocity = None
            if body.HasAPI(_P.RigidBodyAPI):
                velocity = _P.RigidBodyAPI(body).GetVelocityAttr().Get()
            speed = 0.0 if velocity is None else float(velocity.GetLength()) if hasattr(velocity, "GetLength") else max(abs(v) for v in velocity)
            rest_error = abs(float(z) - float(support_z))
            ok = rest_error <= args.rest_tol and speed <= args.speed_tol
            results.append({**obj, "pass": bool(ok), "rest_error_m": rest_error, "speed_m_s": speed})

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "drop_test.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        lines = ["object | category | pass | rest_error_m | speed_m_s"]
        for row in results:
            lines.append(
                f"{row['prim_path']} | {row['category']} | {row.get('pass')} | "
                f"{row.get('rest_error_m', '')} | {row.get('speed_m_s', '')}"
            )
        (out / "drop_test.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 0 if all(row.get("pass") for row in results) else 1
    finally:
        simulation_app.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    return run_isaac(args)


if __name__ == "__main__":
    sys.exit(main())
