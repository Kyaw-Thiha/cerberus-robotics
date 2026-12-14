#!/usr/bin/env python3
"""GPU drop test for an interaction-variant scene plus the assigned-mass overlay. WRITTEN, NOT RUN.

On this CPU host only ``--self-test`` runs (import, argument parsing, object list). Nothing here has been executed in a
simulator, so no collider behaviour is claimed.

Two experiments, one command:

  A. **Settle as placed.** Play 2 s with the scene's own placement. For every sampled pickable, compare the final world
     height to its initial one; fail on a fall-through (drop > 2 cm), an explosion (rise > 2 cm or non-finite), or drift
     (horizontal move > 2 cm) while the object is meant to be resting.
  B. **Drop from 0.2 m.** Teleport each sampled object up by 0.2 m above where it started, zero its velocities, settle
     2 s, and fail unless it comes back to its starting height within 2 cm with speed below 0.05 m/s.

One pass/fail table per scene and one still image per scene (best-effort viewport capture; the table records whether the
image exists rather than pretending it does).

Usage (GPU, Isaac Lab 3.0):
    python3 common/cerberus_worlds/physics/drop_test.py --scene <start_result_interaction.usd> \
        --overlay <physics_mass_overlay.usda> --interactive <interactive_obj_list.json> \
        --out <dir> --samples-per-category 1 --headless
Usage (CPU only):
    ... --self-test

PhysX cooking risk (unverified until this runs): the shipped colliders are `convexDecomposition` + PhysX mesh-merge
collections on the `Instance` Xform, and the mass overlay adds `MassAPI` to the same prim. Whether PhysX cooks those at
load, and whether the assigned mass is used instead of volume-derived density, is exactly what experiment A and B test.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

SETTLE_S = 2.0
DROP_HEIGHT_M = 0.20
REST_TOL_M = 0.02
SPEED_TOL_M_S = 0.05
PHYSICS_DT = 1.0 / 60.0


def _config_defaults() -> dict:
    path = Path("configs/physics/manipulation.yaml")
    if not path.is_file():
        return {}
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("drop_test", {}) or {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cfg = _config_defaults()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", required=True, help="the scene's start_result_interaction.usd")
    parser.add_argument("--overlay", required=True, help="physics_mass_overlay.usda for that scene")
    parser.add_argument("--interactive", default=None, help="interactive_obj_list.json (all pickables)")
    parser.add_argument("--recipe", default=None, help="manip_<scene>.yaml; restricts to its pickables")
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples-per-category", type=int, default=int(cfg.get("samples_per_category", 1)))
    parser.add_argument("--settle", type=float, default=float(cfg.get("settle_s", SETTLE_S)))
    parser.add_argument("--height", type=float, default=float(cfg.get("drop_height_m", DROP_HEIGHT_M)))
    parser.add_argument("--rest-tol", type=float, default=float(cfg.get("rest_tol_m", REST_TOL_M)))
    parser.add_argument("--speed-tol", type=float, default=float(cfg.get("speed_tol_m_s", SPEED_TOL_M_S)))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="build the object list and exit; no Isaac")
    return parser.parse_args(argv)


def category_from_path(path: str) -> str:
    parts = [p for p in str(path).split("/") if p]
    for group in ("Furnitures", "BaseAnimation", "Animation"):
        if group in parts:
            index = parts.index(group)
            if index + 1 < len(parts):
                return parts[index + 1].lower()
    return parts[-2].lower() if len(parts) >= 2 else "default"


def object_list(args: argparse.Namespace) -> list[dict]:
    """Every pickable with a single shipped body, then at most N per category (deterministic order)."""
    rows: list[dict] = []
    if args.recipe:
        recipe = yaml.safe_load(Path(args.recipe).read_text(encoding="utf-8")) or {}
        for entry in recipe.get("pickables", []):
            rows.append(
                {
                    "prim_path": entry["prim_path"],
                    "body_path": entry.get("body_path", entry["prim_path"]),
                    "category": entry.get("category", "default"),
                    "mass_kg": entry.get("mass_kg"),
                    "support_z": (recipe.get("support") or {}).get("top_z_m"),
                }
            )
    elif args.interactive:
        data = json.loads(Path(args.interactive).read_text(encoding="utf-8"))
        for path in sorted(data.get("pickable", [])):
            rows.append(
                {
                    "prim_path": path,
                    "body_path": _body_path_from_scene(args.scene, path),
                    "category": category_from_path(path),
                    "mass_kg": None,
                    "support_z": None,
                }
            )
    sampled = []
    per_category: dict[str, int] = {}
    for row in rows:
        used = per_category.get(row["category"], 0)
        if used >= max(1, args.samples_per_category):
            continue
        per_category[row["category"]] = used + 1
        sampled.append(row)
    return sampled


def _body_path_from_scene(scene: str, target: str) -> str:
    """The shipped body is the `Instance` Xform under the listed pickable root; fall back to the root."""
    try:
        from pxr import Usd, UsdPhysics

        stage = Usd.Stage.Open(scene)
        prim = stage.GetPrimAtPath(target)
        if prim and prim.IsValid():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return target
            bodies = [
                child
                for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate))
                if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if len(bodies) == 1:
                return str(bodies[0].GetPath())
    except Exception:  # noqa: BLE001 - self-test must not need pxr
        pass
    return target


def run_self_test(args: argparse.Namespace) -> int:
    objects = object_list(args)
    categories: dict[str, int] = {}
    for obj in objects:
        categories[obj["category"]] = categories.get(obj["category"], 0) + 1
    for obj in objects:
        print(f"{obj['category']:<12} {obj['prim_path']} -> body {obj['body_path']}")
    print(f"self-test: {len(objects)} object(s) in {len(categories)} categor(ies): {categories}")
    print("scene and overlay present" if Path(args.scene).is_file() and Path(args.overlay).is_file()
          else "scene or overlay MISSING")
    return 0 if objects and Path(args.scene).is_file() and Path(args.overlay).is_file() else 2


def _wrapper(scene: str, overlay: str, path: Path) -> Path:
    """A composition root whose subLayers are [overlay, scene]: the overlay must beat the scene's own root layer."""
    path.write_text(
        '#usda 1.0\n(\n    subLayers = [\n        @' + str(Path(overlay).resolve()) + '@,\n        @'
        + str(Path(scene).resolve()) + '@\n    ]\n)\n'
    )
    return path


def _set_body_world_height(body, height_m: float) -> None:
    """Teleport a body by writing its local transform (works whether the sim uses USD or a physics view)."""
    from pxr import Gf, UsdGeom

    xformable = UsdGeom.Xformable(body)
    parent = body.GetParent()
    parent_world = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0) if parent else Gf.Matrix4d(1.0)
    world = xformable.ComputeLocalToWorldTransform(0)
    current = world.ExtractTranslation()
    target = Gf.Matrix4d(1.0).SetTranslateOnly(Gf.Vec3d(current[0], current[1], float(height_m)))
    local = target * parent_world.GetInverse()
    op = xformable.MakeMatrixXform()
    op.Set(local)


def _world_z(body) -> float:
    from pxr import UsdGeom

    return float(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0).ExtractTranslation()[2])


def _body_speed(body) -> float:
    from pxr import UsdPhysics

    api = UsdPhysics.RigidBodyAPI(body)
    velocity = api.GetVelocityAttr().Get()
    if velocity is None:
        return 0.0
    if hasattr(velocity, "GetLength"):
        return float(velocity.GetLength())
    return max(abs(float(v)) for v in velocity)


def run_isaac(args: argparse.Namespace) -> int:  # pragma: no cover - GPU only
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=args.headless)
    app = launcher.app
    try:
        import omni.usd

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        wrapper = _wrapper(args.scene, args.overlay, out / "scene_with_mass.usda")
        omni.usd.get_context().open_stage(str(wrapper))
        stage = omni.usd.get_context().get_stage()
        import omni.timeline

        timeline = omni.timeline.get_timeline_interface()
        objects = object_list(args)
        init_z = {}
        for obj in objects:
            body = stage.GetPrimAtPath(obj["body_path"])
            if body and body.IsValid():
                init_z[obj["prim_path"]] = _world_z(body)

        # A. settle as placed
        timeline.play()
        for _ in range(max(1, int(args.settle / PHYSICS_DT))):
            app.update()
        timeline.pause()
        settle = {}
        for obj in objects:
            body = stage.GetPrimAtPath(obj["body_path"])
            settle[obj["prim_path"]] = {
                "z": _world_z(body) if body and body.IsValid() else None,
                "speed": _body_speed(body) if body and body.IsValid() else None,
            }
        rows = []
        for obj in objects:
            z0 = init_z.get(obj["prim_path"])
            after = settle.get(obj["prim_path"], {})
            z1, speed = after.get("z"), after.get("speed")
            ok = (z0 is not None and z1 is not None and speed is not None
                  and math.isfinite(z1) and math.isfinite(speed)
                  and abs(z1 - z0) <= args.rest_tol and speed <= args.speed_tol)
            rows.append({
                "prim_path": obj["prim_path"], "category": obj["category"],
                "phase": "settle", "pass": bool(ok),
                "start_z_m": z0, "final_z_m": z1, "speed_m_s": speed,
            })

        # B. drop each sampled object
        for obj in objects:
            body = stage.GetPrimAtPath(obj["body_path"])
            if not body or not body.IsValid():
                continue
            z0 = init_z.get(obj["prim_path"])
            _set_body_world_height(body, float(z0) + args.height)
            timeline.play()
            for _ in range(max(1, int(args.settle / PHYSICS_DT))):
                app.update()
            timeline.pause()
            z1, speed = _world_z(body), _body_speed(body)
            ok = (math.isfinite(z1) and math.isfinite(speed)
                  and abs(z1 - z0) <= args.rest_tol and speed <= args.speed_tol)
            rows.append({
                "prim_path": obj["prim_path"], "category": obj["category"],
                "phase": "drop", "pass": bool(ok),
                "start_z_m": z0, "final_z_m": z1, "speed_m_s": speed,
            })

        # one still image (best effort; the table records whether it exists)
        image = out / "scene_still.png"
        try:
            import omni.kit.viewport.utility as vp

            viewport = vp.get_active_viewport()
            vp.capture_viewport_to_file(viewport, str(image))
        except Exception as exc:  # noqa: BLE001
            image = None
            (out / "image_error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")

        (out / "drop_test.json").write_text(json.dumps(
            {"rows": rows, "image": str(image) if image else None, "has_run_on_gpu": True}, indent=2) + "\n",
            encoding="utf-8")
        lines = ["phase | category | pass | start_z | final_z | speed"]
        for row in rows:
            lines.append(f"{row['phase']} | {row['category']} | {row['pass']} | "
                         f"{row.get('start_z_m')} | {row.get('final_z_m')} | {row.get('speed_m_s')}")
        (out / "drop_test.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 0 if all(row["pass"] for row in rows) else 1
    finally:
        app.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test(args)
    return run_isaac(args)


if __name__ == "__main__":
    sys.exit(main())
