"""CPU validation of an overlay against the composed stage. No Isaac, no PhysX, no GPU.

The checks are the ones a nested-body crash or an invisible object would otherwise only reveal on the GPU:
the target exists, it has exactly one body, that body has at least one collider on a *gprim* (a CollisionAPI on an
Xform cooks nothing), its mass is inside the payload clamp, it is not a body inside another body, and the collider
count is inside the budget. The package-removal case must fail; a validator that cannot fail proves nothing.
"""

from __future__ import annotations

from pathlib import Path

from pxr import Usd, UsdPhysics

from . import overlay as overlay_mod
from .overlay import Plan


def _is_body(prim: Usd.Prim) -> bool:
    return bool(prim and prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI))


def _is_gprim(prim: Usd.Prim) -> bool:
    """Colliders cook on geometry prims; an Xform with CollisionAPI does not."""
    return bool(prim and prim.IsValid() and prim.GetTypeName() in {"Mesh", "Cube", "Sphere", "Capsule", "Cylinder", "Cone"})


def validate(
    scene_path: str | Path,
    overlay_path: str | Path,
    plan: Plan,
    manipulation: dict,
) -> dict:
    stage = overlay_mod.open_with_overlay(scene_path, overlay_path)
    payload_clamp = float(manipulation.get("payload", {}).get("max_object_mass_kg", 2.0))
    budget = int((manipulation.get("collider_budget", {}) or {}).get("max_colliders_per_scene", 6000))
    failures: list[dict] = []
    rows: list[dict] = []
    collider_total = 0
    body_total = 0

    for binding in plan.bindings:
        row = {"prim_path": binding.target.prim_path, "body_path": binding.body_path, "category": binding.target.category}
        prim = stage.GetPrimAtPath(binding.target.prim_path)
        if not prim or not prim.IsValid():
            failures.append({**row, "check": "prim_exists", "detail": "not on the composed stage"})
            rows.append({**row, "ok": False})
            continue
        body = stage.GetPrimAtPath(binding.body_path)
        if not _is_body(body):
            failures.append({**row, "check": "rigid_body", "detail": "no RigidBodyAPI on the body prim"})
            rows.append({**row, "ok": False})
            continue
        body_total += 1

        if not binding.collider_paths:
            failures.append({**row, "check": "collider_count", "detail": "binding has no collider paths"})
        colliders = [stage.GetPrimAtPath(path) for path in binding.collider_paths]
        for path, collider in zip(binding.collider_paths, colliders):
            if not collider or not collider.IsValid():
                failures.append({**row, "check": "collider_exists", "detail": path})
            elif not collider.HasAPI(UsdPhysics.CollisionAPI):
                failures.append({**row, "check": "collision_api", "detail": path})
            elif not _is_gprim(collider):
                failures.append(
                    {
                        **row,
                        "check": "collider_gprim",
                        "detail": f"{path} is a {collider.GetTypeName()}, not a geometry prim",
                    }
                )
        collider_total += len(colliders)
        row["colliders"] = len(colliders)

        if body.HasAPI(UsdPhysics.MassAPI):
            mass = UsdPhysics.MassAPI(body).GetMassAttr().Get()
            row["mass_kg"] = mass
            if mass is None or float(mass) <= 0.0:
                failures.append({**row, "check": "mass_positive", "detail": f"mass={mass}"})
            elif float(mass) > payload_clamp + 1e-6:
                failures.append({**row, "check": "mass_clamp", "detail": f"mass {mass} > payload {payload_clamp}"})
        else:
            failures.append({**row, "check": "mass_api", "detail": "no MassAPI on the body"})

        parent = body.GetParent()
        while parent and parent.IsValid():
            if _is_body(parent):
                failures.append(
                    {**row, "check": "nested_body", "detail": f"body {body.GetPath()} is inside body {parent.GetPath()}"}
                )
                break
            parent = parent.GetParent()
        rows.append({**row, "ok": not any(f.get("prim_path") == binding.target.prim_path for f in failures)})

    if collider_total > budget:
        failures.append({"check": "collider_budget", "detail": f"{collider_total} colliders > budget {budget}"})
    if len(plan.bindings) != len(plan.bindings):
        failures.append({"check": "plan", "detail": "unreachable"})

    return {
        "scene": str(scene_path),
        "overlay": str(overlay_path),
        "targets": len(plan.bindings),
        "bodies": body_total,
        "colliders": collider_total,
        "failures": failures,
        "ok": not failures,
        "rows": rows,
    }


def summarize(result: dict) -> str:
    state = "PASS" if result["ok"] else "FAIL"
    lines = [
        (
            f"{state}: {result['targets']} targets, {result['bodies']} bodies, "
            f"{result['colliders']} colliders, {len(result['failures'])} failure(s)"
        )
    ]
    for failure in result["failures"][:20]:
        lines.append(f"  - {failure.get('check')}: {failure.get('prim_path', '')} {failure.get('detail', '')}")
    return "\n".join(lines)
