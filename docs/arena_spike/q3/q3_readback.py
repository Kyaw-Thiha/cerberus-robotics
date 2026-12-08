"""Read back what an Arena env actually built, and refuse to run when an override did not apply.

Why this exists: on 2026-12-04 the P1/P2 variants produced byte-identical traces and the physics dumps carried no
physics at all, so "pad boxes / friction changed nothing" could not be distinguished from "the override never
applied" (the q10 failure mode). This module reads the BUILT stage and the BUILT env and compares them to the
requested overrides; any mismatch raises :class:`ReadbackError` and the driver aborts the variant.

The stage reader is split from the env reader (`observe_stage` vs `observe`) so the same code runs on the laptop with
usd-core against the real pad-box asset — that is the CPU gate for review item 3.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Repo root on sys.path so the spec module imports when this file is loaded by path from a test or the driver.
_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

TOL = 1e-3


def _close(a, b) -> bool:
    """Float32-safe equality for USD-authored floats (review D3)."""
    try:
        a = float(a)
        b = float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= max(1e-9, 1e-6 * max(abs(a), abs(b)))

# Inner pad-face plane in the finger frame (metres), measured from link7.STL / link8.STL pad-region vertices and
# written by make_pad_box_asset.py into artifact_padboxes.json. The pad boxes' inner faces must lie on this plane.
PAD_FACE_INNER_Y = {"link7": -0.021898, "link8": 0.021898}
PAD_BOX_MIN_THICKNESS_M = 0.005


class ReadbackError(RuntimeError):
    """A requested override was not observed in the built env."""


def _f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _f_many(value):
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return [float(v) for v in value.flatten()]
    except Exception:  # noqa: BLE001
        pass
    if isinstance(value, (list, tuple)):
        return [_f(v) for v in value]
    return _f(value)


def verify(requested: dict, observed: dict) -> dict:
    """Compare requested overrides with the built env. Returns a summary; raises on any mismatch.

    ``requested`` keys: asset (path or name), pad_friction, cube_friction, combine, contact_offset, rest_offset,
    drive_stiffness, drive_damping, drive_effort, dt, decimation, solver (bool), arm_drive_scale (float),
    cube_mode ("normal"|"none"), cube_edge_m (float), pad_box (bool), pad_box_min_thickness_m (float).
    """
    problems: list[str] = []
    checks: list[dict] = []

    def check(name, ok, want, got):
        checks.append({"check": name, "ok": bool(ok), "requested": want, "observed": got})
        if not ok:
            problems.append(f"{name}: requested {want!r}, observed {got!r}")

    robot = observed.get("robot", {})
    pads = observed.get("pads", {})
    cube = observed.get("cube", {})
    drives = observed.get("drives", {})
    sim = observed.get("sim", {})

    if requested.get("asset"):
        want = str(requested["asset"]).split("/")[-1]
        got_path = str(robot.get("usd_path") or "")
        got_layer = str(robot.get("layer") or "")
        check("asset", want in got_path or want in got_layer, want, {"usd_path": got_path, "layer": got_layer})

    # Keep None materials in the list: a collider with no material must fail an explicit friction request.
    pad_cols = [c for link in ("link7", "link8") for c in pads.get(link, {}).get("colliders", [])]
    pad_mats = [c.get("material") for c in pad_cols]
    if requested.get("pad_friction") is not None:
        want = float(requested["pad_friction"])
        check("pad_friction",
              bool(pad_mats) and all(m is not None and _f(m.get("static_friction")) == want
                                     and _f(m.get("dynamic_friction")) == want for m in pad_mats),
              want, [None if m is None else (_f(m.get("static_friction")), _f(m.get("dynamic_friction")))
                     for m in pad_mats])
    if requested.get("combine"):
        want = str(requested["combine"]).lower()
        check("combine",
              bool(pad_mats) and all(m is not None and str(m.get("combine") or "").lower() == want
                                     for m in pad_mats),
              want, [None if m is None else m.get("combine") for m in pad_mats])
    if requested.get("cube_friction") is not None:
        want = float(requested["cube_friction"])
        mats = [c.get("material") for c in cube.get("colliders", [])]
        mats = [m for m in mats if m]
        check("cube_friction", bool(mats) and all(_f(m.get("static_friction")) == want for m in mats),
              want, [_f(m.get("static_friction")) for m in mats])
    for key, attr in (("contact_offset", "contact_offset"), ("rest_offset", "rest_offset")):
        if requested.get(key) is not None:
            want = float(requested[key])
            got = [_f(c.get(attr)) for c in pad_cols]
            # USD stores these as float32 (0.0099999998 for 0.01); exact equality rejected G6/G8 on the box
            # (review D3). A 1e-6 relative tolerance accepts the float32 rounding and still rejects a real change.
            check(key, bool(got) and all(_close(v, want) for v in got), want, got)

    grip = drives.get("arx5_gripper") or {}
    for key, field in (("drive_stiffness", "stiffness"), ("drive_damping", "damping"), ("drive_effort", "effort")):
        if requested.get(key) is not None:
            want = float(requested[key])
            got = grip.get(field)
            vals = got if isinstance(got, list) else [got]
            check(key, bool(vals) and all(_f(v) == want for v in vals), want, got)

    if requested.get("dt") is not None:
        check("dt", _f(sim.get("dt")) == float(requested["dt"]), float(requested["dt"]), _f(sim.get("dt")))
    if requested.get("decimation") is not None:
        check("decimation", sim.get("decimation") == int(requested["decimation"]),
              int(requested["decimation"]), sim.get("decimation"))
    if requested.get("solver"):
        got = sim.get("solver") or {}
        check("solver", got.get("solver_position_iteration_count") == 64
              and got.get("solver_velocity_iteration_count") == 16, {"pos": 64, "vel": 16}, got)

    # --- arm-hold gate (E3): every arm group's stiffness and damping scaled; the gripper unchanged --------------
    if requested.get("arm_drive_scale") is not None:
        want_scale = float(requested["arm_drive_scale"])
        baseline = _arm_baseline()
        got = {k: v for k, v in drives.items() if k.startswith("arx5_joint")}
        ok = bool(got) and set(got) == set(baseline)
        detail = {}
        for name, base in baseline.items():
            seen = got.get(name) or {}
            s = _f(seen.get("stiffness"))
            d = _f(seen.get("damping"))
            detail[name] = {"stiffness": s, "damping": d,
                            "want_stiffness": base["stiffness"] * want_scale,
                            "want_damping": base["damping"] * want_scale}
            ok = ok and s is not None and d is not None \
                and abs(s - base["stiffness"] * want_scale) <= 1e-6 \
                and abs(d - base["damping"] * want_scale) <= 1e-6
        check("arm_drive_scale", ok, want_scale, detail)
        if requested.get("drive_stiffness") is not None:  # the gripper must NOT have been scaled with the arm
            check("gripper_not_scaled_with_arm",
                  _f(grip.get("stiffness")) in (None, float(requested["drive_stiffness"])),
                  float(requested["drive_stiffness"]), grip.get("stiffness"))

    # --- cube mode / size (E0/E1 no cube; E5 4.0 cm) -----------------------------------------------------------
    cube_cols = cube.get("colliders", [])
    if requested.get("cube_mode") == "none":
        enabled = [c.get("collision_enabled") for c in cube_cols]
        edge = _f(cube.get("edge_m"))
        no_collision = bool(enabled) and all(v is False for v in enabled)
        tiny = edge is not None and edge <= 0.002
        check("cube_no_contact", no_collision or tiny,
              "colliders disabled or edge <= 2 mm", {"collision_enabled": enabled, "edge_m": edge})
        check("cube_kinematic", cube.get("kinematic") is True, True, cube.get("kinematic"))
    if requested.get("cube_edge_m") is not None:
        want = float(requested["cube_edge_m"])
        got = _f(cube.get("edge_m"))
        check("cube_edge_m", got is not None and abs(got - want) <= 0.003, want, got)

    # --- pad-box gate (review item 3) -------------------------------------------------------------------------
    if requested.get("pad_box"):
        min_thick = float(requested.get("pad_box_min_thickness_m", PAD_BOX_MIN_THICKNESS_M))
        for link in ("link7", "link8"):
            cols = pads.get(link, {}).get("colliders", [])
            boxes = [c for c in cols if str(c.get("type")) == "Cube" and c.get("scale")]
            got = []
            for c in boxes:
                scale = [float(v) for v in c["scale"]]
                translate = [float(v) for v in (c.get("translate") or [0, 0, 0])]
                inner = translate[1] - math.copysign(scale[1] / 2.0, PAD_FACE_INNER_Y[link])
                got.append({"scale": scale, "translate": translate, "inner_face_y": round(inner, 6)})
            thickness_ok = bool(got) and all(g["scale"][1] >= min_thick - 1e-6 for g in got)
            aligned = bool(got) and all(abs(g["inner_face_y"] - PAD_FACE_INNER_Y[link]) <= 0.0015 for g in got)
            check(f"pad_box_{link}_thickness_ge_5mm", thickness_ok, min_thick,
                  [g["scale"][1] for g in got])
            check(f"pad_box_{link}_inner_face_aligned", aligned, PAD_FACE_INNER_Y[link],
                  [g["inner_face_y"] for g in got])
            check(f"pad_box_{link}_hull_inactive", all(c.get("active") is False
                                                       for c in cols if str(c.get("type")) != "Cube"),
                  "hull inactive", [(c.get("type"), c.get("active")) for c in cols])

    summary = {"ok": not problems, "checks": checks, "problems": problems}
    if problems:
        raise ReadbackError("override read-back failed: " + "; ".join(problems))
    return summary


def _arm_baseline() -> dict[str, dict]:
    """Arm actuator gains from the spec module (pure dataclasses; no Lab import)."""
    from common.cerberus_description.go2_arx5_spec import ARX5_ACTUATOR_GAINS

    return {f"arx5_{name}": {"stiffness": g.stiffness, "damping": g.damping}
            for name, g in ARX5_ACTUATOR_GAINS.items()}


# --- stage reader (works with usd-core alone: the CPU gate) -----------------------------------------------------
def _material(prim):
    try:
        from pxr import UsdPhysics
    except Exception:  # noqa: BLE001
        return None
    rel = prim.GetRelationship("material:binding:physics")
    if not rel or not rel.GetTargets():
        return None
    mat = prim.GetStage().GetPrimAtPath(rel.GetTargets()[0])
    if not mat:
        return None
    api = UsdPhysics.MaterialAPI(mat)
    combine = mat.GetAttribute("physxMaterial:frictionCombineMode")
    return {
        "path": str(mat.GetPath()),
        "static_friction": _f(api.GetStaticFrictionAttr().Get()) if api.GetStaticFrictionAttr() else None,
        "dynamic_friction": _f(api.GetDynamicFrictionAttr().Get()) if api.GetDynamicFrictionAttr() else None,
        "restitution": _f(api.GetRestitutionAttr().Get()) if api.GetRestitutionAttr() else None,
        "combine": combine.Get() if combine else None,
    }


def _collision_enabled(prim) -> bool:
    attr = prim.GetAttribute("physics:collisionEnabled")
    if not attr or attr.Get() is None:
        return True
    return bool(attr.Get())


def _prims_under(prim):
    """Descendants including instance proxies. The Arena robot/cube are instanceable, so a plain PrimRange sees none
    of their colliders (measured on the box: Stage A's read-back found the Robot prim but 0 pad colliders)."""
    from pxr import Usd

    return Usd.PrimRange(prim, Usd.TraverseInstanceProxies())


def _colliders_under(prim):
    from pxr import UsdPhysics

    out = []
    for p in _prims_under(prim):
        if p != prim and p.HasAPI(UsdPhysics.CollisionAPI):
            approx = p.GetAttribute("physics:approximation")
            contact = p.GetAttribute("physxCollision:contactOffset")
            rest = p.GetAttribute("physxCollision:restOffset")
            translate = p.GetAttribute("xformOp:translate")
            scale = p.GetAttribute("xformOp:scale")
            out.append({
                "path": str(p.GetPath()),
                "type": str(p.GetTypeName()),
                "approximation": approx.Get() if approx else None,
                "contact_offset": _f(contact.Get()) if contact and contact.Get() is not None else None,
                "rest_offset": _f(rest.Get()) if rest and rest.Get() is not None else None,
                "translate": [float(v) for v in translate.Get()] if translate and translate.Get() else None,
                "scale": [float(v) for v in scale.Get()] if scale and scale.Get() else None,
                "active": bool(p.IsActive()),
                "collision_enabled": _collision_enabled(p),
                "material": _material(p),
            })
    return out


def _bbox_edge(prim):
    """World-space x/y/z extents of a prim, or None if USD cannot compute them."""
    from pxr import Usd, UsdGeom

    try:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                  [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = rng.GetMin(), rng.GetMax()
        if not rng.IsEmpty() and all(math.isfinite(float(v)) for v in list(lo) + list(hi)):
            return [float(hi[i] - lo[i]) for i in range(3)]
    except Exception:  # noqa: BLE001
        pass
    return None


def observe_stage(stage, requested_asset: str = "") -> dict:
    """Read the robot pads and the pick object from a USD stage. No env, no simulator API: the CPU gate uses this."""
    from pxr import UsdPhysics

    observed: dict = {"sim": {}, "robot": {}, "pads": {}, "cube": {}, "drives": {}, "source": "stage"}
    try:
        observed["robot"]["stage_root_layer"] = stage.GetRootLayer().identifier
    except Exception:  # noqa: BLE001
        pass
    robot_prim = None
    for prim in stage.Traverse():
        if prim.GetName() in ("Robot", "go2_arx5"):
            robot_prim = prim
            break
    if robot_prim is not None:
        try:
            observed["robot"]["layer"] = robot_prim.GetPrimStack()[0].layer.identifier
        except Exception:  # noqa: BLE001
            pass
        # The converted asset nests an *instance* of the same link one level down (link7/link7) for the visuals;
        # keep the rigid body prim that carries a collider, not the visual instance.
        fingers: dict = {}
        for p in _prims_under(robot_prim):
            if p.GetName() not in ("link7", "link8") or not p.IsActive():
                continue
            has_col = any(q.HasAPI(UsdPhysics.CollisionAPI) for q in _prims_under(p))
            score = (2 if has_col else 0) + (1 if p.HasAPI(UsdPhysics.RigidBodyAPI) else 0)
            if p.GetName() not in fingers or score > fingers[p.GetName()][0]:
                fingers[p.GetName()] = (score, p)
        fingers = {k: v[1] for k, v in fingers.items()}
    else:
        fingers = {}
    for name in ("link7", "link8"):
        observed["pads"][name] = {"colliders": _colliders_under(fingers[name]) if name in fingers else []}

    cube_prim = None
    for prim in stage.Traverse():
        if prim.GetName() not in ("dex_cube", "pick_box", "Cube_2", "Object") or not prim.IsActive():
            continue
        # prefer the rigid body prim; the asset can nest another prim of the same name (the fingers do)
        if cube_prim is None or (not cube_prim.HasAPI(UsdPhysics.RigidBodyAPI)
                                 and prim.HasAPI(UsdPhysics.RigidBodyAPI)):
            cube_prim = prim
    if cube_prim is not None:
        mass = cube_prim.GetAttribute("physics:mass")
        kin = cube_prim.GetAttribute("physics:kinematicEnabled")
        edge = _bbox_edge(cube_prim)
        observed["cube"] = {
            "path": str(cube_prim.GetPath()),
            "colliders": _colliders_under(cube_prim),
            "mass": _f(mass.Get()) if mass and mass.Get() is not None else None,
            "kinematic": bool(kin.Get()) if kin and kin.Get() is not None else None,
            # The pick pose is yaw-only (PICK_YAW_RANGE is a z rotation), so the world AABB's x/y are inflated by
            # the yaw but z is exactly the edge. Never use max(extents): a 45 deg yaw would read 1.41x.
            "edge_m": edge[2] if edge else None,
            "extents_m": edge,
            "approximation": next((c.get("approximation") for c in _colliders_under(cube_prim)), None),
        }
    observed["requested_asset"] = requested_asset
    return observed


def observe(env, stage, requested_asset: str = "") -> dict:
    """Read the built env plus the built stage. Every access is guarded; a missing field becomes None."""
    observed = observe_stage(stage, requested_asset=requested_asset)
    observed["source"] = "env"
    try:
        observed["sim"] = {
            "dt": float(env.cfg.sim.dt),
            "decimation": int(env.cfg.decimation),
            "solver": {k: getattr(getattr(env.cfg.sim, "physics", None), k, None)
                       for k in ("solver_position_iteration_count", "solver_velocity_iteration_count")},
        }
    except Exception as exc:  # noqa: BLE001
        observed["sim"] = {"error": f"{type(exc).__name__}: {exc}"}
    robot = env.scene["robot"]
    try:
        observed["robot"]["usd_path"] = getattr(getattr(robot, "cfg", None), "spawn", None).usd_path
    except Exception:  # noqa: BLE001
        observed["robot"]["usd_path"] = None
    try:
        groups = {}
        for key, act in robot.actuators.items():
            groups[key] = {"stiffness": _f_many(getattr(act, "stiffness", None)),
                           "damping": _f_many(getattr(act, "damping", None)),
                           "effort": _f_many(getattr(act, "effort_limit", None))}
        observed["drives"] = groups
    except Exception as exc:  # noqa: BLE001
        observed["drives"] = {"error": f"{type(exc).__name__}: {exc}"}
    return observed
