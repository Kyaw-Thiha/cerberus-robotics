"""Read back what an Arena env actually built, and refuse to run when an override did not apply.

Why this exists: on 2026-12-04 the P1/P2 variants produced byte-identical traces and the physics dumps carried no
physics at all, so "pad boxes / friction changed nothing" could not be distinguished from "the override never
applied" (the q10 failure mode). This module reads the BUILT stage and the BUILT env and compares them to the
requested overrides; any mismatch raises :class:`ReadbackError` and the driver aborts the run.

The verifier takes plain dicts, so it is unit-tested on CPU with a fake stage where an override is silently dropped.
The stage reader is separate and only runs inside Isaac.
"""

from __future__ import annotations

TOL = 1e-3


class ReadbackError(RuntimeError):
    """A requested override was not observed in the built env."""


def _f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def verify(requested: dict, observed: dict) -> dict:
    """Compare requested overrides with the built env. Returns a summary; raises on any mismatch.

    ``requested`` keys: asset (path or name), pad_friction, cube_friction, combine, contact_offset, rest_offset,
    drive_stiffness, drive_damping, drive_effort, dt, decimation, solver (bool).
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
    pad_mats = [c.get("material") for link in ("link7", "link8") for c in pads.get(link, {}).get("colliders", [])]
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
            cols = [c for link in ("link7", "link8") for c in pads.get(link, {}).get("colliders", [])]
            got = [_f(c.get(attr)) for c in cols]
            check(key, bool(got) and all(v == want for v in got), want, got)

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

    summary = {"ok": not problems, "checks": checks, "problems": problems}
    if problems:
        raise ReadbackError("override read-back failed: " + "; ".join(problems))
    return summary


# --- stage reader (Isaac only) ---------------------------------------------------------------------------------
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


def _colliders_under(prim):
    from pxr import Usd, UsdPhysics

    out = []
    for p in Usd.PrimRange(prim):
        if p != prim and p.HasAPI(UsdPhysics.CollisionAPI):
            approx = p.GetAttribute("physics:approximation")
            contact = p.GetAttribute("physxCollision:contactOffset")
            rest = p.GetAttribute("physxCollision:restOffset")
            out.append({
                "path": str(p.GetPath()),
                "approximation": approx.Get() if approx else None,
                "contact_offset": _f(contact.Get()) if contact and contact.Get() is not None else None,
                "rest_offset": _f(rest.Get()) if rest and rest.Get() is not None else None,
                "material": _material(p),
            })
    return out


def observe(env, stage, requested_asset: str = "") -> dict:
    """Read the built stage and env. Every access is guarded; a missing field becomes None, not a crash."""
    from pxr import Usd

    observed: dict = {"sim": {}, "robot": {}, "pads": {}, "cube": {}, "drives": {}}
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
        root = stage.GetRootLayer().identifier
        observed["robot"]["stage_root_layer"] = root
    except Exception:  # noqa: BLE001
        pass

    # Locate the robot prim and the two finger bodies by name anywhere under it.
    robot_prim = None
    for prim in stage.Traverse():
        if prim.GetName() == "Robot":
            robot_prim = prim
            break
    if robot_prim is not None:
        try:
            observed["robot"]["layer"] = robot_prim.GetPrimStack()[0].layer.identifier
        except Exception:  # noqa: BLE001
            pass
        fingers = {p.GetName(): p for p in Usd.PrimRange(robot_prim) if p.GetName() in ("link7", "link8")}
    else:
        fingers = {}
    for name in ("link7", "link8"):
        observed["pads"][name] = {"colliders": _colliders_under(fingers[name]) if name in fingers else []}

    cube_prim = None
    for prim in stage.Traverse():
        if prim.GetName() in ("dex_cube", "Cube_2", "Object"):
            cube_prim = prim
            break
    if cube_prim is not None:
        mass = cube_prim.GetAttribute("physics:mass")
        observed["cube"] = {"path": str(cube_prim.GetPath()), "colliders": _colliders_under(cube_prim),
                            "mass": _f(mass.Get()) if mass and mass.Get() is not None else None}

    try:
        groups = {}
        for key, act in robot.actuators.items():
            groups[key] = {"stiffness": _f_many(getattr(act, "stiffness", None)),
                           "damping": _f_many(getattr(act, "damping", None)),
                           "effort": _f_many(getattr(act, "effort_limit", None))}
        observed["drives"] = groups
    except Exception as exc:  # noqa: BLE001
        observed["drives"] = {"error": f"{type(exc).__name__}: {exc}"}
    observed["requested_asset"] = requested_asset
    return observed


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
