"""Q4 read-back gate: read what the built env/stage ACTUALLY has, and fail any override that did not reach it.

Why this exists: on the earlier box the pad-box and friction variants produced byte-identical traces because the
override never reached the simulation and nothing noticed. A knob "applied" only in a cfg object is worth nothing,
so every requested knob is checked against the built stage, the built env, or a PhysX view, and a requested knob
that is not observed applied is a FAILURE -- never a silent pass.

This module extends ``docs/arena_spike/q3/q3_readback.py`` (it imports its stage reader and its legacy checks; it
does not copy them) with the Q4 knobs: solver at articulation AND scene level, CCD, pad-box thickness, arm/rigid
gain scales, cube mass, engine-level material read-back, and asset provenance.

Everything here is importable on the laptop without Isaac: ``isaaclab``/``pxr``/``omni`` imports happen inside
function bodies or behind ``try``, so the stage half runs with usd-core alone (the CPU gate) and the env half is
unit-tested with fakes.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_Q3 = _REPO / "docs" / "arena_spike" / "q3"
for _path in (str(_REPO), str(_Q3)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# --- measured baselines ------------------------------------------------------------------------------------------
# PhysxCfg defaults, MEASURED at isaaclab_physx/isaaclab_physx/physics/physx_manager_cfg.py:102-134
# (min=1 / max=255 position, min=0 / max=255 velocity). The articulation root in the Go2 asset config carries
# 4 / 0 (isaaclab_assets/isaaclab_assets/robots/unitree.py:167-172), and PhysX clamps the actor count to the scene
# [min, max] range (same file, "The solver takes the number of iterations specified by the actor with the highest
# iteration and clamps it to the range [min_position_iteration_count, max_position_iteration_count]").
SCENE_SOLVER_BASELINE = {
    "min_position_iteration_count": 1,
    "max_position_iteration_count": 255,
    "min_velocity_iteration_count": 0,
    "max_velocity_iteration_count": 255,
}
ARTICULATION_SOLVER_BASELINE = {
    "solver_position_iteration_count": 4,
    "solver_velocity_iteration_count": 0,
}
# E4 physics dump, MEASURED at ~/cerberus-results/q3_e/E4/physics_dump.json (dt 0.01, decimation 5, control 0.05).
BASE_DT_S = 0.01
BASE_DECIMATION = 5

TOL_OFFSET_M = 1e-6
TOL_GAIN_ABS = 1e-6
TOL_PAD_BOX_M = 2.5e-4  # 0.25 mm: a 5 mm asset must fail a 10 mm request, float noise must not
TOL_INNER_FACE_M = 1.5e-3  # same 1.5 mm the Q3 gate allows
TOL_CUBE_EDGE_M = 3e-3

# Keys this module verifies itself; everything else in the legacy set goes through q3_readback.verify.
_LEGACY_KEYS = (
    "asset",
    "pad_friction",
    "cube_friction",
    "combine",
    "contact_offset",
    "rest_offset",
    "drive_stiffness",
    "drive_damping",
    "drive_effort",
    "dt",
    "decimation",
    "cube_mode",
    "cube_edge_m",
)
_Q4_KEYS = (
    "solver",
    "ccd",
    "pad_box_thickness_mm",
    "arm_drive_scale",
    "rigid_gain_scale",
    "cube_mass",
    "procedure",
)


def _f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _nums(value):
    """The observed drive fields arrive as floats or as lists/tensors (per actuator)."""
    if value is None:
        return None
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return [float(v) for v in value.flatten()]
    except Exception:  # noqa: BLE001
        pass
    if isinstance(value, (list, tuple)):
        return [_f(v) for v in value]
    return [_f(value)]


def base_timing() -> dict:
    """The E4 base timing, from its physics dump when it is on this laptop, else the measured constants."""
    path = Path.home() / "cerberus-results" / "q3_e" / "E4" / "physics_dump.json"
    dt, decimation = BASE_DT_S, BASE_DECIMATION
    try:
        import json

        dump = json.loads(path.read_text())
        dt = float(dump.get("dt", dt))
        decimation = int(dump.get("decimation", decimation))
    except Exception:  # noqa: BLE001 - the dump is evidence, not a dependency
        pass
    return {"dt": dt, "decimation": decimation, "control_dt": dt * decimation,
            "source": str(path) if path.is_file() else "measured constants (E4 dump absent)"}


def _check(checks: list, failures: list, name, ok, requested, observed, detail=None) -> None:
    row = {"name": name, "ok": bool(ok), "requested": requested, "observed": observed}
    if detail is not None:
        row["detail"] = detail
    checks.append(row)
    if not ok:
        failures.append(f"{name}: requested {requested!r}, observed {observed!r}"
                        + (f" ({detail})" if detail else ""))


def verify(spec: dict, observed: dict) -> dict:
    """Compare the requested Q4 spec with the built env/stage.

    Returns ``{"ok": bool, "checks": [...], "failures": [...]}``. A requested knob that is absent, unchanged from
    the baseline, or outside its tolerance is a failure. Informational rows (e.g. "engine material getter
    unavailable") are ``ok=True`` with a ``detail`` saying what was verified instead.
    """
    checks: list[dict] = []
    failures: list[str] = []
    spec = dict(spec or {})

    # --- legacy knobs: reuse the Q3 verifier for what it checks correctly ---------------------------------------
    # One key per call: q3_readback.verify RAISES on the first mismatch, so a single combined call would lose the
    # per-knob verdicts the ladder report needs.
    requested_any = False
    try:
        import q3_readback
    except ImportError as exc:  # pragma: no cover - q3_readback is in the repo
        q3_readback = None
        failures.append(f"legacy verify unavailable: {exc}")
    for key in _LEGACY_KEYS:
        if key not in spec:
            continue
        requested_any = True
        if q3_readback is None:
            continue
        try:
            legacy_out = q3_readback.verify({key: spec[key]}, observed)
            for row in legacy_out.get("checks", []):
                name = row.pop("check", row.get("name", key))
                checks.append({"name": name, "ok": bool(row.get("ok")), "requested": row.get("requested"),
                               "observed": row.get("observed"), "source": "q3_readback.verify"})
            failures.extend(legacy_out.get("problems", []))
        except Exception as exc:  # noqa: BLE001 - ReadbackError, or a malformed observed document
            check = {"name": key, "ok": False, "requested": spec[key], "observed": "verify() raised",
                     "detail": f"{type(exc).__name__}: {exc}"}
            checks.append(check)
            failures.append(f"{key}: {type(exc).__name__}: {exc}")

    pads = observed.get("pads", {}) or {}
    cube = observed.get("cube", {}) or {}
    sim = observed.get("sim", {}) or {}
    drives = observed.get("drives", {}) or {}

    # --- collider census: a request cannot be verified against zero colliders ---------------------------------
    pad_cols = [c for link in ("link7", "link8") for c in (pads.get(link, {}) or {}).get("colliders", [])]
    if any(k in spec for k in ("pad_friction", "contact_offset", "rest_offset", "combine")):
        _check(checks, failures, "pad_collider_count", len(pad_cols) > 0,
               ">= 1 pad collider", len(pad_cols),
               "the finger colliders must be visible to the gate (instance proxies included)")
    cube_cols = cube.get("colliders", []) or []

    requested_any = requested_any or any(key in spec for key in _Q4_KEYS)

    # --- solver: articulation level AND scene level, plus the effective clamp ---------------------------------
    if spec.get("solver"):
        art = sim.get("articulation_solver") or {}
        scene = sim.get("scene_solver") or {}
        root_selection = sim.get("articulation_selection")
        _check(checks, failures, "solver_articulation_root",
               root_selection in ("robot", "only_articulation"),
               "exactly one articulation root belonging to the robot",
               {"selection": root_selection, "robot": sim.get("robot_articulation_prims"),
                "all": sim.get("articulation_prims"), "robot_prim": sim.get("robot_prim")},
               "the kitchen background has its own articulation (door joint); the first root in traversal order "
               "is not necessarily the robot's")
        art_pos = art.get("solver_position_iteration_count")
        art_vel = art.get("solver_velocity_iteration_count")
        scene_min_pos = scene.get("min_position_iteration_count")
        scene_max_pos = scene.get("max_position_iteration_count")
        scene_min_vel = scene.get("min_velocity_iteration_count")
        scene_max_vel = scene.get("max_velocity_iteration_count")
        effective = _effective_solver(art_pos, scene_min_pos, scene_max_pos,
                                      art_vel, scene_min_vel, scene_max_vel)
        art_ok = art_pos == 64 and art_vel == 16
        scene_ok = (scene_min_pos, scene_max_pos) == (64, 64) and (scene_min_vel, scene_max_vel) == (16, 16)
        eff_ok = effective == (64, 16)
        _check(checks, failures, "solver_articulation", art_ok, {"position": 64, "velocity": 16},
               {"position": art_pos, "velocity": art_vel},
               "physxArticulation:solver*IterationCount on the articulation root")
        _check(checks, failures, "solver_scene", scene_ok,
               {"min_pos": 64, "max_pos": 64, "min_vel": 16, "max_vel": 16},
               {"min_pos": scene_min_pos, "max_pos": scene_max_pos,
                "min_vel": scene_min_vel, "max_vel": scene_max_vel},
               "physxScene:min/max*IterationCount")
        _check(checks, failures, "solver_effective", eff_ok, {"position": 64, "velocity": 16},
               {"position": effective[0], "velocity": effective[1]},
               "PhysX clamps the actor count to the scene [min, max]; this is the value the solver uses")

    # --- CCD ----------------------------------------------------------------------------------------------------
    if spec.get("ccd"):
        got = sim.get("enable_ccd")
        gpu = bool(sim.get("gpu_dynamics"))
        reason = None
        if got is not True and gpu:
            reason = ("ccd_unsupported_on_gpu: Lab disables CCD whenever GPU dynamics is on "
                      "(isaaclab_physx/physics/physx_manager.py:838-843)")
        _check(checks, failures, "ccd", got is True, True, got, reason)
        if gpu:
            checks.append({"name": "ccd_gpu", "ok": True, "requested": "n/a", "observed": "gpu dynamics on",
                           "detail": "CCD cannot be enabled with GPU dynamics in Lab 3.0; G7 must run without it"})

    # --- offsets must stay finger-scoped: a robot-wide fallback lifts the standing feet ------------------------
    if spec.get("contact_offset") is not None or spec.get("rest_offset") is not None:
        scope = observed.get("collision_offsets_scope")
        others = observed.get("robot_other_colliders")
        want_c = _f(spec.get("contact_offset"))
        want_r = _f(spec.get("rest_offset"))
        offenders = [c for c in (others or [])
                     if (want_c is not None and _f(c.get("contact_offset")) is not None
                         and abs(_f(c.get("contact_offset")) - want_c) <= TOL_OFFSET_M)
                     or (want_r is not None and _f(c.get("rest_offset")) is not None
                         and abs(_f(c.get("rest_offset")) - want_r) <= TOL_OFFSET_M)]
        if scope == "all_robot_colliders":
            _check(checks, failures, "collision_offsets_scope", False, "finger_colliders",
                   scope, "the runner recorded a whole-robot fallback; the standing base height changed")
        elif others is None:
            _check(checks, failures, "collision_offsets_scope", False,
                   "non-finger colliders observed at their baseline",
                   "not observed",
                   "without the non-finger census a robot-wide fallback cannot be excluded")
        else:
            _check(checks, failures, "collision_offsets_scope", not offenders,
                   "no non-finger collider carries the requested offset",
                   {"checked": len(others), "offenders": [c.get("path") for c in offenders]},
                   "contact/rest offsets are a finger-only request; a whole-robot application lifts the feet")

    # --- pad-box asset gate: exact thickness, inner face, no active hull --------------------------------------
    wants_pad_box = spec.get("asset") == "padboxes" or "pad_box_thickness_mm" in spec
    if wants_pad_box:
        thickness_m = float(spec.get("pad_box_thickness_mm", 5.0)) / 1000.0
        for link in ("link7", "link8"):
            cols = (pads.get(link, {}) or {}).get("colliders", [])
            boxes = [c for c in cols if str(c.get("type")) == "Cube" and c.get("scale")]
            scales = [_f(g["scale"][1]) for g in boxes]
            thick_ok = len(scales) == 1 and scales[0] is not None and abs(scales[0] - thickness_m) <= TOL_PAD_BOX_M
            _check(checks, failures, f"pad_box_{link}_thickness",
                   thick_ok, thickness_m, scales,
                   "exactly one active Cube collider per finger, the requested thickness")
            inner_from_face, wanted_face = _pad_face_errors(link, boxes)
            aligned = bool(inner_from_face) and all(abs(got - wanted_face) <= TOL_INNER_FACE_M
                                                    for got in inner_from_face)
            _check(checks, failures, f"pad_box_{link}_inner_face", aligned, wanted_face,
                   inner_from_face, "the box's inner face must stay on the measured pad-face plane")
            active_other = [(c.get("type"), c.get("path")) for c in cols if str(c.get("type")) != "Cube"]
            _check(checks, failures, f"pad_box_{link}_no_active_hull", not active_other, "no active non-Cube collider",
                   active_other, "the finger hull colliders must be deactivated in the pad-box asset")
            hull_states = (pads.get(link, {}) or {}).get("hull_paths") or []
            if hull_states:
                # Absent is as good as inactive: neither can collide. Only an ACTIVE hull fails.
                _check(checks, failures, f"pad_box_{link}_hull_inactive_by_path",
                       all(state.get("active") is not True for state in hull_states),
                       "no known hull prim active",
                       [(state.get("path"), state.get("present"), state.get("active")) for state in hull_states],
                       "checked by absolute path: inactive prims are not traversed, so the census alone cannot see them")

    # --- asset provenance: the file the built env loaded is the requested one ---------------------------------
    asset = observed.get("asset", {}) or {}
    got_path = str(asset.get("usd_path") or "")
    got_layer = str(asset.get("layer") or "")
    if not got_path and not got_layer:  # a reader that only filled the robot block still counts
        got_path = str(observed.get("robot", {}).get("usd_path") or "")
        got_layer = str(observed.get("robot", {}).get("layer") or "")
    if spec.get("_expected_asset_basename"):
        want = str(spec["_expected_asset_basename"])
        _check(checks, failures, "asset_loaded", want in got_path or want in got_layer, want,
               {"usd_path": got_path, "layer": got_layer})
    if asset.get("md5"):
        checks.append({"name": "asset_md5", "ok": True, "requested": "n/a", "observed": asset.get("md5"),
                       "detail": "md5 of the local file the requested asset resolves to"})
    if asset.get("missing"):
        _check(checks, failures, "asset_exists", False, "a built asset file", asset.get("missing"))

    # --- arm / gripper gains: every arx5_joint* group scaled, the gripper NOT scaled --------------------------
    if spec.get("rigid_gain_scale") is not None and spec.get("procedure") != "rung1_rigid":
        _check(checks, failures, "rigid_gain_scale_scope", False,
               "rigid_gain_scale only with procedure=rung1_rigid",
               {"procedure": spec.get("procedure"), "rigid_gain_scale": spec.get("rigid_gain_scale")},
               "the rigid-arm multiplier must not leak into the pick pipeline")
    scale = _requested_arm_scale(spec)
    if scale is not None:
        import q3_readback

        baseline = q3_readback._arm_baseline()
        got = {k: v for k, v in drives.items() if k.startswith("arx5_joint")}
        detail = {}
        ok = bool(got) and set(got) == set(baseline)
        for name, base in baseline.items():
            seen = got.get(name) or {}
            stiff = _nums(seen.get("stiffness"))
            damp = _nums(seen.get("damping"))
            want_s = base["stiffness"] * scale
            want_d = base["damping"] * scale
            detail[name] = {"stiffness": stiff, "damping": damp,
                            "want_stiffness": want_s, "want_damping": want_d}
            ok = ok and bool(stiff) and bool(damp) and all(
                abs(v - want_s) <= TOL_GAIN_ABS for v in stiff) and all(
                abs(v - want_d) <= TOL_GAIN_ABS for v in damp)
        _check(checks, failures, "arm_drive_scale", ok, scale, detail,
               "stiffness AND damping, every arx5_joint* group")
        grip = _nums((drives.get("arx5_gripper") or {}).get("stiffness"))
        grip_want = float(spec.get("drive_stiffness")) if spec.get("drive_stiffness") is not None else None
        if grip_want is None:
            grip_ok = bool(grip) and all(abs(v - _gripper_baseline()["stiffness"]) <= TOL_GAIN_ABS for v in grip)
        else:
            grip_ok = bool(grip) and all(abs(v - grip_want) <= TOL_GAIN_ABS for v in grip)
        _check(checks, failures, "gripper_not_scaled_with_arm", grip_ok,
               grip_want if grip_want is not None else _gripper_baseline()["stiffness"], grip,
               "the arm scale must not touch arx5_gripper")

    # --- cube mass ---------------------------------------------------------------------------------------------
    if spec.get("cube_mass") is not None:
        want = float(spec["cube_mass"])
        got = _f(cube.get("mass"))
        _check(checks, failures, "cube_mass", got is not None and abs(got - want) <= 1e-6, want, got,
               "physics:mass on the pick object")

    # --- engine-level material read-back (optional; present only when the tensors view exposes it) -----------
    engine = observed.get("engine", {}) or {}
    for key, want_key in (("pad_friction", "pad_friction"), ("cube_friction", "cube_friction")):
        if spec.get(want_key) is None:
            continue
        values = (engine.get(key) or {}).get("values") if isinstance(engine.get(key), dict) else None
        want = float(spec[want_key])
        if values:
            pairs = _material_friction_pairs(values)
            if pairs is None:
                _check(checks, failures, f"engine_{key}", False,
                       {"static": want, "dynamic": want},
                       {"values": values, "error": "expected [static, dynamic, restitution] rows"},
                       "the tensors view returned a shape the gate cannot interpret as friction")
            else:
                _check(checks, failures, f"engine_{key}",
                       all(abs(s - want) <= 1e-6 and abs(d - want) <= 1e-6 for s, d in pairs),
                       {"static": want, "dynamic": want}, pairs,
                       "friction columns only (0 static, 1 dynamic); restitution is not friction")
        else:
            checks.append({"name": f"engine_{key}", "ok": True, "requested": want,
                           "observed": (engine.get(key) or {}).get("error", "unavailable")
                           if isinstance(engine.get(key), dict) else "unavailable",
                           "detail": "PhysX view getter unavailable in this Lab build; the USD attribute on the "
                                     "collider prims was verified instead"})
    if spec.get("combine") and engine:
        checks.append({"name": "engine_combine", "ok": True, "requested": spec.get("combine"),
                       "observed": "not exposed by the PhysX tensors view",
                       "detail": "combine mode read from physxMaterial:frictionCombineMode; with both materials at "
                                 "the same friction the average, min and max rules give the same coefficient"})

    if not requested_any:
        failures.append("nothing was requested: the gate has nothing to verify")
    return {"ok": not failures, "checks": checks, "failures": failures}


def _material_friction_pairs(values):
    """``get_material_properties`` rows are [static_friction, dynamic_friction, restitution].

    Returns [(static, dynamic), ...] per body, or None when the data cannot be split into triples.
    """
    try:
        nums = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if not nums or len(nums) % 3:
        return None
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums), 3)]


def _gripper_baseline() -> dict:
    from common.cerberus_description.go2_arx5_spec import GRIPPER_ACTUATOR_GAINS

    return {"stiffness": GRIPPER_ACTUATOR_GAINS.stiffness, "damping": GRIPPER_ACTUATOR_GAINS.damping,
            "effort": GRIPPER_ACTUATOR_GAINS.effort_limit}


def _requested_arm_scale(spec: dict):
    """The arm gain multiplier this spec asks for, or None.

    ``arm_drive_scale`` wins when both keys are present: the two are alternative spellings of one multiplier, and
    multiplying them would ask for x100 on the K2 rung. Rigid mode only counts under procedure=rung1_rigid.
    """
    if spec.get("arm_drive_scale") is not None:
        return float(spec["arm_drive_scale"])
    if spec.get("procedure") == "rung1_rigid" and spec.get("rigid_gain_scale") is not None:
        return float(spec["rigid_gain_scale"])
    return None


def _effective_solver(art_pos, min_pos, max_pos, art_vel, min_vel, max_vel):
    def clamp(value, low, high):
        if value is None or low is None or high is None:
            return None
        return max(low, min(high, value))

    return clamp(art_pos, min_pos, max_pos), clamp(art_vel, min_vel, max_vel)


def _pad_face_errors(link: str, boxes: list) -> tuple[list, float]:
    import q3_readback

    face = q3_readback.PAD_FACE_INNER_Y[link]
    out = []
    for box in boxes:
        scale = [float(v) for v in box["scale"]]
        translate = [float(v) for v in (box.get("translate") or box.get("parent_translate") or [0, 0, 0])]
        out.append(translate[1] - math.copysign(scale[1] / 2.0, face))
    return out, face


# --- observation ------------------------------------------------------------------------------------------------
def _physx_cfg(sim_cfg):
    """The object carrying the PhysX scene fields, wherever the Lab line puts it."""
    physics = getattr(sim_cfg, "physics", None)
    if physics is not None and hasattr(physics, "enable_ccd"):
        return physics
    nested = getattr(physics, "physx", None)
    if nested is not None and hasattr(nested, "enable_ccd"):
        return nested
    return physics


def _has_schema_or_namespace(prim, schema: str, namespace: str) -> bool:
    """True when the prim carries the PhysX schema or an attribute in its namespace.

    ``GetAppliedSchemas`` only reports *registered* schemas, and plain usd-core (the laptop gate, a stage opened
    without the PhysX plugin) registers none -- so the namespace check keeps the reader usable there and on any
    stage assembled without the schema applied.
    """
    try:
        if schema in prim.GetAppliedSchemas():
            return True
        return any(attr.GetName().startswith(namespace) for attr in prim.GetAttributes())
    except Exception:  # noqa: BLE001
        return False


def _find_scene_prim(stage):
    try:
        for prim in stage.Traverse():
            if _has_schema_or_namespace(prim, "PhysxSceneAPI", "physxScene:"):
                return prim
    except Exception:  # noqa: BLE001
        pass
    return None


def _robot_prim(stage):
    """The robot's spawn prim on the built stage, by the name Lab gives it. None off-stage or on a raw asset."""
    try:
        for prim in stage.Traverse():
            if prim.GetName() in ("Robot", "go2_arx5"):
                return prim
    except Exception:  # noqa: BLE001
        pass
    return None


def _select_articulation_roots(arts, robot_path: str | None) -> dict:
    """Split the articulation roots into the ROBOT's and everything else (the kitchen door is an articulation too).

    A root belongs to the robot when it IS the robot prim or a descendant of it. With no robot prim on the stage,
    an exact ``/Robot`` path segment is the fallback filter.
    """
    if robot_path:
        robot = [p for p in arts
                 if str(p.GetPath()) == robot_path or str(p.GetPath()).startswith(robot_path.rstrip("/") + "/")]
    else:
        robot = [p for p in arts if "/Robot" in str(p.GetPath())]
    return {"robot": robot, "others": [p for p in arts if p not in robot],
            "all": [str(p.GetPath()) for p in arts]}


def _find_articulation_prims(stage):
    out = []
    try:
        from pxr import Usd

        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            if _has_schema_or_namespace(prim, "PhysxArticulationAPI", "physxArticulation:"):
                out.append(prim)
    except Exception:  # noqa: BLE001
        pass
    return out


def _attr(prim, name):
    if prim is None:
        return None
    try:
        attr = prim.GetAttribute(name)
        if attr and attr.Get() is not None:
            return attr.Get()
    except Exception:  # noqa: BLE001
        pass
    return None


def _asset_evidence(stage, env, requested_asset: str = "") -> dict:
    """Provenance: the path the env spawned, the prim's layer, the root layer, and the local md5."""
    out: dict = {"requested": requested_asset}
    try:
        robot = env.scene["robot"]
        spawn = getattr(getattr(robot, "cfg", None), "spawn", None)
        out["usd_path"] = getattr(spawn, "usd_path", None)
    except Exception:  # noqa: BLE001
        out["usd_path"] = None
    try:
        for prim in stage.Traverse():
            if prim.GetName() in ("Robot", "go2_arx5"):
                stack = prim.GetPrimStack()
                if stack:
                    out["layer"] = stack[0].layer.identifier
                break
        out["stage_root_layer"] = stage.GetRootLayer().identifier
    except Exception:  # noqa: BLE001
        pass
    candidates = [out.get("usd_path"), out.get("layer"), requested_asset]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(str(candidate))
        if path.is_file():
            import hashlib

            out["md5"] = hashlib.md5(path.read_bytes()).hexdigest()
            out["local_path"] = str(path)
            break
    if requested_asset and not Path(str(requested_asset)).is_file() and str(requested_asset).endswith(".usd"):
        out["missing"] = str(requested_asset)
    return out


def _stage_collider_flags(stage) -> dict:
    """path -> {"instance_proxy": bool}; instance proxies are the colliders a spawner override cannot author on."""
    out = {}
    try:
        from pxr import Usd

        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            out[str(prim.GetPath())] = {"instance_proxy": bool(prim.IsInstanceProxy()),
                                        "is_instance": bool(prim.IsInstance())}
    except Exception:  # noqa: BLE001
        pass
    return out


def _parent_translate(stage, path) -> dict:
    """For a box authored as parent-translate + child-scale, the collider prim's own translate is empty.

    The pose then lives on the parent xform; the gate needs it to check the inner face.
    """
    if not path:
        return {}
    try:
        prim = stage.GetPrimAtPath(str(path))
        if not prim or not prim.IsValid():
            return {}
        own = prim.GetAttribute("xformOp:translate")
        if own and own.Get() is not None:
            return {}
        parent = prim.GetParent()
        if not parent or not parent.IsValid():
            return {}
        attr = parent.GetAttribute("xformOp:translate")
        value = attr.Get() if attr else None
        return {"parent_translate": [float(v) for v in value], "parent_path": str(parent.GetPath())} \
            if value is not None else {}
    except Exception:  # noqa: BLE001
        return {}


def _hull_path_states(stage, robot_prim, link: str) -> list[dict]:
    """The known hull collider prims for a finger, checked by absolute path (inactive prims are not traversed)."""
    if robot_prim is None:
        return []
    base = robot_prim.GetPath()
    candidates = [f"{base}/Geometry/base/base_link/link1/link2/link3/link4/link5/link6/{link}/{link}_1",
                  f"{base}/Geometry/base/base_link/link1/link2/link3/link4/link5/link6/{link}/colliders/{link}_collision"]
    out = []
    for path in candidates:
        state = {"path": path, "present": False, "active": None}
        try:
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                state["present"] = True
                state["active"] = bool(prim.IsActive())
        except Exception:  # noqa: BLE001
            pass
        out.append(state)
    return out


def _enrich_sim_from_stage(sim: dict, stage) -> None:
    scene_prim = _find_scene_prim(stage)
    sim["scene_solver"] = {
        key: _attr(scene_prim, f"physxScene:{_camel(key)}") for key in SCENE_SOLVER_BASELINE
    }
    sim["enable_ccd"] = _attr(scene_prim, "physxScene:enableCCD")
    gpu = _attr(scene_prim, "physxScene:enableGPUDynamics")
    sim["gpu_dynamics"] = bool(gpu) if gpu is not None else None
    sim["scene_prim"] = str(scene_prim.GetPath()) if scene_prim is not None else None
    arts = _find_articulation_prims(stage)
    robot_prim = _robot_prim(stage)
    robot_path = str(robot_prim.GetPath()) if robot_prim is not None else None
    selection = _select_articulation_roots(arts, robot_path)
    sim["articulation_prim_count"] = len(arts)
    sim["articulation_prims"] = selection["all"]
    sim["robot_prim"] = robot_path
    sim["robot_articulation_prims"] = [str(p.GetPath()) for p in selection["robot"]]
    sim["other_articulation_prims"] = [str(p.GetPath()) for p in selection["others"]]
    if len(selection["robot"]) == 1:
        art, sim["articulation_selection"] = selection["robot"][0], "robot"
    elif not selection["robot"] and robot_path is None and len(arts) == 1:
        # no robot prim on the stage (a synthetic or stripped stage): the single root can only be the robot's
        art, sim["articulation_selection"] = arts[0], "only_articulation"
    elif not selection["robot"]:
        art, sim["articulation_selection"] = None, "no_robot_root"
    else:
        art, sim["articulation_selection"] = None, "multiple_robot_roots"
    sim["articulation_solver"] = {
        key: _attr(art, f"physxArticulation:{_camel(key)}") for key in ARTICULATION_SOLVER_BASELINE
    } if art is not None else {}
    sim["articulation_prim"] = str(art.GetPath()) if art is not None else None


def _camel(snake: str) -> str:
    head, *tail = snake.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in tail)


def observe_stage_physics(stage, requested_asset: str = "") -> dict:
    """Stage-only observation (usd-core, no env): the CPU gate used by the tests and the preflight."""
    import q3_readback

    observed = q3_readback.observe_stage(stage, requested_asset=requested_asset)
    observed["source"] = "stage"
    observed["asset"] = _asset_evidence(stage, None, requested_asset)
    sim = observed.setdefault("sim", {})
    _enrich_sim_from_stage(sim, stage)
    _enrich_stage_census(observed, stage)
    return observed


def _enrich_stage_census(observed: dict, stage) -> None:
    robot_prim = None
    try:
        for prim in stage.Traverse():
            if prim.GetName() in ("Robot", "go2_arx5"):
                robot_prim = prim
                break
    except Exception:  # noqa: BLE001
        pass
    flags = _stage_collider_flags(stage)
    for link in ("link7", "link8"):
        pad = observed.setdefault("pads", {}).setdefault(link, {})
        for collider in pad.get("colliders", []) or []:
            collider.update(flags.get(collider.get("path"), {}))
            collider.update(_parent_translate(stage, collider.get("path")))
        pad["hull_paths"] = _hull_path_states(stage, robot_prim, link)
    for collider in (observed.get("cube", {}) or {}).get("colliders", []) or []:
        collider.update(flags.get(collider.get("path"), {}))
    observed["robot_other_colliders"] = _other_robot_colliders(stage, robot_prim)


def _other_robot_colliders(stage, robot_prim) -> list[dict] | None:
    """Every robot collider outside the two fingers, with its contact/rest offsets (the fallback detector)."""
    if robot_prim is None:
        return None
    try:
        import q3_readback
        from pxr import UsdPhysics

        out = []
        for prim in q3_readback._prims_under(robot_prim):
            if prim == robot_prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            path = str(prim.GetPath())
            if "/link7" in path or "/link8" in path:
                continue
            contact = prim.GetAttribute("physxCollision:contactOffset")
            rest = prim.GetAttribute("physxCollision:restOffset")
            out.append({"path": path, "type": str(prim.GetTypeName()),
                        "contact_offset": _f(contact.Get()) if contact and contact.Get() is not None else None,
                        "rest_offset": _f(rest.Get()) if rest and rest.Get() is not None else None})
        return out
    except Exception:  # noqa: BLE001
        return None


def _enrich_engine(observed: dict, env) -> None:
    """Optional engine-level read-back: the PhysX tensors view's material getter, when this build exposes it."""
    engine: dict = {}
    keys = {"pad_friction": "robot", "cube_friction": None}
    try:
        for name in env.scene.keys():  # noqa: SIM118 - InteractiveScene has keys()
            if name in ("dex_cube", "pick_box"):
                keys["cube_friction"] = name
                break
    except Exception:  # noqa: BLE001
        pass
    for key, scene_key in keys.items():
        if scene_key is None:
            continue
        entry: dict = {}
        try:
            view = env.scene[scene_key].root_physx_view
            getter = getattr(view, "get_material_properties", None)
            if getter is None:
                entry["error"] = "no get_material_properties on the PhysX view"
            else:
                props = getter()
                values = _flatten_numbers(props)
                entry["values"] = values
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"{type(exc).__name__}: {exc}"
        engine[key] = entry
    observed["engine"] = engine


def _flatten_numbers(value):
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return [float(v) for v in value.flatten().tolist()]
    except Exception:  # noqa: BLE001
        pass
    try:
        out = []
        for item in value if isinstance(value, (list, tuple)) else [value]:
            if isinstance(item, (list, tuple)):
                out.extend(float(v) for v in item)
            else:
                out.append(float(item))
        return out
    except Exception:  # noqa: BLE001
        return None


def observe_physics(env, stage, spec: dict | None = None, requested_asset: str = "") -> dict:
    """Observe the BUILT env and stage. Never reads the requested cfg for the values it reports."""
    import q3_readback

    spec = dict(spec or {})
    if env is None:
        observed = observe_stage_physics(stage, requested_asset=requested_asset)
    else:
        observed = q3_readback.observe(env, stage, requested_asset=requested_asset)
        observed["source"] = "env"
        observed["asset"] = _asset_evidence(stage, env, requested_asset)
        sim = observed.setdefault("sim", {})
        sim["source"] = "env+stage"
        try:
            sim["dt"] = float(env.cfg.sim.dt)
            sim["decimation"] = int(env.cfg.decimation)
            sim["control_dt"] = sim["dt"] * sim["decimation"]
            sim["device"] = str(getattr(env, "device", ""))
        except Exception as exc:  # noqa: BLE001
            sim["error"] = f"{type(exc).__name__}: {exc}"
        _enrich_sim_from_stage(sim, stage)
        try:
            cfg_physx = _physx_cfg(env.cfg.sim)
            sim["cfg_scene_solver"] = {key: getattr(cfg_physx, key, None) for key in SCENE_SOLVER_BASELINE}
            sim["cfg_enable_ccd"] = getattr(cfg_physx, "enable_ccd", None)
        except Exception:  # noqa: BLE001
            pass
        _enrich_stage_census(observed, stage)
        _enrich_engine(observed, env)
    if spec:
        observed["requested"] = spec
    return observed
