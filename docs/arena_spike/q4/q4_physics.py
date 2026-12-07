"""Q4 physics knobs: apply each variant knob where the engine reads it, then prove it reached the build.

The five API functions are fixed by CONTRACT.md section 3.2::

    apply_physics_overrides(cfg, spec)            # BEFORE gym.make
    install_runtime_physics(env, spec)            # AFTER gym.make/reset
    observe_physics(env, stage, spec)             # read-back FROM the built env / stage / PhysX views
    verify_physics(spec, observed)                # a requested but unobserved knob is a FAILURE
    asset_for(spec)                               # USD path for this spec (patched / padboxes 5 mm / 10 mm)

Why the shape of each knob was chosen (Lab 3.0 source, all cited in status/phys.md "Attribute chains"):

* ``physics_material`` and ``collision_props`` are authored by the USD spawner with a prim traversal that SKIPS
  instance prims (isaaclab/sim/utils/prims.py:622-625). The robot's finger colliders live inside an instanceable
  reference, so the Q3 overrides were never authored on them. The spawner's own fix is
  ``UsdFileCfg.make_uninstanceable``, which runs before any override (isaaclab/sim/spawners/from_files/from_files.py
  :711-712, from_files_cfg.py:270-280). This module turns it on whenever a recursive override is requested.
* Solver iterations exist at two layers: scene ``PhysxCfg.min/max_*_iteration_count`` (physx_manager_cfg.py:102-134)
  and per-articulation ``physxArticulation:solver*IterationCount``. Lab's Go2 config authors 4/0 on the root
  (isaaclab_assets/robots/unitree.py:167-172), and PhysX clamps the actor count to the scene range, so BOTH must be
  set to 64/16 for the effective value to be 64/16.
* CCD cannot coexist with GPU dynamics in Lab 3.0: ``enable_ccd = cfg.enable_ccd and not is_gpu`` with a warning
  (isaaclab_physx/physics/physx_manager.py:838-843). The box runs on cuda, so ``ccd`` will read back False there and
  ``verify_physics`` reports that as a failure with reason ``ccd_unsupported_on_gpu`` -- never a silent pass.
* A procedural pick box (E5B) can host a contact sensor: ``activate_contact_sensors`` is a spawner-level flag
  (spawner_cfg.py:165-170) applied by the clone wrapper to every rigid body under the spawn prim
  (prims.py:739-742, schemas.py:1353-1400), and ``CuboidCfg`` inherits it. ``enable_box_contact_sensor`` applies it
  from here, without editing Arena.

Importable on the laptop without Isaac: all ``isaaclab`` imports are inside function bodies.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_Q4 = Path(__file__).resolve().parent
_Q3 = _REPO / "docs" / "arena_spike" / "q3"
for _path in (str(_REPO), str(_Q4), str(_Q3)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

ASSETS_DIR = _REPO / "data" / "assets" / "go2_arx5"
ASSET_NAMES = {
    ("shipped", 0): "go2_arx5.usd",
    ("patched", 0): "go2_arx5_patched.usd",
    ("padboxes", 5): "go2_arx5_padboxes.usd",
    ("padboxes", 10): "go2_arx5_padboxes10.usd",
}
# Measured md5s of the local builds (ASSETS.md keeps the table). Recorded so a result can say which bytes ran.
ASSET_MD5 = {
    "go2_arx5.usd": "5ae69bb81abc9d4203b8c13bcc8a2f79",
    "go2_arx5_patched.usd": "44b8980a9fe63dfdbc1b4d41f3cf6e87",
    "go2_arx5_padboxes.usd": "54ff359dc7b03235abf98e22434606e8",
    # Q4 build (split translate/scale authoring); the builder is not byte-reproducible, so this identifies this build.
    "go2_arx5_padboxes10.usd": "4c91c7da7077eea9b9bbd9bc5250b325",
}
# Lab 3.0 disables CCD whenever GPU dynamics is on (isaaclab_physx/physics/physx_manager.py:838-843).
CCD_SUPPORTED_ON_GPU = False

# Legacy keys q3_arena_run.apply_overrides already implements correctly (it does not handle solver/material/offsets
# on the fingers, so those stay here). Everything else in the Q4 spec is procedure-level and belongs to q4ctrl.
_LEGACY_DELEGATED = (
    "dt",
    "decimation",
    "drive_stiffness",
    "drive_damping",
    "drive_effort",
    "arm_drive_scale",
    "cube_mass",
    "cube_mode",
    "cube_edge_m",
    "cube_base_edge_m",
)
# These need the colliders inside instanceable references to be authored on, so the spawner must un-instance first.
_RECURSIVE_OVERRIDES = ("pad_friction", "combine", "contact_offset", "rest_offset", "cube_friction")


# --- asset selection --------------------------------------------------------------------------------------------
def asset_for(spec: dict) -> str:
    """Absolute USD path for this spec. ``pad_box_thickness_mm`` selects the 10 mm build when set to 10."""
    spec = dict(spec or {})
    asset = spec.get("asset") or "patched"
    if str(asset).endswith(".usd"):
        path = Path(str(asset))
        if not path.is_absolute():
            path = _REPO / path
        return str(path)
    if asset == "padboxes":
        thickness = float(spec.get("pad_box_thickness_mm", 5.0))
        key = ("padboxes", round(thickness))
        if key not in ASSET_NAMES:
            raise ValueError(f"no pad-box asset for thickness {thickness} mm; built: 5, 10")
        return str(ASSETS_DIR / ASSET_NAMES[key])
    key = (str(asset), 0)
    if key not in ASSET_NAMES:
        raise ValueError(f"unknown asset {asset!r}; use patched, shipped, padboxes or a .usd path")
    return str(ASSETS_DIR / ASSET_NAMES[key])


def requested_asset_basename(spec: dict) -> str:
    try:
        return Path(asset_for(spec)).name
    except ValueError:
        return ""


# --- G7 / timing helper -----------------------------------------------------------------------------------------
def g7_spec_fragment(include_ccd: bool = False) -> dict:
    """The exact spec keys for G7: physics dt halved, decimation doubled (the control period is unchanged).

    PLAN G7 is "CCD on and physics dt halved (**or 2x substeps**)". CCD cannot be enabled while GPU dynamics is on --
    Lab forces ``physxScene:enableCCD`` to False and warns (isaaclab_physx/physics/physx_manager.py:838-843) -- and
    the per-body CCD attribute the Isaac Sim 6 skill documents has no Lab cfg field. Halving dt and doubling
    decimation IS the plan's 2x-substeps alternative and it is the only form of G7 that can pass the read-back gate
    on the box, so ``ccd`` is off by default. Pass ``include_ccd=True`` only for a variant you intend to record as
    NOT RUN for that half (``verify_physics`` then fails it with reason ``ccd_unsupported_on_gpu``).
    """
    timing = base_timing()
    fragment = {"dt": timing["dt"] / 2.0, "decimation": timing["decimation"] * 2}
    if include_ccd:
        fragment["ccd"] = True
    return fragment


def base_timing() -> dict:
    import q4_readback

    return q4_readback.base_timing()


# --- cfg-level application (before gym.make) --------------------------------------------------------------------
def _scene_entity(cfg, predicate, keys=None):
    """Find (name, entity) in cfg.scene by type name, without importing Lab (same trick as q3_arena_run)."""
    scene = getattr(cfg, "scene", None)
    if scene is None:
        return None
    preferred = list(keys or [])
    fallback = None
    for name in list(preferred) + [n for n in dir(scene) if not n.startswith("_")]:
        try:
            value = getattr(scene, name)
        except Exception:  # noqa: BLE001
            value = None
        if value is not None and predicate(value):
            if name in preferred:
                return name, value
            if fallback is None:
                fallback = (name, value)
    return fallback


def _is_articulation(obj) -> bool:
    return type(obj).__name__ == "ArticulationCfg"


def _is_rigid(obj) -> bool:
    return type(obj).__name__ == "RigidObjectCfg" and hasattr(obj, "spawn")


def _replace_entity(cfg, name: str, entity) -> None:
    scene = cfg.scene
    try:
        object.__setattr__(scene, name, entity)
    except Exception:  # noqa: BLE001 - a configclass may be immutable through setattr
        scene.__dict__[name] = entity


def _physx_cfg(sim_cfg):
    import q4_readback

    return q4_readback._physx_cfg(sim_cfg)


def _result(ok, value=None, error=None) -> dict:
    return {"ok": bool(ok), "value": value, "error": error}


def _apply_asset(cfg, spec) -> dict:
    try:
        want = asset_for(spec) if (spec.get("asset") or spec.get("pad_box_thickness_mm") is not None) else None
    except ValueError as exc:
        return _result(False, None, str(exc))
    if want is None:
        return {"requested": None, "skipped": "no asset key"}
    if not Path(want).is_file():
        return _result(False, want, f"asset file missing on this machine: {want}")
    entity = _scene_entity(cfg, _is_articulation)
    if entity is None:
        return _result(False, want, "no ArticulationCfg in the scene")
    name, rcfg = entity
    try:
        spawn = rcfg.spawn
        _replace_entity(cfg, name, rcfg.replace(spawn=spawn.replace(usd_path=want)))
        return _result(True, want)
    except Exception as exc:  # noqa: BLE001
        return _result(False, want, f"{type(exc).__name__}: {exc}")


def _apply_uninstanceable(cfg, spec) -> dict:
    if not any(key in spec for key in _RECURSIVE_OVERRIDES):
        return {"required": False}
    out: dict = {"required": True, "robot": None, "pick": None}
    entity = _scene_entity(cfg, _is_articulation)
    if entity is not None:
        name, rcfg = entity
        out["robot"] = _set_uninstanceable(cfg, name, rcfg)
    pick = _scene_entity(cfg, _is_rigid, keys=["dex_cube", "pick_box"])
    if pick is not None and (spec.get("cube_friction") is not None or spec.get("combine")):
        name, pcfg = pick
        out["pick"] = _set_uninstanceable(cfg, name, pcfg)
    return out


def _set_uninstanceable(cfg, name: str, entity) -> dict:
    spawn = getattr(entity, "spawn", None)
    if spawn is None or not hasattr(spawn, "make_uninstanceable"):
        return _result(False, None, "spawn has no make_uninstanceable field (not a USD file spawner)")
    try:
        _replace_entity(cfg, name, entity.replace(spawn=spawn.replace(make_uninstanceable=True)))
        return _result(True, True)
    except Exception as exc:  # noqa: BLE001
        return _result(False, None, f"{type(exc).__name__}: {exc}")


def _material_kwargs(spawn, spec: dict) -> dict:
    """Requested material fields, keeping any non-None field the asset's own material already carries."""
    kwargs: dict = {}
    existing = getattr(spawn, "physics_material", None)
    if existing is not None:
        for field in ("static_friction", "dynamic_friction", "restitution",
                      "friction_combine_mode", "restitution_combine_mode"):
            value = getattr(existing, field, None)
            if value is not None:
                kwargs[field] = value
    if spec.get("pad_friction") is not None:
        kwargs["static_friction"] = float(spec["pad_friction"])
        kwargs["dynamic_friction"] = float(spec["pad_friction"])
    if spec.get("combine"):
        kwargs["friction_combine_mode"] = spec["combine"]
        kwargs["restitution_combine_mode"] = spec["combine"]
    return kwargs


def _apply_pad_material(cfg, spec) -> dict:
    if not (spec.get("pad_friction") is not None or spec.get("combine")):
        return {"requested": None}
    entity = _scene_entity(cfg, _is_articulation)
    if entity is None:
        return _result(False, None, "no ArticulationCfg in the scene")
    import isaaclab.sim as sim_utils

    name, rcfg = entity
    kwargs = _material_kwargs(rcfg.spawn, spec)
    if not kwargs:
        return _result(False, None, "no material fields to set")
    try:
        material = sim_utils.RigidBodyMaterialCfg(**kwargs)
        _replace_entity(cfg, name, rcfg.replace(spawn=rcfg.spawn.replace(physics_material=material)))
        return _result(True, kwargs)
    except Exception as exc:  # noqa: BLE001
        return _result(False, None, f"{type(exc).__name__}: {exc}")


FINGER_COLLIDER_PATTERN = "/.*/link[78](/.*)?"


def _apply_collision_offsets(cfg, spec) -> dict:
    """G6: contact/rest offset on the FINGER colliders only.

    The plan asks for the finger colliders. Lab's legacy ``CollisionPropertiesCfg`` is a whole-asset request with no
    per-prim targeting, and applying contact_offset 0.01 to the Go2 feet would lift the standing robot by up to
    1 cm - an extra change G6 must not make. Lab's spawner accepts a ``{regex: [fragment]}`` mapping instead
    (from_files_cfg.py:145-162 / props_expr), so this authors a ``PhysxCollisionCfg`` fragment on the finger
    subtree. The spawner's writers skip instance prims (prims.py:622-625), so ``make_uninstanceable`` must be on
    for this spec (``_apply_uninstanceable`` sets it). If the fragment class cannot be imported, it falls back to
    the whole-robot legacy cfg and says so, so the gate still runs and the scope is visible in the result.
    """
    if spec.get("contact_offset") is None and spec.get("rest_offset") is None:
        return {"requested": None}
    entity = _scene_entity(cfg, _is_articulation)
    if entity is None:
        return _result(False, None, "no ArticulationCfg in the scene")
    name, rcfg = entity
    kwargs = {}
    if spec.get("contact_offset") is not None:
        kwargs["contact_offset"] = float(spec["contact_offset"])
    if spec.get("rest_offset") is not None:
        kwargs["rest_offset"] = float(spec["rest_offset"])
    try:
        from isaaclab_physx.sim.schemas import PhysxCollisionCfg

        fragment = PhysxCollisionCfg(**kwargs)
        _replace_entity(cfg, name, rcfg.replace(spawn=rcfg.spawn.replace(
            collision_props={FINGER_COLLIDER_PATTERN: [fragment]})))
        return _result(True, {"scope": "finger_colliders", "pattern": FINGER_COLLIDER_PATTERN, **kwargs})
    except Exception as exc:  # noqa: BLE001
        fragment_error = f"{type(exc).__name__}: {exc}"
    try:
        import isaaclab.sim as sim_utils

        _replace_entity(cfg, name, rcfg.replace(spawn=rcfg.spawn.replace(
            collision_props=sim_utils.CollisionPropertiesCfg(**kwargs))))
        return _result(True, {"scope": "all_robot_colliders", **kwargs},
                       f"finger-scoped fragment unavailable ({fragment_error}); whole-robot fallback used")
    except Exception as exc:  # noqa: BLE001
        return _result(False, None, f"{type(exc).__name__}: {exc}")


def _apply_cube_material(cfg, spec) -> dict:
    if not (spec.get("cube_friction") is not None or spec.get("combine")):
        return {"requested": None}
    pick = _scene_entity(cfg, _is_rigid, keys=["dex_cube", "pick_box"])
    if pick is None:
        return _result(False, None, "no pick RigidObjectCfg in the scene")
    import isaaclab.sim as sim_utils

    name, pcfg = pick
    spawn = pcfg.spawn
    kwargs: dict = {}
    existing = getattr(spawn, "physics_material", None)
    if existing is not None:
        for field in ("static_friction", "dynamic_friction", "restitution",
                      "friction_combine_mode", "restitution_combine_mode"):
            value = getattr(existing, field, None)
            if value is not None:
                kwargs[field] = value
    if spec.get("cube_friction") is not None:
        kwargs["static_friction"] = float(spec["cube_friction"])
        kwargs["dynamic_friction"] = float(spec["cube_friction"])
    if spec.get("combine"):
        kwargs["friction_combine_mode"] = spec["combine"]
    try:
        _replace_entity(cfg, name, pcfg.replace(spawn=spawn.replace(
            physics_material=sim_utils.RigidBodyMaterialCfg(**kwargs))))
        return _result(True, {"entity": name, **kwargs})
    except Exception as exc:  # noqa: BLE001
        return _result(False, None, f"{type(exc).__name__}: {exc}")


def _rewrite_articulation_fragments(props, position: int, velocity: int):
    """Return (new_props, patched) for a list / single cfg / pattern->list mapping of articulation fragments."""
    patched = False

    def patch_one(fragment):
        nonlocal patched
        if hasattr(fragment, "solver_position_iteration_count"):
            patched = True
            return fragment.replace(solver_position_iteration_count=position,
                                    solver_velocity_iteration_count=velocity)
        return fragment

    if props is None:
        return props, False
    if isinstance(props, dict):
        out = {}
        for pattern, fragments in props.items():
            if isinstance(fragments, (list, tuple)):
                out[pattern] = [patch_one(item) for item in fragments]
            else:
                out[pattern] = patch_one(fragments)
        return out, patched
    if isinstance(props, (list, tuple)):
        return [patch_one(item) for item in props], patched
    return patch_one(props), patched


def _apply_solver(cfg, spec) -> dict:
    if not spec.get("solver"):
        return {"requested": None}
    out: dict = {"requested": {"position": 64, "velocity": 16}}
    physx = _physx_cfg(cfg.sim)
    scene = {}
    for field, value in (("min_position_iteration_count", 64), ("max_position_iteration_count", 64),
                         ("min_velocity_iteration_count", 16), ("max_velocity_iteration_count", 16)):
        if physx is not None and hasattr(physx, field):
            try:
                setattr(physx, field, value)
                scene[field] = value
            except Exception as exc:  # noqa: BLE001
                scene[field] = f"failed: {exc}"
        else:
            scene[field] = "unavailable"
    out["scene"] = scene
    entity = _scene_entity(cfg, _is_articulation)
    if entity is None:
        out["articulation"] = _result(False, None, "no ArticulationCfg in the scene")
        return out
    name, rcfg = entity
    try:
        props = getattr(rcfg.spawn, "articulation_props", None)
        new_props, patched = _rewrite_articulation_fragments(props, 64, 16)
        if not patched:
            out["articulation"] = _result(False, None, "no articulation fragment with solver iteration fields")
            return out
        _replace_entity(cfg, name, rcfg.replace(spawn=rcfg.spawn.replace(articulation_props=new_props)))
        out["articulation"] = _result(True, {"position": 64, "velocity": 16})
    except Exception as exc:  # noqa: BLE001
        out["articulation"] = _result(False, None, f"{type(exc).__name__}: {exc}")
    return out


def _apply_ccd(cfg, spec) -> dict:
    if "ccd" not in spec:
        return {"requested": None}
    physx = _physx_cfg(cfg.sim)
    if physx is None or not hasattr(physx, "enable_ccd"):
        return _result(False, None, "the sim cfg has no PhysX backend object with enable_ccd")
    try:
        physx.enable_ccd = bool(spec["ccd"])
        return _result(True, bool(spec["ccd"]),
                       None if CCD_SUPPORTED_ON_GPU else
                       "requested on GPU dynamics: Lab will force physxScene:enableCCD to False")
    except Exception as exc:  # noqa: BLE001
        return _result(False, None, f"{type(exc).__name__}: {exc}")


def apply_physics_overrides(cfg, spec: dict) -> dict:
    """Apply the Q4 variant to the Arena env cfg, BEFORE gym.make. Returns what was set (or why not)."""
    spec = dict(spec or {})
    applied: dict = {}
    applied["asset"] = _apply_asset(cfg, spec)
    applied["uninstanceable"] = _apply_uninstanceable(cfg, spec)

    legacy_spec = {key: spec[key] for key in _LEGACY_DELEGATED if key in spec}
    # rigind_gain_scale is a second spelling of arm_drive_scale for the rigid rung; fold it in only when the runner
    # has not already done so, so the arm is never scaled twice.
    if (spec.get("rigid_gain_scale") is not None and spec.get("procedure") == "rung1_rigid"
            and "arm_drive_scale" not in legacy_spec):
        legacy_spec["arm_drive_scale"] = float(spec["rigid_gain_scale"])
        applied["rigid_gain_scale"] = {"folded_into_arm_drive_scale": float(spec["rigid_gain_scale"])}
    elif spec.get("rigid_gain_scale") is not None and "arm_drive_scale" in legacy_spec:
        applied["rigid_gain_scale"] = {"skipped": "arm_drive_scale already set; refusing to scale twice"}
    if legacy_spec:
        try:
            import q3_arena_run

            applied["legacy"] = q3_arena_run.apply_overrides(cfg, legacy_spec)
        except Exception as exc:  # noqa: BLE001
            applied["legacy"] = f"failed: {type(exc).__name__}: {exc}"
    else:
        applied["legacy"] = {"skipped": "no legacy keys"}

    applied["pad_material"] = _apply_pad_material(cfg, spec)
    applied["collision_offsets"] = _apply_collision_offsets(cfg, spec)
    applied["cube_material"] = _apply_cube_material(cfg, spec)
    applied["solver"] = _apply_solver(cfg, spec)
    applied["ccd"] = _apply_ccd(cfg, spec)
    applied["requested"] = spec
    return applied


# --- runtime installation (after gym.make / reset) --------------------------------------------------------------
def _author_material_on_prim(stage, prim_path: str, material_path: str) -> tuple[bool, str | None]:
    """Bind a physics material to one collider prim. Instance proxies cannot be authored on: report, never raise."""
    try:
        from pxr import UsdPhysics, UsdShade

        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return False, "prim not found"
        if prim.IsInstanceProxy():
            return False, "instance_proxy_not_authorable"
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            return False, "not a collider"
        material = UsdShade.Material(stage.GetPrimAtPath(material_path))
        api = UsdShade.MaterialBindingAPI.Apply(prim)
        api.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _collider_paths(stage, robot_name: str = "Robot") -> dict:
    """link -> [collider prim paths] for the fingers, through instance proxies."""
    try:
        from pxr import Usd, UsdPhysics

        root = None
        for prim in stage.Traverse():
            if prim.GetName() in (robot_name, "go2_arx5"):
                root = prim
                break
        if root is None:
            return {}
        out: dict = {"link7": [], "link8": []}
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            toks = str(prim.GetPath()).split("/")
            for link, found in out.items():
                if link in toks:
                    found.append(str(prim.GetPath()))
        return out
    except Exception:  # noqa: BLE001
        return {}


def install_runtime_physics(env, spec: dict) -> dict:
    """Anything that can only be set (or re-set) on the built stage. Never raises; returns what happened."""
    spec = dict(spec or {})
    report: dict = {"material": {}, "offsets": {}, "solver": {}, "ccd": {}, "notes": []}
    try:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
    except Exception as exc:  # noqa: BLE001
        report["notes"].append(f"no stage: {type(exc).__name__}: {exc}")
        return report
    paths = _collider_paths(stage)
    report["collider_paths"] = {link: len(items) for link, items in paths.items()}

    # Belt and braces for G3: bind a material directly on colliders that are NOT instance proxies.
    if spec.get("pad_friction") is not None or spec.get("combine"):
        import isaaclab.sim as sim_utils

        kwargs = {"static_friction": float(spec.get("pad_friction", 0.0)),
                  "dynamic_friction": float(spec.get("pad_friction", 0.0))}
        if spec.get("combine"):
            kwargs["friction_combine_mode"] = spec["combine"]
        material_path = "/World/Q4PadMaterial"
        try:
            sim_utils.spawn_physics_material(material_path, sim_utils.RigidBodyMaterialCfg(**kwargs), stage=stage)
            for link, items in paths.items():
                results = []
                for path in items:
                    ok, why = _author_material_on_prim(stage, path, material_path)
                    results.append({"path": path, "ok": ok, "why": why})
                report["material"][link] = results
        except Exception as exc:  # noqa: BLE001
            report["material"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Belt and braces for G6: author contact/rest offsets on non-instance-proxied pad colliders.
    if spec.get("contact_offset") is not None or spec.get("rest_offset") is not None:
        try:
            from pxr import Sdf

            values = {}
            if spec.get("contact_offset") is not None:
                values["physxCollision:contactOffset"] = float(spec["contact_offset"])
            if spec.get("rest_offset") is not None:
                values["physxCollision:restOffset"] = float(spec["rest_offset"])
            for link, items in paths.items():
                results = []
                for path in items:
                    prim = stage.GetPrimAtPath(path)
                    if not prim or prim.IsInstanceProxy():
                        results.append({"path": path, "ok": False, "why": "instance_proxy_not_authorable"})
                        continue
                    for attr, value in values.items():
                        prim.CreateAttribute(attr, Sdf.ValueTypeNames.Float).Set(value)
                    results.append({"path": path, "ok": True})
                report["offsets"][link] = results
        except Exception as exc:  # noqa: BLE001
            report["offsets"] = {"error": f"{type(exc).__name__}: {exc}"}

    # Record (and best-effort write) the per-articulation solver counts on the ROBOT's root prim only.
    if spec.get("solver"):
        try:
            from pxr import Sdf

            selection = _solver_roots_to_write(stage)
            written, skipped = [], []
            for prim in selection["write"]:
                try:
                    prim.CreateAttribute("physxArticulation:solverPositionIterationCount",
                                         Sdf.ValueTypeNames.Int).Set(64)
                    prim.CreateAttribute("physxArticulation:solverVelocityIterationCount",
                                         Sdf.ValueTypeNames.Int).Set(16)
                    written.append({"path": str(prim.GetPath()), "ok": True})
                except Exception as exc:  # noqa: BLE001
                    written.append({"path": str(prim.GetPath()), "ok": False, "why": str(exc)})
            for prim in selection["skip"]:
                skipped.append(str(prim.GetPath()))
            report["solver"] = {"roots_written": written, "roots_skipped": skipped,
                                "selection": selection["selection"], "robot_prim": selection["robot_prim"],
                                "note": "the cfg-level fragment is authoritative; a post-reset write may not "
                                        "reach the created PhysX articulation. Only the robot's root is written: "
                                        "the kitchen door is an articulation too and must not be retuned."}
        except Exception as exc:  # noqa: BLE001
            report["solver"] = {"error": f"{type(exc).__name__}: {exc}"}

    if "ccd" in spec:
        try:
            scene = None
            for prim in stage.Traverse():
                if "PhysxSceneAPI" in prim.GetAppliedSchemas():
                    scene = prim
                    break
            report["ccd"] = {"prim": str(scene.GetPath()) if scene is not None else None,
                             "observed": bool(scene.GetAttribute("physxScene:enableCCD").Get())
                             if scene is not None and scene.GetAttribute("physxScene:enableCCD") else None,
                             "note": "Lab forces CCD off under GPU dynamics (physx_manager.py:838-843)"}
        except Exception as exc:  # noqa: BLE001
            report["ccd"] = {"error": f"{type(exc).__name__}: {exc}"}
    return report


def _solver_roots_to_write(stage) -> dict:
    """Which articulation roots the runtime solver write targets: the ROBOT's, never another articulation's.

    The kitchen background carries its own articulation (door joint), so "write every root" would retune it and the
    read-back could then confirm a door prim instead of the robot. Ambiguous stages write nothing and say why.
    """
    import q4_readback

    roots = _articulation_root_prims(stage)
    robot = q4_readback._robot_prim(stage)
    robot_path = str(robot.GetPath()) if robot is not None else None
    selection = q4_readback._select_articulation_roots(roots, robot_path)
    if len(selection["robot"]) == 1:
        return {"write": selection["robot"], "skip": selection["others"],
                "robot_prim": robot_path, "selection": "robot"}
    if not selection["robot"] and robot_path is None and len(roots) == 1:
        return {"write": roots, "skip": [], "robot_prim": None, "selection": "only_articulation"}
    return {"write": [], "skip": roots, "robot_prim": robot_path,
            "selection": "no_robot_root" if not selection["robot"] else "multiple_robot_roots"}


def _articulation_root_prims(stage):
    import q4_readback

    out = []
    try:
        from pxr import Usd

        for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
            if q4_readback._has_schema_or_namespace(prim, "PhysxArticulationAPI", "physxArticulation:"):
                out.append(prim)
    except Exception:  # noqa: BLE001
        pass
    return out


# --- observation and verification -------------------------------------------------------------------------------
def observe_physics(env, stage, spec: dict | None = None) -> dict:
    import q4_readback

    spec = dict(spec or {})
    requested = asset_for(spec) if spec else ""
    return q4_readback.observe_physics(env, stage, spec, requested_asset=requested)


def verify_physics(spec: dict, observed: dict) -> dict:
    """The read-back gate. Adds the exact expected asset basename so the loaded file is checked by name."""
    import q4_readback

    spec = dict(spec or {})
    enriched = dict(spec)
    if spec.get("asset") or spec.get("pad_box_thickness_mm") is not None:
        basename = requested_asset_basename(spec)
        if basename:
            enriched["_expected_asset_basename"] = basename
    return q4_readback.verify(enriched, observed)


# --- C5: the procedural 4.0 cm box and its missing contact reporter -------------------------------------------
def enable_box_contact_sensor(pick_cfg):
    """Return the pick RigidObjectCfg with ``activate_contact_sensors=True`` on its spawner.

    Evidence: E5B failed with "could not find any bodies with contact reporter API". The contact sensor needs
    ``PhysxContactReportAPI`` on the pick body, which the spawner adds only when its
    ``activate_contact_sensors`` flag is set (isaaclab/sim/utils/prims.py:739-742 -> schemas.py:1353-1400,
    applied to the rigid bodies under the spawn prim, including the prim itself). Arena's procedural box spawns a
    ``CuboidCfg`` without that flag (common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:777-790), and
    ``CuboidCfg`` inherits the flag from ``RigidObjectSpawnerCfg`` (spawner_cfg.py:165-170).
    """
    spawn = getattr(pick_cfg, "spawn", None)
    if spawn is None:
        raise TypeError("pick cfg has no spawn")
    replaced_spawn = spawn.replace(activate_contact_sensors=True)
    return pick_cfg.replace(spawn=replaced_spawn)


def box_contact_sensor_state(pick_cfg) -> dict:
    spawn = getattr(pick_cfg, "spawn", None)
    return {"activate_contact_sensors": bool(getattr(spawn, "activate_contact_sensors", False)),
            "spawn_type": type(spawn).__name__ if spawn is not None else None}
