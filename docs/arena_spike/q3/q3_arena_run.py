#!/usr/bin/env python3
"""Run Q2's proven Arena record path with Q3 overrides — no hand-built env.

This wraps `scripts/arena_mimic_go2_arx5.py record` (the exact entry point Q2 used on this image, R2 box-q8/q10/q12)
and adds only what S1 needs:

* cfg overrides applied between `_compose_env` and `gym.make` (dt/decimation, solver iterations, gripper drive,
  pad/pick material, contact offsets, cube mass) — the same knobs as the S1 variants, on the path that works;
* one `physics_dump.json` written from the BUILT env (actuator gains as instantiated, dt, decimation, solver, pick
  object mass/material, contact sensor presence), so the stiffness question is answered by the env, not the cfg;
* a per-attempt JSONL trace path passed through to the recorder.

Closing ramp note: this path's gripper action is `BinaryJointPositionAction` (open/close), so a true position ramp is
not expressible without replacing the action term. The P3 variant therefore substitutes a slow close by lowering the
gripper drive (stiffness/damping), and says so in its dump and in the report.

Usage (inside the image, cwd=/workspace/cerberus):

    /isaac-sim/python.sh docs/arena_spike/q3/q3_arena_run.py --variant V0 --overrides '{}' \
        --attempts 3 --out-dir <dir> --trace <dir>/trace.jsonl --physics-dump <dir>/physics_dump.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

STATE: dict = {"applied": {}, "dump_path": None, "env": None}


def _is_articulation(obj) -> bool:
    return type(obj).__name__ == "ArticulationCfg"


def _is_rigid(obj) -> bool:
    return type(obj).__name__ == "RigidObjectCfg" and hasattr(obj, "spawn")


def _entities(cfg) -> dict:
    scene = getattr(cfg, "scene", None)
    out = {"robot": None, "picks": []}
    if scene is None:
        return out
    for name in dir(scene):
        if name.startswith("_"):
            continue
        try:
            value = getattr(scene, name)
        except Exception:  # noqa: BLE001
            value = None
        if _is_articulation(value) and out["robot"] is None:
            out["robot"] = (name, value)
        elif _is_rigid(value):
            out["picks"].append((name, value))
    return out


def apply_overrides(cfg, spec: dict) -> dict:
    """Apply the variant knobs to the Arena env cfg. Every attempt is recorded, successes and failures alike."""
    import isaaclab.sim as sim_utils

    applied: dict = {}
    ents = _entities(cfg)
    robot = ents["robot"]
    if robot is not None:
        name, rcfg = robot
        spawn = rcfg.spawn
        if spec.get("dt") is not None:
            cfg.sim.dt = float(spec["dt"])
        if spec.get("decimation") is not None:
            cfg.decimation = int(spec["decimation"])
        if spec.get("solver"):
            physx = getattr(getattr(cfg.sim, "physics", None), "physx", None) or getattr(cfg.sim, "physics", None)
            done = {}
            for field, value in (("solver_position_iteration_count", 64), ("solver_velocity_iteration_count", 16),
                                 ("min_position_iteration_count", 64), ("max_position_iteration_count", 64),
                                 ("min_velocity_iteration_count", 16), ("max_velocity_iteration_count", 16)):
                if physx is not None and hasattr(physx, field):
                    try:
                        setattr(physx, field, value)
                        done[field] = value
                    except Exception as exc:  # noqa: BLE001
                        done[field] = f"failed: {exc}"
            applied["solver"] = done or "unavailable"
        if spec.get("drive_stiffness") or spec.get("drive_damping") or spec.get("drive_effort"):
            groups = dict(rcfg.actuators)
            key = next((k for k in groups if "grip" in k.lower()), None)
            if key:
                kwargs = {}
                if spec.get("drive_stiffness"):
                    kwargs["stiffness"] = float(spec["drive_stiffness"])
                if spec.get("drive_damping"):
                    kwargs["damping"] = float(spec["drive_damping"])
                if spec.get("drive_effort"):
                    kwargs["effort_limit"] = float(spec["drive_effort"])
                try:
                    groups[key] = groups[key].replace(**kwargs)
                    cfg.scene.__dict__[name] = rcfg.replace(actuators=groups)
                    applied["drive"] = {"group": key, **kwargs}
                except Exception as exc:  # noqa: BLE001
                    applied["drive"] = f"failed: {exc}"
        if spec.get("pad_friction") or spec.get("combine"):
            kwargs = {}
            if spec.get("pad_friction"):
                kwargs.update(static_friction=float(spec["pad_friction"]),
                              dynamic_friction=float(spec["pad_friction"]))
            if spec.get("combine"):
                kwargs.update(friction_combine_mode=spec["combine"],
                              restitution_combine_mode=spec["combine"])
            try:
                cfg.scene.__dict__[name] = cfg.scene.__dict__[name].replace(
                    spawn=cfg.scene.__dict__[name].spawn.replace(
                        physics_material=sim_utils.RigidBodyMaterialCfg(**kwargs)))
                applied["pad_material"] = kwargs
            except Exception as exc:  # noqa: BLE001
                applied["pad_material"] = f"failed: {exc}"
        if "contact_offset" in spec or "rest_offset" in spec:
            try:
                spawn = cfg.scene.__dict__[name].spawn
                if hasattr(spawn, "collision_props"):
                    cfg.scene.__dict__[name] = cfg.scene.__dict__[name].replace(
                        spawn=spawn.replace(collision_props=sim_utils.CollisionPropertiesCfg(
                            contact_offset=float(spec.get("contact_offset", 0.02)),
                            rest_offset=float(spec.get("rest_offset", 0.0)))))
                    applied["contact_offset"] = {"contact": spec.get("contact_offset"),
                                                 "rest": spec.get("rest_offset")}
                else:
                    applied["contact_offset"] = "unavailable: spawn has no collision_props"
            except Exception as exc:  # noqa: BLE001
                applied["contact_offset"] = f"failed: {exc}"
    for pname, pcfg in ents["picks"]:
        spawn = getattr(pcfg, "spawn", None)
        if spawn is None:
            continue
        if spec.get("cube_friction") or spec.get("combine"):
            kwargs = {}
            if spec.get("cube_friction"):
                kwargs.update(static_friction=float(spec["cube_friction"]),
                              dynamic_friction=float(spec["cube_friction"]))
            if spec.get("combine"):
                kwargs.update(friction_combine_mode=spec["combine"])
            try:
                cfg.scene.__dict__[pname] = pcfg.replace(
                    spawn=spawn.replace(physics_material=sim_utils.RigidBodyMaterialCfg(**kwargs)))
                applied.setdefault("pick_material", {})[pname] = kwargs
            except Exception as exc:  # noqa: BLE001
                applied.setdefault("pick_material", {})[pname] = f"failed: {exc}"
        if spec.get("cube_mass"):
            try:
                cfg.scene.__dict__[pname] = pcfg.replace(
                    spawn=spawn.replace(mass_props=sim_utils.MassPropertiesCfg(mass=float(spec["cube_mass"]))))
                applied.setdefault("cube_mass", {})[pname] = float(spec["cube_mass"])
            except Exception as exc:  # noqa: BLE001
                applied.setdefault("cube_mass", {})[pname] = f"failed: {exc}"
    applied["asset"] = os.environ.get("CERBERUS_FUSED_USD", "(default)")
    return applied


def _safe(value):
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return float(value.flatten()[0]) if value.numel() == 1 else [float(v) for v in value.flatten()]
    except Exception:  # noqa: BLE001
        pass
    return value


def physics_dump(env, applied: dict) -> dict:
    from common.cerberus_compat.isaac_data import (
        as_tensor,  # noqa: F401  (importability check)
    )

    dump = {"applied": applied}
    try:
        dump["num_envs"] = int(env.num_envs)
        dump["dt"] = float(env.cfg.sim.dt)
        dump["decimation"] = int(env.cfg.decimation)
        dump["control_dt"] = dump["dt"] * dump["decimation"]
        dump["device"] = str(env.device)
    except Exception as exc:  # noqa: BLE001
        dump["sim"] = f"unavailable: {exc}"
    try:
        robot = env.scene["robot"]
        groups = {}
        for key, act in robot.actuators.items():
            groups[key] = {
                "stiffness": _safe(getattr(act, "stiffness", None)),
                "damping": _safe(getattr(act, "damping", None)),
                "effort_limit": _safe(getattr(act, "effort_limit", None)),
            }
        dump["actuators"] = groups
        dump["action_terms"] = list(env.action_manager.active_terms)
    except Exception as exc:  # noqa: BLE001
        dump["actuators"] = f"unavailable: {exc}"
    try:
        try:
            dump["contact_sensor"] = "bodies=" + ",".join(env.scene["contact_pads"].body_names)
        except Exception:  # noqa: BLE001
            dump["contact_sensor"] = "absent"
    except Exception as exc:  # noqa: BLE001
        dump["contact_sensor"] = f"unavailable: {exc}"
    try:
        dump["scene_keys"] = sorted(env.scene.keys())
        for name in env.scene.keys():  # noqa: SIM118 - InteractiveScene has keys(), not __contains__
            try:
                ent = env.scene[name]
                spawn = getattr(getattr(ent, "cfg", None), "spawn", None)
                if spawn is not None and hasattr(spawn, "size"):
                    dump.setdefault("objects", {})[name] = {
                        "size": [_safe(v) for v in spawn.size],
                        "mass": getattr(getattr(spawn, "mass_props", None), "mass", None),
                    }
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        dump["scene"] = f"unavailable: {exc}"
    return dump


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--overrides", default="{}")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--trace", default="")
    ap.add_argument("--physics-dump", default="")
    ap.add_argument("--asset", default="")
    ap.add_argument("--grasp-z-offset", type=float, default=None)
    ap.add_argument("--headless", action="store_true", default=True)
    args = ap.parse_args(argv)
    spec = json.loads(args.overrides)
    # The asset path must be set BEFORE importing the recorder: go2_arx5_cfg builds its module-level cfgs at import
    # and resolves CERBERUS_FUSED_USD then. (Control-cycle 1 failure, 2026-12-04.)
    if args.asset:
        # The spec reads CERBERUS_GO2_ARX5_USD (go2_arx5_spec.GO2_ARX5_USD_ENV); older runners set
        # CERBERUS_FUSED_USD, which the spec ignores. Set BOTH so no caller can silently miss it — the read-back
        # gate caught exactly this on 2026-12-05 (requested patched, observed default).
        os.environ["CERBERUS_GO2_ARX5_USD"] = args.asset
        os.environ["CERBERUS_FUSED_USD"] = args.asset
    global rec
    import scripts.arena_mimic_go2_arx5 as rec
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    STATE["dump_path"] = args.physics_dump or str(out / "physics_dump.json")

    original_compose = rec._compose_env

    def compose_with_overrides(args_cli, mimic):
        name, cfg, env_kwargs = original_compose(args_cli, mimic)
        STATE["applied"] = apply_overrides(cfg, spec)
        print(f"[q3] overrides applied: {json.dumps(STATE['applied'])[:600]}", flush=True)
        return name, cfg, env_kwargs

    rec._compose_env = compose_with_overrides

    import gymnasium as gym

    original_make = gym.make

    def make_with_dump(*a, **k):
        env = original_make(*a, **k)
        requested = {**spec, "asset": args.asset or os.environ.get("CERBERUS_FUSED_USD", "")}
        observed = {}
        readback_doc = {"ok": False, "variant": args.variant, "requested": requested}
        try:
            import omni.usd
            from q3_readback import ReadbackError, observe, verify

            stage = omni.usd.get_context().get_stage()
            observed = observe(env.unwrapped, stage, requested_asset=requested["asset"])
            readback_doc["observed"] = observed
            readback_doc.update(verify(requested, observed))
        except ReadbackError as exc:
            readback_doc["error"] = str(exc)
            (Path(args.out_dir) / "readback.json").write_text(json.dumps(readback_doc, indent=2))
            print(f"[q3] READ-BACK FAILED: {exc}", flush=True)
            raise
        except Exception as exc:
            readback_doc["error"] = f"observer: {type(exc).__name__}: {exc}"
            (Path(args.out_dir) / "readback.json").write_text(json.dumps(readback_doc, indent=2))
            print(f"[q3] READ-BACK ERROR: {readback_doc['error']}", flush=True)
            raise
        (Path(args.out_dir) / "readback.json").write_text(json.dumps(readback_doc, indent=2))
        try:
            dump = physics_dump(env.unwrapped, STATE["applied"])
            dump["variant"] = args.variant
            dump["requested"] = requested
            dump["observed"] = observed
            Path(STATE["dump_path"]).write_text(json.dumps(dump, indent=2))
            print(f"[q3] physics dump written: {STATE['dump_path']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            Path(STATE["dump_path"]).write_text(json.dumps({"variant": args.variant,
                                                             "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return env

    gym.make = make_with_dump

    report = str(out / "report.json")
    rec_argv = ["record", "--headless", "--overwrite",
                "--pick_kind", "arena", "--pick_object", "dex_cube",
                "--num_demos", "1", "--max_attempts", str(args.attempts),
                "--close_pause_steps", str(int(spec.get("close_pause_steps", 40))),
                "--report", report]
    if args.grasp_z_offset is not None:
        rec_argv += ["--grasp_z_offset", str(float(args.grasp_z_offset))]
    if args.trace:
        rec_argv += ["--trace", args.trace, "--trace-attempts", str(args.attempts)]
    print(f"[q3] recorder argv: {' '.join(rec_argv)}", flush=True)
    rc = rec.main(rec_argv)
    # main may hard-exit; if it returns, record the code for the driver.
    (out / "exit_code.txt").write_text(str(rc))
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
