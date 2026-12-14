#!/usr/bin/env python3
"""Run Q2's proven Arena record path with Q3 overrides — no hand-built env.

This wraps `scripts/arena_mimic_go2_arx5.py record` (the exact entry point Q2 used on this image, R2 box-q8/q10/q12)
and adds only what the E-series needs:

* cfg overrides applied between `_compose_env` and `gym.make` (gripper drive, arm-drive scale, pad/pick material,
  contact offsets, cube mass, cube size, cube absent);
* one `physics_dump.json` written from the BUILT env (actuator gains as instantiated, dt, decimation, solver, pick
  object mass/material/size), so the stiffness question is answered by the env, not the cfg;
* a per-attempt JSONL trace path passed through to the recorder;
* per-control-step `arm_joint_tracking_err_rad` and raw PhysX pad↔cube contact normals merged into every trace row
  (and mirrored to `contact_normals.jsonl`), plus the cube's net contact force as a fallback.

The E0/E1 "no cube" mode disables the pick object's collision and makes it kinematic (pose frozen at the E4 spawn
pose). The arm plan is then identical to E4 but nothing can be grasped — a clean no-contact control. It is recorded
as `cube_mode=none`; the read-back gate checks both the disabled colliders and the kinematic flag.

Closing ramp note: this path's gripper action is `BinaryJointPositionAction` (open/close), so a true position ramp is
not expressible without replacing the action term.

Usage (inside the image, cwd=/workspace/cerberus):

    /isaac-sim/python.sh docs/arena_spike/q3/q3_arena_run.py --variant E4 --overrides '{}' \
        --attempts 3 --out-dir <dir> --trace <dir>/trace.jsonl --physics-dump <dir>/physics_dump.json \
        --contact-normals <dir>/contact_normals.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

ASSUMED_CUBE_EDGE_M = 0.048  # Arena dex_cube at scale 0.8: the built stage's collider is a 0.06 Cube x 0.8 and the
# read-back measured a 0.048 m z extent on box 1204088 (E4/E5). The earlier 0.052 was inferred from the rest height
# and was wrong; with 0.052 the E5 resize over-shrank to 0.0369 m and the gate refused it.
PICK_KEYS = ("dex_cube", "pick_box")  # scene keys of the pick object on the two Arena pick kinds

STATE: dict = {"applied": {}, "dump_path": None, "env": None, "sample": None, "step": 0,
               "contact_path": None, "probe": None}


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


def _scaled(value, factor: float):
    """Scale a Lab spawn `scale` (float or tuple) by `factor` without importing Lab."""
    if isinstance(value, (list, tuple)):
        return tuple(float(v) * factor for v in value)
    return float(value) * factor


def apply_overrides(cfg, spec: dict) -> dict:
    """Apply the variant knobs to the Arena env cfg. Every attempt is recorded, successes and failures alike."""
    import isaaclab.sim as sim_utils

    applied: dict = {}
    ents = _entities(cfg)
    robot = ents["robot"]
    if robot is not None:
        name, rcfg = robot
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
            # Re-read the entity: a previous block in this function may already have replaced it. Both the drive
            # block and the arm-gain block below rebuild `actuators` from whatever they read here, so reading the
            # stale `rcfg` twice silently discarded the first change (found by Q4: drive x3 + arm x3 lost the drive).
            rcfg = cfg.scene.__dict__.get(name, rcfg)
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
        # E3: arm-joint drive gains x scale. Only the `arx5_joint*` groups; the gripper stays at its own value.
        if spec.get("arm_drive_scale") is not None:
            scale = float(spec["arm_drive_scale"])
            rcfg = cfg.scene.__dict__.get(name, rcfg)  # keep any drive_* change made just above
            groups = dict(rcfg.actuators)
            changed = {}
            for key in list(groups):
                if not key.startswith("arx5_joint"):
                    continue
                group = groups[key]
                try:
                    old_s = float(group.stiffness)
                    old_d = float(group.damping)
                    groups[key] = group.replace(stiffness=old_s * scale, damping=old_d * scale)
                    changed[key] = {"stiffness": [old_s, old_s * scale], "damping": [old_d, old_d * scale]}
                except Exception as exc:  # noqa: BLE001
                    changed[key] = f"failed: {exc}"
            try:
                cfg.scene.__dict__[name] = rcfg.replace(actuators=groups)
                applied["arm_drive"] = {"scale": scale, "groups": changed}
            except Exception as exc:  # noqa: BLE001
                applied["arm_drive"] = f"failed: {exc}"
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

    # Only the PICK object: the scene also holds a kinematic rigid plate, and resizing/disabling that would be a
    # different experiment (the pre-E-series code applied cube knobs to every rigid object; scoped here).
    pick = next((item for item in ents["picks"] if item[0] in PICK_KEYS), None)
    applied["pick_entity"] = pick[0] if pick else None
    for pname, pcfg in ([pick] if pick else []):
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
        if spec.get("cube_mode") == "none":
            try:
                spawn2 = cfg.scene.__dict__[pname].spawn
                # Preserve whatever the asset set (contact-report flags, gravity, ...); change only the two bits
                # this control needs. A fresh RigidBodyPropertiesCfg could silently drop the contact-report API the
                # task's cube sensor needs, and the env would fail to build.
                cprops = getattr(spawn2, "collision_props", None)
                cprops = (cprops.replace(collision_enabled=False) if cprops is not None
                          else sim_utils.CollisionPropertiesCfg(collision_enabled=False))
                rprops = getattr(spawn2, "rigid_props", None)
                rprops = (rprops.replace(kinematic_enabled=True) if rprops is not None
                          else sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True))
                # Belt and braces: the spawner's property write may not reach colliders inside an instanceable
                # reference (the cube's colliders are), so also shrink the object to 1 mm. Either mechanism alone
                # makes contact impossible; the read-back gate accepts either and checks the kinematic flag.
                current = getattr(spawn2, "scale", None)
                tiny = _scaled(current, 0.001 / ASSUMED_CUBE_EDGE_M) if current is not None else None
                if tiny is not None:
                    spawn2 = spawn2.replace(scale=tiny)
                spawn2 = spawn2.replace(collision_props=cprops, rigid_props=rprops)
                cfg.scene.__dict__[pname] = cfg.scene.__dict__[pname].replace(spawn=spawn2)
                applied.setdefault("cube_mode", {})[pname] = {
                    "mode": "none (collision disabled + scaled to 1 mm, kinematic)",
                    "scale": tiny,
                    "collision_props_from": "asset" if getattr(spawn2, "collision_props", None) else "default",
                    "rigid_props_from": "asset" if getattr(spawn2, "rigid_props", None) else "default",
                }
            except Exception as exc:  # noqa: BLE001
                applied.setdefault("cube_mode", {})[pname] = f"failed: {exc}"
        if spec.get("cube_edge_m"):
            try:
                target = float(spec["cube_edge_m"])
                base = float(spec.get("cube_base_edge_m", ASSUMED_CUBE_EDGE_M))
                spawn2 = cfg.scene.__dict__[pname].spawn
                current = getattr(spawn2, "scale", None)
                if current is None:
                    raise RuntimeError("spawn has no scale field")
                new_scale = _scaled(current, target / base)
                cfg.scene.__dict__[pname] = cfg.scene.__dict__[pname].replace(
                    spawn=spawn2.replace(scale=new_scale))
                applied.setdefault("cube_edge_m", {})[pname] = {
                    "target": target, "from_scale": current, "to_scale": new_scale,
                    "assumed_base_edge_m": base,
                }
            except Exception as exc:  # noqa: BLE001
                applied.setdefault("cube_edge_m", {})[pname] = f"failed: {exc}"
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
                elif spawn is not None and hasattr(spawn, "scale"):
                    dump.setdefault("objects", {})[name] = {
                        "scale": _safe(spawn.scale),
                        "mass": getattr(getattr(spawn, "mass_props", None), "mass", None),
                    }
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        dump["scene"] = f"unavailable: {exc}"
    return dump


def _arm_tracking(env) -> dict:
    """max |joint_pos - joint_pos_target| over joint1..joint6, in radians."""
    try:
        from common.cerberus_compat.isaac_data import as_tensor

        robot = env.scene["robot"]
        gids, _ = robot.find_joints([f"joint{i}" for i in range(1, 7)], preserve_order=True)
        pos = as_tensor(robot.data.joint_pos)[0, gids]
        tgt = as_tensor(robot.data.joint_pos_target)[0, gids]
        err = [float(p) - float(t) for p, t in zip(pos.tolist(), tgt.tolist())]
        return {"per_joint_rad": [round(e, 5) for e in err],
                "max_abs_rad": round(max(abs(e) for e in err), 5) if err else None}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def install_step_probe(env, cube_name: str) -> None:
    """Wrap env.step so every control step samples the pad↔cube contacts and the arm tracking error."""
    from q3_contacts import PadCubeContacts, cube_net_force

    probe = PadCubeContacts(env, cube_name)
    STATE["probe"] = probe
    original = env.step

    def step_with_probe(action):
        out = original(action)
        STATE["step"] = int(STATE.get("step", 0)) + 1
        sample = {"step": STATE["step"], "arm_joint_tracking": _arm_tracking(env),
                  "pad_cube_contacts": probe.sample(), "cube_net_force": cube_net_force(env, cube_name)}
        STATE["sample"] = sample
        path = STATE.get("contact_path")
        contacts = sample["pad_cube_contacts"]
        if path and (contacts.get("total") or sample["cube_net_force"].get("available")):
            try:
                with Path(path).open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(sample) + "\n")
            except Exception:  # noqa: BLE001
                pass
        return out

    env.step = step_with_probe


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--overrides", default="{}")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--trace", default="")
    ap.add_argument("--physics-dump", default="")
    ap.add_argument("--contact-normals", default="")
    ap.add_argument("--asset", default="")
    ap.add_argument("--grasp-z-offset", type=float, default=None)
    ap.add_argument("--pick-kind", default="arena")
    ap.add_argument("--capture-dir", default="")
    ap.add_argument("--capture-single", action="store_true")
    ap.add_argument("--capture-width", type=int, default=640)
    ap.add_argument("--capture-height", type=int, default=360)
    ap.add_argument("--capture-fps", type=int, default=10)
    ap.add_argument("--pick-box-size", type=float, default=None)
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
    STATE["contact_path"] = args.contact_normals or str(out / "contact_normals.jsonl")
    Path(STATE["contact_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(STATE["contact_path"]).write_text("")

    original_compose = rec._compose_env

    def compose_with_overrides(args_cli, mimic):
        name, cfg, env_kwargs = original_compose(args_cli, mimic)
        STATE["applied"] = apply_overrides(cfg, spec)
        STATE["pick_key"] = STATE["applied"].get("pick_entity")
        print(f"[q3] overrides applied: {json.dumps(STATE['applied'])[:800]}", flush=True)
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
        # The recorder's pad/cube geometry uses this edge; take it from the built cube when USD gives one.
        cube_edge = (observed.get("cube") or {}).get("edge_m") or spec.get("cube_edge_m") or ASSUMED_CUBE_EDGE_M
        try:
            env.unwrapped._probe_cube_edge_m = float(cube_edge)
        except Exception:  # noqa: BLE001
            pass
        # Per-step raw contacts + arm tracking (merged into the recorder's trace rows).
        try:
            cube_key = STATE.get("pick_key") or "dex_cube"
            install_step_probe(env.unwrapped, cube_key)
        except Exception as exc:  # noqa: BLE001 - the probe must never block the run
            print(f"[q3] contact probe install failed: {type(exc).__name__}: {exc}", flush=True)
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

    original_trace_row = rec._trace_row

    def trace_row_with_probe(**kwargs):
        row = original_trace_row(**kwargs)
        sample = STATE.get("sample") or {}
        if sample:
            row["arm_joint_tracking_err_rad"] = sample.get("arm_joint_tracking")
            row["pad_cube_contacts"] = sample.get("pad_cube_contacts")
            row["cube_net_force_w"] = sample.get("cube_net_force")
            row["control_step"] = sample.get("step")
        return row

    rec._trace_row = trace_row_with_probe

    if args.capture_dir:
        import q3_capture

        def make_rig(env, opts):
            try:
                return q3_capture.build_rig(env, opts, width=args.capture_width,
                                            height=args.capture_height, single=args.capture_single), None
            except BaseException as exc:  # noqa: BLE001 - video is evidence, never a gate
                return None, f"{type(exc).__name__}: {exc}"

        rec._make_capture_rig = make_rig
        rec._AttemptVideo = q3_capture.StillsVideo
        print(f"[q3] capture: dir={args.capture_dir} single={args.capture_single} "
              f"{args.capture_width}x{args.capture_height}", flush=True)

    report = str(out / "report.json")
    rec_argv = ["record", "--headless", "--overwrite",
                "--pick_kind", args.pick_kind, "--pick_object", "dex_cube",
                "--num_demos", "1", "--max_attempts", str(args.attempts),
                "--close_pause_steps", str(int(spec.get("close_pause_steps", 40))),
                "--report", report]
    if args.pick_kind == "box" and args.pick_box_size is not None:
        rec_argv += ["--pick_box_size_m", str(float(args.pick_box_size))]
    if args.grasp_z_offset is not None:
        rec_argv += ["--grasp_z_offset", str(float(args.grasp_z_offset))]
    if args.trace:
        rec_argv += ["--trace", args.trace, "--trace-attempts", str(args.attempts)]
    if args.capture_dir:
        rec_argv += ["--capture-dir", args.capture_dir, "--capture-attempts", "1",
                     "--capture-every", "3", "--capture-fps", str(args.capture_fps)]
    print(f"[q3] recorder argv: {' '.join(rec_argv)}", flush=True)
    rc = rec.main(rec_argv)
    # main may hard-exit; if it returns, record the code for the driver.
    (out / "exit_code.txt").write_text(str(rc))
    return int(rc or 0)


if __name__ == "__main__":
    raise SystemExit(main())
