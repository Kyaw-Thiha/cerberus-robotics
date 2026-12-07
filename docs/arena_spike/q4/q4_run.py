#!/usr/bin/env python3
"""Q4 box-side runner: one variant per process (CONTRACT 3.3).

    /isaac-sim/python.sh docs/arena_spike/q4/q4_run.py --variant NAME --spec-json '<json>' --attempts N --out-dir DIR

Two procedures:

* ``pick_pipeline`` (default) — the real Arena record path with the configured hold mode. Wraps
  ``scripts/arena_mimic_go2_arx5.py`` exactly as `docs/arena_spike/q3/q3_arena_run.py` does: patch
  ``rec._compose_env`` to apply the Q4 physics overrides between compose and ``gym.make``, run the read-back gate from
  ``q4_physics`` on the built env, install the Q3 contact probe, and let the recorder's own `_run_record` drive it.
* ``rung1_rigid`` — no IK action term, no planner; absolute joint targets (`q4_rigid.RigidRunner`).

Artefacts in ``DIR`` (names fixed by CONTRACT 3.3): ``trace.jsonl``, ``report.json``, ``physics_dump.json``,
``readback.json``, ``contact_normals.jsonl``, ``arm_error.jsonl``, ``stills/*.png``, ``run.log`` (written by the
launcher). The runner never writes ``summary.json``.

Exit codes: 0 ok; 3 read-back failed or a documented NOT RUN (mount_z/ik_mode unsupported, FK self-check refused);
4 build failed; anything else = crash.

Why not call `q3_arena_run.main` for the pick path: it installs the *Q3* read-back (`from q3_readback import ...`
inside its own closure, no hook) and would overwrite ``readback.json`` after the Q4 gate -- and `q4_readback` imports
`q3_readback`, so shadowing that module is not possible either. The seam used here is the one q3 published: its
module-level `STATE`, `apply_overrides`, `install_step_probe`, `physics_dump`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

Q4 = Path(__file__).resolve().parent
REPO = Q4.parents[2]
Q3 = REPO / "docs" / "arena_spike" / "q3"
for _path in (str(Q4), str(Q3), str(REPO)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import q4_rigid
import q4_trace

from policy.manipulation.go2_arx5_stack.waypoints import HOLD_MODES

MOUNT_Z_URDF = 0.07  # data/assets/go2_arx5/go2_arx5.urdf, arm_mount_joint origin xyz
PROCEDURES = ("pick_pipeline", "rung1_rigid", "lab_reference")
EXIT_OK, EXIT_NOT_RUN, EXIT_BUILD = 0, 3, 4
_EXIT_FN = None  # tests replace this to observe a documented refusal without killing pytest
_KIT_APP = None  # keep the SimulationApp alive: dropping the last reference closes Kit


def _write_json(path, doc) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=str))
    os.replace(tmp, path)


def _hard_exit(code: int) -> None:
    """Flush and exit. Kit cannot be shut down cleanly on this image (`_finish`,
    scripts/arena_mimic_go2_arx5.py:567-575), so every exit from the box path is a hard one."""
    if _EXIT_FN is not None:
        _EXIT_FN(code)
        raise SystemExit(code)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    os._exit(int(code))


def _runtime_spec(spec: dict) -> dict:
    """Drop the driver-only keys if a caller passes the full spec (q4_specs.runtime_spec is the normal path)."""
    drop = ("trials", "kind", "label", "attempts")
    return {k: v for k, v in dict(spec or {}).items() if k not in drop}


def unsupported_reason(spec: dict) -> str | None:
    """Documented NOT SUPPORTED cases, decided before any env is built (no spend on a knob we cannot apply)."""
    spec = spec or {}
    if spec.get("ik_mode") == "absolute":
        return ("NOT SUPPORTED: ik_mode=absolute -- Lab's DifferentialIKController has action_dim 7 for absolute "
                "pose commands (isaaclab/controllers/differential_ik.py:82-90) plus the 1-D binary gripper "
                "(BinaryJointPositionActionCfg), i.e. 8, while the recorder and the waypoint machine emit "
                "(pos3, rot3, gripper) = 7 (waypoints.py:28, emb.ACTION_DIM)")
    mount = spec.get("mount_z_m")
    if mount is not None and abs(float(mount) - MOUNT_Z_URDF) > 1e-9:
        return (f"NOT SUPPORTED: mount_z_m={mount} -- the arm mount is the fixed joint arm_mount_joint at "
                f"(0, 0, {MOUNT_Z_URDF}) baked into data/assets/go2_arx5/go2_arx5.urdf and the fused USD; PhysX "
                "fixed joints cannot be re-posed after the stage is built, so a different mount needs a rebuilt "
                "asset (q4phys). mount_z_m=0.07 is accepted because it is the baked value")
    if spec.get("procedure") == "lab_reference":
        return ("NOT AVAILABLE: lab_reference -- no unmodified Lab reference launcher is wired in (q4_specs."
                "lab_reference); Rung R is an uncovered case in the plan")
    if spec.get("hold") is not None and spec.get("hold") not in HOLD_MODES:
        return f"BAD SPEC: hold={spec.get('hold')!r} is not one of {HOLD_MODES}"
    if spec.get("procedure") not in (None, *PROCEDURES):
        return f"BAD SPEC: unknown procedure {spec.get('procedure')!r}"
    return None


def refuse(out_dir, reason: str, *, variant: str = "", spec: dict | None = None,
           extra: dict | None = None) -> int:
    """Write the refusal where the contract puts it (readback.json) and return exit 3."""
    doc = {"ok": False, "not_run": True, "reason": reason, "variant": variant,
           "requested": spec or {}, "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    doc.update(extra or {})
    _write_json(Path(out_dir) / "readback.json", doc)
    print(f"[q4] NOT RUN: {reason}", flush=True)
    return EXIT_NOT_RUN


# ---------------------------------------------------------------------------------------------------------
# shared env build (pick and rigid differ only in what happens after `gym.make`)
# ---------------------------------------------------------------------------------------------------------
def _recorder_args(args, spec: dict) -> list[str]:
    """argv for the recorder's own parser, so default filling happens in exactly one place."""
    hold = str(spec.get("hold", "as_run"))
    attempts = max(1, int(args.attempts))
    out = Path(args.out_dir)
    # num_demos = attempts so the recorder never stops early on a success (ACCEPT10 needs all 10 attempts); the
    # export goes to the variant directory instead of the repo default (data/demos/...).
    argv = ["record", "--headless", "--overwrite",
            "--pick_kind", args.pick_kind, "--pick_object", "dex_cube",
            "--num_demos", str(attempts), "--max_attempts", str(attempts),
            "--output", str(out / "demos.hdf5"),
            "--trace", str(out / "trace.jsonl"), "--trace-attempts", str(attempts),
            "--report", str(out / "report.json"),
            "--hold_mode", hold,
            "--lift_speed_m_s", str(float(spec.get("lift_speed_m_s", 0.10))),
            "--lift_speed_scale", str(float(spec.get("lift_speed_scale", 1.0))),
            "--settle_delay_s", str(float(spec.get("settle_delay_s", 0.0))),
            "--pick_center_dz", str(float(spec.get("pick_center_dz", 0.0) or 0.0))]
    if spec.get("stills", True):
        # Cameras are an AppLauncher flag: the recorder's rig is what turns them on. capture_attempts 0 keeps the
        # recorder from filming MP4s (video is a separate launch, PLAN section 7); the stills come from q4_stills.
        argv += ["--capture-dir", str(out / "stills_video"), "--capture-attempts", "0"]
    for key, flag in (("close_pause_steps", "--close_pause_steps"),
                      ("max_episode_steps", "--max_episode_steps"),
                      ("hover_height", "--hover_height"),
                      ("grasp_z_offset", "--grasp_z_offset"),
                      ("grasp_pitch_deg", "--grasp_pitch_deg"),
                      ("grasp_yaw_deg", "--grasp_yaw_deg"),
                      ("grasp_forward_offset_m", "--grasp_forward_offset_m")):
        if spec.get(key) is not None:
            argv += [flag, str(spec[key])]
    return argv


def _physics_module():
    """q4_physics when it exists (it does), q3's overrides + read-back as the documented fallback."""
    try:
        import q4_physics

        return q4_physics
    except Exception as exc:  # noqa: BLE001
        print(f"[q4] q4_physics unavailable ({type(exc).__name__}: {exc}); falling back to Q3 overrides/read-back",
              flush=True)
        return None


def _stage():
    try:
        import omni.usd

        return omni.usd.get_context().get_stage()
    except Exception as exc:  # noqa: BLE001 - the read-back reports the missing stage; it must not raise here
        print(f"[q4] no USD stage: {type(exc).__name__}: {exc}", flush=True)
        return None


def _readback_doc(env, spec: dict, variant: str, applied: dict, physics) -> dict:
    """Install the runtime knobs, then READ BACK from the built env/stage and verify (CONTRACT 3.2)."""
    if physics is None:
        import q3_readback

        stage = _stage()
        requested = dict(spec)
        if stage is None:
            return {"ok": False, "variant": variant, "requested": requested, "applied": applied,
                    "observed": {}, "failures": ["no USD stage"], "checks": [],
                    "source": "q3_readback (fallback)"}
        observed = q3_readback.observe(env, stage, requested_asset=str(spec.get("asset", "")))
        try:
            verdict = q3_readback.verify(requested, observed)
        except Exception as exc:  # noqa: BLE001 - q3 verify raises on a mismatch
            verdict = {"ok": False, "failures": [str(exc)], "checks": []}
        doc = {"ok": bool(verdict.get("ok")), "variant": variant, "requested": requested, "applied": applied,
               "observed": observed, **verdict}
        doc["source"] = "q3_readback (fallback)"
        return doc
    stage = _stage()
    install = physics.install_runtime_physics(env, spec)
    observed = physics.observe_physics(env, stage, spec)
    verdict = physics.verify_physics(spec, observed)
    doc = {"ok": bool(verdict.get("ok")), "variant": variant, "requested": spec, "applied": applied,
           "install": install, "observed": observed, **verdict, "source": "q4_physics"}
    return doc


def _cube_key(env, spec: dict) -> str:
    return q4_rigid.pick_key(env, spec)


def stills_labels_for(previous, phase: str) -> tuple[str, ...]:
    """Phase boundaries -> still labels, read off the trace row stream (one row per control step).

    The row's ``phase`` is the phase whose action was just applied, so the first ``close`` row is the moment the
    gripper starts closing (pregrasp), the first non-close row after a close row is the end of the close, and the
    first non-lift row after a lift row is the top of the lift.
    """
    if phase == "close" and previous != "close":
        return ("pregrasp",)
    if previous == "close" and phase != "close":
        return ("close_end",)
    if previous == "lift" and phase != "lift":
        return ("lift_top",)
    return ()


# ---------------------------------------------------------------------------------------------------------
# rung 1
# ---------------------------------------------------------------------------------------------------------
def run_rigid(args, spec: dict, out: Path, *, build=None, runner_cls=None, physics=None,
              stills_factory=None, probe_factory=None) -> int:
    physics = physics if physics is not None else _physics_module()
    runner_cls = runner_cls or q4_rigid.RigidRunner
    build = build or _build_env_rigid
    _write_json(out / "report.json", {"variant": args.variant, "procedure": "rung1_rigid", "status": "starting",
                                      "requested": spec, "attempts_requested": max(1, args.attempts)})
    try:
        env, applied = build(args, spec, out, physics)
    except BaseException as exc:  # noqa: BLE001 - a build failure is exit 4
        traceback.print_exc()
        _write_json(out / "report.json", {"variant": args.variant, "procedure": "rung1_rigid", "status": "build_failed",
                                          "error": f"{type(exc).__name__}: {exc}",
                                          "traceback": traceback.format_exc()})
        return EXIT_BUILD
    doc = _readback_doc(env, spec, args.variant, applied, physics)
    if spec.get("mount_z_m") is not None and abs(float(spec["mount_z_m"]) - MOUNT_Z_URDF) <= 1e-9:
        doc["mount_z_m"] = {"requested": float(spec["mount_z_m"]), "baked_urdf": MOUNT_Z_URDF,
                            "note": "accepted: equals the baked value"}
    _write_json(out / "readback.json", doc)
    if not doc["ok"]:
        print(f"[q4] READ-BACK FAILED: {doc.get('failures')}", flush=True)
        _write_json(out / "report.json", {"variant": args.variant, "procedure": "rung1_rigid",
                                          "status": "readback_failed", "readback": doc.get("failures", [])})
        return EXIT_NOT_RUN

    import q3_arena_run

    try:
        _write_json(out / "physics_dump.json", q3_arena_run.physics_dump(env, applied))
    except BaseException as exc:  # noqa: BLE001 - the dump is evidence, never a gate
        _write_json(out / "physics_dump.json", {"error": f"{type(exc).__name__}: {exc}", "applied": applied})
    writer = q4_trace.TraceWriter(out / "trace.jsonl", out / "arm_error.jsonl", out / "contact_normals.jsonl")
    if stills_factory is None:
        try:
            from q4_stills import StillsRecorder

            stills_factory = StillsRecorder
        except Exception as exc:  # noqa: BLE001 - stills are optional evidence
            print(f"[q4] stills unavailable: {type(exc).__name__}: {exc}", flush=True)
    probe = None
    net = None
    if probe_factory is not None:
        probe, net = probe_factory(env, _cube_key(env, spec))
    else:
        try:
            import q3_contacts

            probe = q3_contacts.PadCubeContacts(env, _cube_key(env, spec))
            net = q3_contacts.cube_net_force
        except Exception as exc:  # noqa: BLE001 - contact logging must never fail a trial
            print(f"[q4] contact probe unavailable: {type(exc).__name__}: {exc}", flush=True)
    runner = runner_cls(env, spec, writer, out_dir=out, attempts=max(1, args.attempts), variant=args.variant,
                        stills_factory=stills_factory, contact_probe=probe, cube_net_force_fn=net)
    report = runner.run()
    report["readback_ok"] = True
    _write_json(out / "report.json", report)
    print(f"[q4] rigid done: attempts_done={report.get('attempts_done')} status={report.get('status')}", flush=True)
    if report.get("status") == "not_run":
        return EXIT_NOT_RUN
    if report.get("attempts_done", 0) == 0:
        return EXIT_BUILD
    return EXIT_OK


def _build_env_rigid(args, spec: dict, out: Path, physics):
    """The real build: Arena compose, Q4 overrides, gym.make. Runs only on the box."""
    import gymnasium as gym
    import q3_arena_run

    import scripts.arena_mimic_go2_arx5 as rec

    asset = physics.asset_for(spec) if physics is not None else str(spec.get("asset", ""))
    if asset:
        os.environ["CERBERUS_GO2_ARX5_USD"] = asset
        os.environ["CERBERUS_FUSED_USD"] = asset
    rec_args = rec.build_parser().parse_args(_recorder_args(args, spec))
    if spec.get("stills", True):
        rec_args.capture_dir = str(Path(out) / "stills_video")  # camera enable flag for _launch_app only
    plan = rec.resolve_plan(rec_args)
    rec.registry.get_backend(rec.BACKEND).prepare_scene_env(plan["scene_id"])
    global _KIT_APP
    _KIT_APP = rec._launch_app(rec_args)  # module-level: the app must outlive this function
    rec._purge_leaked_isaaclab_assets()
    rec.registry.get_backend(rec.BACKEND).register_embodiment(rec.GO2_ARX5_EMBODIMENT)
    name, env_cfg, _kwargs = rec._compose_env(rec_args, mimic=True)
    if os.environ.get("CERBERUS_NEWTON_ACTUATORS", "").lower() in ("off", "0", "false"):
        env_cfg.sim.use_newton_actuators = False  # same switch as scripts/arena_mimic_go2_arx5.py:1150-1157
    if physics is not None:
        applied = physics.apply_physics_overrides(env_cfg, spec)
    else:
        applied = q3_arena_run.apply_overrides(env_cfg, spec)
    print(f"[q4] overrides applied: {json.dumps(applied)[:800]}", flush=True)
    env = gym.make(name, cfg=env_cfg)
    return env.unwrapped, applied


# ---------------------------------------------------------------------------------------------------------
# pick pipeline
# ---------------------------------------------------------------------------------------------------------
def run_pick(args, spec: dict, out: Path, *, physics=None) -> int:
    """The real Arena record path with the configured hold mode and the Q4 gates. Hard-exits through the recorder."""
    physics = physics if physics is not None else _physics_module()
    import gymnasium as gym
    import q3_arena_run

    import scripts.arena_mimic_go2_arx5 as rec

    asset = physics.asset_for(spec) if physics is not None else str(spec.get("asset", ""))
    # The recorder resolves the USD path at import time (go2_arx5_cfg builds its cfgs at module scope).
    if asset:
        os.environ["CERBERUS_GO2_ARX5_USD"] = asset
        os.environ["CERBERUS_FUSED_USD"] = asset

    rec.TRACE_META = {"procedure": "pick_pipeline", "variant": args.variant,
                      "hold_mode": str(spec.get("hold", "as_run"))}
    out.mkdir(parents=True, exist_ok=True)
    trace_path = out / "trace.jsonl"
    readback_path = out / "readback.json"
    _write_json(out / "report.json", {"variant": args.variant, "procedure": "pick_pipeline", "status": "starting",
                                      "requested": spec})

    state: dict = {"applied": {}, "gate": None}
    original_compose = rec._compose_env

    def compose_with_q4(rec_args, mimic):
        name, env_cfg, env_kwargs = original_compose(rec_args, mimic)
        try:
            if physics is not None:
                state["applied"] = physics.apply_physics_overrides(env_cfg, spec)
            else:
                state["applied"] = q3_arena_run.apply_overrides(env_cfg, spec)
        except BaseException as exc:  # noqa: BLE001 - a knob that cannot be applied is a build failure
            _write_json(out / "report.json", {"variant": args.variant, "procedure": "pick_pipeline",
                                              "status": "build_failed",
                                              "error": f"{type(exc).__name__}: {exc}",
                                              "traceback": traceback.format_exc()})
            _hard_exit(EXIT_BUILD)
        print(f"[q4] overrides applied: {json.dumps(state['applied'])[:800]}", flush=True)
        return name, env_cfg, env_kwargs

    rec._compose_env = compose_with_q4

    original_make = gym.make

    def make_with_gate(*a, **k):
        try:
            wrapped = original_make(*a, **k)
        except BaseException as exc:  # noqa: BLE001 - build failure
            _write_json(out / "report.json", {"variant": args.variant, "procedure": "pick_pipeline",
                                              "status": "build_failed",
                                              "error": f"{type(exc).__name__}: {exc}",
                                              "traceback": traceback.format_exc()})
            _hard_exit(EXIT_BUILD)
        env = wrapped.unwrapped
        state["env"] = env
        try:
            doc = _readback_doc(env, spec, args.variant, state["applied"], physics)
        except BaseException as exc:  # noqa: BLE001 - an observer that cannot read is a failed gate, never a pass
            doc = {"ok": False, "variant": args.variant, "requested": spec, "observed": {},
                   "error": f"{type(exc).__name__}: {exc}", "failures": ["read-back observer raised"]}
        _write_json(readback_path, doc)
        state["gate"] = doc
        if not doc.get("ok"):
            print(f"[q4] READ-BACK FAILED: {doc.get('failures')}", flush=True)
            _write_json(out / "report.json", {"variant": args.variant, "procedure": "pick_pipeline",
                                              "status": "readback_failed", "readback": doc.get("failures", [])})
            _hard_exit(EXIT_NOT_RUN)
        cube_key = _cube_key(env, spec)
        try:
            import q3_arena_run as _q3

            _q3.STATE["contact_path"] = str(out / "contact_normals.jsonl")
            Path(_q3.STATE["contact_path"]).write_text("")
            _q3.install_step_probe(env, cube_key)
        except BaseException as exc:  # noqa: BLE001 - the probe must never block the run
            print(f"[q4] contact probe install failed: {type(exc).__name__}: {exc}", flush=True)
        try:
            cube_edge = (doc.get("observed", {}).get("cube") or {}).get("edge_m")
            if cube_edge:
                env._probe_cube_edge_m = float(cube_edge)
            _write_json(out / "physics_dump.json", q3_arena_run.physics_dump(env, state["applied"]))
        except BaseException as exc:  # noqa: BLE001
            print(f"[q4] physics dump failed: {type(exc).__name__}: {exc}", flush=True)
        return wrapped

    gym.make = make_with_gate

    arm_error_path = out / "arm_error.jsonl"
    arm_error_path.write_text("")
    original_trace_row = rec._trace_row
    stills_by_attempt: dict = {}
    prev_phase: dict = {}
    stills_factory = None
    if spec.get("stills", True):
        try:
            from q4_stills import StillsRecorder

            stills_factory = StillsRecorder
        except Exception as exc:  # noqa: BLE001 - stills are optional evidence
            print(f"[q4] stills unavailable: {type(exc).__name__}: {exc}", flush=True)

    def _capture(attempt: int, label: str) -> None:
        if stills_factory is None or state.get("env") is None:
            return
        recorder = stills_by_attempt.get(attempt)
        if recorder is None:
            try:
                recorder = stills_by_attempt[attempt] = stills_factory(state["env"], out, attempt)
            except BaseException as exc:  # noqa: BLE001 - a stills failure must never stop a trial
                print(f"[q4] stills recorder failed: {type(exc).__name__}: {exc}", flush=True)
                return
        recorder.capture(label)

    def trace_row_with_q4(**kwargs):
        row = original_trace_row(**kwargs)
        if stills_factory is not None:
            # Phase boundaries read off the row stream (the row carries the phase the action was computed for):
            # first close row = pregrasp, leaving close = close_end, leaving lift = lift_top.
            attempt = int(row.get("attempt", 0) or 0)
            phase = str(row.get("phase", ""))
            for label in stills_labels_for(prev_phase.get(attempt), phase):
                _capture(attempt, label)
            prev_phase[attempt] = phase
        sample = q3_arena_run.STATE.get("sample") or {}
        if sample:  # the Q3 probe merge (q3_arena_run.py:471-479), reused through its published STATE seam
            row["arm_joint_tracking_err_rad"] = sample.get("arm_joint_tracking")
            row["pad_cube_contacts"] = sample.get("pad_cube_contacts")
            row["cube_net_force_w"] = sample.get("cube_net_force")
            row["control_step"] = sample.get("step")
            with arm_error_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(q4_trace.arm_error_row(
                    attempt=int(row.get("attempt", 0) or 0), step=int(row.get("step", 0) or 0),
                    phase=str(row.get("phase", "")), hold_mode=str(row.get("hold_mode", "")),
                    arm_joint_tracking=row.get("arm_joint_tracking_err_rad"),
                    action_pos=row.get("arm_action_pos"), action_rot=row.get("arm_action_rot"),
                    target_pose=row.get("target_pose"), command_delta=row.get("command_delta"),
                    variant=str(row.get("variant", "")))) + "\n")
        return row

    rec._trace_row = trace_row_with_q4

    rec_argv = _recorder_args(args, spec)
    print(f"[q4] recorder argv: {' '.join(rec_argv)}", flush=True)
    rc = rec.main(rec_argv)
    # Only reached when the recorder returns (CPU fakes / a run whose _finish was patched out).
    if state["gate"] is not None and not state["gate"].get("ok"):
        return EXIT_NOT_RUN
    return EXIT_OK if rc in (0, None) else int(rc)


# ---------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Q4 box-side runner (one variant per process)")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--spec-json", default="{}")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pick-kind", default="arena")
    ap.add_argument("--procedure", default=None, help="override spec['procedure'] (diagnostics only)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    spec = _runtime_spec(json.loads(args.spec_json or "{}"))
    if args.procedure:
        spec["procedure"] = args.procedure
    procedure = spec.get("procedure", "pick_pipeline")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reason = unsupported_reason(spec)
    if reason:
        return refuse(out, reason, variant=args.variant, spec=spec)
    try:
        if procedure == "rung1_rigid":
            return run_rigid(args, spec, out)
        if procedure == "pick_pipeline":
            return run_pick(args, spec, out)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - anything else is a crash; leave a report
        traceback.print_exc()
        _write_json(out / "report.json", {"variant": args.variant, "procedure": procedure, "status": "crash",
                                          "error": f"{type(exc).__name__}: {exc}",
                                          "traceback": traceback.format_exc()})
        return EXIT_BUILD
    return refuse(out, f"BAD SPEC: unknown procedure {procedure!r}", variant=args.variant, spec=spec)


if __name__ == "__main__":
    raise SystemExit(main())
