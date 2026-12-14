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
EXIT_OK, EXIT_NOT_RUN, EXIT_BUILD, EXIT_BAD_SPEC = 0, 3, 4, 2
ROBOT_SCENE_KEY = "robot"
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


def exit_code_for(reason: str | None) -> int:
    """A malformed spec is a driver bug (exit 2); a legitimate refusal is NOT RUN (exit 3). Review L5."""
    return EXIT_BAD_SPEC if (reason or "").startswith("BAD SPEC:") else EXIT_NOT_RUN


def seed_random_and_torch(seed: int, torch_module=None) -> dict:
    """The recorder's seeding for the rigid path too (review M1): `random` for the reset events, torch for the rest."""
    import random

    random.seed(seed)
    torch_module = torch_module if torch_module is not None else q4_rigid._import_torch()
    if torch_module is not None:
        torch_module.manual_seed(seed)
    return {"seed": int(seed), "torch": torch_module is not None}


def arm_tracking_from_env(env, joint_names=None) -> dict:
    """Arm joint error read straight from the articulation (review L4 fallback when the Q3 probe is missing)."""
    names = list(joint_names or ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"])
    try:
        robot = env.scene[ROBOT_SCENE_KEY]
        ids, _ = robot.find_joints(names, preserve_order=True)
        ids = [int(i) for i in q4_rigid.to_list(ids)]
        pos = q4_rigid.to_list(robot.data.joint_pos)
        target = q4_rigid.to_list(robot.data.joint_pos_target)
        pos = pos[0] if pos and isinstance(pos[0], (list, tuple)) else pos
        target = target[0] if target and isinstance(target[0], (list, tuple)) else target
        err = [float(pos[i]) - float(target[i]) for i in ids]
        return {"per_joint_rad": [round(e, 5) for e in err],
                "max_abs_rad": round(max(abs(e) for e in err), 5) if err else None,
                "source": "direct"}
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        return {"error": f"{type(exc).__name__}: {exc}", "source": "direct"}


def _asset_check(spec: dict) -> str | None:
    """M6: a missing USD or URDF must be a NOT RUN before any Kit launch, not a build failure."""
    physics = _physics_module()
    if physics is not None:
        try:
            path = Path(physics.asset_for(spec))
        except Exception as exc:  # noqa: BLE001 - an unknown asset key is a bad spec
            return f"BAD SPEC: asset {spec.get('asset')!r} has no build ({exc})"
        if not path.is_file():
            return f"NOT SUPPORTED: USD asset missing at {path} (ship it with the box; BOX_HANDOFF_Q4.md section 2)"
    if (spec or {}).get("procedure") == "rung1_rigid":
        urdf = Path((spec or {}).get("urdf_path") or q4_rigid.kin.DEFAULT_URDF)
        if not urdf.is_file():
            return f"NOT SUPPORTED: URDF missing at {urdf} (rung 1 solves IK from it)"
    return None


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
    return _asset_check(spec)


def refuse(out_dir, reason: str, *, variant: str = "", spec: dict | None = None,
           extra: dict | None = None) -> int:
    """Write the refusal where the contract puts it (readback.json); exit 3, or 2 for a malformed spec (L5)."""
    doc = {"ok": False, "not_run": True, "reason": reason, "variant": variant,
           "requested": spec or {}, "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    doc.update(extra or {})
    _write_json(Path(out_dir) / "readback.json", doc)
    print(f"[q4] NOT RUN: {reason}", flush=True)
    return exit_code_for(reason)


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
    capture_dir = spec.get("capture_dir")
    if capture_dir:
        # PLAN section 7 video launch (q4_video.py): one attempt, close-up + wide view, slowed later. The recorder
        # writes <capture_dir>/attempt_XX.mp4 and the still_*.png files q4_video uploads.
        argv += ["--capture-dir", str(capture_dir), "--capture-attempts", str(attempts),
                 "--capture-every", str(int(spec.get("capture_every", 3))),
                 "--capture-fps", str(int(spec.get("capture_fps", 10)))]
    elif spec.get("stills", True):
        # Cameras are an AppLauncher flag: the recorder's rig is what turns them on. capture_attempts 0 keeps the
        # recorder from filming MP4s; the stills come from q4_stills (one rig per run, review M3).
        argv += ["--capture-dir", str(out / "stills_video"), "--capture-attempts", "0"]
    for key, flag in (("seed", "--seed"),
                      ("close_pause_steps", "--close_pause_steps"),
                      ("max_episode_steps", "--max_episode_steps"),
                      ("hover_height", "--hover_height"),
                      ("grasp_z_offset", "--grasp_z_offset"),
                      ("grasp_pitch_deg", "--grasp_pitch_deg"),
                      ("grasp_yaw_deg", "--grasp_yaw_deg"),
                      ("grasp_forward_offset_m", "--grasp_forward_offset_m"),
                      ("place_forward_offset_m", "--place_forward_offset_m"),
                      ("place_rot_tol", "--place_rot_tol"),
                      ("place_hold_steps", "--place_hold_steps"),
                      ("descend_place_speed_scale", "--descend_place_speed_scale")):
        if spec.get(key) is not None:
            argv += [flag, str(spec[key])]
    # Q5: the configured sensor rig and its proof capture (off unless the spec asks; `stills` false keeps the
    # q4 capture rig out of the way so only these cameras exist).
    if spec.get("enable_cameras"):
        argv.append("--enable_cameras")
    for key, flag in (("camera_mode", "--camera_mode"),
                      ("camera_resolution", "--camera_resolution"),
                      ("camera_randomization", "--camera_randomization"),
                      ("camera_proof_dir", "--camera-proof-dir"),
                      ("camera_proof_ring", "--camera-proof-ring")):
        if spec.get(key) not in (None, ""):
            argv += [flag, str(spec[key])]
    if spec.get("debug_closeup_camera"):
        argv.append("--debug_closeup_camera")
        if spec.get("debug_closeup_resolution") is not None:
            argv += ["--debug_closeup_resolution", str(int(spec["debug_closeup_resolution"]))]
    if spec.get("no_stills"):
        argv.append("--no-stills")
    if spec.get("export_all"):
        argv.append("--export_all")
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


def attempt_video_class():
    """`q3_capture.StillsVideo` with the attempt index in its PNG names (review N4).

    The recorder (and my rigid factory) writes `attempt_XX.mp4`; `StillsVideo.close` writes `still_NNN.png` with no
    attempt, so a multi-attempt video run kept only the last attempt's stills. The attempt is read back from the MP4
    name, which the recorder chooses, so no signature changes.
    """
    import re

    import q3_capture

    class AttemptVideo(q3_capture.StillsVideo):
        def __init__(self, path, fps):
            super().__init__(path, fps)
            match = re.search(r"attempt_(\d+)", Path(path).stem)
            self.attempt = int(match.group(1)) if match else 0

        def close(self):
            super().close()
            renamed = []
            for still in self.stills:
                src = Path(still)
                tail = src.stem.split("_")[-1] if src.stem.split("_")[-1].isdigit() else "000"
                dst = src.with_name(f"still_{self.attempt:02d}_{tail}.png")
                try:
                    src.replace(dst)
                    renamed.append(str(dst))
                except OSError:
                    renamed.append(str(src))
            self.stills = renamed

    return AttemptVideo


class _NullStills:
    def capture(self, label):
        return {"ok": False, "skipped": True, "reason": "stills unavailable", "label": label}

    def summary(self):
        return {"enabled": False, "captured": [], "errors": []}


class SharedStills:
    """ONE camera rig for the whole run (review M3); the attempt number only changes the PNG filename."""

    def __init__(self, factory):
        self.factory = factory
        self.recorder = None
        self.error = None

    def __call__(self, env, out_dir, attempt):
        if self.recorder is None:
            try:
                self.recorder = self.factory(env, out_dir, attempt)
            except BaseException as exc:  # noqa: BLE001 - stills must never cost a trial
                self.error = f"{type(exc).__name__}: {exc}"
                return _NullStills()
        self.recorder.attempt = int(attempt)
        return self.recorder

    def summary(self):
        if self.recorder is None:
            return {"enabled": True, "captured": [], "errors": [{"error": self.error}] if self.error else []}
        try:
            return self.recorder.summary()
        except BaseException as exc:  # noqa: BLE001
            return {"enabled": True, "error": f"{type(exc).__name__}: {exc}"}


def _stills_factory():
    try:
        from q4_stills import StillsRecorder

        return SharedStills(StillsRecorder)
    except Exception as exc:  # noqa: BLE001 - stills are optional evidence
        print(f"[q4] stills unavailable: {type(exc).__name__}: {exc}", flush=True)
        return None


def _video_factory(spec: dict, out: Path, env, opts):
    """PLAN section 7 capture for the rigid procedure: one MP4 + first/middle/last PNGs per attempt.

    The same rig q3_video uses (`q3_capture.build_rig`: close side view + wide view, stacked; `single` after an RTX
    OOM), built ONCE per run. Returns ``None`` when no ``capture_dir`` was requested.
    """
    capture_dir = spec.get("capture_dir")
    if not capture_dir:
        return None
    try:
        import q3_capture
    except Exception as exc:  # noqa: BLE001 - capture is evidence, never a gate
        print(f"[q4] capture unavailable: {type(exc).__name__}: {exc}", flush=True)
        return None
    width = int(spec.get("capture_width", 640))
    height = int(spec.get("capture_height", 360))
    single = bool(spec.get("capture_single", False))
    fps = int(spec.get("capture_fps", 10))
    video_cls = attempt_video_class()  # N4: attempt-prefixed stills
    rig_cache: dict = {}

    def factory(index: int):
        rig = rig_cache.get("rig")
        if rig is None:
            rig = rig_cache["rig"] = q3_capture.build_rig(env, opts, width=width, height=height, single=single)
        writer = video_cls(Path(capture_dir) / f"attempt_{int(index):02d}.mp4", fps)
        return writer, (lambda: rig.capture("work"))

    return factory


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
        built = build(args, spec, out, physics)
    except BaseException as exc:  # noqa: BLE001 - a build failure is exit 4
        traceback.print_exc()
        _write_json(out / "report.json", {"variant": args.variant, "procedure": "rung1_rigid", "status": "build_failed",
                                          "error": f"{type(exc).__name__}: {exc}",
                                          "reason": f"build failed: {type(exc).__name__}: {exc}",
                                          "traceback": traceback.format_exc()})
        return EXIT_BUILD
    env, applied = built[0], built[1]
    opts = built[2] if len(built) > 2 else None
    try:  # L3: an observer that raises is a FAILED gate (exit 3), never a build failure (exit 4)
        doc = _readback_doc(env, spec, args.variant, applied, physics)
    except BaseException as exc:  # noqa: BLE001
        doc = {"ok": False, "variant": args.variant, "requested": spec, "observed": {},
               "error": f"{type(exc).__name__}: {exc}",
               "failures": ["read-back observer raised"], "checks": []}
    if spec.get("mount_z_m") is not None and abs(float(spec["mount_z_m"]) - MOUNT_Z_URDF) <= 1e-9:
        doc["mount_z_m"] = {"requested": float(spec["mount_z_m"]), "baked_urdf": MOUNT_Z_URDF,
                            "note": "accepted: equals the baked value"}
    # N10: the offset tolerance in force for this variant, in the read-back document as well as report.json
    doc["offset_tol_mm"] = float(spec.get("offset_tol_mm", 8.0))
    _write_json(out / "readback.json", doc)
    if not doc["ok"]:
        print(f"[q4] READ-BACK FAILED: {doc.get('failures')}", flush=True)
        reason = "read-back failed: " + "; ".join(str(f) for f in (doc.get("failures") or ["unknown"]))
        _write_json(out / "report.json", {"variant": args.variant, "procedure": "rung1_rigid",
                                          "status": "readback_failed", "reason": reason,
                                          "readback": doc.get("failures", [])})
        return EXIT_NOT_RUN

    import q3_arena_run

    try:
        _write_json(out / "physics_dump.json", q3_arena_run.physics_dump(env, applied))
    except BaseException as exc:  # noqa: BLE001 - the dump is evidence, never a gate
        _write_json(out / "physics_dump.json", {"error": f"{type(exc).__name__}: {exc}", "applied": applied})
    writer = q4_trace.TraceWriter(out / "trace.jsonl", out / "arm_error.jsonl", out / "contact_normals.jsonl")
    if stills_factory is None and not spec.get("capture_dir"):
        # The video launch writes its own first/middle/last PNGs (q3_capture.StillsVideo); a second, stills-only rig
        # would double the camera count in the one launch where VRAM is already the retry risk.
        stills_factory = _stills_factory()
    video_factory = _video_factory(spec, out, env, opts)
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
                        stills_factory=stills_factory, contact_probe=probe, cube_net_force_fn=net,
                        video_factory=video_factory,
                        capture_every=int(spec.get("capture_every", 3)))
    if getattr(runner, "write_kind", None) == "list":
        # N5: torch missing would send Python lists to Lab's joint writes (the pass-1 C1 defect). Refuse instead.
        reason = ("NOT SUPPORTED: torch is unavailable, so absolute joint writes would be Python lists instead of "
                  "float32 tensors on env.device (review C1/N5)")
        doc.update({"ok": False, "not_run": True, "reason": reason})
        _write_json(out / "readback.json", doc)
        _write_json(out / "report.json", {"variant": args.variant, "procedure": "rung1_rigid",
                                          "status": "not_run", "reason": reason,
                                          "attempts_requested": max(1, args.attempts), "attempts_done": 0})
        print(f"[q4] NOT RUN: {reason}", flush=True)
        return EXIT_NOT_RUN
    report = runner.run()
    report["readback_ok"] = True
    report["attempts_requested"] = max(1, args.attempts)
    report["capture"] = {"dir": str(spec.get("capture_dir") or ""), "wanted": bool(spec.get("capture_dir"))}
    if probe is None:
        report.setdefault("metrics", {})["contact_probe"] = "unavailable"
    _write_json(out / "report.json", report)
    print(f"[q4] rigid done: attempts_done={report.get('attempts_done')} status={report.get('status')}", flush=True)
    if report.get("status") == "error":
        return EXIT_BUILD  # a crash inside an attempt is a failed run, even if earlier attempts completed
    if report.get("status") == "not_run":
        return EXIT_NOT_RUN
    if report.get("attempts_done", 0) == 0:
        return EXIT_BUILD
    return EXIT_OK


def _build_env_rigid(args, spec: dict, out: Path, physics):
    """The real build: Arena compose, Q4 overrides, gym.make. Runs only on the box."""
    # M5: the USD path must be in the environment BEFORE the recorder is imported — go2_arx5_cfg builds its module-level
    # articulation cfgs at import and resolves the fused USD then (the same failure q3 hit, q3_arena_run.py:266-274).
    asset = physics.asset_for(spec) if physics is not None else str(spec.get("asset", ""))
    if asset:
        os.environ["CERBERUS_GO2_ARX5_USD"] = asset
        os.environ["CERBERUS_FUSED_USD"] = asset
    import gymnasium as gym
    import q3_arena_run

    import scripts.arena_mimic_go2_arx5 as rec

    rec_args = rec.build_parser().parse_args(_recorder_args(args, spec))
    if spec.get("capture_dir") or spec.get("stills", True):
        # AppLauncher(enable_cameras=True) is keyed off capture_dir (`_launch_app`, arena_mimic:682); for the rigid
        # procedure nothing else reads it, so both stills and video need it set.
        rec_args.capture_dir = str(spec.get("capture_dir") or Path(out) / "stills_video")
    seed_random_and_torch(int(getattr(rec_args, "seed", 1)))  # M1: the rig must repeat the pick path's poses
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
    return env.unwrapped, applied, rec.emb.options_from_namespace(rec_args)


# ---------------------------------------------------------------------------------------------------------
# pick pipeline
# ---------------------------------------------------------------------------------------------------------
def run_pick(args, spec: dict, out: Path, *, physics=None) -> int:
    """The real Arena record path with the configured hold mode and the Q4 gates. Hard-exits through the recorder."""
    physics = physics if physics is not None else _physics_module()
    # M5: the USD path must be in the environment BEFORE the recorder import (go2_arx5_cfg resolves it at module scope;
    # the measured failure is recorded in q3_arena_run.py:266-274). The cfg-level override still runs as well.
    asset = physics.asset_for(spec) if physics is not None else str(spec.get("asset", ""))
    if asset:
        os.environ["CERBERUS_GO2_ARX5_USD"] = asset
        os.environ["CERBERUS_FUSED_USD"] = asset
    import gymnasium as gym
    import q3_arena_run

    import scripts.arena_mimic_go2_arx5 as rec

    rec.TRACE_META = {"procedure": "pick_pipeline", "variant": args.variant,
                      "hold_mode": str(spec.get("hold", "as_run"))}
    out.mkdir(parents=True, exist_ok=True)
    trace_path = out / "trace.jsonl"
    readback_path = out / "readback.json"
    _write_json(out / "report.json", {"variant": args.variant, "procedure": "pick_pipeline", "status": "starting",
                                      "requested": spec})

    state: dict = {"applied": {}, "gate": None, "env": None, "probe_error": None, "capture": {},
                   "diagnostics": {"procedure": "pick_pipeline", "variant": args.variant,
                                   "hold": str(spec.get("hold", "as_run")),
                                   # N14: the applied offset and the fact that nothing clamps it
                                   "pick_center_dz": float(spec.get("pick_center_dz", 0.0) or 0.0),
                                   "pick_center_dz_clamp": "none (applied verbatim to the grasp target z)"}}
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
                                              "status": "readback_failed",
                                              "reason": "read-back failed: "
                                                        + "; ".join(str(f) for f in (doc.get("failures") or ["unknown"])),
                                              "readback": doc.get("failures", [])})
            _hard_exit(EXIT_NOT_RUN)
        cube_key = _cube_key(env, spec)
        try:
            import q3_arena_run as _q3

            _q3.STATE["contact_path"] = str(out / "contact_normals.jsonl")
            Path(_q3.STATE["contact_path"]).write_text("")
            _q3.install_step_probe(env, cube_key)
        except BaseException as exc:  # noqa: BLE001 - the probe must never block the run
            state["probe_error"] = f"{type(exc).__name__}: {exc}"
            state["diagnostics"]["contact_probe"] = state["probe_error"]
            print(f"[q4] contact probe install failed: {state['probe_error']}", flush=True)
        else:
            state["diagnostics"]["contact_probe"] = "installed"
        try:
            cube_edge = (doc.get("observed", {}).get("cube") or {}).get("edge_m")
            if cube_edge:
                env._probe_cube_edge_m = float(cube_edge)
            _write_json(out / "physics_dump.json", q3_arena_run.physics_dump(env, state["applied"]))
        except BaseException as exc:  # noqa: BLE001
            state["diagnostics"]["physics_dump_error"] = f"{type(exc).__name__}: {exc}"
            print(f"[q4] physics dump failed: {state['diagnostics']['physics_dump_error']}", flush=True)
        return wrapped

    gym.make = make_with_gate

    # --- capture (H5) / stills (M3) ---------------------------------------------------------------------
    capture_dir = spec.get("capture_dir")
    # One camera ownership per launch: the video rig already saves first/middle/last PNGs, so a video run does not
    # also build the stills rig (VRAM; see DECISIONS).
    stills = _stills_factory() if (spec.get("stills", True) and not capture_dir) else None
    if capture_dir or stills is not None:
        import q3_capture

        width = int(spec.get("capture_width", 640))
        height = int(spec.get("capture_height", 360))
        single = bool(spec.get("capture_single", False))

        def make_capture_rig(env, opts):
            if not capture_dir:
                # Cameras are on for the stills only: do not build a second rig that films nothing. Neutral text:
                # the recorder prints this verbatim (review N6).
                return None, "not used (stills-only run: q4_stills owns the cameras)"
            try:
                return q3_capture.build_rig(env, opts, width=width, height=height, single=single), None
            except BaseException as exc:  # noqa: BLE001 - capture is evidence, never a gate
                state["capture"] = {"error": f"{type(exc).__name__}: {exc}"}
                return None, state["capture"]["error"]

        rec._make_capture_rig = make_capture_rig
        rec._AttemptVideo = attempt_video_class()  # N4
        state["capture"] = {"dir": str(capture_dir or ""), "width": width, "height": height,
                           "single": single, "fps": int(spec.get("capture_fps", 10))}
        state["diagnostics"]["capture"] = state["capture"]

    original_write_report = rec._write_report

    def write_report_with_q4(path, report):
        """L4: the runner's own diagnostics ride along in the recorder's report.json (probe/capture/dump failures)."""
        try:
            report.setdefault("metrics", {})["q4"] = dict(state["diagnostics"])
        except BaseException:  # noqa: BLE001 - never block the report
            pass
        return original_write_report(path, report)

    rec._write_report = write_report_with_q4

    arm_error_path = out / "arm_error.jsonl"
    arm_error_path.write_text("")
    original_trace_row = rec._trace_row
    prev_phase: dict = {}

    def _capture(attempt: int, label: str) -> None:
        if stills is None or state.get("env") is None:
            return
        try:  # one rig per run (M3): SharedStills sets .attempt for the filename
            stills(state["env"], out, attempt).capture(label)
        except BaseException as exc:  # noqa: BLE001 - a stills failure must never stop a trial
            state["diagnostics"]["stills_error"] = f"{type(exc).__name__}: {exc}"

    def trace_row_with_q4(**kwargs):
        row = original_trace_row(**kwargs)
        if stills is not None:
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
            contacts = sample.get("pad_cube_contacts") or {}
            row["pad_cube_contacts"] = contacts
            row["cube_net_force_w"] = sample.get("cube_net_force")
            row["control_step"] = sample.get("step")
            if contacts.get("available"):
                per_pad = []
                for pair in contacts.get("pairs") or []:
                    value = pair.get("normal_force_sum_n")
                    if value is None:
                        value = sum(abs(float(v)) for v in (pair.get("force_n") or []))
                    per_pad.append(round(float(value), 4))
                row["contact_normal_force_n"] = per_pad if per_pad else None
                row["contact_normal_force_total_n"] = round(sum(per_pad), 4) if per_pad else None
                row["contact_status"] = "ok" if per_pad else "unavailable: no pads in contact view"
            else:
                row["contact_normal_force_n"] = None
                row["contact_normal_force_total_n"] = None
                row["contact_status"] = contacts.get("error") or "unavailable: contact probe error"
        if row.get("arm_joint_tracking_err_rad") is None and state.get("env") is not None:
            # L4: no probe sample (e.g. the contact view failed) — read the arm error straight from the articulation
            row["arm_joint_tracking_err_rad"] = arm_tracking_from_env(state["env"])
            row["arm_joint_tracking_source"] = "direct"
        try:  # CONTRACT 3.3: one arm_error row per control step, probe or no probe
            with arm_error_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(q4_trace.arm_error_row(
                    attempt=int(row.get("attempt", 0) or 0), step=int(row.get("step", 0) or 0),
                    phase=str(row.get("phase", "")), hold_mode=str(row.get("hold_mode", "")),
                    arm_joint_tracking=row.get("arm_joint_tracking_err_rad"),
                    action_pos=row.get("arm_action_pos"), action_rot=row.get("arm_action_rot"),
                    target_pose=row.get("target_pose"), command_delta=row.get("command_delta"),
                    variant=str(row.get("variant", "")))) + "\n")
        except BaseException as exc:  # noqa: BLE001
            state["diagnostics"]["arm_error_write"] = f"{type(exc).__name__}: {exc}"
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
