#!/usr/bin/env python3
"""Q3 continuation driver: S1 variants on Q2's Arena record path, with trace-derived tags.

Variants (3 attempts each, in-process resets inside the recorder):

  V0  patched asset, Q2 defaults (close_pause 40)              — the baseline Q2 ran
  P1  go2_arx5_padboxes.usd (flat 5 mm pad boxes)              — the 0c wedge fix
  P2  padboxes + pad and cube friction 2.0, combine max
  P3  patched + slow close by reduced gripper drive            — ramp substitute (binary gripper action)
  P4  patched + drive stiffness 5e3, damping 3e2, effort 150   — the value q.md wrongly attributed to Q2

Tags come from the recorder's `--trace` JSONL, mapped onto `verdicts.py` (unchanged):
separation = finger_m[0]+finger_m[1]; cube displacement over the close frames; rise and
cube-to-pad-midpoint distance over the lift frames. The contact sensor is absent on this path, so
`sensor_configured=false` is recorded and no CONTACT_* tag is emitted (H11 = NOT RUN, not "zero force").

Stage 2 geometry is read from V0's first close frame (fingers open): cube centre vs the true pad midpoint.

    python docs/arena_spike/q3/q3_arena_driver.py --mode real --out <dir>
    python docs/arena_spike/q3/q3_arena_driver.py --mode fake --out /tmp/q3-arena-gate --r2-target /tmp/...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import q3_e_rules
import q3_launch
import q3_stage_a
import upload
import verdicts as V

PAD_FACE_OFFSET_M = 0.0636  # TCP is this far ahead of the pad body origins along the approach axis (MEASURED)

VARIANTS: dict[str, dict] = {
    "V0": {},
    "P1": {"asset": "padboxes"},
    "P2": {"asset": "padboxes", "pad_friction": 2.0, "cube_friction": 2.0, "combine": "max"},
    "P3": {"drive_stiffness": 3.0e2, "drive_damping": 3.0e1},
    "P4": {"drive_stiffness": 5.0e3, "drive_damping": 3.0e2, "drive_effort": 150.0},
}


def log(msg: str) -> None:
    print(f"[q3a {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    os.replace(tmp, path)


def _rot_axis_xyzw(q, axis):
    """World direction of one eef-frame axis (0=x approach, 1=y finger-close) from an (x, y, z, w) quaternion.

    The recorder now writes `*_xyzw`; older traces carry `*_wxyz` in the name but the values were always Lab 3.0
    (x, y, z, w) — proven by the measured body/ee positions (bodies 6.3 cm above the TCP at a downward grasp).
    Treating them as wxyz put the pad midpoint 19 cm off.
    """
    x, y, z, w = q
    if axis == 0:
        return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    return (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))


def _mid(a, b):
    return [(a[i] + b[i]) / 2.0 for i in range(3)]


def _contact_summary(rows: list[dict]) -> dict:
    """Per-pad raw contact normals seen during the close, straight from the recorder's step sample."""
    if not rows:
        return {"available": False, "reason": "no contact sample in the trace"}
    available = any(r.get("available") for r in rows)
    per_pad: dict[str, dict] = {}
    for r in rows:
        for pair in r.get("pairs") or []:
            entry = per_pad.setdefault(pair.get("pad"), {"contacts": 0, "normals": [], "max_force_n": 0.0})
            entry["contacts"] += int(pair.get("count") or 0)
            for n in pair.get("normals_w") or []:
                if len(entry["normals"]) < 8:
                    entry["normals"].append(n)
            for f in pair.get("force_n") or []:
                entry["max_force_n"] = max(entry["max_force_n"], float(f or 0.0))
    backend = next((r.get("backend") for r in rows if r.get("backend")), None)
    error = next((r.get("error") for r in rows if r.get("error")), None)
    return {"available": available, "backend": backend, "error": error,
            "close_frames_with_contact": sum(1 for r in rows if r.get("total")),
            "pairs": per_pad}


def parse_trace(path: Path, dt_control: float = 0.05, cube_width_m: float = 0.052) -> list[dict]:
    """Group trace rows into attempts (step resets) and derive the S1 metrics for each."""
    attempts: list[list[dict]] = []
    current: list[dict] = []
    last_step = 0
    if not path.is_file():
        return []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("step", 0) < last_step and current:
            attempts.append(current)
            current = []
        last_step = row.get("step", 0)
        current.append(row)
    if current:
        attempts.append(current)

    trials = []
    for idx, rows in enumerate(attempts):
        close = [r for r in rows if r.get("phase") == "close"]
        lift = [r for r in rows if r.get("phase") in ("lift", "above_place")]
        trial = {"variant": "", "trial": idx, "cube_width_m": cube_width_m, "source": "trace",
                 "close": {"sensor_configured": False}, "lift": {}}
        if close:
            first, last = close[0], close[-1]
            sep0 = float(first["finger_m"][0] + first["finger_m"][1])
            sep1 = float(last["finger_m"][0] + last["finger_m"][1])
            trial["close"].update({
                "sep_start_m": sep0,
                "sep_end_m": sep1,
                "cube_disp_m": math.dist(first["pick_xy"], last["pick_xy"]),
                "finger_travel_m": {"joint7": abs(last["finger_m"][0] - first["finger_m"][0]),
                                    "joint8": abs(last["finger_m"][1] - first["finger_m"][1])},
                "pads_in_sensor": False,
                "pads_with_contact": 0,
                "force_filtered_n": {"joint7": None, "joint8": None},
                "force_raw_n": {"link7": None, "link8": None},
            })
            stopped = 0.0
            prev = None
            for r in reversed(close):
                if prev is None:
                    prev = r
                    continue
                if all(abs(r["finger_m"][i] - prev["finger_m"][i]) < 1e-3 * dt_control for i in range(2)):
                    stopped += dt_control
                    prev = r
                else:
                    break
            trial["close"]["stopped_s"] = stopped
            # E-series: end-effector height change during the close, in mm (signed; + = the arm rose).
            trial["eef_rise_mm"] = round((float(last["eef_z"]) - float(first["eef_z"])) * 1000.0, 3)
            tracking = [r.get("arm_joint_tracking_err_rad") or {} for r in close]
            errs = [float(t["max_abs_rad"]) for t in tracking if t.get("max_abs_rad") is not None]
            trial["arm_joint_tracking_err_rad"] = {"max_abs_rad": round(max(errs), 5) if errs else None}
            contact_rows = [(r.get("pad_cube_contacts") or {}) for r in close if r.get("pad_cube_contacts")]
            trial["contact"] = _contact_summary(contact_rows)
            trial["close"]["at_limit"] = any(v <= 1e-4 or v >= 0.0439 for v in last["finger_m"])
            # geometry at the LAST close frame (pads at the object): Stage 2, in the gripper frame
            if last.get("pad_w") and len(last["pad_w"]) == 2:
                mid = _mid(last["pad_w"][0], last["pad_w"][1])
                q = last.get("eef_quat_xyzw") or last.get("eef_quat_wxyz")
                app = _rot_axis_xyzw(q, 0)
                close_axis = _rot_axis_xyzw(q, 1)
                true_mid = [mid[i] + PAD_FACE_OFFSET_M * app[i] for i in range(3)]
                cube = [last["pick_xy"][0], last["pick_xy"][1], last["pick_z"]]
                d = [cube[i] - true_mid[i] for i in range(3)]
                trial["geometry"] = {
                    "cube_center": cube, "pad_mid_true": true_mid,
                    "close_axis_offset_m": sum(d[i] * close_axis[i] for i in range(3)),
                    "approach_axis_offset_m": sum(d[i] * app[i] for i in range(3)),
                    "sep_end_m": sep1, "fingers": list(last["finger_m"]),
                    "pose_ok": abs(sum(d[i] * close_axis[i] for i in range(3))) <= 0.008,
                    "vertical_offset_m": d[2],
                }
        if lift and close:
            z0 = close[-1]["pick_z"]
            best = max(lift, key=lambda r: r["pick_z"])
            rise = float(best["pick_z"] - z0)
            dist = None
            if best.get("pad_w") and len(best["pad_w"]) == 2:
                mid = _mid(best["pad_w"][0], best["pad_w"][1])
                approach = _rot_axis_xyzw(best.get("eef_quat_xyzw") or best.get("eef_quat_wxyz"), 0)
                true_mid = [mid[i] + PAD_FACE_OFFSET_M * approach[i] for i in range(3)]
                dist = math.dist([best["pick_xy"][0], best["pick_xy"][1], best["pick_z"]], true_mid)
            stable = 0.0
            for r in reversed(lift):
                if r["pick_z"] >= best["pick_z"] - 0.01:
                    stable += dt_control
                else:
                    break
            trial["lift"] = {"cube_z_start_m": z0, "cube_z_top_m": float(best["pick_z"]),
                             "cube_z_rise_m": rise, "pad_mid_dist_top_m": dist, "stable_s": stable}
        trial["success"] = bool(lift and trial["lift"].get("cube_z_rise_m", 0.0) >= 0.08)
        trials.append(trial)
    return trials


def run_variant(args, name: str, spec: dict, out: Path) -> dict:
    vdir = out / name
    vdir.mkdir(parents=True, exist_ok=True)
    asset = {"patched": "go2_arx5_patched.usd", "padboxes": "go2_arx5_padboxes.usd"}.get(
        spec.get("asset", "patched"), "go2_arx5_patched.usd")
    asset_path = str(Path(args.asset_dir) / asset)
    trace = vdir / "trace.jsonl"
    report = vdir / "report.json"
    dump = vdir / "physics_dump.json"
    launch_info: dict = {"mode": "fake"}
    if args.mode == "fake":
        import q3_arena_fake

        q3_arena_fake.write(name, spec, args.attempts, trace, dump)
        rc = 0
    else:
        overrides = {k: v for k, v in spec.items() if k != "asset"}
        cmd = [
            "/isaac-sim/python.sh", str(HERE / "q3_arena_run.py"),
            "--variant", name, "--overrides", json.dumps(overrides),
            "--attempts", str(args.attempts), "--out-dir", str(vdir),
            "--trace", str(trace), "--physics-dump", str(dump), "--asset", asset_path,
        ]
        if spec.get("grasp_z_offset") is not None:
            cmd += ["--grasp-z-offset", str(float(spec["grasp_z_offset"]))]
        log(f"launch {name} ({asset})")
        # The recorder writes its report and trace, then may hang in SimulationApp shutdown on this image (measured
        # 10:03Z), so artefacts are the success test. A Kit startup crash is retried by the shared policy (3 launches,
        # 5 s apart); it is not a trial attempt.
        launch_info = q3_launch.launch_with_crash_retry(
            cmd, log_path=vdir / "run.log", timeout=args.timeout,
            required_artifacts=(report, trace), max_launches=q3_launch.MAX_LAUNCHES,
            pause_s=q3_launch.PAUSE_S)
        rc = launch_info["rc"]
        log(f"{name} launches={launch_info['launch_count']} crashes={launch_info['crash_count']} success={launch_info['success']}")
        if launch_info["crashed_all"] or (launch_info["retry_stopped_by_budget"] and launch_info["crash_count"]):
            summary = q3_launch.not_run_summary(name, spec, args.attempts, launch_info)
            write_json(vdir / "summary.json", summary)
            for f in (vdir / "summary.json", vdir / "run.log", vdir / "launches.json"):
                if f.is_file():
                    try:
                        upload.upload_file(f, f"arena/{name}/{f.name}", args.r2_target)
                    except Exception as exc:  # noqa: BLE001
                        log(f"upload {f.name} failed: {exc}")
            log(f"{name} NOT RUN: {summary['reason']}")
            return summary

    # Read-back gate: an override that did not apply invalidates the variant (and the whole run).
    rb_path = vdir / "readback.json"
    readback = {}
    if rb_path.is_file():
        try:
            readback = json.loads(rb_path.read_text())
        except json.JSONDecodeError:
            readback = {"ok": False, "error": "unreadable readback.json"}
    if not readback.get("ok"):
        detail = readback.get("error") or "readback.json missing"
        log(f"{name} READ-BACK NOT OK: {detail}")
        raise RuntimeError(f"{name}: override read-back failed ({detail}); aborting instead of reporting an "
                           f"unverified variant")

    trials = parse_trace(trace)
    for t in trials:
        t["variant"] = name
        t["commanded_offset_m"] = float(spec.get("grasp_z_offset", 0.0))
        geo = t.get("geometry") or {}
        t["achieved_offset_m"] = (-float(geo["vertical_offset_m"])
                                  if geo.get("vertical_offset_m") is not None else None)
    summary = V.summarize_variant(trials)
    summary["returncode"] = rc
    summary["readback"] = readback
    summary["trials_detail"] = trials
    write_json(vdir / "summary.json", {"variant": name, "spec": spec, "attempts": args.attempts,
                                       "returncode": rc, "summary": summary})
    for f in (vdir / "summary.json", dump, trace, report):
        if f.is_file():
            try:
                upload.upload_file(f, f"arena/{name}/{f.name}", args.r2_target)
            except Exception as exc:  # noqa: BLE001
                log(f"upload {f.name} failed: {exc}")
    log(f"{name}: held {summary['held']}/{summary['trials']} tags={ {k: v for k, v in summary['tags'].items() if v} }")
    return summary


def run_stage_a(args, out: Path, names: list[str]) -> int:
    """Stage A with the pre-registered rules applied after every variant, stopping as soon as one fires."""
    from datetime import UTC, datetime

    created = datetime.fromisoformat(args.created_ts) if args.created_ts else None
    all_trials: list[dict] = []
    decisions: list[dict] = []
    for name in names:
        summary = run_variant(args, name, VARIANTS[name], out)
        all_trials.extend(summary["trials_detail"])
        elapsed_h = ((datetime.now(UTC) - created).total_seconds() / 3600.0) if created else 0.0
        decision = q3_stage_a.evaluate(all_trials, elapsed_h=elapsed_h, spent_usd=elapsed_h * args.rate_usd_h,
                                       base_h=args.base_hours, base_usd=args.base_usd)
        decisions.append({"after": name, **decision})
        log(f"stage A after {name}: rule {decision['rule']} -> {decision['action']} ({decision['reason']})")
        if decision["action"] == "stop":
            break
        if decision["action"] == "run10":
            best = float(decision["best_offset_m"])
            VARIANTS["BEST10"] = {"asset": "patched", "grasp_z_offset": best}
            run_variant(args, "BEST10", VARIANTS["BEST10"], out)
            break
    # Stage B only when the moved-cube rule reached the end of the sweep and the spend allows it.
    last = decisions[-1] if decisions else {}
    if last.get("rule") == "B" and last.get("action") == "stage_b":
        for off in last.get("offsets_m") or []:
            name = f"PB{str(off).replace('.', 'p').replace('-', 'm')}"
            VARIANTS[name] = {"asset": "padboxes", "grasp_z_offset": off}
            run_variant(args, name, VARIANTS[name], out)
    doc = {"stage": "A", "decisions": decisions,
           "attempts": [{"variant": t.get("variant"), "trial": t.get("trial"),
                         "commanded_offset_m": t.get("commanded_offset_m"),
                         "achieved_offset_m": t.get("achieved_offset_m"),
                         "tags": V.trial_tags(t), "sep_end_m": (t.get("close") or {}).get("sep_end_m"),
                         "cube_disp_m": (t.get("close") or {}).get("cube_disp_m")} for t in all_trials]}
    write_json(out / "verdict_stage_a.json", doc)
    try:
        upload.upload_file(out / "verdict_stage_a.json", "arena/verdict_stage_a.json", args.r2_target)
    except Exception as exc:  # noqa: BLE001
        log(f"upload verdict_stage_a failed: {exc}")
    log("stage A done")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "fake"), default="real")
    ap.add_argument("--out", default="docs/arena_spike/q3/run")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--asset-dir", default="data/assets/go2_arx5")
    ap.add_argument("--r2-target", default=None)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--only", default="", help="comma-separated variant names")
    ap.add_argument("--stage", choices=("s1", "a", "e"), default="s1")
    ap.add_argument("--created-ts", default="", help="box create time (UTC ISO) for the spend rule")
    ap.add_argument("--rate-usd-h", type=float, default=1.086559)
    ap.add_argument("--base-hours", type=float, default=3.054)
    ap.add_argument("--base-usd", type=float, default=3.695)
    ap.add_argument("--session-start", type=float, default=0.0,
                    help="box create time, epoch seconds (required for --stage e)")
    ap.add_argument("--session-budget-h", type=float, default=0.7)
    ap.add_argument("--fake-scenario", default="default", help="CPU gate scenario (q3_arena_fake.SCENARIOS)")
    args = ap.parse_args(argv)
    if args.r2_target:
        os.environ["Q3_R2_TARGET"] = args.r2_target
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "a":
        stage = {f"Z{str(o).replace('.', 'p').replace('-', 'm')}": {"asset": "patched", "grasp_z_offset": o}
                 for o in (0.0, -0.012, -0.019, -0.024)}
        VARIANTS.update(stage)
        names = list(stage)
    else:
        names = [n for n in (args.only.split(",") if args.only else VARIANTS) if n]
    log(f"start mode={args.mode} variants={names} target={upload.target() or '(none)'}")

    if args.stage == "a":
        return run_stage_a(args, out, names)

    if args.stage == "e":
        if not args.session_start:
            raise SystemExit("--stage e needs --session-start (box create time, epoch seconds)")
        try:
            return run_e_series(args, out)
        except Exception:  # noqa: BLE001 - always leave a traceback and whatever verdict exists
            tb = traceback.format_exc()
            (out / "driver_error.txt").write_text(tb)
            log(tb)
            return 4

    results = {}
    geometry = None
    for name in names:
        results[name] = run_variant(args, name, VARIANTS[name], out)
        for t in results[name]["trials_detail"]:
            if geometry is None and t.get("geometry"):
                geometry = t["geometry"]

    decision = V.branch_s1({k: {"trials": v["trials"], "held": v["held"], "tags": v["tags"],
                                "metrics": v["metrics"], "contact_pads_max": v.get("contact_pads_max", 0),
                                "expelled_one_pad": v.get("expelled_one_pad", 0)} for k, v in results.items()},
                           geometry=geometry)
    doc = V.verdict_json("S1-arena", decision.get("lead_variant") or "all",
                         {k: v["metrics"] for k, v in results.items()}, decision["verdict_tag"],
                         decision["next_stage"], [str(out / n / "summary.json") for n in names],
                         reason=decision["reason"], actions=decision["actions"],
                         variants={k: {"held": v["held"], "trials": v["trials"], "tags": v["tags"]} for k, v in results.items()},
                         geometry=geometry,
                         notes={"control": "Q2 one-attempt smoke ran first on the box",
                                "close_ramp": "P3 substitutes a reduced-drive slow close (binary gripper action)",
                                "contact": "no contact sensor on the Arena path; H11 NOT RUN"})
    write_json(out / "verdict_S1_arena.json", doc)
    try:
        upload.upload_file(out / "verdict_S1_arena.json", "arena/verdict_S1_arena.json", args.r2_target)
    except Exception as exc:  # noqa: BLE001
        log(f"upload verdict failed: {exc}")
    log(f"branch: {doc['verdict_tag']} -> {doc['next_stage']} ({doc['reason']})")
    return 0



# =================================================================================================================
# E-series (2026-12-07): fixed six variants, one process per variant, pre-registered rules inside the driver.
# =================================================================================================================
E_FIXED = ["E4", "E5", "E0", "E1", "E2", "E3"]
# The brief's drive is 1e3/1e2/50 for every E variant; requesting it explicitly makes the read-back gate verify it
# instead of trusting the asset default (which measured 1e3/1e2/50 on the box).
DRIVE = {"drive_stiffness": 1000.0, "drive_damping": 100.0, "drive_effort": 50.0}
E_VARIANTS: dict[str, dict] = {
    "E4": {"asset": "patched", "cube": "normal", **DRIVE},
    "E5": {"asset": "patched", "cube": "resized", "cube_edge_m": 0.040, **DRIVE},
    "E0": {"asset": "patched", "cube": "none", **DRIVE},
    "E1": {"asset": "padboxes", "cube": "none", **DRIVE},
    "E2": {"asset": "padboxes", "cube": "normal", **DRIVE},
    "E3": {"asset": "patched", "cube": "normal", "arm_drive_scale": 3.0, **DRIVE},
}
E5B = {"asset": "patched", "cube": "resized", "cube_edge_m": 0.040, "pick_kind": "box", "pick_box_size_m": 0.040,
       **DRIVE}
ASSET_FILES = {"patched": "go2_arx5_patched.usd", "padboxes": "go2_arx5_padboxes.usd"}


class Budget:
    """Session budget from the box create time. The driver checks it itself; no env var is involved."""

    def __init__(self, start_epoch: float, budget_h: float, rate_usd_h: float):
        self.start = float(start_epoch)
        self.budget_h = float(budget_h)
        self.rate = float(rate_usd_h)

    def elapsed_h(self) -> float:
        return max(0.0, (time.time() - self.start) / 3600.0)

    def remaining_h(self) -> float:
        return self.budget_h - self.elapsed_h()

    def spent_usd(self) -> float:
        return self.elapsed_h() * self.rate

    def can_start(self, est_h: float = 0.05) -> bool:
        return self.remaining_h() >= est_h

    def doc(self) -> dict:
        return {"started_epoch": self.start, "budget_h": self.budget_h,
                "elapsed_h": round(self.elapsed_h(), 4), "remaining_h": round(self.remaining_h(), 4),
                "spent_usd": round(self.spent_usd(), 4)}


def runtime_spec(spec: dict) -> dict:
    """Driver-only keys stripped; the box receives exactly the knobs it must apply and verify."""
    out = {k: v for k, v in spec.items()
           if k not in ("asset", "cube", "pick_kind", "pick_box_size_m", "name", "attempts")}
    if spec.get("cube") == "none":
        out["cube_mode"] = "none"
    if spec.get("cube") == "resized":
        out["cube_edge_m"] = float(spec["cube_edge_m"])
    if spec.get("asset") == "padboxes":
        out["pad_box"] = True
    return out


def asset_path_for(spec: dict, asset_dir: str) -> str:
    return str(Path(asset_dir) / ASSET_FILES.get(spec.get("asset", "patched"), ASSET_FILES["patched"]))


def _upload_variant(args, vdir: Path, name: str) -> None:
    for fname in ("summary.json", "readback.json", "physics_dump.json", "trace.jsonl", "report.json",
                  "contact_normals.jsonl", "run.log", "launches.json"):
        f = vdir / fname
        if f.is_file():
            try:
                upload.upload_file(f, f"E/{name}/{fname}", args.r2_target)
            except Exception as exc:  # noqa: BLE001
                log(f"upload {name}/{fname} failed: {exc}")


def run_variant_e(args, name: str, spec: dict, out: Path, budget=None) -> dict:
    vdir = out / name
    vdir.mkdir(parents=True, exist_ok=True)
    asset_path = asset_path_for(spec, args.asset_dir)
    trace = vdir / "trace.jsonl"
    report = vdir / "report.json"
    dump = vdir / "physics_dump.json"
    contacts = vdir / "contact_normals.jsonl"
    readback_path = vdir / "readback.json"
    overrides = runtime_spec(spec)
    attempts = int(spec.get("attempts") or args.attempts)
    launch_info: dict = {"mode": "fake"}
    if args.mode == "fake":
        import q3_arena_fake

        q3_arena_fake.write(name, overrides, attempts, trace, dump,
                            scenario=getattr(args, "fake_scenario", "default"),
                            readback_path=readback_path, report_path=report, contact_path=contacts,
                            asset_path=asset_path)
        rc = 0
    else:
        cmd = [
            "/isaac-sim/python.sh", str(HERE / "q3_arena_run.py"),
            "--variant", name, "--overrides", json.dumps(overrides),
            "--attempts", str(attempts), "--out-dir", str(vdir),
            "--trace", str(trace), "--physics-dump", str(dump),
            "--contact-normals", str(contacts), "--asset", asset_path,
            "--pick-kind", str(spec.get("pick_kind", "arena")),
        ]
        if spec.get("pick_box_size_m") is not None:
            cmd += ["--pick-box-size", str(float(spec["pick_box_size_m"]))]
        if spec.get("grasp_z_offset") is not None:
            cmd += ["--grasp-z-offset", str(float(spec["grasp_z_offset"]))]
        log(f"launch {name} ({Path(asset_path).name})")
        launch_info = q3_launch.launch_with_crash_retry(
            cmd, log_path=vdir / "run.log", timeout=args.timeout,
            required_artifacts=(report, trace), max_launches=q3_launch.MAX_LAUNCHES,
            pause_s=q3_launch.PAUSE_S, budget=budget)
        rc = launch_info["rc"]
        log(f"{name} launches={launch_info['launch_count']} crashes={launch_info['crash_count']} "
            f"success={launch_info['success']} seconds={[item['seconds'] for item in launch_info['launches']]}")
        if launch_info["crashed_all"] or (launch_info["retry_stopped_by_budget"] and launch_info["crash_count"]):
            summary = q3_launch.not_run_summary(name, spec, attempts, launch_info,
                                                asset=Path(asset_path).name)
            write_json(vdir / "summary.json", summary)
            _upload_variant(args, vdir, name)
            log(f"{name} NOT RUN: {summary['reason']}")
            return summary

    readback = {}
    if readback_path.is_file():
        try:
            readback = json.loads(readback_path.read_text())
        except json.JSONDecodeError:
            readback = {"ok": False, "error": "unreadable readback.json"}
    if not readback.get("ok"):
        detail = readback.get("error") or "readback.json missing"
        log(f"{name} READ-BACK NOT OK: {detail}")
        summary = {"variant": name, "spec": spec, "attempts": attempts, "trials": 0, "held": 0,
                   "tags": {}, "metrics": {}, "trials_detail": [], "readback_failed": True,
                   "readback_error": detail, "returncode": rc, "launch": launch_info}
        write_json(vdir / "summary.json", summary)
        _upload_variant(args, vdir, name)
        return summary

    width = None
    observed_cube = (readback.get("observed") or {}).get("cube") or {}
    if observed_cube.get("edge_m") is not None:
        width = float(observed_cube["edge_m"])
    elif spec.get("cube_edge_m") is not None:
        width = float(spec["cube_edge_m"])
    trials = parse_trace(trace, cube_width_m=width or spec.get("cube_edge_m") or 0.048)
    for t in trials:
        t["variant"] = name
        t["commanded_offset_m"] = float(spec.get("grasp_z_offset", 0.0))
        geo = t.get("geometry") or {}
        t["achieved_offset_m"] = (-float(geo["vertical_offset_m"])
                                  if geo.get("vertical_offset_m") is not None else None)
    summary = V.summarize_variant(trials)
    summary.update({
        "returncode": rc, "readback": readback, "trials_detail": trials,
        "cube_width_m": width, "eef_rise_mm": [t.get("eef_rise_mm") for t in trials],
        "rise_spread": _rise_spread([t.get("eef_rise_mm") for t in trials]),
        "contact": _merge_contacts(trials),
        "arm_drive_scale": spec.get("arm_drive_scale"),
        "asset": Path(asset_path).name,
        "launch": launch_info,
    })
    write_json(vdir / "summary.json", {"variant": name, "spec": spec, "attempts": attempts,
                                       "returncode": rc, "summary": summary})
    _upload_variant(args, vdir, name)
    log(f"{name}: rise {summary['eef_rise_mm']} mm held {summary['held']}/{summary['trials']} "
        f"tags={ {k: v for k, v in summary['tags'].items() if v} }")
    return summary


def _rise_spread(values) -> dict:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "min_mm": round(min(vals), 2), "max_mm": round(max(vals), 2),
            "range_mm": round(max(vals) - min(vals), 2), "mean_mm": round(sum(vals) / len(vals), 2)}


def _merge_contacts(trials: list[dict]) -> dict:
    pairs: dict[str, dict] = {}
    backend = None
    for t in trials:
        c = t.get("contact") or {}
        backend = backend or c.get("backend")
        for pad, entry in (c.get("pairs") or {}).items():
            dst = pairs.setdefault(pad, {"contacts": 0, "normals": [], "max_force_n": 0.0})
            dst["contacts"] += int(entry.get("contacts") or 0)
            for n in (entry.get("normals") or [])[:4]:
                if len(dst["normals"]) < 8:
                    dst["normals"].append(n)
            dst["max_force_n"] = max(dst["max_force_n"], float(entry.get("max_force_n") or 0.0))
    return {"backend": backend, "pairs": pairs,
            "trials_with_contact": sum(1 for t in trials if (t.get("contact") or {}).get("close_frames_with_contact"))}


def _series_entry(summary: dict) -> dict:
    return {k: summary.get(k) for k in ("trials", "held", "tags", "metrics", "trials_detail", "readback_failed",
                                        "readback_error", "eef_rise_mm", "rise_spread", "contact", "readback",
                                        "not_run", "reason", "launch")}


def _run_checked(args, name: str, spec: dict, out: Path, budget: Budget, series: dict,
                 est_h: float = 0.05) -> dict | None:
    if not budget.can_start(est_h):
        log(f"budget stop before {name}: remaining {budget.remaining_h():.3f} h < {est_h:.3f} h")
        return None
    summary = run_variant_e(args, name, spec, out, budget=budget)
    series[name] = dict(_series_entry(summary), spec=spec)
    return summary


def run_e_series(args, out: Path) -> int:
    """Fixed six variants in the brief's order, then R1/R2/R3 extras, then the video plan. Budget-gated."""
    from datetime import UTC, datetime

    budget = Budget(args.session_start, args.session_budget_h, args.rate_usd_h)
    log(f"E-series start: {budget.doc()}")
    series: dict[str, dict] = {}
    events: list[dict] = []
    extras_run: list[str] = []
    stopped = False
    missing: list[str] = []
    requested = [n for n in (getattr(args, "only", "") or "").split(",") if n]
    fixed = [n for n in E_FIXED if not requested or n in requested]
    if requested:
        log(f"only={requested}: fixed variants this invocation = {fixed}")

    # E4 first: the R4 gate decides whether Stage A repeats at all.
    if "E4" in fixed:
        e4 = _run_checked(args, "E4", E_VARIANTS["E4"], out, budget, series, est_h=0.06)
        if e4 is None:
            stopped = True
            missing.append("E4")
        elif e4.get("not_run"):
            log(f"E4 NOT RUN ({e4.get('reason')}): no control, stopping")
            stopped = True
            events.append({"rule": "R4", "fired": False,
                           "reason": f"E4 {e4.get('reason')}; no control data, stopping"})
        elif e4.get("readback_failed"):
            log("E4 read-back failed: no control, stopping")
            stopped = True
            events.append({"rule": "R4", "fired": False, "reason": "E4 read-back failed; no control data"})
        else:
            decision = q3_e_rules.rule_after_e4(series)
            events.append(decision)
            log(f"R4: fired={decision.get('fired')} {decision.get('reason')}")
            if decision.get("action") == "stop":
                stopped = True

    if not stopped and "E5" in fixed:
        e5 = _run_checked(args, "E5", E_VARIANTS["E5"], out, budget, series, est_h=0.06)
        if e5 is None:
            stopped = True
        elif e5.get("readback_failed"):
            log("E5 read-back failed (cube resize not observed): trying the procedural 4.0 cm box, labelled E5B")
            e5b = _run_checked(args, "E5B", E5B, out, budget, series, est_h=0.07)
            if e5b is not None and not e5b.get("readback_failed"):
                series["E5"] = dict(_series_entry(e5b), substitute="E5B (procedural 4.0 cm box)",
                                    e5_error=e5.get("readback_error"))
            else:
                missing.append("E5")
        if "E5" in series:
            decision = q3_e_rules.rule_after_e5(series)
            events.append(decision)
            log(f"R5: {decision.get('tag')} {decision.get('reason')}")

    if not stopped:
        for name in [n for n in ("E0", "E1", "E2", "E3") if n in fixed]:
            summary = _run_checked(args, name, E_VARIANTS[name], out, budget, series, est_h=0.06)
            if summary is None:
                stopped = True
                missing.append(name)
                break

    # Extras: R1 / R2 / R3 in the brief's order, only if the fixed six produced E0/E2/E4.
    action = q3_e_rules.rule_after_fixed(series) if not missing_e0(series) else {"rule": "NONE", "action": "stop",
                                                                                "reason": "E0 missing"}
    events.append(action)
    log(f"post-fixed rule: {action['rule']} -> {action['action']} ({action['reason']})")

    if action["action"] == "arm_hold_chain" and not stopped:
        for screen in action["screen"]:
            est = 0.06
            summary = _run_checked(args, screen["name"], screen["spec"], out, budget, series, est_h=est)
            if summary is None:
                stopped = True
                break
            if not summary.get("not_run"):
                extras_run.append(screen["name"])
            spread = summary.get("rise_spread") or {}
            high = spread.get("max_mm")
            if high is not None and float(high) < action["stop_below_mm"]:
                scale = float(screen["spec"]["arm_drive_scale"])
                for offset in action["repeat_offsets"]:
                    if scale == 3.0 and offset == 0.0 and "E3" in series:
                        log("arm x3 with the cube at offset 0 already ran as E3; not repeated")
                        continue
                    suffix = "0" if offset == 0.0 else f"m{abs(offset) * 1000:.0f}"
                    name = f"CUBE_A{int(scale)}_{suffix}"
                    spec = {"asset": "patched", "cube": "normal", "arm_drive_scale": scale,
                            "grasp_z_offset": offset, **DRIVE}
                    repeat_summary = _run_checked(args, name, spec, out, budget, series, est_h=0.06)
                    if repeat_summary is None:
                        stopped = True
                        break
                    if not repeat_summary.get("not_run"):
                        extras_run.append(name)
                break
    elif action["action"] == "wedge_confirmed" and not stopped:
        for offset in action["offsets"]:
            suffix = f"m{abs(offset) * 1000:.0f}"
            name = f"PZ_{suffix}"
            spec = {"asset": "padboxes", "cube": "normal", "grasp_z_offset": offset, **DRIVE}
            pz_summary = _run_checked(args, name, spec, out, budget, series, est_h=0.06)
            if pz_summary is None:
                stopped = True
                break
            if not pz_summary.get("not_run"):
                extras_run.append(name)
        if not stopped:
            best_name, best_offset = _best_offset(series, ["E2", "PZ_m12", "PZ_m19"],
                                                  [0.0, -0.012, -0.019])
            log(f"best pad-box offset: {best_offset:+.3f} m ({best_name}); 10 attempts")
            best = {"asset": "padboxes", "cube": "normal", "grasp_z_offset": best_offset,
                    "attempts": 10, **DRIVE}
            best_summary = _run_checked(args, "BEST10", best, out, budget, series, est_h=0.20)
            if best_summary is None:
                stopped = True
            elif not best_summary.get("not_run"):
                extras_run.append("BEST10")
    elif action["action"] == "flat_pad_contact" and not stopped:
        pf = action["variant"]
        summary = _run_checked(args, pf["name"], pf["spec"], out, budget, series, est_h=0.06)
        if summary is None:
            stopped = True
        elif not summary.get("not_run"):
            extras_run.append(pf["name"])
        # "check the cube's collision approximation": read it back from E2's observed stage, never inferred.
        approx = ((series.get("E2") or {}).get("readback") or {}).get("observed", {}).get("cube", {}).get("approximation")
        events.append({"rule": "R3", "cube_collision_approximation": approx,
                       "normals_from": (series.get("E2") or {}).get("contact")})
        log(f"R3: cube collision approximation = {approx}")

    verdict = {
        "stage": "E",
        "generated": datetime.now(UTC).isoformat(),
        "variants": {k: {kk: vv for kk, vv in v.items() if kk != "trials_detail"} for k, v in series.items()},
        "trials": [{"variant": t.get("variant"), "trial": t.get("trial"),
                    "eef_rise_mm": t.get("eef_rise_mm"),
                    "held": "HELD" in (t.get("tags") or []),
                    "sep_end_m": (t.get("close") or {}).get("sep_end_m"),
                    "cube_disp_m": (t.get("close") or {}).get("cube_disp_m"),
                    "commanded_offset_m": t.get("commanded_offset_m"),
                    "achieved_offset_m": t.get("achieved_offset_m"),
                    "arm_joint_tracking_err_rad": t.get("arm_joint_tracking_err_rad"),
                    "tags": V.trial_tags(t)}
                   for name in series for t in (series[name].get("trials_detail") or [])],
        "rule_events": events,
        "extras_run": extras_run,
        "missing": [n for n in fixed if n not in series],
        "not_run": [n for n, v in series.items() if v.get("readback_failed") or not v.get("trials")],
        "stopped": stopped,
        "budget": budget.doc(),
        "verdict_tag": q3_e_rules.verdict_tag(
            {"rule_events": events, "stopped_before_fixed": stopped and "E0" not in series}),
        "contact": {k: (v.get("contact") or {}) for k, v in series.items()},
        "decisions": [
            ("E0/E1 'no cube' = the pick object kept (same pose reads and arm plan) but kinematic, shrunk to 1 mm and "
             "its colliders disabled; the gate accepts either no enabled collider or edge <= 2 mm, and requires the "
             "kinematic flag."),
            ("E5 resize is an in-process cfg scale on Arena's dex_cube UsdFileCfg (0.8 -> 0.6154, from the measured "
             "0.052 m edge); if the gate cannot observe a 0.040 m cube, E5 is replaced by E5B (procedural 4.0 cm box, "
             "pick_kind=box), labelled."),
            ("E3 changes exactly the six arx5_joint* groups' stiffness and damping x3 (50/50/80/30/30/20 N*m/rad -> "
             "150/150/240/90/90/60; damping 3/2/3/3/2.5/1 -> 9/6/9/9/7.5/3); the gripper stays 1e3/1e2/50 and the "
             "read-back gate checks every arm group plus that the gripper did not scale."),
        ],
        "video_plan": _video_plan(series, budget),
    }
    write_json(out / "verdict_E.json", verdict)
    try:
        upload.upload_file(out / "verdict_E.json", "verdict_E.json", args.r2_target)
    except Exception as exc:  # noqa: BLE001
        log(f"upload verdict_E failed: {exc}")
    write_json(out / "video_plan.json", verdict["video_plan"])
    try:
        upload.upload_file(out / "video_plan.json", "video_plan.json", args.r2_target)
    except Exception as exc:  # noqa: BLE001
        log(f"upload video_plan failed: {exc}")
    if verdict["video_plan"]["run"]:
        log(f"video plan: {[e['name'] for e in verdict['video_plan']['entries']]}")
    else:
        log(f"video skipped by the driver: {verdict['video_plan']['reason']}")
    log(f"E-series done: {verdict['verdict_tag']}")
    return 0


def missing_e0(series: dict) -> bool:
    return "E0" not in series


def _best_offset(series: dict, names: list[str], offsets: list[float]) -> tuple[str, float]:
    """Most HELD, then smallest max rise, then the least negative offset."""
    best = None
    for name, offset in zip(names, offsets):
        entry = series.get(name) or {}
        if entry.get("readback_failed") or not entry.get("trials_detail"):
            continue
        spread = entry.get("rise_spread") or {}
        key = (int(entry.get("held") or 0), -(float(spread.get("max_mm") or 1e9)))
        if best is None or key > best[0]:
            best = (key, name, float(offset))
    return (best[1], best[2]) if best else (names[0], offsets[0])


def _video_plan(series: dict, budget: Budget) -> dict:
    """E4, then the best variant with a cube (smallest rise or any HELD), then E2 if nothing held anywhere."""
    entries = []
    with_cube = ["E4", "E5", "E2", "E3", "PZ_m12", "PZ_m19", "BEST10", "PF", "CUBE_A3_0", "CUBE_A3_m12",
                 "CUBE_A10_0", "CUBE_A10_m12"]
    if "E4" in series and series["E4"].get("trials_detail"):
        entries.append({"name": "E4", "spec": series["E4"].get("spec") or E_VARIANTS["E4"], "attempts": 1})
    candidates = [(n, series[n]) for n in with_cube if n in series and not series[n].get("readback_failed")
                  and series[n].get("trials_detail")]
    held = [(n, s) for n, s in candidates if int(s.get("held") or 0) > 0]
    best = None
    if held:
        best = max(held, key=lambda item: int(item[1].get("held") or 0))[0]
    elif candidates:
        best = min(candidates, key=lambda item: float((item[1].get("rise_spread") or {}).get("max_mm") or 1e9))[0]
    if best and best != "E4":
        spec = series.get(best, {}).get("spec") or E_VARIANTS.get(best) or {"asset": "patched", "cube": "normal"}
        entries.append({"name": best, "spec": spec, "attempts": 1})
    nothing_held = not any(int(v.get("held") or 0) > 0 for v in series.values())
    if nothing_held and "E2" in series and all(e["name"] != "E2" for e in entries):
        entries.append({"name": "E2", "spec": series.get("E2", {}).get("spec") or E_VARIANTS["E2"],
                        "attempts": 1})
    if "E0" not in series:  # the control/fixed series produced no results; there is nothing to film
        return {"run": False, "entries": [], "remaining_h": round(budget.remaining_h(), 4),
                "reason": "no fixed-series results (control missing); nothing to film"}
    run = budget.remaining_h() >= 0.15 and bool(entries)
    return {"run": run, "entries": entries, "remaining_h": round(budget.remaining_h(), 4),
            "reason": ("ok" if run else
                       f"remaining {budget.remaining_h():.3f} h < 0.15 h" if entries else "no variant to film")}


if __name__ == "__main__":
    raise SystemExit(main())
