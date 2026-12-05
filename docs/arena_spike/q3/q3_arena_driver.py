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
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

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


def _rot_axis_wxyz(q, axis):
    """World direction of one eef-frame axis (0=x approach, 1=y finger-close).

    The trace field is named *_wxyz but Lab 3.0 stores (x, y, z, w) — proven by the measured body/ee positions
    (bodies 6.3 cm above the TCP at a downward grasp). Treating it as wxyz put the pad midpoint 19 cm off.
    """
    x, y, z, w = q
    if axis == 0:
        return (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    return (2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x))


def _mid(a, b):
    return [(a[i] + b[i]) / 2.0 for i in range(3)]


def parse_trace(path: Path, dt_control: float = 0.05) -> list[dict]:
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
        trial = {"variant": "", "trial": idx, "cube_width_m": 0.052, "source": "trace",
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
            trial["close"]["at_limit"] = any(v <= 1e-4 or v >= 0.0439 for v in last["finger_m"])
            # geometry at the LAST close frame (pads at the object): Stage 2, in the gripper frame
            if last.get("pad_w") and len(last["pad_w"]) == 2:
                mid = _mid(last["pad_w"][0], last["pad_w"][1])
                q = last.get("eef_quat_xyzw") or last.get("eef_quat_wxyz")
                app = _rot_axis_wxyz(q, 0)
                close_axis = _rot_axis_wxyz(q, 1)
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
                approach = _rot_axis_wxyz(best.get("eef_quat_xyzw") or best.get("eef_quat_wxyz"), 0)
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
        # Run directly: the recorder writes its report and trace, then hangs in SimulationApp shutdown on this image
        # (measured 10:03Z). A written report is success; a timeout with no report is a real failure and is retried
        # once. kit_launch is not used here because with no startup marker it waits for a process that never exits.
        for attempt in (1, 2):
            with (vdir / "run.log").open("w") as fh:
                try:
                    rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                        timeout=args.timeout, check=False).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
            if report.is_file() and trace.is_file():
                log(f"{name} rc={rc}, report+trace present (attempt {attempt})")
                break
            log(f"{name} attempt {attempt} rc={rc} without report/trace")
            if attempt == 2:
                log(f"{name} FAILED before writing results; leaving rc={rc}")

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
    from datetime import datetime, timezone

    created = datetime.fromisoformat(args.created_ts.replace("Z", "+00:00")) if args.created_ts else None
    all_trials: list[dict] = []
    decisions: list[dict] = []
    for name in names:
        summary = run_variant(args, name, VARIANTS[name], out)
        all_trials.extend(summary["trials_detail"])
        elapsed_h = ((datetime.now(timezone.utc) - created).total_seconds() / 3600.0) if created else 0.0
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
    ap.add_argument("--stage", choices=("s1", "a"), default="s1")
    ap.add_argument("--created-ts", default="", help="box create time (UTC ISO) for the spend rule")
    ap.add_argument("--rate-usd-h", type=float, default=1.086559)
    ap.add_argument("--base-hours", type=float, default=3.054)
    ap.add_argument("--base-usd", type=float, default=3.319)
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


if __name__ == "__main__":
    raise SystemExit(main())
