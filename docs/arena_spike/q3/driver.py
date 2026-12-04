#!/usr/bin/env python3
"""Track Q3 driver: runs a stage, applies the branch rules mechanically, writes one verdict.json per stage.

Design points that matter on a box billed by the minute:

* One process per group of at most 4 variants, each group launched through `docs/arena_spike/kit_launch.py` (startup
  watchdog, 3 retries, crash artefacts). A crash loses the variant in flight, never the variants already written.
* The harness writes one result JSON per variant and uploads it before the next variant starts (real mode). The
  driver reads those files; it never holds results in memory across a crash.
* All branch decisions come from `verdicts.py`, which is pure and unit-tested; the driver only performs the actions
  a rule returns.
* `--mode fake` replaces the Kit harness with `fake_s1.py` but keeps the real result writer, the real verdict logic
  and the real upload function, so the CPU gate exercises the code the box will run.

    python docs/arena_spike/q3/driver.py --mode fake --out /tmp/q3-gate --r2-target /tmp/q3-gate/r2
    python docs/arena_spike/q3/driver.py --mode real --out /workspace/cerberus-data/s17/q3 \
        --harness "python docs/arena_spike/q3/s1_harness.py"

Exit codes: 0 stage completed (any verdict), 3 a group could not start after retries, 4 a group failed mid-run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import upload
import verdicts as V

# --- variant table ---------------------------------------------------------------------------------------------
# Stage 1 as specified in the brief, plus two Stage-0 branching variants:
#   "padboxes_V0/V8" replace the finger convex-hull wedges with flat 5 mm pad boxes (the 0c finding). The brief's
#   Stage-0 rule authorises a fixed-recipe variant next to "before" when an audit row fails clearly.
S1_VARIANTS: dict[str, dict] = {
    "V0": {},
    "V1": {"close_ramp_steps": 40},
    "V2": {"dt": 0.005, "decimation": 10, "ccd": True},
    "V3": {"cube_friction": 2.0, "pad_friction": 2.0, "combine": "max"},
    "V4": {"drive_stiffness": 3.0e3, "drive_damping": 3.0e2, "drive_effort": 150.0},
    "V5": {"solver": True},
    "V6": {"contact_offset": 0.01, "rest_offset": 0.0},
    "V7": {"cube_mass": 0.05},
    "V8": {
        "close_ramp_steps": 40,
        "dt": 0.005,
        "decimation": 10,
        "ccd": True,
        "cube_friction": 2.0,
        "pad_friction": 2.0,
        "combine": "max",
        "drive_stiffness": 3.0e3,
        "drive_damping": 3.0e2,
        "drive_effort": 150.0,
        "solver": True,
        "contact_offset": 0.01,
        "rest_offset": 0.0,
    },
}
PADBOX_VARIANTS: dict[str, dict] = {
    "padboxes_V0": dict(S1_VARIANTS["V0"], asset="padboxes"),
    "padboxes_V8": dict(S1_VARIANTS["V8"], asset="padboxes"),
}
GROUP_SIZE = 4


def log(msg: str) -> None:
    print(f"[q3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    os.replace(tmp, path)


def spawn(cmd: list[str], log_path: Path, timeout: float) -> tuple[int, str]:
    """Run one command, capture its output, enforce a wall-clock timeout."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as fh:
        try:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, check=False)
            return proc.returncode, ""
        except subprocess.TimeoutExpired:
            return 124, f"timeout after {timeout:.0f}s"


def run_group(args, names: list[str], specs: dict[str, dict], stage_dir: Path, tag: str) -> dict[str, Path]:
    """Run one group of variants and return {variant: result_path}. Missing files mean a lost variant."""
    group_dir = stage_dir / "groups" / tag
    group_dir.mkdir(parents=True, exist_ok=True)
    spec_json = json.dumps({n: specs[n] for n in names})
    out_path = group_dir / "results.json"

    if args.mode == "fake":
        import fake_s1

        doc = fake_s1.run_group(names, specs, args.trials)
        write_json(out_path, doc)
        files = {}
        for name in names:
            per = out_path.parent / f"variant_{name}.json"
            write_json(per, {**doc.get(name, {"variant": name, "trials": [], "error": "missing"})})
            files[name] = per
        return files

    harness_cmd = args.harness.split()
    cmd = [
        sys.executable,
        str(HERE.parent / "kit_launch.py"),
        "--out", str(group_dir / "launch"),
        "--marker", "stage: build_env",
        "--timeout", str(args.startup_timeout),
        "--retries", "3",
        "--",
        *harness_cmd,
        "--variants", spec_json,
        "--trials", str(args.trials),
        "--out-dir", str(group_dir),
        "--asset-dir", args.asset_dir,
    ]
    log(f"launch {tag}: {names}")
    rc, note = spawn(cmd, group_dir / "launch.log", args.group_timeout)
    log(f"launch {tag} rc={rc} {note}")
    files = {}
    for name in names:
        p = group_dir / f"variant_{name}.json"
        if p.is_file():
            files[name] = p
        else:
            log(f"variant {name} has no result file (lost to a crash or a timeout)")
    if not files and rc != 0:
        raise RuntimeError(f"group {tag} produced nothing (rc={rc} {note})")
    return files


def load_and_summarize(files: dict[str, Path]) -> dict[str, dict]:
    out = {}
    for name, path in files.items():
        try:
            doc = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            log(f"cannot read {path}: {exc}")
            continue
        trials = doc.get("trials") or []
        summary = V.summarize_variant(trials)
        summary["error"] = doc.get("error")
        out[name] = summary
        log(f"{name}: held {summary['held']}/{summary['trials']} tags={ {k: v for k, v in summary['tags'].items() if v} }")
    return out


def smoke(args) -> None:
    """One variant, one trial, no branch logic: proves the harness builds an env and writes a trial before the
    real matrix spends the window. A broken harness is the most expensive failure mode on a box billed by the hour."""
    stage_dir = Path(args.out) / "S0_smoke"
    stage_dir.mkdir(parents=True, exist_ok=True)
    files = run_group(args, ["SMOKE"], {"SMOKE": dict(S1_VARIANTS["V0"])}, stage_dir, "smoke")
    if "SMOKE" not in files:
        raise RuntimeError("smoke variant produced no result file; see S0_smoke/groups/smoke/launch.log")
    doc = json.loads(files["SMOKE"].read_text())
    trial = (doc.get("trials") or [{}])[0]
    if "close" not in trial:
        raise RuntimeError(f"smoke trial has no metrics: {json.dumps(doc)[:600]}")
    log(f"smoke ok: sep={trial['close'].get('sep_end_m')} reached={trial.get('reached_hold_pose')}")


def stage_s1(args) -> dict:
    stage_dir = Path(args.out) / "S1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        smoke(args)
    names = list(S1_VARIANTS)
    files: dict[str, Path] = {}
    for i in range(0, len(names), GROUP_SIZE):
        chunk = names[i:i + GROUP_SIZE]
        files.update(run_group(args, chunk, S1_VARIANTS, stage_dir, f"g{i // GROUP_SIZE}"))

    missing = [n for n in names if n not in files]
    if "V0" in missing or len(missing) > 2:
        raise RuntimeError(f"too many variants lost before branching: missing {missing}; stopping instead of "
                           f"branching on partial data")
    if missing:
        log(f"WARNING: branching without {missing} (each lost to a crash/timeout)")
    results = load_and_summarize(files)
    for path in files.values():
        try:
            upload.upload_file(path, f"S1/{path.name}", args.r2_target)
        except Exception as exc:  # noqa: BLE001 - an upload failure must be visible, not fatal
            log(f"upload failed for {path.name}: {exc}")

    decision = V.branch_s1(results)
    log(f"S1 branch: {decision['verdict_tag']} -> {decision['next_stage']} ({decision['reason']})")

    verdict_paths = [str(p) for p in files.values()]

    # The pad-box diagnostic is cheap and answers the 0c wedge finding; run it when the tree asks for S1b.
    if decision["next_stage"] == "s1b":
        log("S1b: explicit 5 mm pad boxes on both fingers")
        pb_dir = Path(args.out) / "S1b"
        pb_dir.mkdir(parents=True, exist_ok=True)
        pb_files = {}
        pb_names = list(PADBOX_VARIANTS)
        for i in range(0, len(pb_names), GROUP_SIZE):
            chunk = pb_names[i:i + GROUP_SIZE]
            pb_files.update(run_group(args, chunk, PADBOX_VARIANTS, pb_dir, f"pb{i // GROUP_SIZE}"))
        pb_results = load_and_summarize(pb_files)
        merged = {**results, **pb_results}
        verdict_paths += [str(p) for p in pb_files.values()]
        for path in pb_files.values():
            try:
                upload.upload_file(path, f"S1b/{path.name}", args.r2_target)
            except Exception as exc:  # noqa: BLE001
                log(f"upload failed for {path.name}: {exc}")
        decision = V.branch_s1(merged)
        log(f"S1b branch: {decision['verdict_tag']} -> {decision['next_stage']} ({decision['reason']})")
        results = merged

    doc = V.verdict_json(
        stage="S1",
        variant=decision.get("lead_variant") or "all",
        metrics={k: v["metrics"] for k, v in results.items()},
        verdict_tag=decision["verdict_tag"],
        next_stage=decision["next_stage"],
        evidence_paths=verdict_paths,
        reason=decision["reason"],
        actions=decision["actions"],
        variants={k: {"held": v["held"], "trials": v["trials"], "tags": v["tags"]} for k, v in results.items()},
        threshold_overrides={},
        missing_variants=missing,
    )
    out = Path(args.out) / "verdict_S1.json"
    write_json(out, doc)
    try:
        upload.upload_file(out, "verdict_S1.json", args.r2_target)
    except Exception as exc:  # noqa: BLE001
        log(f"upload failed for verdict: {exc}")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("fake", "real"), default="real")
    ap.add_argument("--stage", default="s1")
    ap.add_argument("--out", default="docs/arena_spike/q3/run")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--r2-target", default=None, help="override Q3_R2_TARGET (local dir or rclone target)")
    ap.add_argument("--harness", default=f"{HERE / 's1_harness.py'} --headless")
    ap.add_argument("--asset-dir", default="data/assets/go2_arx5")
    ap.add_argument("--startup-timeout", type=float, default=240.0)
    ap.add_argument("--group-timeout", type=float, default=1500.0)
    ap.add_argument("--no-smoke", action="store_true", help="skip the one-variant smoke pre-step")
    args = ap.parse_args(argv)
    args.smoke = not args.no_smoke
    if args.r2_target:
        os.environ["Q3_R2_TARGET"] = args.r2_target
    Path(args.out).mkdir(parents=True, exist_ok=True)
    log(f"driver start mode={args.mode} stage={args.stage} out={args.out} target={upload.target() or '(none)'}")
    write_json(Path(args.out) / "run_manifest.json",
               {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": args.mode,
                "stage": args.stage, "trials": args.trials, "argv": sys.argv})
    try:
        if args.stage == "s1":
            stage_s1(args)
        else:
            raise SystemExit(f"stage {args.stage} is not implemented by this driver (s1 only; s2/s3/s5 have "
                             f"their own entry points)")
    except Exception:  # noqa: BLE001 - always leave a traceback on disk
        tb = traceback.format_exc()
        (Path(args.out) / "driver_error.txt").write_text(tb)
        log(tb)
        return 4
    log("driver done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
