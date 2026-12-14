#!/usr/bin/env python3
"""Q4 ladder driver: runs PLAN.md section 4's rungs, applies its branch rules, writes and uploads every result.

    python3 docs/arena_spike/q4/q4_ladder_driver.py --mode real|fake|dry-run --out DIR --r2-target r2:<bucket>/<p>

Per variant: GPU gate -> one Kit process (``q4_run.py`` through ``q3_launch.launch_with_crash_retry``) -> read-back
gate -> ``q3_arena_driver.parse_trace`` + ``verdicts.trial_tags`` -> ``summary.json`` -> upload (summary, readback,
physics dump, trace, report, arm_error, contact normals, stills) -> ``ladder_state.json`` + ``ladder_results.md``.
The runner never writes ``summary.json``; this driver derives it from the trace with the real verdict code.

``fake`` mode runs ``q4_fake_run.py`` through the SAME launch, writer, verdict and upload path against a local
directory remote named ``r2`` (an alias remote, as the Q3 gate does). ``dry-run`` prints the gate/launch/upload
commands and the decision path for a supplied fake scenario, executing nothing.

Budget (PLAN section 5): 2.5 h AND 2.7 USD from the box create epoch; checked before every launch and every relaunch;
at 80 % the ladder jumps to rung 4 with the best known config (or writes the report), at 100 % it stops.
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

Q4 = Path(__file__).resolve().parent
Q3 = Q4.parent / "q3"
for path in (str(Q3), str(Q4)):
    if path not in sys.path:
        sys.path.insert(0, path)

import q3_arena_driver as Q3D
import q3_launch
import q4_budget as B
import q4_rules as R
import q4_specs as S
import q4_verdicts as Q4V
import upload
import verdicts as V

IMAGE = "kevinkyawthiha/cerberus-remote-v6:v6-ga"
REPO_ROOT = Path(__file__).resolve().parents[3]  # /workspace/cerberus in the box container
DT_CONTROL_S = 0.05
PAD_FACE_OFFSET_M = Q3D.PAD_FACE_OFFSET_M

# Wall-clock estimates for the budget gate (Q3 notes: 3-5 min per variant + 35-60 s of Kit start per launch).
EST_H = {"rung1": 0.06, "pipeline": 0.07, "accept10": 0.20}
# C1: the timeout must exceed the driver's own estimate (Q3 measured 3-5 min per 3-trial variant; ACCEPT10 is 10
# attempts plus stills). A run cut at the timeout is a PARTIAL run, never a success (q3_launch counts fresh artefacts
# as success even at rc 124, so the driver overrides that below).
LAUNCH_TIMEOUT_S = 1800.0
ACCEPT_TIMEOUT_S = 3600.0
UPLOAD_FILES = ("spec.json", "summary.json", "readback.json", "physics_dump.json", "trace.jsonl", "report.json",
                "contact_normals.jsonl", "arm_error.jsonl", "run.log", "launches.json")


def log(msg: str) -> None:
    print(f"[q4d {time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2))
    os.replace(tmp, path)


def group_attempts(rows: list[dict]) -> list[list[dict]]:
    """Split trace rows into attempts on a step counter reset (the same rule ``parse_trace`` uses)."""
    attempts: list[list[dict]] = []
    current: list[dict] = []
    last = 0
    for row in rows:
        if row.get("step", 0) < last and current:
            attempts.append(current)
            current = []
        last = row.get("step", 0)
        current.append(row)
    if current:
        attempts.append(current)
    return attempts


def _rot(q, axis):
    return Q3D._rot_axis_xyzw(q, axis)


def _pad_mid_dist(row: dict):
    """Distance from the cube centre to the true pad midpoint at one trace row (None when the row cannot say)."""
    if not (row.get("pad_w") and len(row["pad_w"]) == 2 and row.get("pick_xy")):
        return None
    mid = [(row["pad_w"][0][i] + row["pad_w"][1][i]) / 2.0 for i in range(3)]
    q = row.get("eef_quat_xyzw") or row.get("eef_quat_wxyz")
    if not q:
        return None
    approach = _rot(q, 0)
    true_mid = [mid[i] + PAD_FACE_OFFSET_M * approach[i] for i in range(3)]
    return (sum((a - b) ** 2 for a, b in zip(
        [row["pick_xy"][0], row["pick_xy"][1], row["pick_z"]], true_mid))) ** 0.5


def enrich_trials(trials: list[dict], trace: Path) -> dict:
    """Add the Q4-only metrics the Q3 parser does not carry: close-start offset, lift-wide cube slip, a lift window
    that includes the ``top`` rows of the rung-1 procedure (CONTRACT 3.4), and the strict 1 s radius maximum (M6)."""
    info = {"trace_attempts": 0, "top_rows": 0}
    if not trace.is_file():
        return {**info, "error": "trace missing"}
    rows = []
    for line in trace.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    groups = group_attempts(rows)
    info["trace_attempts"] = len(groups)
    for trial, group in zip(trials, groups):
        close = [r for r in group if r.get("phase") == "close"]
        lift = [r for r in group if r.get("phase") in ("lift", "above_place", "top")]
        info["top_rows"] += sum(1 for r in group if r.get("phase") == "top")
        if close:
            first = close[0]
            if first.get("pad_w") and len(first["pad_w"]) == 2:
                mid = [(first["pad_w"][0][i] + first["pad_w"][1][i]) / 2.0 for i in range(3)]
                q = first.get("eef_quat_xyzw") or first.get("eef_quat_wxyz")
                approach = _rot(q, 0) if q else (0.0, 0.0, -1.0)
                close_axis = _rot(q, 1) if q else (0.0, 1.0, 0.0)
                true_mid = [mid[i] + PAD_FACE_OFFSET_M * approach[i] for i in range(3)]
                cube = [first["pick_xy"][0], first["pick_xy"][1], first["pick_z"]]
                d = [cube[i] - true_mid[i] for i in range(3)]
                along = sum(d[i] * close_axis[i] for i in range(3))
                trial["offset_at_close"] = {
                    "vector_m": [round(v, 5) for v in d],
                    "close_axis_m": round(along, 5),
                    "approach_axis_m": round(sum(d[i] * approach[i] for i in range(3)), 5),
                    "norm_m": round(sum(v * v for v in d) ** 0.5, 5),
                    "flagged_gt_8mm": abs(along) > 0.008,
                }
            trial["cube_start_xy"] = first.get("pick_xy")
            runner_keys = ("pick_center_dz_applied", "pick_center_dz_clamped_m", "reach_clamp_m",
                           "offset_clamp_m", "pick_center_dz")
            found = {k: close[-1][k] for k in runner_keys if k in close[-1]}
            if found:
                trial["runner_offset"] = found  # N14: the runner's applied/clamped value, when q4ctrl writes it
        if close and lift:
            z0 = float(close[-1]["pick_z"])
            best = max(lift, key=lambda r: float(r["pick_z"]))
            rise = float(best["pick_z"]) - z0
            dist = None
            if best.get("pad_w") and len(best["pad_w"]) == 2:
                mid = [(best["pad_w"][0][i] + best["pad_w"][1][i]) / 2.0 for i in range(3)]
                approach = _rot(best.get("eef_quat_xyzw") or best.get("eef_quat_wxyz"), 0)
                true_mid = [mid[i] + PAD_FACE_OFFSET_M * approach[i] for i in range(3)]
                dist = (sum((a - b) ** 2 for a, b in zip(
                    [best["pick_xy"][0], best["pick_xy"][1], best["pick_z"]], true_mid))) ** 0.5
            stable = 0.0
            window = []
            for r in reversed(lift):
                if float(r["pick_z"]) >= float(best["pick_z"]) - 0.01:
                    stable += DT_CONTROL_S
                    window.append(r)
                else:
                    break
            window_dists = [d for d in (_pad_mid_dist(r) for r in window) if d is not None]
            trial["lift"] = {"cube_z_start_m": z0, "cube_z_top_m": float(best["pick_z"]),
                             "cube_z_rise_m": rise, "pad_mid_dist_top_m": dist,
                             "stable_s": round(stable, 3),
                             "pad_mid_dist_window_max_m": (round(max(window_dists), 5)
                                                           if window_dists else None),
                             "window_s": round(stable, 3)}
            trial["success"] = bool(rise >= V.HELD_RISE_M)
            plan_held = Q4V.held_metrics(close, lift)
            trial["lift"].update({"held_window_ok": plan_held["held"],
                                  "held_window_dist_max_m": plan_held["window_dist_max_m"],
                                  "held_window_rows": plan_held["rows_after_8cm"],
                                  "held_window_expected_rows": plan_held["window_expected_rows"],
                                  "held_reason": plan_held["reason"]})
            x0, y0 = close[-1]["pick_xy"][0], close[-1]["pick_xy"][1]
            trial["cube_slip_m"] = round(max(
                (((r["pick_xy"][0] - x0) ** 2 + (r["pick_xy"][1] - y0) ** 2) ** 0.5) for r in lift), 5)
    return info


def build_summary(name: str, spec: dict, trace: Path, readback: dict, launch: dict,
                  stills: dict, attempts: int) -> dict:
    """The per-variant document: spec, per-trial metrics with the real tags, HELD, rise stats, gates."""
    observed_cube = ((readback.get("observed") or {}).get("cube") or {}) if readback else {}
    width = observed_cube.get("edge_m")
    if width is None:
        width = spec.get("cube_edge_m") or 0.048
    trials = Q3D.parse_trace(trace, cube_width_m=float(width))
    info = enrich_trials(trials, trace)
    commanded = float(spec["pick_center_dz"]) if spec.get("pick_center_dz") is not None else 0.0
    for trial in trials:
        trial["variant"] = name
        trial["rise_mm"] = trial.get("eef_rise_mm")
        trial["tags"] = Q4V.trial_tags(trial)
        trial["held"] = "HELD" in trial["tags"]
        trial["held_q3"] = "HELD_Q3" in trial["tags"]
        trial["contact_state"] = Q4V.contact_state(trial)
        geometry = trial.get("geometry") or {}
        achieved = geometry.get("close_axis_offset_m")
        trial["commanded_offset_m"] = commanded
        trial["achieved_offset_m"] = achieved
        trial["offset_delta_m"] = round(achieved - commanded, 5) if achieved is not None else None
        trial["at_limit"] = bool((trial.get("close") or {}).get("at_limit"))
        window_max = (trial.get("lift") or {}).get("pad_mid_dist_window_max_m")
        trial["held_strict"] = bool(trial["held"] and window_max is not None
                                    and window_max <= V.HELD_RADIUS_M)
    stats = R.stats(trials)
    summary = {
        "variant": name,
        "spec": spec,
        "attempts": attempts,
        "trials": stats["n"],
        "held": stats["held"],
        "mean_rise_mm": stats["mean_mm"],
        "max_rise_mm": stats["max_mm"],
        "min_rise_mm": stats["min_mm"],
        "range_rise_mm": stats["range_mm"],
        "tags": stats["tags"],
        "trials_detail": trials,
        "cube_width_m": float(width),
        "enrichment": info,
        "verdicts": V.summarize_variant(trials),
        "readback": {"ok": bool(readback.get("ok")), "failures": readback.get("failures") or [],
                     "verify_source": readback.get("verify_source")},
        "launch": launch,
        "stills": stills,
        "not_run": False,
        "held_definition": {
            "tag": "HELD (PLAN): cube rise >= 8 cm and every row of the last 1 s stays within 1 cm of the pad "
                   "midpoint; HELD_Q3 is the old Q3 tag (one-instant radius + a z-stability window)",
            "note": "the Q3 tag is kept for comparison as HELD_Q3; contact is a precondition only when contact data "
                    "exist, otherwise contact_state is NOT MEASURED",
            "held_strict_trials": sum(1 for t in trials if t.get("held_strict")),
            "held_q3_trials": sum(1 for t in trials if t.get("held_q3")),
            "contact_states": sorted({t.get("contact_state") for t in trials}),
        },
    }
    return summary


def as_pipeline(spec: dict) -> dict:
    """A rung-1 or committed spec expressed as a rung-2/acceptance ``pick_pipeline`` spec."""
    out = {k: v for k, v in spec.items() if k not in S.RUNG1_ONLY_KEYS}
    out["procedure"] = "pick_pipeline"
    out.setdefault("hold", "as_run")
    return out


def not_run_summary(name: str, spec: dict, attempts: int, reason: str, launch=None, readback=None) -> dict:
    return {"variant": name, "spec": spec, "attempts": attempts, "trials": 0, "held": 0,
            "mean_rise_mm": None, "max_rise_mm": None, "min_rise_mm": None, "range_rise_mm": None,
            "tags": {}, "trials_detail": [], "not_run": True, "reason": reason,
            "readback": {"ok": bool((readback or {}).get("ok")), "failures": (readback or {}).get("failures") or []},
            "launch": launch or {}, "stills": {"status": "NOT RUN"}}


class Ladder:
    def __init__(self, args):
        self.args = args
        self.mode = args.mode
        self.scenario = args.fake_scenario
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.r2 = args.r2_target or ""
        self.only = [n for n in (args.only or "").split(",") if n]
        self.dry = self.mode == "dry-run"
        self.dry_lines: list[str] = []
        self.series: dict[str, dict] = {}
        self.decisions: list[dict] = []
        self.committed: dict | None = None
        self.physics: dict | None = None
        self.rung2_base: dict | None = None
        self.state = {"phase": "rung1", "series": {}, "decisions": [], "committed": None,
                      "physics": None, "physics_src": None, "rung2_base": None, "commit_src": None,
                      "stopped": False, "reason": None, "jumped": False, "only": self.only,
                      "session_start": args.session_start_epoch, "mode": self.mode,
                      "scenario": self.scenario, "gate": None, "created": utc_iso()}
        self.budget = B.Budget(args.session_start_epoch or time.time(), cap_h=args.cap_h, cap_usd=args.cap_usd)
        self.gate_checked = False
        self.gate_calls = 0
        if args.resume:
            self.load_state()

    # --- persistence -------------------------------------------------------------------------------------------
    def state_path(self) -> Path:
        return self.out / "ladder_state.json"

    def load_state(self) -> None:
        path = self.state_path()
        if not path.is_file():
            log(f"--resume: no {path}; starting fresh")
            return
        loaded = json.loads(path.read_text())
        self.state.update(loaded)
        self.series = loaded.get("series") or {}
        self.decisions = loaded.get("decisions") or []
        self.committed = loaded.get("committed")
        self.physics = loaded.get("physics")
        self.rung2_base = loaded.get("rung2_base")
        if self.args.session_start_epoch:
            self.state["session_start"] = self.args.session_start_epoch
        elif loaded.get("session_start"):
            self.budget = B.Budget(loaded["session_start"], cap_h=self.args.cap_h, cap_usd=self.args.cap_usd)
        log(f"--resume: phase={self.state.get('phase')} done={list(self.series)} "
            f"budget={self.budget.describe()}")

    def save_state(self) -> None:
        if self.dry:
            return
        self.state.update({"series": self.series, "decisions": self.decisions,
                           "committed": self.committed, "physics": self.physics,
                           "rung2_base": self.rung2_base, "budget": self.budget.doc(),
                           "session_start": self.budget.start})
        write_json(self.state_path(), self.state)
        report = self.out / "ladder_results.md"
        report.write_text(self.results_md())
        for path, rel in ((self.state_path(), "ladder_state.json"), (report, "ladder_results.md")):
            self.upload(path, rel)

    def results_md(self) -> str:
        lines = [f"# Q4 ladder results ({self.mode}, scenario={self.scenario})", "",
                 f"Generated {utc_iso()}. Phase: `{self.state.get('phase')}`. Budget: {self.budget.describe()}.", "",
                 "| variant | trial | rise mm | HELD | tags | sep m | cube disp m | slip m | offset@close mm |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for name, summary in self.series.items():
            trials = summary.get("trials_detail") or []
            if not trials:
                lines.append(f"| {name} | - | - | - | NOT RUN: {summary.get('reason')} | - | - | - | - |")
            for trial in trials:
                tags = ",".join(trial.get("tags") or []) or "-"
                offset = (trial.get("offset_at_close") or {}).get("close_axis_m")
                lines.append(
                    f"| {name} | {trial.get('trial')} | {trial.get('rise_mm')} | "
                    f"{'yes' if trial.get('held') else 'no'} | {tags} | "
                    f"{(trial.get('close') or {}).get('sep_end_m')} | "
                    f"{(trial.get('close') or {}).get('cube_disp_m')} | {trial.get('cube_slip_m')} | "
                    f"{round((offset or 0.0) * 1000, 2) if offset is not None else '-'} |")
        lines += ["", "## Decisions", ""]
        for decision in self.decisions:
            lines.append(f"* `{decision.get('decision')}` -> `{decision.get('next')}` "
                         f"(adopt {decision.get('adopt')}): {decision.get('reason')}")
        if self.committed:
            lines += ["", "## Committed config", "", "```json", json.dumps(self.committed, indent=2), "```"]
        return "\n".join(lines) + "\n"

    # --- upload ------------------------------------------------------------------------------------------------
    def upload(self, path: Path, remote_rel: str) -> bool:
        if self.dry or not path.is_file():
            return False
        try:
            result = upload.upload_file(path, remote_rel, self.r2 or None)
            return bool(result) and result.get("mode") != "none"
        except Exception as exc:  # noqa: BLE001 - an upload failure must not kill the ladder
            log(f"upload {remote_rel} failed: {exc}")
            return False

    def upload_variant(self, name: str, vdir: Path) -> dict:
        done = {}
        for fname in UPLOAD_FILES:
            path = vdir / fname
            if path.is_file():
                done[fname] = self.upload(path, f"{name}/{fname}")
        stills = vdir / "stills"
        if stills.is_dir() and not self.dry:
            try:
                result = upload.upload_tree(stills, f"{name}/stills", self.r2 or None)
                done["stills"] = result["count"]
            except Exception as exc:  # noqa: BLE001
                log(f"upload {name}/stills failed: {exc}")
        return done

    def record_decision(self, decision: dict) -> None:
        entry = {"at": utc_iso(), **decision}
        self.decisions.append(entry)
        log(f"rule {decision.get('decision')} -> {decision.get('next')} "
            f"(adopt {decision.get('adopt')}): {decision.get('reason')}")

    def stop(self, reason: str) -> None:
        self.state["stopped"] = True
        self.state["reason"] = reason
        self.state["phase"] = "stopped"
        log(f"STOP: {reason}")

    # --- GPU gate ----------------------------------------------------------------------------------------------
    def gate(self) -> dict:
        if self.mode == "dry-run":
            lines = [
                f"docker run --rm --gpus all --entrypoint nvidia-smi {IMAGE} -L",
                (f"docker run --rm --gpus all --entrypoint /isaac-sim/python.sh {IMAGE} -c "
                 f"\"import torch;print(torch.cuda.is_available())\""),
            ]
            self.dry_lines.extend(f"GATE {line}" for line in lines)
            for line in lines:
                print(f"[dry-run] GATE {line}")
            return {"ok": True, "dry": True}
        if self.mode == "fake":
            import q4_fake_run

            self.gate_calls += 1
            answer = q4_fake_run.gate_for(self.scenario, call=self.gate_calls)
            ok = bool(answer.get("nvidia_smi_ok")) and bool(answer.get("torch_cuda"))
            return {"ok": ok, "source": "fake", "call": self.gate_calls, **answer}
        # The driver runs INSIDE the image container on the box (box_session.sh), where `docker` is not available:
        # run the two checks directly there, and through `docker run` only when the driver itself is on the host.
        in_container = Path("/isaac-sim/python.sh").exists()
        nv_cmd = (["nvidia-smi", "-L"] if in_container else
                  ["docker", "run", "--rm", "--gpus", "all", "--entrypoint", "nvidia-smi", IMAGE, "-L"])
        torch_cmd = (["/isaac-sim/python.sh", "-c", "import torch;print(torch.cuda.is_available())"]
                     if in_container else
                     ["docker", "run", "--rm", "--gpus", "all", "--entrypoint", "/isaac-sim/python.sh", IMAGE,
                      "-c", "import torch;print(torch.cuda.is_available())"])
        result = {"source": "real", "where": "container" if in_container else "host", "ok": False,
                  "commands": [nv_cmd, torch_cmd]}
        try:
            nv = subprocess.run(nv_cmd, capture_output=True, text=True, timeout=180, check=False)
            result["nvidia_smi_ok"] = nv.returncode == 0 and "GPU" in (nv.stdout or "")
            result["nvidia_smi"] = (nv.stdout or "").strip()[:400]
            torch = subprocess.run(torch_cmd, capture_output=True, text=True, timeout=300, check=False)
            result["torch_cuda"] = "True" in (torch.stdout or "").split()
            result["torch"] = (torch.stdout or "").strip()[:200]
            result["torch_rc"] = torch.returncode
            result["ok"] = bool(result["nvidia_smi_ok"]) and bool(result["torch_cuda"])
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    def check_gate(self) -> bool:
        answer = self.gate()  # PLAN/contract: before EVERY launch, including a relaunch
        # Box 1204613: NVML briefly fails in a fresh container in the seconds after a Kit container exits
        # ("Failed to initialize NVML: Unknown Error"); fresh containers saw the GPU 3 of 3 a minute later.
        # Retry ONLY while nvidia-smi itself is down; nvidia-smi healthy + torch False still stops at once.
        for _ in range(4):
            if self.dry or answer.get("ok") or answer.get("nvidia_smi_ok"):
                break
            log(f"GPU gate: nvidia-smi not ready ({str(answer.get('nvidia_smi'))[:80]}); retry in 10 s")
            time.sleep(10)
            answer = self.gate()
        self.state["gate"] = answer
        if self.dry:
            return True
        write_json(self.out / "gate.json", answer)
        if answer.get("ok") and not self.gate_checked:
            self.upload(self.out / "gate.json", "gate.json")
        self.gate_checked = bool(answer.get("ok"))
        if not answer.get("ok"):
            if answer.get("nvidia_smi_ok") and answer.get("torch_cuda") is False:
                self.stop("GPU gate: nvidia-smi is healthy but torch.cuda.is_available() is False "
                          "(the box 1204088 failure); do not burn launches")
            else:
                self.stop(f"GPU gate failed: {answer}")
            return False
        return True

    def _gated_runner(self, cmd, **kwargs):
        """The subprocess runner q3_launch calls for EVERY launch: the GPU gate runs first (H4)."""
        if not self.check_gate():
            log("GPU gate failed before a launch; not launching")
            return subprocess.CompletedProcess(cmd, returncode=1)
        stdout = kwargs.pop("stdout", None)
        stderr = kwargs.pop("stderr", None)
        timeout = kwargs.pop("timeout", None)
        kwargs.pop("check", None)
        return subprocess.run(cmd, stdout=stdout, stderr=stderr, timeout=timeout, check=False)

    # --- launching one variant ---------------------------------------------------------------------------------
    def runner_cmd(self, name: str, spec: dict, vdir: Path, attempts: int) -> list[str]:
        wire = json.dumps(S.runtime_spec(spec))
        if self.mode == "fake":
            cmd = [sys.executable, str(Q4 / "q4_fake_run.py"), "--variant", name, "--spec-json", wire,
                   "--attempts", str(attempts), "--out-dir", str(vdir), "--scenario", self.scenario]
            if getattr(self.args, "scenario_file", ""):
                cmd += ["--scenario-file", self.args.scenario_file]
            return cmd
        return ["/isaac-sim/python.sh", str(Q4 / "q4_run.py"), "--variant", name, "--spec-json", wire,
                "--attempts", str(attempts), "--out-dir", str(vdir)]

    def _merge_launches(self, vdir: Path, name: str, records: list[dict]) -> dict:
        merged = {"variant": name, "records": records,
                  "launch_count": sum(r.get("launch_count", 0) for r in records),
                  "crash_count": sum(r.get("crash_count", 0) for r in records),
                  "success": any(r.get("success") for r in records),
                  "rc": records[-1].get("rc") if records else None,
                  "cuda_relaunch": len(records) > 1}
        write_json(vdir / "launches.json", merged)
        return merged

    @staticmethod
    def launch_timeout(name: str) -> float:
        """C1: a per-variant timeout that exceeds the driver's own estimate (ACCEPT10 is 10 attempts)."""
        return ACCEPT_TIMEOUT_S if name == S.ACCEPT10_NAME else LAUNCH_TIMEOUT_S

    def launch(self, name: str, spec: dict, vdir: Path, attempts: int) -> dict:
        vdir.mkdir(parents=True, exist_ok=True)
        required = (vdir / "report.json", vdir / "trace.jsonl")
        timeout = self.launch_timeout(name)
        log(f"launch {name}: timeout {timeout:.0f} s")

        def one_launch(spec_used: dict) -> dict:
            return q3_launch.launch_with_crash_retry(
                self.runner_cmd(name, spec_used, vdir, attempts), log_path=vdir / "run.log",
                timeout=timeout, required_artifacts=required, max_launches=q3_launch.MAX_LAUNCHES,
                pause_s=q3_launch.PAUSE_S, budget=self.budget, runner=self._gated_runner)

        records = [one_launch(spec)]
        text = self._log_tail(vdir / "run.log")
        # PLAN section 7: a variant that dies in under 5 s with "No CUDA GPUs are available" is relaunched ONCE.
        last = (records[-1].get("launches") or [{}])[-1]
        if (not records[-1].get("success") and "No CUDA GPUs are available" in text
                and float(last.get("seconds") or 99) < 5.0):
            log(f"{name}: fast CUDA failure; one relaunch (not a trial)")
            records.append(one_launch(spec))
        merged = self._merge_launches(vdir, name, records)
        # H6: an RTX OOM retries once without stills whatever `success` says (the OOM can kill the process before a
        # fresh trace exists); stills must never cost a trial.
        text = self._log_tail(vdir / "run.log")
        oom = "OUT_OF_DEVICE_MEMORY" in text or "vkAllocateMemory" in text
        if spec.get("stills", True) and oom:
            log(f"{name}: stills OOM signature; relaunching once with stills=false")
            records.append(one_launch({**spec, "stills": False}))
            merged = self._merge_launches(vdir, name, records)
            merged["stills_retry"] = "no-stills"
        merged["stills_found"] = len(list((vdir / "stills").glob("*.png"))) \
            if (vdir / "stills").is_dir() else 0
        merged["timed_out"] = any(item.get("rc") == 124 for rec in records
                                  for item in rec.get("launches") or [])
        if merged["timed_out"]:
            merged["launch_success_artefacts"] = merged["success"]
            merged["success"] = False
        write_json(vdir / "launches.json", merged)
        return merged

    @staticmethod
    def _log_tail(path: Path, chars: int = 4000) -> str:
        try:
            return path.read_text(errors="replace")[-chars:]
        except OSError:
            return ""

    # --- one variant -------------------------------------------------------------------------------------------
    @staticmethod
    def _report_attempts(vdir: Path):
        """(attempts_requested, attempts_done, not_run/crash reason) from report.json when the runner writes them."""
        path = vdir / "report.json"
        if not path.is_file():
            return None, None, None
        try:
            doc = json.loads(path.read_text())
        except json.JSONDecodeError:
            return None, None, None
        req = doc.get("attempts_requested")
        done = doc.get("attempts_done")
        reason = doc.get("reason") or doc.get("error")
        if reason is None and str(doc.get("status")) in ("not_run", "crash"):
            reason = f"status {doc.get('status')}"
        return req, done, reason

    @staticmethod
    def _trace_complete(trials: list[dict], attempts: int) -> bool:
        """N8: every requested attempt exists and the last one has both close and lift rows."""
        if len(trials) < attempts:
            return False
        last = trials[attempts - 1]
        return bool(last.get("close")) and bool(last.get("lift"))

    def _store(self, name: str, vdir: Path, summary: dict) -> dict:
        write_json(vdir / "summary.json", summary)
        self.series[name] = summary
        summary["uploads"] = self.upload_variant(name, vdir)
        write_json(vdir / "summary.json", summary)
        if summary["uploads"]:
            self.upload(vdir / "summary.json", f"{name}/summary.json")
        self.save_state()
        if summary.get("not_run"):
            log(f"{name} NOT RUN: {summary.get('reason')}")
        else:
            log(f"{name}: held {summary['held']}/{summary['trials']} mean rise {summary['mean_rise_mm']} mm "
                f"tags={ {k: v for k, v in summary['tags'].items() if v} }"
                + (" [timed_out: used]" if summary.get("timed_out") else ""))
            offsets = [t.get("offset_at_close") for t in summary["trials_detail"] if t.get("offset_at_close")]
            flagged = [t["close_axis_m"] for t in offsets if t.get("flagged_gt_8mm")]
            if flagged:
                log(f"{name}: cube-to-pad-midpoint offset along the closing axis exceeds 8 mm: {flagged} m")
        return summary

    def run_variant(self, name: str, spec: dict, attempts: int | None = None) -> dict | None:
        attempts = int(attempts or spec.get("trials") or 3)
        if not self.args.stills:
            spec = {**spec, "stills": False}
        if name in self.series:
            log(f"{name}: already in state; skipping")
            return self.series[name]
        if self.dry:
            return self._predict(name, spec, attempts)
        if name in ("G7", "G8") and not self.state.get("ccd_note"):
            self.state["ccd_note"] = S.CCD_NOTE
            log(S.CCD_NOTE)
        vdir = self.out / name
        vdir.mkdir(parents=True, exist_ok=True)
        write_json(vdir / "spec.json", {"variant": name, "spec": spec, "attempts": attempts})
        launch = self.launch(name, spec, vdir, attempts)
        if self.mode == "fake":
            self.budget.start -= self._est(name, spec) * 3600.0  # fake variants cost their estimate
        readback = {}
        rb_path = vdir / "readback.json"
        if rb_path.is_file():
            try:
                readback = json.loads(rb_path.read_text())
            except json.JSONDecodeError:
                readback = {"ok": False, "error": "unreadable readback.json"}

        # A gate refusal inside the launch hook stops the ladder; report that reason, not "readback missing".
        if self.state.get("stopped"):
            return self._store(name, vdir, not_run_summary(
                name, spec, attempts, self.state.get("reason") or "stopped before the launch", launch=launch,
                readback=readback))

        # N7: exit 2 means the driver handed the runner a malformed spec -- our bug, stop the ladder.
        if launch.get("rc") == 2:
            reason = readback.get("reason") or "q4_run rejected the spec (exit 2)"
            self.stop(f"driver bug: malformed spec rejected by q4_run (exit 2): {reason}")
            return self._store(name, vdir, not_run_summary(
                name, spec, attempts, f"driver bug: malformed spec (exit 2): {reason}", launch=launch,
                readback=readback))

        # M8: a WRITTEN read-back failure explains the run better than a crash label; a missing file does not.
        if rb_path.is_file() and not readback.get("ok"):
            reason = (readback.get("reason") or readback.get("error")
                      or "; ".join(readback.get("failures") or [])
                      or (f"build failed (exit {launch.get('rc')})" if launch.get("rc") == 4
                          else "readback.json missing"))
            prefix = "" if readback.get("not_run") else "read-back failed: "
            return self._store(name, vdir, not_run_summary(name, spec, attempts, f"{prefix}{reason}",
                                                           launch=launch, readback=readback))
        if launch.get("crash_count") and not launch.get("success") and not launch.get("timed_out"):
            return self._store(name, vdir, not_run_summary(
                name, spec, attempts, f"kit_startup_crash ({launch.get('crash_count')} launches)",
                launch=launch, readback=readback))
        if not readback.get("ok"):
            reason = (f"build failed (exit {launch.get('rc')})" if launch.get("rc") == 4
                      else "readback.json missing")
            return self._store(name, vdir, not_run_summary(name, spec, attempts, reason, launch=launch))

        stills = {"requested": bool(spec.get("stills", True)),
                  "found": launch.get("stills_found", 0),
                  "status": ("NOT RUN (OOM; relaunched without stills)" if launch.get("stills_retry")
                             else ("ok" if launch.get("stills_found") else "NOT RUN (no files)"))}
        summary = build_summary(name, spec, vdir / "trace.jsonl", readback, launch, stills, attempts)
        req, done, report_reason = self._report_attempts(vdir)
        trace_ok = self._trace_complete(summary["trials_detail"], attempts)
        report_ok = req is not None and done is not None and int(done) >= int(req)

        # N1: a timeout after a COMPLETE run is a finished result (the recorder is known to hang in shutdown);
        # a genuinely cut run is NOT RUN.
        if launch.get("timed_out"):
            if trace_ok or report_ok:
                summary["timed_out"] = True
                log(f"{name}: launch timed out (rc 124) after a complete run "
                    f"({summary['trials']}/{attempts} trials, attempts_done={done}); using the data")
            else:
                summary.update({"not_run": True, "reason": (
                    f"launch timed out at the {self.launch_timeout(name):.0f} s limit (rc 124): "
                    f"{summary['trials']} of {attempts} attempts complete, attempts_done={done}")})

        # C2/N8: completeness from the report seam plus the last trial's rows.
        if not summary.get("not_run"):
            short_trials = summary["trials"] != attempts
            short_report = req is not None and done is not None and int(done) < int(req)
            if short_trials or short_report or not trace_ok:
                if summary["trials"] == 0 and report_reason:
                    reason = f"no trials: {report_reason}"          # ctrl N9: the runner's refusal reason
                elif summary["trials"] == 0:
                    reason = "no trials written (the trace is empty)"
                elif short_report and not short_trials:
                    reason = f"report: attempts_done {done} of {req}; the trace is partial"
                elif short_trials:
                    reason = f"short run: {summary['trials']} of {attempts} trials written; no rule may use it"
                else:
                    reason = "the last attempt has no close/lift rows; the trace is partial"
                summary.update({"not_run": True, "reason": reason})
        return self._store(name, vdir, summary)

    def _predict(self, name: str, spec: dict, attempts: int) -> dict:
        """Dry-run: the scenario's predicted trial metrics, no files, no launch."""
        import q4_fake_run

        trials = q4_fake_run.predicted_trials(self.scenario, name, attempts)
        for trial in trials:
            trial.setdefault("offset_at_close", {"close_axis_m": 0.0, "flagged_gt_8mm": False})
        stats = R.stats(trials)
        summary = {"variant": name, "spec": spec, "attempts": attempts, "trials": stats["n"],
                   "held": stats["held"], "mean_rise_mm": stats["mean_mm"], "max_rise_mm": stats["max_mm"],
                   "min_rise_mm": stats["min_mm"], "range_rise_mm": stats["range_mm"], "tags": stats["tags"],
                   "trials_detail": trials, "readback": {"ok": True, "verify_source": "dry-run"},
                   "not_run": False, "dry": True}
        cmd = " ".join(self.runner_cmd(name, spec, self.out / name, attempts))
        self.dry_lines.append(f"LAUNCH {name}: {cmd}")
        for fname in UPLOAD_FILES:
            dest = f"{self.r2 or 'r2:<bucket>/<prefix>'}/{name}/{fname}"
            self.dry_lines.append(f"UPLOAD {self.out / name / fname} -> {dest}")
        print(f"[dry-run] LAUNCH {name}: {cmd}")
        self.series[name] = summary
        return summary

    # --- rules view --------------------------------------------------------------------------------------------
    def rule_series(self) -> dict:
        return {name: {"trials": summary.get("trials_detail") or [],
                       "attempts": summary.get("attempts"),
                       "held": summary.get("held"),
                       "not_run": bool(summary.get("not_run")),
                       "readback_failed": bool(summary.get("not_run") and "read-back" in str(summary.get("reason")))}
                for name, summary in self.series.items()}

    def adopt(self, name: str) -> str | None:
        """Take a rung-1 variant's physics into rung 2.

        Returns None when adopted, or a refusal reason when the variant's physics collapse to G0 (only rigid-only
        keys were selected). It never stops the ladder itself: rung 1 tries the ranked winners (N2) and stops only
        when none is expressible.
        """
        spec = (self.series.get(name) or {}).get("spec") or S.get(name)
        physics = {k: v for k, v in spec.items() if k not in S.RIGID_ONLY_KEYS}
        dropped = [k for k in S.RIGID_ONLY_KEYS if k in spec and k not in
                   ("procedure", "rigid_gain_scale", "cube_start")]
        if dropped:
            self.record_decision({"decision": "DROPPED_RIGID_ONLY", "next": None, "adopt": name,
                                  "reason": f"{name} selected; pick_pipeline cannot express {dropped}, so they are "
                                            f"stripped before rung 2/acceptance",
                                  "evidence": {"dropped": dropped, "spec": spec}})
            self.state["dropped_rigid_only"] = sorted(set(self.state.get("dropped_rigid_only") or []) | set(dropped))
        if name != "G0" and physics == S.physics_fragments("G0"):
            return (f"{name} reduces to the G0 physics once {dropped or 'the rigid-only keys'} are stripped: "
                    f"slow close (close_ramp_s) cannot be expressed in the pick_pipeline, whose gripper action is "
                    f"binary. No expressible knob remains")
        self.physics = physics
        self.state["physics_src"] = name
        log(f"adopted rung-1 physics from {name}" + (f" (DROPPED_RIGID_ONLY: {dropped})" if dropped else ""))
        return None

    def skip_variant(self, name: str, reason: str, spec: dict, attempts: int) -> dict:
        """Record a variant as NOT RUN without a launch (M2). Dry-run only prints it."""
        if self.dry:
            summary = not_run_summary(name, spec, attempts, reason)
            self.series[name] = summary
            self.dry_lines.append(f"SKIP {name}: {reason}")
            return summary
        vdir = self.out / name
        vdir.mkdir(parents=True, exist_ok=True)
        summary = not_run_summary(name, spec, attempts, reason)
        write_json(vdir / "summary.json", summary)
        self.series[name] = summary
        self.upload_variant(name, vdir)
        self.save_state()
        log(f"{name} NOT RUN: {reason}")
        return summary

    def _est(self, name: str, spec: dict) -> float:
        if name == S.ACCEPT10_NAME:
            return EST_H["accept10"]
        return EST_H["rung1"] if spec.get("procedure") == "rung1_rigid" else EST_H["pipeline"]

    def spec_of(self, name: str) -> dict:
        return (self.series.get(name) or {}).get("spec") or S.get(name)

    def best_known(self) -> dict | None:
        candidates = []
        for name, summary in self.series.items():
            if summary.get("not_run") or not summary.get("trials_detail"):
                continue
            spec = summary.get("spec") or {}
            pipeline = spec.get("procedure") == "pick_pipeline"
            candidates.append(((1 if pipeline else 0, int(summary.get("held") or 0),
                                -(summary.get("mean_rise_mm") if summary.get("mean_rise_mm") is not None else 1e9)),
                               name, spec))
        if not candidates:
            return None
        _, name, spec = max(candidates, key=lambda item: item[0])
        return {"variant": name, "spec": dict(spec)}

    # --- budget -------------------------------------------------------------------------------------------------
    def prelaunch(self, context: str, est_h: float = EST_H["pipeline"]) -> str | None:
        """None = go; "stop"/"rung4" tell the rung loop what to do."""
        if self.state.get("stopped"):
            return "stop"
        if self.budget.exhausted():
            self.stop(f"budget exhausted before {context}: {self.budget.describe()}")
            return "stop"
        if not self.budget.can_start(est_h):
            self.stop(f"the next launch ({context}, estimated {est_h:.2f} h) does not fit the remaining "
                      f"{self.budget.remaining_h():.3f} h / ${self.budget.remaining_usd():.3f}: stopping")
            return "stop"
        if self.budget.at_80_percent() and not self.state.get("jumped"):
            self.state["jumped"] = True
            best = self.best_known()
            if best is None:
                self.stop(f"budget at 80 % ({self.budget.describe()}) with no variant result: writing the report")
                return "stop"
            self.committed = as_pipeline(best["spec"])
            self.state["commit_src"] = best["variant"]
            self.record_decision({"decision": "JUMP_RUNG4", "next": "rung4", "adopt": best["variant"],
                                  "reason": f"budget at 80 % ({self.budget.describe()}); skip to rung 4 with the "
                                            f"best known config", "evidence": {"budget": self.budget.doc()}})
            self.state["phase"] = "rung4"
            return "rung4"
        return None

    # --- rung 1 ------------------------------------------------------------------------------------------------
    def rung1(self) -> int | str:
        names = [n for n in S.RUNG1_NAMES if not self.only or n in self.only]
        if not self.only and "G0" in self.series and R.rung1_can_stop_early(self.rule_series()):
            self.record_decision({"decision": "GOTO_RUNG2", "next": "rung2", "adopt": "G0",
                                  "reason": "G0 (from --resume) held 2 of 3: rule 1 has priority; G1..G8 skipped",
                                  "evidence": {"variants": {"G0": R.variant_stats(self.rule_series(), "G0")}}})
            self.adopt("G0")
            self.state["phase"] = "rung2"
            return 2
        for name in names:
            act = self.prelaunch(f"rung 1 {name}", self._est(name, S.get(name)))
            if act:
                return act
            summary = self.run_variant(name, S.get(name), 3)
            if summary is None:
                return "stop"
            if name == "G0" and summary.get("not_run"):
                self.stop(f"G0 (the rung-1 control) is NOT RUN ({summary.get('reason')}): no physics baseline")
                return "stop"
            if name == "G0" and R.rung1_can_stop_early(self.rule_series()):
                self.record_decision({"decision": "GOTO_RUNG2", "next": "rung2", "adopt": "G0",
                                      "reason": "G0 held 2 of 3: rule 1 has priority, so G1..G8 cannot change the "
                                                "adoption; skipped early (DECISIONS.md)",
                                      "evidence": {"variants": {"G0": R.variant_stats(self.rule_series(), "G0")}}})
                self.adopt("G0")
                self.state["phase"] = "rung2"
                return 2
            self.state["phase"] = "rung1"
            self.save_state()
        if self.only:
            return "only"
        decision = R.rung1_decision(self.rule_series())
        self.record_decision(decision)
        if decision["decision"] == "GOTO_RUNG2":
            candidates = decision["evidence"].get("candidates") or [decision["adopt"]]
            refusal = None
            chosen = None
            for candidate in candidates:
                refusal = self.adopt(candidate)
                if refusal is None:
                    chosen = candidate
                    break
                log(f"{candidate} is not expressible in rung 2 ({refusal}); trying the next winner")
            if refusal is not None:
                self.stop(refusal)
                return "stop"
            if chosen != decision["adopt"]:
                self.record_decision({"decision": "ADOPT_NEXT_WINNER", "next": "rung2", "adopt": chosen,
                                      "reason": f"{decision['adopt']} is not expressible in pick_pipeline; adopted "
                                                f"the next ranked winner {chosen}",
                                      "evidence": {"candidates": candidates}})
            self.state["phase"] = "rung2"
            return 2
        if decision["decision"] == "RUN_LEAVE_ONE_OUT":
            for name in decision["evidence"]["loo"]:
                act = self.prelaunch(f"leave-one-out {name}", EST_H["rung1"])
                if act:
                    return act
                if self.run_variant(name, S.get(name), 3) is None:
                    return "stop"
            loo = R.rung1_loo_decision(self.rule_series())
            self.record_decision(loo)
            if loo["decision"] == "RUN_VERIFY_MIN":
                spec = S.g8_min(loo["evidence"]["remove"])
                act = self.prelaunch("G8_min", EST_H["rung1"])
                if act:
                    return act
                if self.run_variant("G8_min", spec, 3) is None:
                    return "stop"
                final = R.rung1_min_decision(self.rule_series())
                self.record_decision(final)
                adopted = final["adopt"]
            else:
                adopted = loo["adopt"]
            refusal = self.adopt(adopted)
            if refusal is not None:
                self.stop(refusal)
                return "stop"
            self.state["phase"] = "rung2"
            return 2
        if decision["decision"] == "RUN_EXTRA":
            kind = decision["evidence"]["failure"]["kind"]
            for name in decision["evidence"]["extras"]:
                act = self.prelaunch(f"rung 1 extra {name}", EST_H["rung1"])
                if act:
                    return act
                if self.run_variant(name, S.get(name), 3) is None:
                    return "stop"
            after = R.rung1_after_extra(self.rule_series(), kind)
            self.record_decision(after)
            if after["decision"] == "GOTO_RUNG2":
                refusal = self.adopt(after["adopt"])
                if refusal is not None:
                    self.stop(refusal)
                    return "stop"
                self.state["phase"] = "rung2"
                return 2
            return self.rungR()
        if decision["decision"] == "GOTO_RUNGR":
            return self.rungR()
        self.stop(decision["reason"])
        return "stop"

    # --- rung 2 ------------------------------------------------------------------------------------------------
    def rung2(self) -> int | str:
        physics = self.physics or S.physics_fragments("G0")
        for name in S.RUNG2_NAMES:
            if self.only and name not in self.only:
                continue
            act = self.prelaunch(f"rung 2 {name}", EST_H["pipeline"])
            if act:
                return act
            summary = self.run_variant(name, S.rung2_spec(name, physics), 3)
            if summary is None:
                return "stop"
            if name == "K0" and summary.get("not_run"):
                self.stop(f"K0 (the as_run control) is NOT RUN ({summary.get('reason')}): no reproduction")
                return "stop"
        if self.only:
            return "only"
        g0_held = R.available(self.rule_series(), "G0") and R.held_of(self.rule_series(), "G0") >= R.MAJORITY_3
        decision = R.rung2_decision(self.rule_series(), g0_held=bool(g0_held))
        self.record_decision(decision)
        if decision["decision"] == "GOTO_RUNG4":
            self.committed = dict(self.spec_of(decision["adopt"]))
            self.state["commit_src"] = decision["adopt"]
            self.state["phase"] = "rung4"
            return 4
        if decision["decision"] == "GOTO_RUNG3":
            self.rung2_base = dict(self.spec_of(decision["adopt"]))
            self.state["phase"] = "rung3"
            return 3
        if decision["decision"] == "RUN_EXTRA":
            name = decision["next"]
            act = self.prelaunch(f"rung 2 extra {name}", EST_H["pipeline"])
            if act:
                return act
            if self.run_variant(name, S.rung2_spec(name, physics), 3) is None:
                return "stop"
            after = R.rung2_after_absik(self.rule_series())
            self.record_decision(after)
            self.stop(after["reason"])
            return "stop"
        self.stop(decision["reason"])
        return "stop"

    # --- rung 3 ------------------------------------------------------------------------------------------------
    def rung3(self) -> int | str:
        base = self.rung2_base or self.committed or S.rung2_spec("K1", self.physics or S.physics_fragments("G0"))
        variants = S.rung3_variants(base)
        ran = []
        for name in S.RUNG3_NAMES:
            if self.only and name not in self.only:
                continue
            mount = S.MOUNT_Z_STATUS.get(name)
            if mount is not None and not mount[0]:
                self.skip_variant(name, mount[1], variants[name], 3)
                continue
            act = self.prelaunch(f"rung 3 {name}", EST_H["pipeline"])
            if act:
                return act
            summary = self.run_variant(name, variants[name], 3)
            if summary is None:
                return "stop"
            if not summary.get("not_run"):
                ran.append(name)
            if summary.get("not_run"):
                log(f"{name} NOT RUN ({summary.get('reason')}); continuing rung 3")
        if self.only:
            return "only"
        decision = R.rung3_decision(self.rule_series(), ran or list(variants))
        self.record_decision(decision)
        if decision["decision"] == "GOTO_RUNG4":
            self.committed = dict(self.spec_of(decision["adopt"]))
            self.state["commit_src"] = decision["adopt"]
            self.state["phase"] = "rung4"
            return 4
        self.stop(decision["reason"])
        return "stop"

    # --- rung 4 ------------------------------------------------------------------------------------------------
    def rung4(self) -> str:
        config = as_pipeline(self.committed or S.accept10_spec(
            S.rung2_spec("K1", self.physics or S.physics_fragments("G0"))))
        act = self.prelaunch("acceptance", EST_H["accept10"])
        if act == "stop":
            return "stop"
        spec = {**config, "procedure": "pick_pipeline", "trials": 10}
        summary = self.run_variant("ACCEPT10", spec, 10)
        if summary is None:
            return "stop"
        decision = R.rung4_decision(int(summary.get("held") or 0), int(summary.get("trials") or 0))
        self.record_decision(decision)
        if decision["decision"] == "ACCEPT_PASS":
            self.write_acceptance(True, spec, summary, reason=decision["reason"])
        elif decision["decision"] == "ACCEPT_FAIL":
            self.write_acceptance(False, spec, summary, reason=decision["reason"])
        self.stop(f"acceptance: {decision['reason']}")
        return "stop"

    @staticmethod
    def source_commit() -> str:
        """M5/N3: the reviewed commit, from ``$Q4_SOURCE_COMMIT``, the repo root (``/workspace/cerberus`` in the
        container) or ``~/cerberus-q4/SOURCE_COMMIT``, with git HEAD only as the last resort."""
        source = os.environ.get("Q4_SOURCE_COMMIT", "").strip()
        if source:
            return source
        for path in (REPO_ROOT / "SOURCE_COMMIT", Path.home() / "cerberus-q4" / "SOURCE_COMMIT"):
            try:
                if path.is_file():
                    return path.read_text().strip()
            except OSError:
                pass
        try:
            return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                  timeout=30, check=False).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    def write_acceptance(self, passed: bool, spec: dict, summary: dict, reason: str = "") -> None:
        commit = self.source_commit()
        trials = int(summary.get("trials") or 0)
        complete = bool(trials == R.ACCEPT_TRIALS and not summary.get("not_run"))
        detail = reason or summary.get("reason") or ""
        if not complete and summary.get("reason") and summary["reason"] not in detail:
            detail = f"{detail}; {summary['reason']}" if detail else summary["reason"]
        doc = {"passed": passed, "held": summary.get("held"), "trials": trials,
               "trials_expected": R.ACCEPT_TRIALS,
               "complete": complete,
               "reason": detail,
               "timed_out": bool(summary.get("timed_out")),
               "dropped_rigid_only": list(self.state.get("dropped_rigid_only") or []),
               "selected_by": self.state.get("commit_src"),
               "spec": spec, "source_commit": commit, "git_commit": commit, "generated": utc_iso(),
               "trials_detail": [{k: t.get(k) for k in ("trial", "rise_mm", "held", "tags", "cube_slip_m")}
                                 for t in summary.get("trials_detail") or []]}
        name = "ACCEPTANCE_PASS" if passed else "ACCEPTANCE_FAIL"
        if not self.dry:
            write_json(self.out / "committed_config.json", doc)
            (self.out / name).write_text(json.dumps(doc, indent=2) + "\n")
            for fname in ("committed_config.json", name):
                self.upload(self.out / fname, fname)
        log(f"{name}: held {summary.get('held')}/{summary.get('trials')}")

    # --- rung R ------------------------------------------------------------------------------------------------
    def rungR(self) -> str:
        info = S.lab_reference()
        if not info.get("available"):
            decision = R.rungr_decision(None, None, not_run_reason=info.get("reason"))
            self.record_decision(decision)
            self.stop(decision["reason"])
            return "stop"
        act = self.prelaunch("REF_LAB")
        if act == "stop":
            return "stop"
        summary = self.run_variant(S.REF_LAB_NAME, S.ref_lab_spec(), 10)
        if summary is None:
            return "stop"
        decision = R.rungr_decision(int(summary.get("held") or 0), int(summary.get("trials") or 0))
        self.record_decision(decision)
        self.stop(decision["reason"])
        return "stop"

    def video_plan(self) -> dict:
        """PLAN section 7: one attempt of K0 (the failing control) and one of the best variant, last."""
        entries = []
        if "K0" in self.series and not self.series["K0"].get("not_run"):
            entries.append({"name": "K0", "spec": self.series["K0"]["spec"], "attempts": 1})
        best = self.state.get("commit_src")
        if not best:
            pick = self.best_known()
            best = pick["variant"] if pick else None
        if best and best != "K0" and best in self.series and not self.series[best].get("not_run"):
            entries.append({"name": best, "spec": self.series[best]["spec"], "attempts": 1})
        remaining = self.budget.remaining_h()
        run = bool(entries) and remaining >= 0.15
        return {"run": run, "entries": entries, "remaining_h": round(remaining, 4),
                "reason": ("ok" if run else
                           (f"remaining {remaining:.3f} h < 0.15 h" if entries else "no variant to film")),
                "renderer": "docs/arena_spike/q4/q4_video.py -> q4_run.py (spec keys capture_dir/capture_*)",
                "views": "close side view + wider view, 640x360, slowed 0.25x"}

    def run_only(self) -> int:
        """`--only NAMES`: run exactly those variants in rung order, then stop (no branching)."""
        physics = self.physics or S.physics_fragments("G0")
        base = S.rung2_spec("K1", physics)
        rung3 = S.rung3_variants(base)
        plan: list[tuple[int, str, dict, int]] = []
        for name in self.only:
            if name == "G8_min":
                plan.append((1, name, S.g8_min([]), 3))
            elif name in S.RUNG1_NAMES or name.startswith("G8-") or name in S.RUNG1_EXTRA_NAMES:
                plan.append((1, name, S.get(name), 3))
            elif name in S.RUNG2_HOLD or name in S.RUNG2_ABS_IK:
                plan.append((2, name, S.rung2_spec(name, physics), 3))
            elif name in rung3:
                plan.append((3, name, rung3[name], 3))
            elif name == S.ACCEPT10_NAME:
                plan.append((4, name, {**as_pipeline(self.committed or base), "trials": 10}, 10))
            else:
                log(f"--only {name}: unknown variant; skipped")
        for _rung, name, spec, attempts in sorted(plan, key=lambda item: item[0]):
            act = self.prelaunch(f"--only {name}", self._est(name, spec))
            if act:
                log(f"--only: budget action {act}; stopping the remaining names")
                break
            if self.run_variant(name, spec, attempts) is None:
                break
        self.state["phase"] = "only"
        return 0

    def resolve_accept_config(self, value: str) -> dict:
        """--accept-config: 'default', a variant name, or a committed_config.json path -> a pick_pipeline spec."""
        value = (value or "").strip()
        if value in ("", "default"):
            return {**S.physics_fragments("G2"), "procedure": "pick_pipeline", "hold": "as_run"}
        path = Path(value)
        if path.is_file():
            doc = json.loads(path.read_text())
            spec = doc.get("spec") if isinstance(doc, dict) and "spec" in doc else doc
            return as_pipeline(dict(spec))
        if value in S.RUNG1_NAMES:
            return {**S.physics_fragments(value), "procedure": "pick_pipeline", "hold": "as_run"}
        if value in S.RUNG2_HOLD or value in S.RUNG2_ABS_IK:
            return S.rung2_spec(value, self.physics or S.physics_fragments("G2"))
        raise ValueError(f"--accept-config {value!r} is not 'default', a variant name or a config file")

    def write_selected_config(self, spec: dict) -> None:
        doc = {"spec": spec, "selected_by": "--accept-config", "source_commit": self.source_commit(),
               "generated": utc_iso()}
        if self.dry:
            self.dry_lines.append(f"COMMITTED_CONFIG {json.dumps(doc)}")
            return
        write_json(self.out / "committed_config.json", doc)
        self.upload(self.out / "committed_config.json", "committed_config.json")

    # --- orchestration -----------------------------------------------------------------------------------------
    def run(self) -> int:
        phase = self.state.get("phase") or "rung1"
        if isinstance(phase, int):
            phase = f"rung{phase}"
        if self.state.get("stopped"):
            log(f"state says stopped: {self.state.get('reason')}")
            phase = "stopped"
        if phase == "only":
            phase = "rung1"
        if getattr(self.args, "accept_config", ""):
            try:
                self.committed = self.resolve_accept_config(self.args.accept_config)
            except (ValueError, json.JSONDecodeError) as exc:
                self.stop(f"--accept-config: {exc}")
                self.finish()
                return 0
            self.write_selected_config(self.committed)
            self.state["commit_src"] = f"--accept-config {self.args.accept_config}"
            phase = "rung4"
            log(f"--accept-config {self.args.accept_config}: running ACCEPT10 only")
        if phase == "rung4" and not self.args.resume and self.committed is None:
            path = self.out / "committed_config.json"
            if path.is_file():
                try:
                    self.committed = as_pipeline(json.loads(path.read_text())["spec"])
                except (KeyError, json.JSONDecodeError):
                    self.committed = None
            if self.committed is None:
                self.stop("--from-rung 4 needs a committed config: run the rungs first or pass --resume "
                          "(committed_config.json not found)")
                self.finish()
                return 0
        log(f"start phase={phase} mode={self.mode} budget={self.budget.describe()} r2={self.r2 or '(none)'}")
        if self.dry:
            self.gate()
        if self.only:
            rc = self.run_only()
            self.finish()
            return rc
        guard = 0
        while phase not in ("stop", "stopped", "only", "post"):
            guard += 1
            if guard > 40:
                self.stop("driver loop guard: phase did not advance")
                break
            if phase == "rung1":
                phase = self.rung1()
            elif phase == "rung2":
                phase = self.rung2()
            elif phase == "rung3":
                phase = self.rung3()
            elif phase == "rung4":
                phase = self.rung4()
            elif phase in ("rungR", "rungr"):
                phase = self.rungR()
            else:
                self.stop(f"unknown phase {phase!r}")
                break
            if phase == 4:
                phase = "rung4"
            elif phase == 3:
                phase = "rung3"
            elif phase == 2:
                phase = "rung2"
            if phase not in ("rung1", "rung2", "rung3", "rung4", "rungR"):
                break
        self.state["phase"] = "stopped" if self.state.get("stopped") else str(phase)
        self.finish()
        return 0

    def finish(self) -> None:
        verdict = {
            "mode": self.mode, "scenario": self.scenario, "generated": utc_iso(),
            "phase": self.state.get("phase"), "stopped": self.state.get("stopped"),
            "reason": self.state.get("reason"), "budget": self.budget.doc(), "gate": self.state.get("gate"),
            "committed": self.committed, "commit_src": self.state.get("commit_src"),
            "ccd_note": self.state.get("ccd_note"),
            "physics_src": self.state.get("physics_src"),
            "decisions": self.decisions,
            "variants": {name: {k: v for k, v in summary.items() if k != "trials_detail"}
                         for name, summary in self.series.items()},
            "trials": [{"variant": name, "trial": t.get("trial"), "rise_mm": t.get("rise_mm"),
                        "held": t.get("held"), "tags": t.get("tags"),
                        "cube_slip_m": t.get("cube_slip_m"),
                        "offset_at_close": t.get("offset_at_close")}
                       for name, summary in self.series.items()
                       for t in summary.get("trials_detail") or []],
            "not_run": [name for name, summary in self.series.items() if summary.get("not_run")],
            "missing": [n for names in S.RUNGS.values() for n in names if n not in self.series],
            "authorization": {"real_mode": self.mode == "real"},
        }
        if self.dry:
            self.dry_lines.append(f"BUDGET {self.budget.describe()}")
            self.dry_lines.extend(
                f"DECISION {d.get('decision')} -> {d.get('next')} adopt={d.get('adopt')}: {d.get('reason')}"
                for d in self.decisions)
            plan = self.out / "dry_run_plan.txt"
            plan.write_text("\n".join(self.dry_lines) + "\n")
            print("\n".join(self.dry_lines))
            log(f"dry-run plan written to {plan}; nothing was executed or uploaded")
            return
        write_json(self.out / "ladder_verdict.json", verdict)
        self.upload(self.out / "ladder_verdict.json", "ladder_verdict.json")
        plan = self.video_plan()
        write_json(self.out / "video_plan.json", plan)
        self.upload(self.out / "video_plan.json", "video_plan.json")
        self.save_state()
        log(f"verdict: {self.state.get('phase')} stopped={self.state.get('stopped')} "
            f"({self.state.get('reason')})")


def load_scenarios(path: str | None) -> None:
    """Optional extra scenario file for fake mode (a JSON merge over q4_fake_run.SCENARIOS)."""
    if not path:
        return
    import q4_fake_run

    extra = json.loads(Path(path).read_text())
    for name, table in extra.items():
        q4_fake_run.SCENARIOS.setdefault(name, {}).update(table)


def main(argv=None) -> int:
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")  # every launch inherits them (box 1204007 startup crash)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("real", "fake", "dry-run"), default="real")
    ap.add_argument("--out", default="docs/arena_spike/q4/run")
    ap.add_argument("--r2-target", default=os.environ.get("Q4_R2_TARGET", ""))
    ap.add_argument("--session-start-epoch", type=float, default=0.0)
    ap.add_argument("--cap-h", type=float, default=B.LADDER_CAP_H)
    ap.add_argument("--cap-usd", type=float, default=B.LADDER_CAP_USD)
    ap.add_argument("--only", default="", help="comma-separated variant names (no branching)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--from-rung", type=int, default=0, choices=(0, 1, 2, 3, 4))
    ap.add_argument("--stills", dest="stills", action="store_true", default=True)
    ap.add_argument("--no-stills", dest="stills", action="store_false")
    ap.add_argument("--fake-scenario", default="default")
    ap.add_argument("--scenario-file", default="")
    ap.add_argument("--accept-config", default="",
                    help="run ACCEPT10 only on this config: 'default' (G2 physics + hold as_run + normal cube), a "
                         "variant name, or a committed_config.json path")
    args = ap.parse_args(argv)
    # H2: 0 means "not given"; on --resume the saved session_start wins (see Ladder.load_state).
    load_scenarios(args.scenario_file)
    ladder = Ladder(args)
    if args.from_rung and not args.resume:
        ladder.state["phase"] = f"rung{args.from_rung}"
    try:
        return ladder.run()
    except Exception:  # noqa: BLE001 - always leave the traceback and the state behind
        tb = traceback.format_exc()
        (Path(args.out) / "driver_error.txt").write_text(tb)
        log(tb)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
