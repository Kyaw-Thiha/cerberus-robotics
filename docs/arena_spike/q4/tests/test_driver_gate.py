"""End-to-end CPU gate for the Q4 ladder driver: real writers, real verdict code, real rclone uploads.

Each case runs ``q4_ladder_driver.py --mode fake`` as a subprocess against an in-process rclone alias remote named
``r2`` (a temp directory) — the same remote name the box has — and asserts on the decision path in
``ladder_verdict.json`` AND on the files that actually landed in the bucket. The fake runner writes the same
artefact names as ``q4_run.py``; the driver parses the trace with ``q3_arena_driver.parse_trace``, tags it with
``verdicts.trial_tags`` and uploads through ``upload.py`` — none of that is mocked.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DRIVER = REPO / "docs/arena_spike/q4/q4_ladder_driver.py"
Q4 = REPO / "docs/arena_spike/q4"


def run_gate(tmp_path: Path, scenario: str, *, start_offset_s: float = 0.0, extra=(), out: Path | None = None):
    r2_root = tmp_path / "r2"
    r2_root.mkdir(exist_ok=True)
    conf = tmp_path / "rclone.conf"
    conf.write_text(f"[r2]\ntype = alias\nremote = {r2_root}\n")
    out = out or (tmp_path / "out")
    cmd = [sys.executable, str(DRIVER), "--mode", "fake", "--fake-scenario", scenario,
           "--out", str(out), "--r2-target", "r2:gate-bucket/q4",
           "--session-start-epoch", str(time.time() + start_offset_s), *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False,
                          env=dict(os.environ, RCLONE_CONFIG=str(conf)))
    assert proc.returncode == 0, proc.stderr[-3000:]
    verdict_path = out / "ladder_verdict.json"
    assert verdict_path.is_file(), proc.stdout[-3000:] + proc.stderr[-3000:]
    return out, json.loads(verdict_path.read_text()), r2_root / "gate-bucket" / "q4"


def path_of(verdict: dict) -> list[tuple]:
    return [(d["decision"], d.get("next"), d.get("adopt")) for d in verdict["decisions"]]


def summary(out: Path, name: str) -> dict:
    return json.loads((out / name / "summary.json").read_text())


# --- rung 1 -> rung 2 -> acceptance ----------------------------------------------------------------------------
def test_g0_holds_k_rules_and_acceptance_passes(tmp_path):
    out, verdict, bucket = run_gate(tmp_path, "default")
    assert path_of(verdict) == [("GOTO_RUNG2", "rung2", "G0"), ("GOTO_RUNG4", "rung4", "K2"),
                                ("ACCEPT_PASS", "post_acceptance", None)]
    assert verdict["commit_src"] == "K2" and verdict["stopped"] is True
    assert verdict["committed"]["hold"] == "closed_loop" and verdict["committed"]["arm_drive_scale"] == 3.0
    assert (out / "ACCEPTANCE_PASS").is_file() and not (out / "ACCEPTANCE_FAIL").exists()
    assert (bucket / "ACCEPTANCE_PASS").is_file() and (bucket / "committed_config.json").is_file()
    for name in ("G0", "K0", "K1", "K2", "ACCEPT10"):
        assert (out / name / "summary.json").is_file(), name
        for fname in ("summary.json", "readback.json", "trace.jsonl", "physics_dump.json",
                      "contact_normals.jsonl", "arm_error.jsonl", "run.log", "launches.json"):
            assert (bucket / name / fname).is_file(), (name, fname)
        assert json.loads((out / name / "readback.json").read_text())["ok"], name
    assert any((bucket / "ACCEPT10" / "stills").glob("*.png"))
    assert (bucket / "ladder_state.json").is_file() and (bucket / "ladder_results.md").is_file()
    assert (bucket / "gate.json").is_file()
    assert summary(out, "G0")["held"] == 2
    assert summary(out, "ACCEPT10")["held"] == 7


def test_g0_fails_and_g3_holds_then_acceptance_fails(tmp_path):
    out, verdict, bucket = run_gate(tmp_path, "g3_holds_accept_fails")
    assert path_of(verdict) == [("GOTO_RUNG2", "rung2", "G3"), ("GOTO_RUNG4", "rung4", "K1"),
                                ("ACCEPT_FAIL", "stop", None)]
    assert (out / "ACCEPTANCE_FAIL").is_file() and not (out / "ACCEPTANCE_PASS").exists()
    assert (bucket / "ACCEPTANCE_FAIL").is_file()
    # the rung-2 spec carries the physics rung 1 adopted (G3 = friction only; G3 does not change the asset)
    assert summary(out, "K1")["spec"]["pad_friction"] == 2.0
    assert summary(out, "K1")["spec"]["asset"] == "patched"


def test_only_g8_holds_runs_leave_one_out_and_verifies_g8_min(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "only_g8_holds")
    assert [p[0] for p in path_of(verdict)][:3] == ["RUN_LEAVE_ONE_OUT", "RUN_VERIFY_MIN", "GOTO_RUNG2"]
    assert path_of(verdict)[2][2] == "G8_min"
    assert verdict["commit_src"] == "K1"
    spec = summary(out, "G8_min")["spec"]
    assert "close_ramp_s" not in spec        # G1 was unnecessary
    assert spec["ccd"] is False              # G7 stays, but CCD is not applicable on this stack
    assert spec["pad_friction"] == 2.0       # G3 stayed
    for name in [f"G8-G{i}" for i in range(1, 8)]:
        assert (out / name / "summary.json").is_file(), name


# --- nothing holds: the tag branches and rung R ----------------------------------------------------------------
def test_nothing_holds_penetration_runs_10mm_pad_boxes_then_rung_r(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "nothing_penetration")
    assert path_of(verdict)[:2] == [("RUN_EXTRA", "G2_10mm", None), ("GOTO_RUNGR", "rungR", None)]
    assert path_of(verdict)[-1][0] == "STOP_UNCOVERED"
    assert summary(out, "G2_10mm")["spec"]["pad_box_thickness_mm"] == 10.0
    assert summary(out, "G8")["tags"].get("PENETRATION") == 3
    assert "NOT AVAILABLE" in verdict["reason"]
    assert "K0" not in verdict["variants"]


def test_nothing_holds_expelled_runs_pad_boxes_with_friction(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "nothing_expelled")
    assert path_of(verdict)[0] == ("RUN_EXTRA", "G2G3", None)
    spec = summary(out, "G2G3")["spec"]
    assert spec["asset"] == "padboxes" and spec["pad_friction"] == 2.0
    assert summary(out, "G8")["tags"].get("EXPELLED") == 3
    assert path_of(verdict)[-1][0] == "STOP_UNCOVERED"


def test_nothing_holds_blocked_runs_x10_and_half_speed_then_rung_r(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "nothing_blocked")
    assert path_of(verdict)[0] == ("RUN_EXTRA", "G34x10", None)
    assert summary(out, "G34x10")["spec"]["pad_friction"] == 10.0
    assert summary(out, "G34x10_half")["spec"]["lift_speed_scale"] == 0.5
    assert summary(out, "G8")["tags"].get("BLOCKED") == 3
    assert path_of(verdict)[-1][0] == "STOP_UNCOVERED"


def test_blocked_half_speed_extra_holding_is_adopted(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "blocked_half_holds")
    assert ("GOTO_RUNG2", "rung2", "G34x10_half") in path_of(verdict)
    assert path_of(verdict)[-1][0] == "ACCEPT_PASS"


def test_nothing_holds_untagged_goes_straight_to_rung_r(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "nothing_untagged")
    assert path_of(verdict)[0] == ("GOTO_RUNGR", "rungR", None)
    assert path_of(verdict)[-1][0] == "STOP_UNCOVERED"
    assert not (out / "G2_10mm").exists() and not (out / "G34x10").exists()


# --- rung 2 branches -------------------------------------------------------------------------------------------
def test_k0_unstable_stops(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "k0_unstable")
    assert path_of(verdict)[-1][0] == "STOP"
    assert "not stable" in verdict["reason"]
    assert not (out / "ACCEPT10").exists()


def test_high_rise_with_g0_held_requests_abs_ik_then_stops(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "k_high_g0_held")
    assert path_of(verdict)[-2] == ("RUN_EXTRA", "K_absIK", None)
    assert path_of(verdict)[-1][0] == "STOP"
    absik = summary(out, "K_absIK")
    assert absik["not_run"] is True and "NOT SUPPORTED" in absik["reason"]
    assert not (out / "ACCEPT10").exists()


def test_rise_gone_but_not_held_goes_through_rung3_to_acceptance(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "rise_gone_not_held")
    decisions = [p[0] for p in path_of(verdict)]
    assert "GOTO_RUNG3" in decisions and decisions[-1] == "ACCEPT_PASS"
    assert verdict["commit_src"] == "R3_off0"
    assert summary(out, "R3_off0")["held"] == 2
    # the offset variants ran and their specs carry the commanded offsets
    off = summary(out, "R3_off-0.012")
    assert off["spec"]["pick_center_dz"] == -0.012
    # M3: achieved-vs-commanded offset and the runner's limit field are on every trial row
    trial = off["trials_detail"][0]
    assert trial["commanded_offset_m"] == -0.012
    assert "achieved_offset_m" in trial and "offset_delta_m" in trial
    assert isinstance(trial["at_limit"], bool)
    # M2: the mount variants are NOT RUN with a documented reason instead of spending launches
    for name in ("R3_mount0.0", "R3_mount0.07"):
        mount = summary(out, name)
        assert mount["not_run"] is True and mount["reason"]
        assert not (out / name / "run.log").exists()
    assert "NOT SUPPORTED" in summary(out, "R3_mount0.0")["reason"]
    assert "DUPLICATE" in summary(out, "R3_mount0.07")["reason"]


def test_gap_between_5_and_15_mm_is_stop_uncovered(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "gap_between_5_and_15")
    assert path_of(verdict)[-1][0] == "STOP_UNCOVERED"
    assert "10.0" in verdict["reason"]
    assert not (out / "ACCEPT10").exists()


# --- budget ----------------------------------------------------------------------------------------------------
def test_budget_at_80_percent_mid_rung1_jumps_to_rung4_with_the_best_known_config(tmp_path):
    # G0 fails and G3 holds, so rung 1 runs G0..G8 (no early stop) and the jump lands mid-rung-1.
    out, verdict, _ = run_gate(tmp_path, "g3_holds_accept_fails", start_offset_s=-1.7 * 3600)
    decisions = [p[0] for p in path_of(verdict)]
    assert "JUMP_RUNG4" in decisions
    jump = next(d for d in verdict["decisions"] if d["decision"] == "JUMP_RUNG4")
    assert jump["adopt"] == "G3"                      # the only rung-1 variant that held so far
    assert verdict["committed"]["procedure"] == "pick_pipeline"
    assert "G5" not in verdict["variants"] and "G8" not in verdict["variants"]
    assert path_of(verdict)[-1][0] == "ACCEPT_FAIL"   # the scenario's ACCEPT10 holds 3 of 10


def test_budget_exhausted_stops_before_any_variant(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "default", start_offset_s=-3 * 3600)
    assert verdict["stopped"] is True and "budget exhausted" in verdict["reason"]
    assert verdict["variants"] == {}
    assert not (out / "G0").exists()


# --- launch recovery -------------------------------------------------------------------------------------------
def test_kit_startup_crash_then_success(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "crash_once")
    launches = json.loads((out / "G0" / "launches.json").read_text())
    assert launches["launch_count"] == 2 and launches["crash_count"] == 1
    assert summary(out, "G0")["held"] == 2
    assert path_of(verdict)[-1][0] == "ACCEPT_PASS"


def test_kit_startup_crash_three_times_marks_g0_not_run_and_stops(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "crash_x3")
    g0 = summary(out, "G0")
    assert g0["not_run"] is True and "kit_startup_crash" in g0["reason"]
    assert json.loads((out / "G0" / "launches.json").read_text())["launch_count"] == 3
    assert verdict["stopped"] is True and "G0 (the rung-1 control) is NOT RUN" in verdict["reason"]
    assert not (out / "K0").exists()


def test_fast_cuda_failure_gets_exactly_one_relaunch(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "cuda_once")
    launches = json.loads((out / "G0" / "launches.json").read_text())
    assert launches["launch_count"] == 2 and launches["cuda_relaunch"] is True
    assert summary(out, "G0")["held"] == 2
    assert path_of(verdict)[-1][0] == "ACCEPT_PASS"


def test_torch_false_stops_before_any_launch(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "torch_false")
    assert verdict["gate"]["torch_cuda"] is False
    assert "torch.cuda.is_available() is False" in verdict["reason"]
    # the gate hook refuses the child before it runs: no trace, no summary from a measurement
    assert not (out / "G0" / "trace.jsonl").exists()
    assert all(v.get("not_run") for v in verdict["variants"].values())


def test_stills_oom_does_not_cost_the_trial(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "stills_oom")
    launches = json.loads((out / "G0" / "launches.json").read_text())
    assert launches.get("stills_retry") == "no-stills"
    assert summary(out, "G0")["stills"]["status"].startswith("NOT RUN (OOM")
    assert summary(out, "G0")["held"] == 2
    assert path_of(verdict)[-1][0] == "ACCEPT_PASS"


def test_readback_failure_marks_g0_not_run_and_stops(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "readback_fail")
    g0 = summary(out, "G0")
    assert g0["not_run"] is True and "read-back failed" in g0["reason"]
    assert verdict["stopped"] is True and "G0 (the rung-1 control) is NOT RUN" in verdict["reason"]
    assert not (out / "G1").exists()


# --- orchestration ---------------------------------------------------------------------------------------------
def test_only_runs_the_named_variants(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "default", extra=("--only", "G0,K1"))
    assert set(verdict["variants"]) == {"G0", "K1"}
    assert not (out / "ACCEPT10").exists()
    assert verdict["phase"] == "only"


def test_resume_after_a_partial_run_does_not_repeat_work(tmp_path):
    out, first, _ = run_gate(tmp_path, "default", extra=("--only", "G0"))
    assert set(first["variants"]) == {"G0"} and first["phase"] == "only"
    marker = (out / "G0" / ".fake_launches").read_text()
    _, second, bucket = run_gate(tmp_path, "default", extra=("--resume",), out=out)
    assert (out / "G0" / ".fake_launches").read_text() == marker  # G0 was not relaunched
    assert path_of(second)[0] == ("GOTO_RUNG2", "rung2", "G0")
    assert path_of(second)[-1][0] == "ACCEPT_PASS"
    assert (bucket / "ladder_state.json").is_file()


def test_dry_run_prints_commands_and_executes_nothing(tmp_path):
    r2_root = tmp_path / "r2"
    r2_root.mkdir()
    conf = tmp_path / "rclone.conf"
    conf.write_text(f"[r2]\ntype = alias\nremote = {r2_root}\n")
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(DRIVER), "--mode", "dry-run", "--fake-scenario", "default", "--out", str(out),
         "--r2-target", "r2:gate-bucket/q4", "--session-start-epoch", str(time.time())],
        capture_output=True, text=True, timeout=120, check=False, env=dict(os.environ, RCLONE_CONFIG=str(conf)))
    assert proc.returncode == 0, proc.stderr[-2000:]
    plan = (out / "dry_run_plan.txt").read_text()
    assert "LAUNCH G0" in plan and "UPLOAD" in plan and "GATE docker run" in plan
    assert "LAUNCH ACCEPT10" in plan
    assert "DECISION GOTO_RUNG2" in plan and "DECISION ACCEPT_PASS" in plan
    assert not (out / "ladder_verdict.json").exists()
    assert not (out / "G0").exists()
    assert not any(r2_root.rglob("*"))


# --- review round: C1/C2/C3, H2-H6, M2/M4/M8 ---------------------------------------------------------------
def test_timeout_after_a_complete_run_uses_the_data(tmp_path):
    # N1: a post-completion shutdown hang (rc 124) with all 3 attempts written is a finished result.
    out, verdict, _ = run_gate(tmp_path, "timeout")
    g0 = summary(out, "G0")
    assert g0["not_run"] is False and g0["held"] == 2 and g0["timed_out"] is True
    assert json.loads((out / "G0" / "launches.json").read_text())["timed_out"] is True
    assert (out / "K0").exists()          # the ladder continued with the trial data


def test_timeout_after_a_cut_run_is_not_run(tmp_path):
    # N1: the same rc 124 with attempts missing is genuinely partial and must not feed a rule.
    out, verdict, _ = run_gate(tmp_path, "timeout_cut")
    g0 = summary(out, "G0")
    assert g0["not_run"] is True and "timed out" in g0["reason"] and "2 of 3" in g0["reason"]
    assert verdict["stopped"] is True and not (out / "K0").exists()


def test_acceptance_timeout_after_a_complete_run_can_pass(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "accept_timeout")
    acc = summary(out, "ACCEPT10")
    assert acc["not_run"] is False and acc["timed_out"] is True and acc["held"] == 7
    assert path_of(verdict)[-1][0] == "ACCEPT_PASS"
    assert (out / "ACCEPTANCE_PASS").is_file()


def test_acceptance_timeout_after_a_cut_run_fails_with_the_reason(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "accept_timeout_cut")
    acc = summary(out, "ACCEPT10")
    assert acc["not_run"] is True and "timed out" in acc["reason"]
    assert path_of(verdict)[-1][0] == "ACCEPT_FAIL"
    doc = json.loads((out / "ACCEPTANCE_FAIL").read_text())
    assert doc["complete"] is False and doc["trials_expected"] == 10
    assert "timed out" in doc["reason"]


def test_rung1_tries_the_next_expressible_winner(tmp_path):
    # N2: G1 and G3 both hold; G1's only knob is the rigid-only ramp, so G3 must be adopted instead of stopping.
    out, verdict, _ = run_gate(tmp_path, "g1_and_g3_hold")
    decisions = [d for d in verdict["decisions"] if d["decision"] == "GOTO_RUNG2"]
    assert decisions and decisions[0]["adopt"] == "G1"      # the rule ranks G1 first
    fallback = [d for d in verdict["decisions"] if d["decision"] == "ADOPT_NEXT_WINNER"]
    assert fallback and fallback[0]["adopt"] == "G3"        # ... but G1 is not expressible, so G3 is adopted
    assert verdict["stopped"] is True and verdict["reason"].startswith("acceptance")
    assert summary(out, "K1")["spec"]["pad_friction"] == 2.0
    assert (out / "K1").exists() and (out / "K0").exists()
    assert "DROPPED_RIGID_ONLY" in json.dumps(verdict["decisions"])  # G1 was tried and dropped first
    assert "close_ramp_s" not in (verdict.get("committed") or {})


def test_malformed_spec_exit_2_stops_the_ladder(tmp_path):
    # N7: exit 2 is our bug, not a legitimate NOT RUN.
    out, verdict, _ = run_gate(tmp_path, "bad_spec")
    assert verdict["stopped"] is True and "driver bug" in verdict["reason"]
    assert "BAD SPEC" in verdict["reason"]
    assert not (out / "G1").exists()


def test_report_attempts_done_seam_is_enforced(tmp_path):
    # N8: the trace has all 3 groups but the report says one attempt fewer -> NOT RUN.
    out, verdict, _ = run_gate(tmp_path, "report_short")
    g0 = summary(out, "G0")
    assert g0["not_run"] is True and "attempts_done" in g0["reason"]
    assert verdict["stopped"] is True


def test_last_attempt_without_lift_rows_is_not_run(tmp_path):
    # N8/N1: trials == attempts but the last attempt has no lift rows -> partial, NOT RUN.
    out, verdict, _ = run_gate(tmp_path, "missing_lift_last")
    g0 = summary(out, "G0")
    assert g0["not_run"] is True and "close/lift" in g0["reason"]
    assert verdict["stopped"] is True


def test_empty_trace_with_a_runner_refusal_reason_keeps_it(tmp_path):
    # ctrl N9: no rows, but report.json explains why -> that reason, not "short run".
    out, verdict, _ = run_gate(tmp_path, "empty_trace_notrun")
    g0 = summary(out, "G0")
    assert g0["not_run"] is True and "mount_z=0.0 refused" in g0["reason"]
    assert "short run" not in g0["reason"]
    assert verdict["stopped"] is True


def test_short_run_is_not_run_and_stops_the_ladder(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "short_run")
    g0 = summary(out, "G0")
    assert g0["not_run"] is True and "short run" in g0["reason"]
    assert verdict["stopped"] is True and not (out / "G1").exists()


def test_short_acceptance_is_a_failed_acceptance_run(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "short_accept")
    acc = summary(out, "ACCEPT10")
    assert acc["not_run"] is True and "short run" in acc["reason"]
    assert path_of(verdict)[-1][0] == "ACCEPT_FAIL"
    assert (out / "ACCEPTANCE_FAIL").is_file() and not (out / "ACCEPTANCE_PASS").exists()


def test_only_g1_holding_stops_because_slow_close_cannot_be_expressed(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "only_g1_holds")
    decisions = [p[0] for p in path_of(verdict)]
    assert "DROPPED_RIGID_ONLY" in decisions
    assert verdict["stopped"] is True
    assert "slow close" in verdict["reason"] and "pick_pipeline" in verdict["reason"]
    assert "K0" not in verdict["variants"]
    # the adopted physics never reached a pipeline spec with close_ramp_s
    assert "close_ramp_s" not in (verdict.get("committed") or {})


def test_gpu_gate_blocks_a_relaunch_after_the_crash(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "gate_dies_after_first")
    launches = json.loads((out / "G0" / "launches.json").read_text())
    assert launches["launch_count"] == 2          # crash + one gated refusal
    assert summary(out, "G0")["not_run"] is True
    assert (out / "G0" / ".fake_launches").read_text() == "1"  # the refused relaunch never started
    assert verdict["stopped"] is True


def test_stills_oom_before_the_trace_still_gets_a_no_stills_retry(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "stills_oom_early")
    launches = json.loads((out / "G0" / "launches.json").read_text())
    assert launches.get("stills_retry") == "no-stills"
    assert summary(out, "G0")["held"] == 2
    assert path_of(verdict)[-1][0] == "ACCEPT_PASS"


def test_readback_failure_is_reported_ahead_of_the_crash_label(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "crash_after_refusal")
    g0 = summary(out, "G0")
    assert g0["not_run"] is True and "NOT SUPPORTED" in g0["reason"]
    assert "kit_startup_crash" not in g0["reason"]
    assert verdict["stopped"] is True


def test_budget_does_not_start_a_variant_that_does_not_fit(tmp_path):
    out, verdict, _ = run_gate(tmp_path, "default", start_offset_s=-2.48 * 3600)
    assert verdict["stopped"] is True and "does not fit" in verdict["reason"]
    assert not (out / "G0").exists()


def test_dry_run_decision_path_uses_the_scenario_failure_kind(tmp_path):
    r2_root = tmp_path / "r2"
    r2_root.mkdir()
    conf = tmp_path / "rclone.conf"
    conf.write_text(f"[r2]\ntype = alias\nremote = {r2_root}\n")
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(DRIVER), "--mode", "dry-run", "--fake-scenario", "nothing_penetration",
         "--out", str(out), "--r2-target", "r2:gate-bucket/q4", "--session-start-epoch", str(time.time())],
        capture_output=True, text=True, timeout=120, check=False, env=dict(os.environ, RCLONE_CONFIG=str(conf)))
    assert proc.returncode == 0, proc.stderr[-2000:]
    plan = (out / "dry_run_plan.txt").read_text()
    assert "RUN_EXTRA -> G2_10mm" in plan
    assert "GOTO_RUNGR" in plan


def test_from_rung4_without_a_committed_config_refuses(tmp_path):
    # N16
    out, verdict, _ = run_gate(tmp_path, "default", extra=("--from-rung", "4"))
    assert verdict["stopped"] is True and "committed config" in verdict["reason"]
    assert not (out / "ACCEPT10").exists()


def test_from_rung4_uses_a_committed_config_file(tmp_path):
    # N16: a committed_config.json on disk is the config to accept.
    out = tmp_path / "out"
    out.mkdir()
    (out / "committed_config.json").write_text(json.dumps({
        "spec": {"procedure": "pick_pipeline", "hold": "closed_loop"}}))
    out, verdict, _ = run_gate(tmp_path, "default", extra=("--from-rung", "4"), out=out)
    assert (out / "ACCEPT10").exists()
    assert path_of(verdict)[-1][0] == "ACCEPT_PASS"


def test_one_gpu_gate_call_per_launch(tmp_path):
    # N6: the gate hook inside the launch is the only gate (no duplicate before run_variant).
    out, verdict, _ = run_gate(tmp_path, "default", extra=("--only", "G0"))
    state = json.loads((out / "ladder_state.json").read_text())
    assert state["gate"]["call"] == 1


def test_accept_config_runs_acceptance_only(tmp_path):
    # Task 4: --accept-config default = G2 physics + hold as_run + normal cube, ACCEPT10 only.
    out, verdict, _ = run_gate(tmp_path, "default", extra=("--accept-config", "default"))
    assert set(verdict["variants"]) == {"ACCEPT10"}
    assert path_of(verdict)[-1][0] == "ACCEPT_PASS"
    doc = json.loads((out / "committed_config.json").read_text())
    assert str(doc["selected_by"]).startswith("--accept-config")
    spec = doc["spec"]
    assert spec["procedure"] == "pick_pipeline" and spec["hold"] == "as_run"
    assert spec["asset"] == "padboxes" and spec["drive_stiffness"] == 1000.0


def test_accept_config_accepts_a_json_file(tmp_path):
    cfg = tmp_path / "chosen.json"
    cfg.write_text(json.dumps({"spec": {"procedure": "pick_pipeline", "hold": "closed_loop"}}))
    out, verdict, _ = run_gate(tmp_path, "default", extra=("--accept-config", str(cfg)))
    assert set(verdict["variants"]) == {"ACCEPT10"}
    doc = json.loads((out / "committed_config.json").read_text())
    assert doc["spec"]["hold"] == "closed_loop"
