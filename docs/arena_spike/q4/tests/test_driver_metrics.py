"""Per-trial metrics added for the review: strict HELD radius (M6), offsets, limit; source commit (M5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

Q4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Q4))
sys.path.insert(0, str(Q4.parent / "q3"))

import q4_fake_run as F
import q4_ladder_driver as D


def write_trace(path: Path, held: bool, strict_break: bool) -> None:
    values = {"rise": 1.0, "held": held, "sep": 0.054, "disp": 0.001, "slip": 0.0}
    rows = F.attempt_rows(values, rigid=True)
    top = [r for r in rows if r["phase"] == "top"]
    if strict_break and len(top) > 1:
        # the best row (first at the top height) stays on the cube; a later top row drifts 2 cm
        top[-1]["pad_w"] = [[top[-1]["pad_w"][0][0], top[-1]["pad_w"][0][1], top[-1]["pad_w"][0][2] - 0.02],
                            [top[-1]["pad_w"][1][0], top[-1]["pad_w"][1][1], top[-1]["pad_w"][1][2] - 0.02]]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def summary_for(tmp_path: Path, held: bool, strict_break: bool) -> dict:
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, held, strict_break)
    readback = {"ok": True, "observed": {"cube": {"edge_m": 0.048}}}
    return D.build_summary("G0", {"procedure": "rung1_rigid"}, trace, readback, {}, {"status": "ok"}, 1)


def test_plan_held_and_q3_held_are_reported_side_by_side(tmp_path):
    loose = summary_for(tmp_path, held=True, strict_break=False)
    assert loose["trials_detail"][0]["held"] is True          # PLAN definition
    assert loose["trials_detail"][0]["held_q3"] is True       # Q3 agrees on a clean hold
    assert loose["trials_detail"][0]["held_strict"] is True

    drifted = summary_for(tmp_path, held=True, strict_break=True)
    trial = drifted["trials_detail"][0]
    assert trial["held_q3"] is True             # Q3's one-instant radius still passes
    assert trial["held"] is False               # PLAN: not within 1 cm for the whole second
    assert trial["held_strict"] is False
    assert trial["lift"]["pad_mid_dist_window_max_m"] > 0.01
    assert drifted["held_definition"]["held_q3_trials"] == 1
    assert drifted["held_definition"]["held_strict_trials"] == 0


def test_plan_held_survives_a_noisy_height_window(tmp_path):
    # Box 1204613 D6: the cube is carried ~10 cm at 2 mm but the z-stability window is short. PLAN HELD must be
    # true, Q3 HELD false.
    values = {"rise": 1.0, "held": True, "sep": 0.054, "disp": 0.001, "slip": 0.0}
    rows = F.attempt_rows(values, rigid=False)
    top = [r for r in rows if r["phase"] == "above_place"]
    for i, row in enumerate(top):
        jitter = 0.012 if i % 2 else -0.002
        row["pick_z"] = round(row["pick_z"] + jitter, 4)
        for pad in row["pad_w"]:
            pad[2] = round(pad[2] + jitter, 4)
    trace = tmp_path / "trace.jsonl"
    trace.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    readback = {"ok": True, "observed": {"cube": {"edge_m": 0.048}}}
    summary = D.build_summary("K1", {"hold": "closed_loop"}, trace, readback, {}, {}, 1)
    trial = summary["trials_detail"][0]
    assert trial["held_q3"] is False
    assert trial["held"] is True
    assert trial["lift"]["held_window_ok"] is True
    assert trial["contact_state"] in ("measured", "NOT MEASURED")


def test_contact_precondition_only_when_contact_data_exist():
    base = {"lift": {"held_window_ok": True}, "close": {}, "tags": []}
    not_measured = {**base, "contact": {"available": False}}
    measured_ok = {**base, "contact": {"available": True, "close_frames_with_contact": 2}}
    measured_none = {**base, "contact": {"available": True, "close_frames_with_contact": 0}}
    import q4_verdicts as Q4V

    assert "HELD" in Q4V.trial_tags(not_measured)      # no data -> kinematics only, contact NOT MEASURED
    assert Q4V.contact_state(not_measured) == "NOT MEASURED"
    assert "HELD" in Q4V.trial_tags(measured_ok)
    assert "HELD" not in Q4V.trial_tags(measured_none)  # contact data exist and show none


def test_source_commit_prefers_env_then_file(tmp_path, monkeypatch):
    monkeypatch.setenv("Q4_SOURCE_COMMIT", "abc123")
    assert D.Ladder.source_commit() == "abc123"

    monkeypatch.delenv("Q4_SOURCE_COMMIT")
    home = tmp_path / "home"
    (home / "cerberus-q4").mkdir(parents=True)
    (home / "cerberus-q4" / "SOURCE_COMMIT").write_text("deadbeef\n")
    monkeypatch.setenv("HOME", str(home))
    assert D.Ladder.source_commit() == "deadbeef"


def test_acceptance_records_the_source_commit(tmp_path, monkeypatch):
    ladder = D.Ladder(_args(tmp_path))
    monkeypatch.setenv("Q4_SOURCE_COMMIT", "cafebabe")
    ladder.state["dropped_rigid_only"] = ["close_ramp_s"]
    ladder.write_acceptance(True, {"procedure": "pick_pipeline"},
                            {"held": 5, "trials": 10, "trials_detail": []}, reason="HELD 5/10")
    doc = json.loads((tmp_path / "out" / "committed_config.json").read_text())
    assert doc["source_commit"] == "cafebabe" and doc["passed"] is True
    # N9/N23: completeness, the gate size, the reason and the dropped rigid-only keys are in the document
    assert doc["complete"] is True and doc["trials_expected"] == 10
    assert doc["reason"] == "HELD 5/10"
    assert doc["dropped_rigid_only"] == ["close_ramp_s"]
    assert (tmp_path / "out" / "ACCEPTANCE_PASS").is_file()


def test_source_commit_reads_the_repo_root_next_to_the_code(tmp_path, monkeypatch):
    # N3: in the container the repo is /workspace/cerberus and HOME is /root, so the repo-root file must win.
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "SOURCE_COMMIT").write_text("repo-root-commit\n")
    monkeypatch.setattr(D, "REPO_ROOT", repo)
    monkeypatch.delenv("Q4_SOURCE_COMMIT", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    assert D.Ladder.source_commit() == "repo-root-commit"


def test_runner_reported_applied_offset_is_surfaced(tmp_path):
    # N14: when the runner writes the applied pick_center_dz / clamp, the trial row carries it.
    values = {"rise": 1.0, "held": True, "sep": 0.054, "disp": 0.001, "slip": 0.0}
    rows = F.attempt_rows(values, rigid=False)
    close = [r for r in rows if r["phase"] == "close"]
    close[-1]["pick_center_dz_applied"] = -0.019
    close[-1]["reach_clamp_m"] = -0.024
    trace = tmp_path / "trace.jsonl"
    trace.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    readback = {"ok": True, "observed": {"cube": {"edge_m": 0.048}}}
    summary = D.build_summary("R3_off-0.019", {"pick_center_dz": -0.019}, trace, readback, {}, {}, 1)
    runner = summary["trials_detail"][0]["runner_offset"]
    assert runner["pick_center_dz_applied"] == -0.019 and runner["reach_clamp_m"] == -0.024


def _args(tmp_path):
    import argparse

    return argparse.Namespace(mode="fake", fake_scenario="default", out=str(tmp_path / "out"), r2_target="",
                              only="", resume=False, cap_h=2.5, cap_usd=2.7, session_start_epoch=0.0, stills=True)


def test_plan_held_uses_the_max_rise_and_the_last_second_distance(tmp_path):
    # K-like trace: the tail dips below 8 cm mid-window but the cube rose 9 cm and stayed 2 mm from the midpoint.
    values = {"rise": 1.0, "held": True, "sep": 0.054, "disp": 0.001, "slip": 0.0}
    rows = F.attempt_rows(values, rigid=False)
    lift = [r for r in rows if r["phase"] == "lift"]
    z0 = lift[0]["pick_z"]
    for i, row in enumerate(lift):
        if i < len(lift) - 3:
            continue
        row["pick_z"] = round(z0 + 0.07, 4)  # a dip below 8 cm in the last second
        for pad in row["pad_w"]:
            pad[2] = round(pad[2] - 0.02, 4)
    top = [r for r in rows if r["phase"] == "above_place"]
    for row in top:
        row["pick_z"] = round(z0 + 0.09, 4)
    trace = tmp_path / "trace.jsonl"
    trace.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    readback = {"ok": True, "observed": {"cube": {"edge_m": 0.048}}}
    summary = D.build_summary("K0", {"hold": "as_run"}, trace, readback, {}, {}, 1)
    trial = summary["trials_detail"][0]
    assert trial["lift"]["cube_z_rise_m"] >= 0.08
    assert trial["lift"]["held_window_ok"] is True
    assert trial["held"] is True
