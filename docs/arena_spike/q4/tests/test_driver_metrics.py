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


def test_held_tag_is_kept_but_the_strict_flag_catches_a_drift(tmp_path):
    loose = summary_for(tmp_path, held=True, strict_break=False)
    assert loose["trials_detail"][0]["held"] is True
    assert loose["trials_detail"][0]["held_strict"] is True

    drifted = summary_for(tmp_path, held=True, strict_break=True)
    trial = drifted["trials_detail"][0]
    assert trial["held"] is True               # the Q3 tag is unchanged (one-instant radius)
    assert trial["held_strict"] is False       # the whole 1 s window is not within 1 cm
    assert trial["lift"]["pad_mid_dist_window_max_m"] > 0.01
    assert drifted["held_definition"]["held_strict_trials"] == 0
    assert "ONE instant" in drifted["held_definition"]["note"]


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
    ladder.write_acceptance(True, {"procedure": "pick_pipeline"}, {"held": 5, "trials": 10, "trials_detail": []})
    doc = json.loads((tmp_path / "out" / "committed_config.json").read_text())
    assert doc["source_commit"] == "cafebabe" and doc["passed"] is True
    assert (tmp_path / "out" / "ACCEPTANCE_PASS").is_file()


def _args(tmp_path):
    import argparse

    return argparse.Namespace(mode="fake", fake_scenario="default", out=str(tmp_path / "out"), r2_target="",
                              only="", resume=False, cap_h=2.5, cap_usd=2.7, session_start_epoch=0.0, stills=True)
