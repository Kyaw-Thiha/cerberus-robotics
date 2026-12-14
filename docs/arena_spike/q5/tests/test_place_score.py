"""CPU tests for the strict place scorer (synthetic traces + the real old Q5 traces, read-only)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
Q5 = REPO / "docs" / "arena_spike" / "q5"
sys.path.insert(0, str(Q5))
import place_score as ps

REAL = Path.home() / "cerberus-results" / "q5_cam"


def _row(attempt: int, step: int, phase: str, **kw) -> dict:
    base = {
        "attempt": attempt,
        "step": step,
        "phase": phase,
        "finger_m": [0.026, 0.026],
        "cube_to_tcp_m": 0.004,
        "cube_in_eef_m": [0.0, 0.0, 0.004],
        "pick_xy": [1.8, -2.6],
        "pick_z": 0.331,
        "eef_z": 0.331,
        "target_pose": [1.8, -2.6, 0.335],
        "place_xy_err_m": 0.002,
        "contact_normal_force_n": [12.0, 14.0],
        "contact_status": "ok",
        "finger_applied_effort_nm": [-25.0, -26.0],
        "cube_pos_w": [1.8, -2.6, 0.331],
    }
    base.update(kw)
    return base


def _synthetic_trace(path: Path) -> None:
    rows: list[dict] = []
    # attempt 0: held through lift/transport/descent, reaches place waypoint, cube on plate
    for i, phase in enumerate(("above_pick", "descend_pick", "close"), start=1):
        rows.append(_row(0, i, phase))
    rows.append(_row(0, 10, "lift", cube_to_tcp_m=0.004, finger_m=[0.026, 0.026]))
    rows.append(_row(0, 20, "above_place", cube_to_tcp_m=0.006, finger_m=[0.026, 0.026]))
    rows.append(_row(0, 30, "descend_place", cube_to_tcp_m=0.005, finger_m=[0.026, 0.026]))
    rows.append(_row(0, 40, "open", target_pose=[1.8, -2.6, 0.335]))
    rows.append(_row(0, 50, "retreat", target_pose=[1.8, -2.6, 0.435]))
    rows.append(_row(0, 60, "done"))
    # attempt 1: grasp missed / slips after close, contact unavailable -> finger effort fallback
    rows.append(_row(1, 1, "above_pick"))
    rows.append(_row(1, 2, "close", finger_m=[0.026, 0.026], cube_to_tcp_m=0.002))
    for k in range(1, 8):
        step = 10 + k
        dist = 0.002 + 0.006 * k  # grows > 1 cm over the 5-row window by k=6
        rows.append(
            _row(
                1,
                step,
                "lift",
                finger_m=[0.026, 0.026],
                cube_to_tcp_m=dist,
                cube_in_eef_m=[0.002 * k, 0.0, dist],
                contact_normal_force_n=None,
                contact_status="unavailable: no sensor",
                finger_applied_effort_nm=[-10.0, -12.0],
                cube_pos_w=[1.9, -2.4, 0.5],
                place_xy_err_m=0.05,
            )
        )
    rows.append(_row(1, 30, "above_place", finger_m=[0.026, 0.026], cube_to_tcp_m=0.06,
                     contact_normal_force_n=None, contact_status="unavailable: no sensor",
                     cube_pos_w=[1.9, -2.4, 0.5], place_xy_err_m=0.05))
    rows.append(_row(1, 40, "descend_place", finger_m=[0.026, 0.024], cube_to_tcp_m=0.06,
                     contact_normal_force_n=None, contact_status="unavailable: no sensor",
                     cube_pos_w=[1.9, -2.4, 0.5], place_xy_err_m=0.05))
    rows.append(_row(1, 50, "open", cube_pos_w=[1.9, -2.4, 0.5], place_xy_err_m=0.05))
    rows.append(_row(1, 60, "done", cube_pos_w=[1.9, -2.4, 0.5], place_xy_err_m=0.05))
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_real_baseline_is_held_through_descent_but_never_reaches_place():
    trace = REAL / "place_baseline" / "trace.jsonl"
    report = REAL / "place_baseline" / "report.json"
    if not trace.is_file():
        pytest.skip("local Q5 traces not available")
    doc = ps.score_file(trace, report)
    assert len(doc["attempts"]) == 1
    a = doc["attempts"][0]
    assert a["held_through_lift"] is True
    assert a["held_through_transport"] is True
    assert a["held_at_end_of_descend_place"] is True
    assert a["strict_pick_pass"] is True
    assert a["reached_place_waypoint"] is False
    assert a["cube_on_plate_after_release"] is False  # held, never released
    assert a["proxy"] is True
    assert "cube_to_tcp_m<-abs(pick_z-eef_z)" in a["proxy_fields"]
    assert a["place_xy_err_m"] is not None and 0.0 < a["place_xy_err_m"] < 0.04


def test_real_place_fwd_missed_grasp_is_not_held():
    trace = REAL / "place_fwd" / "trace.jsonl"
    report = REAL / "place_fwd" / "report.json"
    if not trace.is_file():
        pytest.skip("local Q5 traces not available")
    doc = ps.score_file(trace, report)
    a = doc["attempts"][0]
    assert a["held_through_lift"] is False
    assert a["held_through_transport"] is False
    assert a["held_at_end_of_descend_place"] is False
    assert a["strict_pick_pass"] is False
    assert a["old_held_at_end_of_lift"] is False
    assert a["reached_place_waypoint"] is True
    assert a["cube_on_plate_after_release"] is False
    assert a["proxy"] is True
    assert a["slip_step"] is not None
    assert a["normal_force_at_slip_source"] == "finger_effort"


def test_synthetic_new_trace_uses_exact_keys_and_scores_plate_release(tmp_path):
    trace = tmp_path / "trace.jsonl"
    report = tmp_path / "report.json"
    _synthetic_trace(trace)
    report.write_text(json.dumps({"variant": "armP", "passed": False, "progress": {"attempts": [
        {"index": 0, "status": "done_without_success"},
        {"index": 1, "status": "done_without_success"},
    ]}}))
    doc = ps.score_file(trace, report, arm="armP", param="p0p02")
    assert [a["attempt"] for a in doc["attempts"]] == [0, 1]
    a0, a1 = doc["attempts"]
    assert a0["proxy"] is False
    assert a0["strict_pick_pass"] is True
    assert a0["held_at_end_of_descend_place"] is True
    assert a0["reached_place_waypoint"] is True
    assert a0["cube_on_plate_after_release"] is True
    assert a0["cube_on_plate_xy_err_m"] == pytest.approx(0.0, abs=1e-6)
    assert a0["slip_step"] is None
    assert a0["normal_force_at_slip"] is None

    assert a1["strict_pick_pass"] is False
    assert a1["held_at_end_of_descend_place"] is False
    assert a1["slip_step"] == 16  # first row where growth over 5 rows exceeds 1 cm
    assert a1["slip_growth_m"] > 0.01
    assert a1["slip_direction_eef_m"] is not None
    assert a1["slip_direction_eef_m"][0] > 0  # +x in eef frame over the window
    assert a1["normal_force_at_slip"] == pytest.approx(22.0)
    assert a1["normal_force_at_slip_source"] == "finger_effort"
    assert a1["cube_on_plate_after_release"] is False
    assert a1["place_xy_err_m"] == pytest.approx(0.05)


def test_contact_normal_force_is_preferred_when_available():
    row = _row(0, 1, "lift", contact_normal_force_n=[20.0, 25.0], contact_status="ok",
               finger_applied_effort_nm=[-1.0, -1.0])
    force, source, per_pad = ps.normal_force_at_row(row)
    assert force == pytest.approx(45.0)
    assert source == "contact_normal_force_n"
    assert per_pad == [20.0, 25.0]
    row["contact_status"] = "unavailable: KeyError"
    force, source, _ = ps.normal_force_at_row(row)
    assert force == pytest.approx(2.0) and source == "finger_effort"


def test_finger_width_change_over_3mm_breaks_held():
    rows = [
        _row(0, 1, "lift", finger_m=[0.026, 0.026], cube_to_tcp_m=0.004),
        _row(0, 2, "above_place", finger_m=[0.026, 0.026], cube_to_tcp_m=0.004),
        _row(0, 3, "descend_place", finger_m=[0.024, 0.024], cube_to_tcp_m=0.004),
    ]
    held, detail = ps.held_at_phase_end(rows, "descend_place", ps.finger_width_sum(rows[0]))
    assert held is False
    assert detail["width_delta_m"] > 0.003


def test_aggregate_writes_counts_and_markdown(tmp_path):
    trace = tmp_path / "trace.jsonl"
    _synthetic_trace(trace)
    a = ps.score_file(trace, None, arm="armP", param="p0p02")["attempts"]
    b = ps.score_file(trace, None, arm="armA", param="f1p0")["attempts"]
    records = a + b
    agg = ps.aggregate_attempts(records)
    assert agg["arms"]["armP"]["attempts"] == 2
    assert agg["arms"]["armP"]["strict_pick_pass"] == 1
    assert agg["arms"]["armA"]["held_descent_and_reached"] == 1
    assert agg["by_param"]["armP/p0p02"]["cube_on_plate_after_release"] == 1
    md = ps.to_markdown(agg)
    assert "| arm |" in md and "armP" in md and "armA" in md and "| arm/param |" in md


def test_cli_score_aggregate_summary(tmp_path):
    trace = REAL / "place_baseline" / "trace.jsonl"
    report = REAL / "place_baseline" / "report.json"
    if not trace.is_file():
        pytest.skip("local Q5 traces not available")
    score_json = tmp_path / "score.json"
    jsonl = tmp_path / "results.jsonl"
    p = subprocess.run(
        [sys.executable, str(Q5 / "place_score.py"), "score", str(trace), str(report),
         "--arm", "run1", "--param", "baseline", "--json-out", str(score_json),
         "--jsonl-out", str(jsonl), "--summary"],
        capture_output=True, text=True, check=False,
    )
    assert p.returncode == 0, p.stderr
    assert "strict_pick=1" in p.stdout and "held_descent=1" in p.stdout
    assert json.loads(score_json.read_text())["attempts"][0]["held_at_end_of_descend_place"] is True
    p2 = subprocess.run(
        [sys.executable, str(Q5 / "place_score.py"), "summary", str(score_json)],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 0 and p2.stdout.strip() == p.stdout.strip()
    agg_json = tmp_path / "agg.json"
    md = tmp_path / "agg.md"
    p3 = subprocess.run(
        [sys.executable, str(Q5 / "place_score.py"), "aggregate", str(jsonl),
         "--json-out", str(agg_json), "--markdown-out", str(md), "--quiet"],
        capture_output=True, text=True, check=False,
    )
    assert p3.returncode == 0, p3.stderr
    assert json.loads(agg_json.read_text())["arms"]["run1"]["attempts"] == 1
    assert "run1" in md.read_text()


def test_release_check_triggers_at_two_of_three():
    attempts = [
        {"held_descent_and_reached": True, "cube_on_plate_after_release": True},
        {"held_descent_and_reached": True, "cube_on_plate_after_release": False},
        {"held_descent_and_reached": False, "cube_on_plate_after_release": False},
    ]
    doc = {"arm": "armP", "param": "p0p02", "attempts": attempts}
    rel = ps.release_check(doc)
    assert rel["triggered"] is True
    assert rel["held_descent_and_reached"] == 2
    assert rel["cube_on_plate_after_release"] == 1
    assert rel["release_check_passed"] is True
    assert "trigger=1" in ps.release_summary_line(rel)
    attempts[1]["held_descent_and_reached"] = False
    assert ps.release_check(doc)["triggered"] is False


def test_held_width_is_not_tripped_by_split_wobble_or_close_to_lift_change():
    # Width reference is the first lift row (0.02544 + 0.02650 = 0.05194 in the old baseline trace).
    rows = [
        _row(0, 1, "close", finger_m=[0.02700, 0.02700], cube_to_tcp_m=0.004),  # 0.0540 before lift
        _row(0, 2, "lift", finger_m=[0.02544, 0.02650], cube_to_tcp_m=0.004),
        _row(0, 3, "above_place", finger_m=[0.02542, 0.02653], cube_to_tcp_m=0.002),
        _row(0, 4, "descend_place", finger_m=[0.02770, 0.02490], cube_to_tcp_m=0.001),  # split wobble, same sum
    ]
    width_ref, _ = ps._width_at_lift_start(rows)
    assert width_ref == pytest.approx(0.05194, abs=1e-6)
    for phase in ("lift", "above_place", "descend_place"):
        held, detail = ps.held_at_phase_end(rows, phase, width_ref)
        assert held is True, (phase, detail)
        assert detail["width_delta_m"] <= ps.HELD_WIDTH_TOL_M
    # The close->lift change (0.0540 vs 0.05194 = 2.06 mm) is not compared because width_ref starts at lift.
    close_width = ps.finger_width_sum(rows[0])
    assert close_width > width_ref


def test_real_baseline_split_row_stays_held():
    trace = REAL / "place_baseline" / "trace.jsonl"
    if not trace.is_file():
        pytest.skip("local Q5 traces not available")
    rows = ps.trace_rows(trace)
    width_ref, _ = ps._width_at_lift_start(rows)
    assert width_ref == pytest.approx(0.05194, abs=1e-4)
    split_rows = [
        r for r in rows
        if r.get("phase") == "descend_place"
        and abs((r.get("finger_m") or [0, 0])[0] - 0.0277) < 0.001
        and abs((r.get("finger_m") or [0, 0])[1] - 0.0249) < 0.001
    ]
    assert split_rows, "expected a descend_place row with the 0.0277/0.0249 finger split"
    split = split_rows[0]
    width = ps.finger_width_sum(split)
    assert abs(width - width_ref) <= ps.HELD_WIDTH_TOL_M
    held, detail = ps.held_at_phase_end(rows, "descend_place", width_ref)
    assert held is True and detail["width_delta_m"] <= ps.HELD_WIDTH_TOL_M
