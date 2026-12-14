"""Driver-level crash handling: E4 crash x3 stops, other variants continue, not_run is recorded, trials unchanged."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import q3_arena_driver as D
import q3_launch


def normal(name: str, rise: float = 24.0, held: int = 0) -> dict:
    trials = [{"variant": name, "trial": i, "eef_rise_mm": rise, "cube_width_m": 0.052,
               "close": {}, "lift": {}, "tags": (["HELD"] if i < held else [])} for i in range(3)]
    return {"variant": name, "trials": 3, "held": held, "tags": {}, "metrics": {},
            "trials_detail": trials, "readback_failed": False, "readback": {},
            "eef_rise_mm": [rise] * 3,
            "rise_spread": {"n": 3, "min_mm": rise, "max_mm": rise, "range_mm": 0.0, "mean_mm": rise},
            "contact": {}}


def crash(name: str) -> dict:
    record = {"launches": [{"index": i, "rc": 1, "signature": "crash_reporter", "seconds": 12.0}
                           for i in (1, 2, 3)],
              "launch_count": 3, "crash_count": 3, "success": False, "crashed_all": True,
              "retry_stopped_by_budget": False, "rc": 1}
    return q3_launch.not_run_summary(name, {"asset": "patched"}, 3, record)


def args_for(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(mode="real", asset_dir=str(tmp_path / "assets"), timeout=10, attempts=3,
                           r2_target=None, session_start=time.time(), session_budget_h=0.7,
                           rate_usd_h=1.086559, fake_scenario="default")


def test_only_runs_the_requested_variant(tmp_path, monkeypatch):
    calls = []

    def fake_run(args, name, spec, out, budget=None):
        calls.append(name)
        return normal(name, 1.5)

    monkeypatch.setattr(D, "run_variant_e", fake_run)
    out = tmp_path / "out"
    out.mkdir()
    args = args_for(tmp_path)
    args.only = "E2"
    D.run_e_series(args, out)
    verdict = json.loads((out / "verdict_E.json").read_text())
    assert calls == ["E2"]
    assert list(verdict["variants"]) == ["E2"]
    assert verdict["missing"] == []


def test_e4_crash_x3_stops_the_series(tmp_path, monkeypatch):
    calls = []

    def fake_run(args, name, spec, out, budget=None):
        calls.append(name)
        return crash(name)

    monkeypatch.setattr(D, "run_variant_e", fake_run)
    out = tmp_path / "out"
    out.mkdir()
    D.run_e_series(args_for(tmp_path), out)
    verdict = json.loads((out / "verdict_E.json").read_text())
    assert calls == ["E4"]
    assert verdict["stopped"] is True and verdict["verdict_tag"] == "STOPPED"
    assert verdict["not_run"] == ["E4"]
    assert verdict["missing"] == ["E5", "E0", "E1", "E2", "E3"]


def test_non_e4_crash_x3_continues_and_is_recorded(tmp_path, monkeypatch):
    calls = []
    rises = {"E4": 24.0, "E0": 1.0, "E1": 0.5, "E2": 1.5, "E3": 12.0}

    def fake_run(args, name, spec, out, budget=None):
        calls.append(name)
        if name == "E5":
            return crash(name)
        return normal(name, rises.get(name, 2.0))

    monkeypatch.setattr(D, "run_variant_e", fake_run)
    out = tmp_path / "out"
    out.mkdir()
    D.run_e_series(args_for(tmp_path), out)
    verdict = json.loads((out / "verdict_E.json").read_text())
    assert calls[:6] == ["E4", "E5", "E0", "E1", "E2", "E3"]
    assert verdict["stopped"] is False
    assert verdict["not_run"] == ["E5"]
    assert verdict["variants"]["E5"]["reason"] == "kit_startup_crash x3"
    assert verdict["extras_run"] == ["PZ_m12", "PZ_m19", "BEST10"]


def test_run_variant_e_marks_not_run_without_a_number(tmp_path, monkeypatch):
    record = {"launches": [{"index": i, "rc": 1, "signature": "crash_reporter", "seconds": 12.0}
                           for i in (1, 2, 3)],
              "launch_count": 3, "crash_count": 3, "success": False, "crashed_all": True,
              "retry_stopped_by_budget": False, "rc": 1}
    monkeypatch.setattr(q3_launch, "launch_with_crash_retry", lambda *a, **k: record)
    out = tmp_path / "out"
    out.mkdir()
    summary = D.run_variant_e(args_for(tmp_path), "E5", {"asset": "patched"}, out)
    assert summary["not_run"] is True and summary["reason"] == "kit_startup_crash x3"
    assert summary["trials"] == 0 and summary["trials_detail"] == []
    written = json.loads((out / "E5" / "summary.json").read_text())
    assert written["reason"] == "kit_startup_crash x3"


def test_a_successful_relaunch_keeps_three_trials(tmp_path, monkeypatch):
    def fake_launch(cmd, *, log_path, timeout, required_artifacts, max_launches, pause_s, budget=None):
        import q3_arena_fake

        out = tmp_path / "out" / "E5"
        out.mkdir(parents=True, exist_ok=True)
        q3_arena_fake.write("E5", {"asset": "patched"}, 3, out / "trace.jsonl",
                            out / "physics_dump.json", readback_path=out / "readback.json",
                            report_path=out / "report.json", contact_path=out / "contact_normals.jsonl",
                            asset_path=str(Path(args_for(tmp_path).asset_dir) / "go2_arx5_patched.usd"))
        return {"launches": [{"index": 1, "rc": 1, "signature": "crash_reporter", "seconds": 10.0},
                             {"index": 2, "rc": 0, "signature": None, "seconds": 300.0}],
                "launch_count": 2, "crash_count": 1, "success": True, "crashed_all": False,
                "retry_stopped_by_budget": False, "rc": 0}

    monkeypatch.setattr(q3_launch, "launch_with_crash_retry", fake_launch)
    out = tmp_path / "out"
    out.mkdir()
    summary = D.run_variant_e(args_for(tmp_path), "E5", {"asset": "patched"}, out)
    assert summary["trials"] == 3
    assert summary["launch"]["crash_count"] == 1
    assert summary["launch"]["launch_count"] == 2
