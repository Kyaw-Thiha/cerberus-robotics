"""CPU tests for the pure ledger/budget guard helper (no network, no keys)."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "budget_guard.py"
_spec = importlib.util.spec_from_file_location("_budget_guard_under_test", _PATH)
bg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bg
_spec.loader.exec_module(bg)


def _row(**kw):
    return json.dumps(kw)


def _ledger(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "ledger.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
BASE_ROWS = [
    {"ts": "2026-12-14T12:10:01Z", "action": "create", "name": "cerberus-old", "id": 1, "price": 1.086559},
    {"ts": "2026-12-14T13:10:01Z", "action": "delete", "name": "cerberus-old", "id": 1},
    {"ts": "2026-12-16T10:00:00Z", "action": "budget", "name": "cerberus-s18-wave1", "track": "s18",
     "cap_usd": 16.4, "hours_cap": 15.0,
     "cumulative_usd_before": 1.086559, "cumulative_hours_before": 1.0},
]


def test_plan_computes_absolute_ceiling_overrides(tmp_path):
    ledger = _ledger(tmp_path, BASE_ROWS)
    plan = bg.compute_plan(ledger, box_hours=3.0, price_per_hour=1.086559, track="s18", now=NOW)
    assert plan["allowed"] is True
    assert plan["overrides"]["HYPERSTACK_MAX_HOURS"] == "3"
    # TOTAL_* are the absolute wave ceiling, not "now + box"
    assert float(plan["overrides"]["HYPERSTACK_TOTAL_SPEND"]) == pytest.approx(1.086559 + 16.4, abs=0.01)
    assert float(plan["overrides"]["HYPERSTACK_TOTAL_HOURS"]) == pytest.approx(1.0 + 15.0)
    assert plan["ledger"]["spend_usd"] == pytest.approx(1.086559, abs=1e-4)
    assert plan["ledger"]["hours"] == pytest.approx(1.0, abs=1e-4)


def test_refuses_when_box_exceeds_wave_usd_or_hours(tmp_path):
    rows = BASE_ROWS + [
        {"ts": "2026-12-16T10:05:00Z", "action": "create", "name": "cerberus-s18-box-a", "id": 2,
         "price": 1.086559},
    ]
    ledger = _ledger(tmp_path, rows)
    # The baseline is the fixture ledger usage at grant time; box-a has been open 1.95 h at 12:00Z ->
    # a 3 h box fits and a 20 h box exceeds the USD + hour ceilings.
    plan = bg.compute_plan(ledger, box_hours=3.0, now=NOW)
    assert plan["allowed"]
    with pytest.raises(bg.BudgetRefused, match="USD ceiling|hour ceiling"):
        bg.compute_plan(ledger, box_hours=20.0, now=NOW)

    # A wave with a tiny cap refuses.
    tiny = _ledger(tmp_path, BASE_ROWS + [
        {"ts": "2026-12-16T11:00:00Z", "action": "budget", "name": "wave-tiny", "track": "tiny",
         "cap_usd": 1.0, "hours_cap": 0.5,
         "cumulative_usd_before": 1.086559, "cumulative_hours_before": 1.0},
    ])
    with pytest.raises(bg.BudgetRefused, match="USD ceiling"):
        bg.compute_plan(tiny, box_hours=3.0, track="tiny", now=NOW)


def test_missing_budget_row_refuses_and_does_not_append(tmp_path):
    rows = [r for r in BASE_ROWS if r.get("action") != "budget"]
    ledger = _ledger(tmp_path, rows)
    before = ledger.read_text(encoding="utf-8")
    with pytest.raises(bg.BudgetRefused, match="no budget row"):
        bg.compute_plan(ledger, box_hours=3.0, now=NOW)
    assert ledger.read_text(encoding="utf-8") == before


def test_open_vm_is_billed_to_now_and_deleted_vm_stops(tmp_path):
    rows = [
        {"ts": "2026-12-16T10:00:00Z", "action": "budget", "name": "wave", "cap_usd": 100.0,
         "hours_cap": 100.0, "cumulative_usd_before": 0.0, "cumulative_hours_before": 0.0},
        {"ts": "2026-12-16T10:00:00Z", "action": "create", "name": "box", "id": 1, "price": 1.0},
    ]
    ledger = _ledger(tmp_path, rows)
    late = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    plan = bg.compute_plan(ledger, box_hours=1.0, price_per_hour=1.0, now=late)
    assert plan["ledger"]["hours"] == pytest.approx(2.0)
    assert plan["ledger"]["spend_usd"] == pytest.approx(2.0)
    assert plan["ledger"]["open_vms"] == ["box"]


def test_baseline_falls_back_to_ledger_usage_without_cumulative_fields(tmp_path):
    rows = [
        {"ts": "2026-12-16T08:00:00Z", "action": "create", "name": "old", "id": 1, "price": 1.0},
        {"ts": "2026-12-16T09:00:00Z", "action": "delete", "name": "old", "id": 1},
        {"ts": "2026-12-16T10:00:00Z", "action": "budget", "name": "wave", "cap_usd": 5.0, "hours_cap": 5.0},
    ]
    ledger = _ledger(tmp_path, rows)
    plan = bg.compute_plan(ledger, box_hours=1.0, price_per_hour=1.0, now=datetime(2026, 12, 16, 10, 30, tzinfo=timezone.utc))
    assert plan["budget_row"]["baseline_usd"] == pytest.approx(1.0)
    assert plan["budget_row"]["baseline_hours"] == pytest.approx(1.0)
    assert plan["ledger"]["ceiling_usd"] == pytest.approx(6.0)


def test_cli_shell_and_json_and_refusal(tmp_path):
    ledger = _ledger(tmp_path, BASE_ROWS)
    assert bg.main(["plan", "--ledger", str(ledger), "--box-hours", "3", "--now", "2026-12-16T12:00:00Z"]) == 0
    import io
    from contextlib import redirect_stderr, redirect_stdout

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = bg.main([
            "plan", "--ledger", str(ledger), "--box-hours", "30",
            "--now", "2026-12-16T12:00:00Z", "--format", "json",
        ])
    assert rc == 3 and "REFUSED" in err.getvalue() and out.getvalue() == ""
    out = io.StringIO()
    with redirect_stdout(out):
        assert bg.main([
            "plan", "--ledger", str(ledger), "--box-hours", "3",
            "--now", "2026-12-16T12:00:00Z", "--format", "json",
        ]) == 0
    payload = json.loads(out.getvalue())
    assert payload["overrides"]["HYPERSTACK_MAX_HOURS"] == "3"
