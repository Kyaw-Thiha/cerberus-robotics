"""The runbook's coordinator ledger command actually satisfies budget_guard.py."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

_BOX_A = Path(__file__).resolve().parents[1]
_REPO = _BOX_A.parents[1]
_RUNBOOK = _REPO / "docs/jeplo_box_runbook.md"


def test_runbook_coordinator_row_parses_and_guard_prints_three_exports(tmp_path):
    text = _RUNBOOK.read_text(encoding="utf-8")
    m = re.search(r"printf '%s\\n' '(\{.*?\"cap_usd\":16\.4.*?\})' >> ~/cerberus-results/hyperstack/ledger\.jsonl", text)
    assert m, "coordinator ledger command missing from runbook"
    row = json.loads(m.group(1).replace("<UTC_TS>", "2026-12-16T00:00:00Z"))
    assert row["action"] == "budget" and row["track"] == "s18"
    assert row["cap_usd"] == 16.4 and row["hours_cap"] == 15.0
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
    proc = subprocess.run(
        ["python3", str(_BOX_A / "budget_guard.py"), "plan", "--ledger", str(ledger),
         "--box-hours", "3", "--track", "s18"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == [
        "export HYPERSTACK_MAX_HOURS=3",
        "export HYPERSTACK_TOTAL_HOURS=15",
        "export HYPERSTACK_TOTAL_SPEND=16.40",
    ]


def test_runbook_states_exact_refusal_text_and_no_agent_append():
    text = _RUNBOOK.read_text(encoding="utf-8")
    assert (
        "[budget-guard] REFUSED: no budget row in the ledger (track='s18', wave=None); STOP and ask the "
        "coordinator to append ONE wave budget row (do not append per-box rows)"
    ) in text
    assert "coordinator runs this ONE-TIME command" in text
    assert "agent never appends ledger rows" in text


def test_runbook_box_side_train_block_has_no_laptop_ledger_command():
    text = _RUNBOOK.read_text(encoding="utf-8")
    box_side = text.split("### 4.2 Train command", 1)[1].split("### 4.3", 1)[0]
    assert "--ledger" not in box_side and "--box-hours" not in box_side
    assert "laptop-only" in box_side.lower()
    laptop = text.split("### 4.1 Budget / lifecycle rules", 1)[1].split("### 4.2", 1)[0]
    assert "Laptop-only budget + create command" in laptop
    assert "--ledger ~/cerberus-results/hyperstack/ledger.jsonl --box-hours 10 --track s18" in laptop
