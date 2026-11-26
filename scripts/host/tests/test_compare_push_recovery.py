"""compare_push_recovery: the with/without-payload table, and its refusal to compare different grids."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "compare_push_recovery.py"
_spec = importlib.util.spec_from_file_location("_compare_push_under_test", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

read_summary = _mod.read_summary
compare = _mod.compare

HEADER = "magnitude_n,terrain_level,trials,successes,success_rate\n"


def _write(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text(HEADER + "".join(rows))
    return path


def test_table_orders_cells_and_totals_weighted_by_trials(tmp_path):
    a = _write(tmp_path, "a.csv", ["0,0,10,10,1.0\n", "80,0,10,5,0.5\n"])
    b = _write(tmp_path, "b.csv", ["0,0,10,9,0.9\n", "80,0,10,4,0.4\n"])
    table = compare(read_summary(a), read_summary(b), "arm off", "arm 1.624 kg")
    assert table.splitlines()[1].startswith("|---")
    assert "| 80 | 0 | 10 | 5/10 (50.0%) | 4/10 (40.0%) | -10.0% |" in table
    assert "**20**" in table and "**15 (75.0%)**" in table and "**13 (65.0%)**" in table


def test_different_grids_are_refused(tmp_path):
    a = _write(tmp_path, "a.csv", ["0,0,10,10,1.0\n"])
    b = _write(tmp_path, "b.csv", ["0,0,20,20,1.0\n"])
    with pytest.raises(SystemExit, match="same"):
        compare(read_summary(a), read_summary(b), "a", "b")


def test_missing_columns_are_named(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("magnitude_n,successes\n80,4\n")
    with pytest.raises(SystemExit, match="expected columns"):
        read_summary(path)
