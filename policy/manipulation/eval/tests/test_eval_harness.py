"""Tests for the eval harness: Wilson interval, grid runner, resume behavior, predicate protocol."""

from __future__ import annotations

import json

import pytest

from policy.manipulation.eval import harness


def test_wilson_known_values():
    low, high = harness.wilson_interval(0, 10)
    assert low == pytest.approx(0.0, abs=1e-9)
    assert high == pytest.approx(0.2775, abs=1e-4)
    low, high = harness.wilson_interval(10, 10)
    assert low == pytest.approx(0.7225, abs=1e-4)
    assert high == pytest.approx(1.0, abs=1e-9)


def test_wilson_mid_value_symmetric_around_sample_mean():
    low, high = harness.wilson_interval(5, 10)
    assert low < 0.5 < high
    # Standard Wilson at p=0.5 is symmetric around 0.5: known value ~0.2366..0.7634.
    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)


def test_wilson_zero_trials_returns_full_interval():
    assert harness.wilson_interval(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize("k,n", [(-1, 10), (11, 10), (1.5, 10), (True, 10), (0, -1)])
def test_wilson_invalid_inputs(k, n):
    with pytest.raises(ValueError):
        harness.wilson_interval(k, n)


def test_run_grid_measured_and_not_run(tmp_path):
    def runner(cell):
        if cell["n_demos"] == 1:
            return {"successes": 3, "config_hash": "cfg-1"}
        return None

    rows = harness.run_grid(
        ["act", "bc"],
        [1, 5],
        eval_episodes=10,
        data_source="scripted",
        runner=runner,
        results_dir=tmp_path,
        config={"act": {"lr": 1e-4}, "bc": {"epochs": 100}},
    )
    assert len(rows) == 4
    first = rows[0]
    assert first["algorithm"] == "act" and first["n_demos"] == 1
    assert first["label"] == "MEASURED"
    assert first["successes"] == 3 and first["success_rate"] == pytest.approx(0.3)
    assert first["wilson_ci_95"][0] == pytest.approx(0.1078, abs=1e-3)
    assert first["wilson_ci_95"][1] == pytest.approx(0.6032, abs=1e-3)
    assert first["config_hash"] == "cfg-1"
    assert first["data_source"] == "scripted"

    not_run = rows[1]
    assert not_run["label"] == "NOT RUN"
    assert not_run["successes"] is None and not_run["success_rate"] is None
    assert not_run["wilson_ci_95"] is None and not_run["config_hash"] is None

    # one JSON file per cell
    files = sorted(p.name for p in tmp_path.glob("*.json"))
    assert files == [
        "act__scripted__n1__e10.json",
        "act__scripted__n5__e10.json",
        "bc__scripted__n1__e10.json",
        "bc__scripted__n5__e10.json",
    ]
    assert json.loads((tmp_path / files[0]).read_text()) == first


def test_run_grid_falls_back_to_config_hash(tmp_path):
    rows = harness.run_grid(
        ["act"],
        [2],
        eval_episodes=4,
        data_source="mimic",
        runner=lambda cell: {"successes": 4},
        results_dir=tmp_path,
        config={"act": {"steps": 1}},
    )
    assert rows[0]["config_hash"] == harness.hash_config(
        {"algorithm": "act", "data_source": "mimic", "config": {"steps": 1}}
    )


def test_run_grid_resume_skips_existing_cells(tmp_path):
    calls = []

    def runner(cell):
        calls.append((cell["algorithm"], cell["n_demos"]))
        return {"successes": 1}

    first = harness.run_grid(
        ["act"], [1, 2], 5, "scripted", runner, results_dir=tmp_path
    )
    assert len(calls) == 2
    calls.clear()
    second = harness.run_grid(
        ["act"], [1, 2], 5, "scripted", runner, results_dir=tmp_path
    )
    assert calls == []  # every cell file existed, resumable skip
    assert second == first

    # adding a new demo count runs only that new cell
    third = harness.run_grid(
        ["act"], [1, 3], 5, "scripted", runner, results_dir=tmp_path
    )
    assert calls == [("act", 3)]
    assert [row["n_demos"] for row in third] == [1, 3]


def test_run_grid_force_reruns(tmp_path):
    calls = []

    def runner(cell):
        calls.append(cell["n_demos"])
        return {"successes": calls[-1] % 2}

    harness.run_grid(["act"], [1, 2], 5, "scripted", runner, results_dir=tmp_path)
    calls.clear()
    rows = harness.run_grid(["act"], [1, 2], 5, "scripted", runner, results_dir=tmp_path, force=True)
    assert calls == [1, 2]
    assert [row["successes"] for row in rows] == [1, 0]


def test_run_grid_no_runner_stays_not_run():
    rows = harness.run_grid(["act"], [1], 5, "external", None)
    assert rows[0]["label"] == "NOT RUN"


def test_run_grid_validates_inputs():
    with pytest.raises(ValueError, match="unknown data_source"):
        harness.run_grid(["act"], [1], 5, "bogus", None)
    with pytest.raises(ValueError):
        harness.run_grid([], [1], 5, "scripted", None)
    with pytest.raises(ValueError):
        harness.run_grid(["act"], [0], 5, "scripted", None)
    with pytest.raises(ValueError):
        harness.run_grid(["act"], [1], 0, "scripted", None)


@pytest.mark.parametrize(
    "result",
    [{"successes": 6}, {"successes": -1}, {"successes": True}, {"successes": "3"}, {"label": "BOGUS", "successes": 1}],
)
def test_run_grid_rejects_bad_runner_result(result):
    with pytest.raises(harness.CellResultError):
        harness.run_grid(["act"], [1], 5, "scripted", lambda cell: result)


def test_count_successes_injects_bool_predicate():
    calls = []

    def predicate(traj):
        calls.append(traj["v"])
        return traj["v"] > 0

    assert harness.count_successes(predicate, [{"v": 1}, {"v": 0}, {"v": 2}]) == 2
    assert calls == [1, 0, 2]
    with pytest.raises(TypeError, match="bool"):
        harness.count_successes(lambda traj: 1, [{"v": 1}])


def test_run_grid_runner_exception_becomes_per_cell_not_run(tmp_path):
    def runner(cell):
        if cell["n_demos"] == 1:
            raise RuntimeError("kit crashed")
        return {"successes": 2, "config_hash": "ok"}

    rows = harness.run_grid(["act"], [1, 5], 5, "scripted", runner, results_dir=tmp_path, config={"x": 1})
    assert rows[0]["label"] == "NOT RUN"
    assert rows[0]["successes"] is None
    assert "RuntimeError: kit crashed" in rows[0]["error"]
    assert rows[1]["label"] == "MEASURED" and rows[1]["successes"] == 2
    saved = json.loads((tmp_path / "act__scripted__n1__e5.json").read_text())
    assert saved["error"] == rows[0]["error"]


def test_make_row_carries_error_for_not_run_mapping():
    row = harness._make_row(
        algorithm="act",
        data_source="scripted",
        n_demos=1,
        n_eval_episodes=5,
        runner_result={"label": "NOT RUN", "error": "SimulatorUnavailable: no sim"},
        fallback_config_hash="h",
    )
    assert row["label"] == "NOT RUN" and row["error"] == "SimulatorUnavailable: no sim"


def test_skill_predicate_conforms_to_injected_bool_protocol():
    # s18-pipe merged: pick_place exposes pick_place_strict(traj) -> bool, usable as the injected predicate.
    from policy.manipulation.skills.pick_place.success import pick_place_strict

    assert callable(pick_place_strict)
    try:
        result = pick_place_strict({})
    except ValueError:
        result = False
    assert isinstance(result, bool)
