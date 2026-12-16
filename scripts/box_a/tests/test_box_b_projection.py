"""CPU tests for the Box A step 7 projection / warm-start-vs-scratch decision helper."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "box_b_projection.py"
_spec = importlib.util.spec_from_file_location("_box_b_projection_under_test", _PATH)
bp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bp
_spec.loader.exec_module(bp)


def _throughput(sps=1000.0):
    return {"schema": "cerberus.arm_aware_v2.throughput/1", "env_steps_per_second": sps, "num_envs": 4096}


def test_decision_rule_warm_start_cap_and_scratch_cap():
    warm = bp.build_projection(
        throughput=_throughput(),
        warm_start=True,
        repro_sane=True,
        total_steps=1000.0,
        warm_start_report={"mode": "expand"},
        repro_report={"sanity": {"pass": True}},
    )
    assert warm["decision"]["route"] == "warm_start"
    assert warm["decision"]["cap_hours"] == 10.0
    assert warm["box_b"]["train_max_minutes"] == round((10.0 - bp.SETUP_HOURS - bp.EVAL_RESERVE_MINUTES / 60.0) * 60)
    assert warm["box_b"]["steps_that_fit"] > 0

    # Either condition false -> scratch 16 h.
    for warm_ok, sane_ok in ((False, True), (True, False), (False, False)):
        proj = bp.build_projection(
            throughput=_throughput(),
            warm_start=warm_ok,
            repro_sane=sane_ok,
            total_steps=1000.0,
        )
        assert proj["decision"]["route"] == "scratch"
        assert proj["decision"]["cap_hours"] == 16.0
        assert proj["decision"]["stop_and_report"] is True
        assert "STOP" in bp.render_markdown(proj)


def test_report_interpreters_and_markdown():
    assert bp.warm_start_loaded({"mode": "warm_start_zero_columns"}) is True
    assert bp.warm_start_loaded({"mode": "scratch"}) is False
    assert bp.warm_start_loaded({"loads": True}) is True
    assert bp.warm_start_loaded(None) is False
    assert bp.reproduction_sane({"sanity": {"pass": True}}) is True
    assert bp.reproduction_sane({"sanity": {"pass": False}}) is False
    assert bp.reproduction_sane({"sane": True}) is True
    proj = bp.build_projection(throughput=_throughput(), warm_start=True, repro_sane=True)
    md = bp.render_markdown(proj)
    assert "warm start" in md.lower()
    assert "--max-minutes" in md
    assert "10.0 h" in md


def test_cli_writes_json_and_md(tmp_path):
    throughput = tmp_path / "throughput.json"
    throughput.write_text(json.dumps(_throughput(1200.0)), encoding="utf-8")
    warm = tmp_path / "warm.json"
    warm.write_text(json.dumps({"mode": "expand"}), encoding="utf-8")
    repro = tmp_path / "repro.json"
    repro.write_text(json.dumps({"sanity": {"pass": True}}), encoding="utf-8")
    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"
    rc = bp.main(
        [
            "--throughput-json",
            str(throughput),
            "--warm-start-json",
            str(warm),
            "--repro-compare-json",
            str(repro),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["decision"]["route"] == "warm_start"
    assert "Box B" in out_md.read_text(encoding="utf-8")


def test_arm_aware_overhead_ratio_scales_effective_throughput_and_schedule():
    base = bp.build_projection(
        throughput=_throughput(1000.0),
        warm_start=False,
        repro_sane=False,
        total_steps=1000.0,
    )
    slow = bp.build_projection(
        throughput=_throughput(1000.0),
        warm_start=False,
        repro_sane=False,
        total_steps=1000.0,
        env_overhead_report={"overhead_ratio": 2.0},
    )
    assert slow["throughput"]["env_steps_per_second"] == pytest.approx(500.0)
    assert slow["throughput"]["measured_flat_env_steps_per_second"] == pytest.approx(1000.0)
    assert slow["throughput"]["arm_aware_overhead_ratio"] == pytest.approx(2.0)
    assert slow["throughput"]["env_overhead_available"] is True
    assert slow["box_b"]["steps_that_fit"] < base["box_b"]["steps_that_fit"]
    assert base["throughput"]["arm_aware_overhead_ratio"] == 1.0
    assert base["throughput"]["env_overhead_available"] is False
    assert "arm-aware overhead" in bp.render_markdown(slow)


def test_overhead_json_ratio_validation():
    assert bp.arm_aware_overhead_ratio(None) is None
    assert bp.arm_aware_overhead_ratio({"overhead_ratio": 0}) is None
    assert bp.arm_aware_overhead_ratio({"overhead_ratio": float("nan")}) is None
    assert bp.arm_aware_overhead_ratio({"overhead_ratio": True}) is None
    assert bp.arm_aware_overhead_ratio({"overhead_ratio": 1.5}) == 1.5
