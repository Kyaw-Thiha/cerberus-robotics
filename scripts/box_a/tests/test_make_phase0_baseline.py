"""CPU tests for the Phase 0 baseline JSON bootstrap (schema accepted by the eval runner)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_BOX_A = _HERE.parent
_REPO = _BOX_A.parents[1]
_PATH = _BOX_A / "make_phase0_baseline.py"
_spec = importlib.util.spec_from_file_location("_make_phase0_baseline_under_test", _PATH)
pb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pb
_spec.loader.exec_module(pb)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_protocol_and_schema_match_the_eval_runner(tmp_path):
    ev = _load(
        "_eval_jeplo_lab3_for_phase0_test",
        _REPO / "policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py",
    )
    assert pb.EVAL_PROTOCOL == ev.DEFAULT_EVAL_PROTOCOL == "jeplo_lab3_acceptance_v1"
    out = tmp_path / "phase0_baseline.json"
    assert pb.main(["--out", str(out)]) == 0
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["label"].startswith("MEASURED-on-earlier-version")
    # The eval-side loader/validator (the same one --baseline-json uses) accepts it.
    loaded = ev._CORE.load_baseline_json(out, ev.DEFAULT_EVAL_PROTOCOL)
    assert loaded["eval_protocol"] == ev.DEFAULT_EVAL_PROTOCOL
    assert loaded["velocity_tracking_error"] == pytest.approx(0.1220)
    curve = loaded["push_recovery_curve"]
    assert len(curve) == 6 * 3 == 18
    assert curve["0.0N@level0"] == pytest.approx(0.88)
    assert curve["200.0N@level8"] == pytest.approx(0.49)
    assert all(0.0 <= v <= 1.0 for v in curve.values())
    assert "docs/reports/phase0_ga_parity.md" in raw["sources"]["push_recovery_curve"]


def test_custom_protocol_is_emitted_verbatim(tmp_path):
    out = pb.write_baseline(tmp_path / "custom.json", eval_protocol="my_protocol")
    assert json.loads(out.read_text(encoding="utf-8"))["eval_protocol"] == "my_protocol"
