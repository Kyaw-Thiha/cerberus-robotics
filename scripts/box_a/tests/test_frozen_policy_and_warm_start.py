"""CPU static/helper tests for the Box A frozen-policy skill-env script."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "frozen_policy_in_skill_env.py"
_spec = importlib.util.spec_from_file_location("_frozen_skill_under_test", _PATH)
fs = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fs
_spec.loader.exec_module(fs)


def test_parser_defaults_and_step_floor():
    args = fs.build_parser().parse_args(["--models", "onnx_dir", "--out", "out.json"])
    assert args.task == fs.DEFAULT_TASK_ID == "Cerberus-Go2Arx5-ArticulatedOpen-v0"
    assert args.steps == 100
    assert args.timeout_s > 0
    assert args.models == "onnx_dir" and args.out == "out.json"


def test_top_level_module_does_not_import_simulator_or_torch():
    source = _PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.append(node.module)
    for forbidden in ("torch", "isaaclab", "isaacsim", "gymnasium", "numpy"):
        assert not any(name == forbidden or name.startswith(forbidden + ".") for name in top_imports)
    assert "last_stage_reached" in source and "watchdog" in source


def test_quat_helpers_match_known_rotation():
    # 180 deg about x in XYZW is (1,0,0,0); rotates y -> -y, z -> -z.
    q = np.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(fs._quat_rotate_xyzw(q, [0.0, 1.0, 0.0]), [0.0, -1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(fs._quat_rotate_xyzw(q, [0.0, 0.0, 1.0]), [0.0, 0.0, -1.0], atol=1e-12)
    # Identity product.
    np.testing.assert_allclose(fs._quat_mul_xyzw([0, 0, 0, 1], [0, 0, 0, 1]), [0, 0, 0, 1])


def test_stage_log_payload_always_has_last_stage():
    log = fs.StageLog()
    log.enter("imports")
    log.enter("make_env", "detail")
    payload = log.payload(status="failed", ok=False, steps_completed=3, steps_requested=100, error="boom")
    assert payload["last_stage_reached"] == "make_env"
    assert payload["steps_completed"] == 3 and payload["ok"] is False
    assert [s["stage"] for s in payload["stages"]] == ["imports", "make_env"]


def test_watchdog_rejects_nonpositive_timeout():
    with pytest.raises(ValueError), fs.watchdog(0):
        pass
