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


def test_action_dim_reads_last_axis_of_batched_action_space():
    source = _PATH.read_text(encoding="utf-8")
    assert "env.action_space.shape[-1]" in source
    assert "env.action_space.shape[0]" not in source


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


def test_frozen_policy_has_plugin_root_on_sys_path_and_imports_policy_after_launcher():
    plugin_root = _PATH.resolve().parents[2] / "policy/locomotion/plugins/jeplo_lab3"
    assert str(plugin_root) in [str(Path(p).resolve()) if Path(p).exists() else p for p in sys.path] or str(plugin_root) in sys.path
    # deploy imports resolve with the plugin root inserted (deploy is a package under the plugin)
    import deploy.jepa_encoder_infer as je  # noqa: F401
    source = _PATH.read_text(encoding="utf-8")
    launch_idx = source.index("stages.enter(\"launch_app\"")
    assert launch_idx < source.index("from policy.locomotion.tasks.arm_aware_v2 import arm_kinematics")
    assert launch_idx < source.index("from policy.manipulation.skills.articulated_open import")
    # The retry marker is printed after AppLauncher returns (not before Kit starts).
    assert source.index("stages.enter(\"register_and_cfg\"") < source.index("skill_register.register_all()")


def test_check_warm_start_loads_pure_modules_by_path_without_policy_import():
    warm = _PATH.parent / "check_warm_start.py"
    source = warm.read_text(encoding="utf-8")
    assert "from policy.locomotion" not in source
    assert "_load_file_module" in source
    import importlib.util

    spec = importlib.util.spec_from_file_location("_check_warm_start_under_test", warm)
    ws = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ws
    spec.loader.exec_module(ws)
    mod = ws._load_file_module(
        "policy/locomotion/plugins/jeplo_lab3/rl/checkpoint_io.py", "_ws_checkpoint_io_test"
    )
    assert hasattr(mod, "plan_layout_warm_start")
    layout = ws._load_file_module("policy/locomotion/jeplo_layout/layout_spec.py", "_ws_layout_test")
    assert layout.arm_aware_layout().total_obs_dim == 1051


def test_main_writes_ok_json_before_close_when_close_raises_system_exit(tmp_path, monkeypatch):
    import json

    out = tmp_path / "step4_frozen.json"
    events = []

    class StubApp:
        def close(self):
            events.append("close")
            payload = json.loads(out.read_text())
            assert payload["status"] == "ok" and payload["ok"] is True
            raise SystemExit(0)

    def fake_run(args, stages, app_holder=None):
        events.append("run")
        app_holder["app"] = StubApp()
        return "ok", True, 100, {"actor_calls": 100, "estimator_calls": 20}

    from common.cerberus_compat import launcher as _launcher

    monkeypatch.setattr(_launcher, "add_launcher_args", lambda parser: None)
    monkeypatch.setattr(fs, "_run", fake_run)
    rc = fs.main(["--models", "fake_onnx", "--out", str(out)], exit_fn=lambda code: events.append(("exit", code)))
    assert rc == 0
    assert events == ["run", "close"]
    payload = json.loads(out.read_text())
    assert payload["status"] == "ok" and payload["steps_completed"] == 100


def test_main_failure_writes_json_and_preserves_rc_before_close(tmp_path, monkeypatch):
    import json

    out = tmp_path / "step4_fail.json"
    events = []

    class StubApp:
        def close(self):
            events.append("close")

    def fake_run(args, stages, app_holder=None):
        app_holder["app"] = StubApp()
        raise RuntimeError("boom")

    from common.cerberus_compat import launcher as _launcher

    monkeypatch.setattr(_launcher, "add_launcher_args", lambda parser: None)
    monkeypatch.setattr(fs, "_run", fake_run)
    rc = fs.main(["--models", "fake_onnx", "--out", str(out)], exit_fn=lambda code: events.append(("exit", code)))
    assert rc == 1
    assert events == [("exit", 1)]
    payload = json.loads(out.read_text())
    assert payload["status"] == "failed" and payload["ok"] is False


def test_frozen_sf8_labels_and_mid360_request_comment():
    source = _PATH.read_text(encoding="utf-8")
    assert "zero-goal by construction" in source
    assert "dcpc_channels_note" in source
    assert "SF-8(a)" in source and "env_cfg.scene.__dict__[\"mid360\"]" in source
    assert "goals == current EE" not in source
