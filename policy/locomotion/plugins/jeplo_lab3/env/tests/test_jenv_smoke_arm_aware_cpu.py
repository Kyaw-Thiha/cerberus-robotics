"""CPU tests for env/smoke_arm_aware.py (simulator execution stays UNTESTED IN SIMULATOR)."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ENV = Path(__file__).resolve().parent.parent
_SCRIPT = _ENV / "smoke_arm_aware.py"


def _load_smoke():
    spec = importlib.util.spec_from_file_location("_jenv_smoke_arm_aware", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_smoke_script_lazy_imports_and_labels():
    src = _SCRIPT.read_text(encoding="utf-8")
    assert "UNTESTED IN SIMULATOR" in src
    tree = ast.parse(src)
    top_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.append(node.module.split(".")[0])
    assert set(top_imports) <= {"argparse", "json", "os", "statistics", "sys", "time", "traceback", "pathlib", "typing", "__future__"}
    assert not (set(top_imports) & {"torch", "numpy", "isaaclab", "gymnasium", "policy"})
    for needle in (
        "AppLauncher",
        "args.headless = True",
        "register_all()",
        "load_env_cfg(task_id)",
        "joint_stiffness",
        "joint_stiffness_max_after_reset",
        "_delta_masses",
        "_contact_force_map",
        "_arm_contact_force_map",
        "obs_priv_dim",
        "perf_counter",
        "warmup_steps",
        "_write_json(out_path, report)",
    ):
        assert needle in src, needle


def test_smoke_cli_defaults_and_overrides():
    mod = _load_smoke()
    parser = mod.build_parser()
    defaults = parser.parse_args([])
    assert defaults.task == mod.DEFAULT_TASK == "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2"
    assert defaults.num_envs == mod.DEFAULT_NUM_ENVS
    assert defaults.steps == mod.DEFAULT_STEPS
    assert defaults.out == mod.DEFAULT_OUT
    custom = parser.parse_args(
        [
            "--task",
            "Isaac-Go2-Arx5-JeploLab3-v1",
            "--num-envs",
            "2",
            "--steps",
            "7",
            "--out",
            "tmp/out.json",
        ]
    )
    assert custom.task == "Isaac-Go2-Arx5-JeploLab3-v1"
    assert custom.num_envs == 2 and custom.steps == 7 and custom.out == "tmp/out.json"


def test_expected_layout_and_report_assembly():
    mod = _load_smoke()
    assert mod.expected_layout(True) == {"policy_obs_dim": 1051, "priv_width": 69}
    assert mod.expected_layout(False) == {"policy_obs_dim": 845, "priv_width": 50}
    report = mod.assemble_report(
        task="T",
        num_envs=4,
        steps=3,
        warmup_steps=1,
        obs_shapes={"reset": {"policy": [4, 1051], "depth": [4, 2, 25, 60]}},
        finite={"reset": True, "all_steps": True},
        step_times_s=[0.5, 1.5, 1.0],
        sanity={"priv_width": 69},
        checks={"a": True, "b": True},
        failures=[],
    )
    assert report["ok"] is True
    assert report["step_time_s"]["count"] == 3
    assert report["step_time_s"]["warmup_steps"] == 1
    assert report["step_time_s"]["mean"] == pytest.approx(1.0)
    assert report["step_time_s"]["median"] == pytest.approx(1.0)
    assert report["step_time_s"]["env_steps_per_second"] == pytest.approx(4.0)
    assert report["step_time_s"]["per_step"] == [0.5, 1.5, 1.0]
    json.dumps(report)
    bad = mod.assemble_report(
        task="T",
        num_envs=4,
        steps=0,
        warmup_steps=0,
        obs_shapes={},
        finite={"reset": False, "all_steps": False},
        step_times_s=[],
        sanity={},
        checks={"a": False},
        failures=["x"],
    )
    assert bad["ok"] is False and bad["failures"] == ["x"]
    err = mod.assemble_report(
        task="T",
        num_envs=1,
        steps=1,
        warmup_steps=0,
        obs_shapes={},
        finite={},
        step_times_s=[],
        sanity={},
        checks={"a": True},
        failures=[],
        error="boom",
    )
    assert err["ok"] is False and err["error"] == "boom"


def test_obs_helpers_and_json_writer(tmp_path):
    mod = _load_smoke()

    class FakeTorch:
        @staticmethod
        def isfinite(x):
            return np.isfinite(x)

    obs = {"policy": np.zeros((2, 1051)), "depth": np.ones((2, 2, 25, 60))}
    shapes, finite = mod._obs_shapes_and_finiteness(obs, FakeTorch)
    assert shapes == {"policy": [2, 1051], "depth": [2, 2, 25, 60]}
    assert finite is True
    bad_obs = {"policy": np.array([[np.nan]])}
    _, finite_bad = mod._obs_shapes_and_finiteness(bad_obs, FakeTorch)
    assert finite_bad is False

    sentinel = object()
    assert mod._reset_obs((sentinel, {})) is sentinel
    assert mod._reset_obs(sentinel) is sentinel
    obs5 = {"policy": 1}
    parts = mod._step_parts((obs5, 2, 3, 4, {"x": 1}))
    assert parts == (obs5, 2, 3, 4, {"x": 1})
    parts4 = mod._step_parts((obs5, 2, 3, 4))
    assert parts4 == (obs5, 2, 3, 4, {})

    out = tmp_path / "nested/out.json"
    mod._write_json(out, {"ok": True, "x": 1})
    assert json.loads(out.read_text()) == {"ok": True, "x": 1}


def test_main_writes_ok_json_before_close_even_if_close_raises_system_exit(tmp_path, monkeypatch):
    mod = _load_smoke()
    out = tmp_path / "step3b_x.json"
    events = []

    class StubApp:
        def close(self):
            events.append("close")
            assert out.is_file(), "JSON must be written before simulation_app.close()"
            assert json.loads(out.read_text())["ok"] is True
            raise SystemExit(0)

    class StubLauncher:
        def __init__(self, args):
            self.app = StubApp()

        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--headless", action="store_true")

    import types

    fake_app_mod = types.ModuleType("isaaclab.app")
    fake_app_mod.AppLauncher = StubLauncher
    fake_isaaclab = types.ModuleType("isaaclab")
    fake_isaaclab.app = fake_app_mod
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", fake_app_mod)

    def fake_run(args):
        events.append("run")
        return mod.assemble_report(
            task=args.task, num_envs=args.num_envs, steps=args.steps, warmup_steps=0,
            obs_shapes={}, finite={"reset": True, "all_steps": True}, step_times_s=[0.1],
            sanity={}, checks={"x": True}, failures=[],
        )

    monkeypatch.setattr(mod, "_run_after_launch", fake_run)
    rc = mod.main(["--out", str(out)], exit_fn=lambda code: events.append(("exit", code)))
    assert rc == 0
    assert events == ["run", "close"]


def test_main_writes_failed_json_and_preserves_nonzero_rc_before_close(tmp_path, monkeypatch):
    mod = _load_smoke()
    out = tmp_path / "step3b_fail.json"
    events = []

    class StubApp:
        def close(self):
            events.append("close")

    class StubLauncher:
        def __init__(self, args):
            self.app = StubApp()

        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--headless", action="store_true")

    import types

    fake_app_mod = types.ModuleType("isaaclab.app")
    fake_app_mod.AppLauncher = StubLauncher
    fake_isaaclab = types.ModuleType("isaaclab")
    fake_isaaclab.app = fake_app_mod
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.app", fake_app_mod)

    def failing_run(args):
        raise RuntimeError("boom")

    monkeypatch.setattr(mod, "_run_after_launch", failing_run)
    rc = mod.main(["--out", str(out)], exit_fn=lambda code: events.append(("exit", code)))
    assert rc == 1
    assert events == [("exit", 1)]
    report = json.loads(out.read_text())
    assert report["ok"] is False and "boom" in report["error"]
