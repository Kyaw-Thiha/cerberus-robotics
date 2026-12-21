"""CPU regression tests for the arm-motion stability eval parser (no Isaac Sim)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "arm_motion_stability_eval.py"


def _load():
    spec = importlib.util.spec_from_file_location("_arm_motion_stability_eval_cpu", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parser_resolves_launcher_device_conflict_and_disables_cameras(monkeypatch):
    class FakeAppLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", type=str, default=None)
            parser.add_argument("--enable_cameras", action="store_true", default=True)
            parser.add_argument("--headless", action="store_true", default=False)

    isaaclab_mod = types.ModuleType("isaaclab")
    app_mod = types.ModuleType("isaaclab.app")
    app_mod.AppLauncher = FakeAppLauncher
    isaaclab_mod.app = app_mod
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", app_mod)

    mod = _load()
    parser = mod._build_parser()
    parsed = parser.parse_args(
        [
            "--checkpoint", "ckpt.pt",
            "--baseline-json", "baseline.json",
            "--output", "out.json",
            "--device", "cpu",
        ]
    )
    assert parsed.device == "cpu"
    assert parsed.enable_cameras is False
