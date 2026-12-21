"""add_launcher_args must not raise when the caller already defines --device."""

import argparse
import sys
import types

from common.cerberus_compat.launcher import add_launcher_args


def test_existing_device_option_is_resolved(monkeypatch):
    class FakeLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", type=str, default="cuda:0")

    app = types.ModuleType("isaaclab.app")
    app.AppLauncher = FakeLauncher
    monkeypatch.setitem(sys.modules, "isaaclab", types.ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    add_launcher_args(parser)

    assert parser.conflict_handler == "error"
    assert parser.parse_args(["--headless"]).headless is True
