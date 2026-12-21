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


def test_parser_no_gate_allows_missing_baseline_and_core_probe_verdict(monkeypatch):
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
    parsed = parser.parse_args(["--checkpoint", "ckpt.pt", "--output", "out.json", "--no-gate"])
    assert parsed.no_gate is True
    assert parsed.baseline_json is None
    assert parsed.enable_cameras is False
    gate = parser.parse_args(
        ["--checkpoint", "ckpt.pt", "--output", "out.json", "--baseline-json", "base.json"]
    )
    assert gate.no_gate is False and gate.baseline_json == "base.json"
    verdict = mod._CORE.probe_verdict()
    assert verdict["computed"] is False and verdict["pass"] is None
    assert verdict["status"] == "NOT COMPUTED (probe)"
    assert verdict["adversarial_gate"] == "NOT RUN"


def test_core_wilson_interval_95_matches_harness():
    import pytest

    mod = _load()
    lo, hi = mod._CORE.wilson_interval_95(128, 128)
    assert lo > 0.9 and hi == pytest.approx(1.0)
    assert mod._CORE.wilson_interval_95(0, 0) == (0.0, 1.0)


def test_v1_policy_obs_slice_maps_arm_aware_1051_to_v1_845():
    import numpy as np

    mod = _load()
    arm = mod._LAYOUT_SPEC.arm_aware_layout()
    v1 = mod._LAYOUT_SPEC.jeplo_v1_layout()
    obs = np.arange(2 * int(arm.observation_space), dtype=np.float64).reshape(2, -1)
    out = mod._slice_arm_aware_policy_obs_to_v1(obs)
    assert out.shape == (2, int(v1.observation_space)) == (2, 845)
    p0, p1 = arm.obs_proprio_hist_range
    h0, h1 = arm.obs_height_scan_range
    priv0, _ = arm.obs_priv_range
    crit0, _ = arm.obs_critic_proprio_range
    frame = obs[:, p0:p1].reshape(2, arm.history_length, arm.frame_dim)[:, :, : v1.frame_dim]
    expected = np.concatenate(
        [
            frame.reshape(2, -1),
            obs[:, h0:h1],
            obs[:, priv0:priv0 + v1.priv_dim],
            obs[:, crit0:crit0 + v1.critic_proprio_dim],
        ],
        axis=-1,
    )
    np.testing.assert_array_equal(out, expected)
    # arm-only columns (cols 45..61 of each frame) are dropped, base columns keep order
    assert out[0, 0] == obs[0, 0]
    assert out[0, v1.frame_dim] == obs[0, arm.frame_dim]
