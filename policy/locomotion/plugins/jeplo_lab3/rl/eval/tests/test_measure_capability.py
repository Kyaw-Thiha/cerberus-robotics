"""CPU tests for measure_capability (planning, derivation, schema/writing; no torch/isaaclab)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_TESTS = Path(__file__).resolve().parent
_EVAL_DIR = _TESTS.parent
_REPO = _EVAL_DIR.parents[5]
_SCRIPT = _EVAL_DIR / "measure_capability.py"
_TEMPLATE = _REPO / "configs/capabilities/jeplo_adapted.yaml"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mc = _load("_jeplo_measure_capability_for_test", _SCRIPT)
_from_planning = _load(
    "_planning_capabilities_for_measure_test", _REPO / "planning/interfaces/capabilities.py"
)


def _mark(cells, successes):
    """Set success flags from a predicate; return measured cell dicts."""
    out = []
    for cell in cells:
        key = (cell["axis"], cell["direction"], float(cell["magnitude"]))
        ok = key in successes
        out.append(
            mc.evaluate_cell(
                cell,
                trials=32,
                no_fall_rate=0.99 if ok else 0.50,
                tracking_error=0.10 if ok else 0.90,
                min_no_fall=0.95,
                max_tracking_error=0.30,
            )
        )
    return out


def test_parse_magnitudes_and_plans():
    assert mc.parse_magnitudes("0.2, 0.1,0.2") == (0.1, 0.2)
    assert mc.parse_magnitudes([0.5, 0.25]) == (0.25, 0.5)
    with pytest.raises(ValueError, match="must not be empty"):
        mc.parse_magnitudes("")
    with pytest.raises(ValueError, match="> 0"):
        mc.parse_magnitudes("0.1,0.0")
    with pytest.raises(ValueError, match="> 0"):
        mc.parse_magnitudes("-0.2")
    with pytest.raises(ValueError, match="parse"):
        mc.parse_magnitudes("abc")

    plan = mc.build_axis_plan(vx_mags=[0.2, 0.5], vy_mags=[0.3], wz_mags=[0.4, 0.8])
    # 2 signs * (2 vx + 1 vy + 2 wz) = 10 cells + 1 stop cell
    assert len(plan) == 11
    ids = [c["cell_id"] for c in plan]
    assert len(set(ids)) == len(ids)
    by_id = {c["cell_id"]: c for c in plan}
    assert by_id["vx_+_0.2"]["command"] == [0.2, 0.0, 0.0]
    assert by_id["vx_-_0.5"]["command"] == [-0.5, 0.0, 0.0]
    assert by_id["vy_+_0.3"]["command"] == [0.0, 0.3, 0.0]
    assert by_id["vy_-_0.3"]["command"] == [0.0, -0.3, 0.0]
    assert by_id["wz_inplace_+_0.8"]["command"] == [0.0, 0.0, 0.8]
    assert by_id["wz_inplace_-_0.4"]["command"] == [0.0, 0.0, -0.4]
    stop = [c for c in plan if c["axis"] == "stop"]
    assert len(stop) == 1 and stop[0]["command"] == [0.0, 0.0, 0.0]
    assert stop[0]["magnitude"] == 0.0 and stop[0]["direction"] == "zero"
    plan_no_stop = mc.build_axis_plan(vx_mags=[0.2], vy_mags=[0.3], wz_mags=[0.4], include_stop=False)
    assert all(c["axis"] != "stop" for c in plan_no_stop)

    drive = mc.build_drive_plan(0.6, wz_mags=[0.5, 1.0])
    assert len(drive) == 4
    d_by_id = {c["cell_id"]: c for c in drive}
    assert d_by_id["wz_drive_+_0.5"]["command"] == [0.6, 0.0, 0.5]
    assert d_by_id["wz_drive_-_1"]["command"] == [0.6, 0.0, -1.0]
    assert all(c["axis"] == "wz_drive" for c in drive)
    with pytest.raises(ValueError, match="vx_drive"):
        mc.build_drive_plan(0.0, wz_mags=[0.5])


def test_evaluate_cell_thresholds_and_validation():
    cell = {"cell_id": "vx_+_0.5", "axis": "vx", "direction": "+", "magnitude": 0.5, "command": [0.5, 0, 0]}
    ok = mc.evaluate_cell(cell, trials=32, no_fall_rate=0.95, tracking_error=0.30)
    assert ok["success"] is True and ok["trials"] == 32
    assert mc.evaluate_cell(cell, trials=32, no_fall_rate=0.949, tracking_error=0.10)["success"] is False
    assert mc.evaluate_cell(cell, trials=32, no_fall_rate=1.0, tracking_error=0.301)["success"] is False
    with pytest.raises(ValueError, match="trials"):
        mc.evaluate_cell(cell, trials=0, no_fall_rate=1.0, tracking_error=0.0)
    with pytest.raises(ValueError, match="no_fall_rate"):
        mc.evaluate_cell(cell, trials=1, no_fall_rate=1.1, tracking_error=0.0)
    with pytest.raises(ValueError, match="tracking_error"):
        mc.evaluate_cell(cell, trials=1, no_fall_rate=1.0, tracking_error=-0.1)


def test_derive_capability_measured_min_below_old_0p5(tmp_path):
    vx_mags = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    vy_mags = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    wz_mags = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0]
    cells = mc.build_axis_plan(vx_mags, vy_mags, wz_mags, include_stop=True)
    drive_cells = mc.build_drive_plan(0.4, wz_mags=wz_mags)
    all_cells = cells + drive_cells

    successes = set()
    for axis, direction, mags in [
        ("vx", "+", (0.2, 0.3, 0.4, 0.5, 0.6, 0.8)),
        ("vx", "-", (0.2, 0.3, 0.4, 0.5, 0.6)),
        ("vy", "+", (0.2, 0.3, 0.4)),
        ("vy", "-", (0.2, 0.3, 0.4)),
        ("wz_inplace", "+", (0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5)),
        ("wz_inplace", "-", (0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5)),
        ("wz_drive", "+", (0.2, 0.3, 0.4, 0.5, 0.75, 1.0)),
        ("wz_drive", "-", (0.2, 0.3, 0.4, 0.5, 0.75, 1.0)),
    ]:
        for m in mags:
            successes.add((axis, direction, float(m)))
    successes.add(("stop", "zero", 0.0))
    results = _mark(all_cells, successes)

    assert mc.choose_drive_vx(results) == pytest.approx(0.5)  # midpoint of 0.2..0.8
    cap = mc.derive_capability(results, name="go2_arx5_locomotion_v2_candidate")
    assert tuple(cap.keys()) == mc.CAPABILITY_KEYS
    assert tuple(cap["response"].keys()) == mc.CAPABILITY_RESPONSE_KEYS
    assert cap["name"] == "go2_arx5_locomotion_v2_candidate"
    assert cap["min_nonzero_speed"] == pytest.approx(0.2)
    assert cap["max_speed"] == {"vx": pytest.approx(0.8), "vy": pytest.approx(0.4), "wz": pytest.approx(1.5)}
    assert cap["straight_speed_range"] == [pytest.approx(0.2), pytest.approx(0.8)]
    assert cap["tight_speed"] == pytest.approx(0.2)
    assert cap["yaw_rate_drive_max"] == pytest.approx(1.0)
    assert cap["yaw_rate_inplace_max"] == pytest.approx(1.5)
    assert cap["inplace_rotation_allowed"] is True
    assert cap["backward_allowed"] is True
    assert cap["backward_range"] == [pytest.approx(-0.6), pytest.approx(-0.2)]
    assert cap["command_rate_hz"] == pytest.approx(50.0)
    assert cap["response"]["source"] == "assumed"

    summary = mc.summarize_measurement(results, cap)
    assert summary["min_nonzero_speed"] == pytest.approx(0.2)
    assert summary["old_0p5_min_still_holds"] is False
    assert summary["matches_0p5_exactly"] is False
    assert "does NOT still hold" in summary["summary"]
    assert summary["stop_cell"]["success"] is True
    assert summary["per_axis_success_ranges"]["vx_+"]["min_success_magnitude"] == pytest.approx(0.2)
    assert summary["per_axis_success_ranges"]["vx_+"]["max_success_magnitude"] == pytest.approx(0.8)

    # schema matches the existing files exactly (top-level and response keys)
    template = yaml.safe_load(_TEMPLATE.read_text(encoding="utf-8"))
    assert set(cap.keys()) == set(template.keys()) == set(mc.CAPABILITY_KEYS)
    assert set(cap["response"].keys()) == set(template["response"].keys())

    # existing loaders accept the derived capability and the written YAML
    caps = _from_planning.Capabilities.from_dict(cap)
    caps.validate()
    comments = mc.default_comments(cap, summary, task_id="Task-X", checkpoint="ckpt.pt", trials=32)
    assert any("0.5 m/s per-axis minimum still holds: NO" in c for c in comments)
    path = mc.write_capability_yaml(tmp_path / "capabilities" / "candidate.yaml", cap, comments=comments)
    text = path.read_text(encoding="utf-8")
    assert "0.5 m/s per-axis minimum still holds: NO" in text
    loaded_yaml = yaml.safe_load(text)
    assert loaded_yaml == cap
    caps2 = _from_planning.load_capabilities(path)
    assert caps2.name == cap["name"]
    assert caps2.min_nonzero_speed == pytest.approx(0.2)
    assert caps2.max_vx == pytest.approx(0.8)
    assert caps2.max_vy == pytest.approx(0.4)
    assert caps2.max_wz == pytest.approx(1.5)
    assert caps2.backward_range == (pytest.approx(-0.6), pytest.approx(-0.2))
    core_cap = mc._EVAL_MOD._CORE.load_capability(path)
    assert core_cap["max_speed"] == {"vx": pytest.approx(0.8), "vy": pytest.approx(0.4), "wz": pytest.approx(1.5)}
    cmds = mc._EVAL_MOD._CORE.sample_capability_commands(128, core_cap, seed=0)
    assert cmds.shape == (128, 3)


def test_derive_capability_old_0p5_min_still_holds(tmp_path):
    vx_mags = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    vy_mags = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    wz_mags = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0]
    cells = mc.build_axis_plan(vx_mags, vy_mags, wz_mags, include_stop=True)
    drive_cells = mc.build_drive_plan(0.6, wz_mags=wz_mags)
    successes = set()
    for axis, direction, mags in [
        ("vx", "+", (0.5, 0.6, 0.8, 1.0)),
        ("vx", "-", (0.5, 0.6, 0.8)),
        ("wz_inplace", "+", (0.5, 0.75, 1.0, 1.5, 2.0)),
        ("wz_inplace", "-", (0.5, 0.75, 1.0, 1.5, 2.0)),
        ("wz_drive", "+", (0.5, 0.75, 1.0, 1.5)),
        ("wz_drive", "-", (0.5, 0.75, 1.0, 1.5)),
    ]:
        for m in mags:
            successes.add((axis, direction, float(m)))
    successes.add(("stop", "zero", 0.0))
    results = _mark(cells + drive_cells, successes)
    cap = mc.derive_capability(results)
    summary = mc.summarize_measurement(results, cap)
    assert cap["min_nonzero_speed"] == pytest.approx(0.5)
    assert summary["old_0p5_min_still_holds"] is True
    assert summary["matches_0p5_exactly"] is True
    assert "still" in summary["summary"].lower()
    assert cap["max_speed"] == {"vx": pytest.approx(1.0), "vy": pytest.approx(0.0), "wz": pytest.approx(2.0)}
    assert cap["straight_speed_range"] == [pytest.approx(0.5), pytest.approx(1.0)]
    assert cap["backward_range"] == [pytest.approx(-0.8), pytest.approx(-0.5)]
    assert cap["yaw_rate_inplace_max"] == pytest.approx(2.0)
    assert cap["yaw_rate_drive_max"] == pytest.approx(1.5)
    assert cap["inplace_rotation_allowed"] is True
    assert cap["backward_allowed"] is True
    # still valid under the existing loader
    _from_planning.Capabilities.from_dict(cap).validate()
    comments = mc.default_comments(cap, summary, task_id="T", checkpoint="c", trials=32)
    assert any("0.5 m/s per-axis minimum still holds: YES" in c for c in comments)
    assert "still" in comments[3].lower()


def test_derive_capability_conservative_and_sparse():
    # contiguous run stops at first failure: isolated high-speed success cannot inflate max_vx
    vx_mags = [0.2, 0.3, 0.4, 0.8]
    cells = mc.build_axis_plan(vx_mags, [], [], include_stop=True)
    successes = {("vx", "+", 0.2), ("vx", "+", 0.3), ("vx", "+", 0.8), ("stop", "zero", 0.0)}
    results = _mark(cells, successes)
    cap = mc.derive_capability(results)
    assert cap["min_nonzero_speed"] == pytest.approx(0.2)
    assert cap["max_speed"]["vx"] == pytest.approx(0.3)
    assert cap["max_speed"]["vy"] == 0.0
    assert cap["max_speed"]["wz"] == 0.0
    assert cap["backward_allowed"] is False
    assert cap["backward_range"] == [0.0, 0.0]
    assert cap["inplace_rotation_allowed"] is False
    assert cap["yaw_rate_drive_max"] == 0.0
    _from_planning.Capabilities.from_dict(cap).validate()

    # no forward success -> honest refusal
    no_fwd = _mark(cells, {("stop", "zero", 0.0)})
    with pytest.raises(mc.CapabilityDerivationError, match="forward vx"):
        mc.derive_capability(no_fwd)
    with pytest.raises(mc.CapabilityDerivationError, match="drive speed"):
        mc.choose_drive_vx(no_fwd)

    # lateral/yaw envelope requires BOTH signs; one-sided success -> 0.0
    cells2 = mc.build_axis_plan([0.2], [0.2, 0.4], [0.5, 1.0], include_stop=False)
    results2 = _mark(
        cells2,
        {("vx", "+", 0.2), ("vy", "+", 0.2), ("vy", "+", 0.4), ("wz_inplace", "+", 0.5), ("wz_inplace", "+", 1.0)},
    )
    cap2 = mc.derive_capability(results2)
    assert cap2["max_speed"]["vy"] == 0.0
    assert cap2["max_speed"]["wz"] == 0.0
    assert cap2["inplace_rotation_allowed"] is False
    _from_planning.Capabilities.from_dict(cap2).validate()


def test_format_and_validation_errors(tmp_path):
    base_cap = mc.derive_capability(
        _mark(
            mc.build_axis_plan([0.2, 0.4], [], [], include_stop=True),
            {("vx", "+", 0.2), ("vx", "+", 0.4), ("stop", "zero", 0.0)},
        )
    )
    # bad key order/set caught by local validator
    bad = dict(base_cap)
    bad["extra"] = 1
    with pytest.raises(mc.CapabilityDerivationError, match="keys"):
        mc.format_capability_yaml(bad)
    bad2 = dict(base_cap)
    bad2["straight_speed_range"] = [0.5, 0.6]
    with pytest.raises(mc.CapabilityDerivationError, match="straight_speed_range"):
        mc.format_capability_yaml(bad2)
    bad3 = dict(base_cap)
    bad3["backward_allowed"] = True
    bad3["backward_range"] = [-0.4, -0.1]
    with pytest.raises(mc.CapabilityDerivationError, match="backward_range"):
        mc.format_capability_yaml(bad3)
    with pytest.raises(ValueError, match="unknown keys"):
        mc.derive_capability(
            _mark(
                mc.build_axis_plan([0.2], [], [], include_stop=False),
                {("vx", "+", 0.2)},
            ),
            response={"bogus": 1},
        )
    text = mc.format_capability_yaml(base_cap, comments=["hello", "line two"])
    assert text.startswith("# hello\n# line two\nname: ")
    assert yaml.safe_load(text) == base_cap


def test_preflight_and_parser():
    parser = mc.build_parser(add_sim_args=False)
    args = parser.parse_args(
        [
            "--checkpoint",
            "c.pt",
            "--output",
            "out.yaml",
            "--trials-per-cell",
            "16",
            "--vx-mags",
            "0.1,0.2",
            "--vy-mags",
            "0.3",
            "--wz-mags",
            "0.5,1.0",
        ]
    )
    pre = mc.preflight(args)
    assert pre["vx_mags"] == (0.1, 0.2)
    assert pre["vy_mags"] == (0.3,)
    assert pre["wz_mags"] == (0.5, 1.0)
    assert pre["task_id"] == mc._EVAL_MOD.PLAY_TASK_ID_ARM_AWARE_V2
    assert pre["command_rate_hz"] == pytest.approx(50.0)
    assert pre["response"]["source"] == "assumed"
    args_stowed = parser.parse_args(
        ["--checkpoint", "c.pt", "--output", "o.yaml", "--arm-stowed", "--task", "Custom"]
    )
    assert mc.preflight(args_stowed)["task_id"] == "Custom"
    args_stowed.task = None
    assert mc.preflight(args_stowed)["task_id"] == mc._EVAL_MOD.PLAY_TASK_ID_V1

    bad = parser.parse_args(["--checkpoint", "c.pt", "--output", "o.yaml", "--trials-per-cell", "0"])
    with pytest.raises(ValueError, match="trials-per-cell"):
        mc.preflight(bad)
    bad = parser.parse_args(["--checkpoint", "c.pt", "--output", "o.yaml", "--min-no-fall", "1.2"])
    with pytest.raises(ValueError, match="min-no-fall"):
        mc.preflight(bad)
    bad = parser.parse_args(["--checkpoint", "c.pt", "--output", "o.yaml", "--max-tracking-error", "-1"])
    with pytest.raises(ValueError, match="max-tracking-error"):
        mc.preflight(bad)
    args_bad_template = parser.parse_args(
        ["--checkpoint", "c.pt", "--output", "o.yaml", "--template", "/nonexistent.yaml"]
    )
    with pytest.raises(FileNotFoundError):
        mc.preflight(args_bad_template)


def test_parser_conflict_handler_resolves_launcher_device(monkeypatch):
    import sys
    import types

    class FakeAppLauncher:
        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument("--device", type=str, default=None)
            parser.add_argument("--enable_cameras", action="store_true", default=True)

    isaaclab_mod = types.ModuleType("isaaclab")
    app_mod = types.ModuleType("isaaclab.app")
    app_mod.AppLauncher = FakeAppLauncher
    isaaclab_mod.app = app_mod
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.app", app_mod)

    parser = mc.build_parser(add_sim_args=True)
    parsed = parser.parse_args(["--checkpoint", "c.pt", "--output", "o.yaml", "--device", "cpu"])
    assert parsed.device == "cpu"


def test_parser_resolves_launcher_device_conflict_and_disables_cameras(monkeypatch):
    import types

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

    parser = mc.build_parser(add_sim_args=True)
    parsed = parser.parse_args(
        ["--checkpoint", "ckpt.pt", "--output", "cap.yaml", "--device", "cpu"]
    )
    assert parsed.device == "cpu"
    assert parsed.enable_cameras is False
