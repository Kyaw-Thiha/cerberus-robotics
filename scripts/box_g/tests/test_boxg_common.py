"""CPU tests for scripts/box_g pure helpers (no simulator, no heavy imports)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.box_g import boxg_common as c


def test_parse_gpu_memory_and_guard():
    assert c.parse_gpu_memory_csv("12000, 49140\n") == (12000.0, 49140.0)
    ok = c.gpu_guard_decision(10000, 49140, 0)
    assert ok["ok"] and ok["reason"] == "ok"
    assert math.isclose(ok["used_fraction"], 10000 / 49140)
    busy = c.gpu_guard_decision(30000, 49140, 1)
    assert not busy["ok"] and busy["reason"] == "gpu_memory_busy"
    heavy = c.gpu_guard_decision(1000, 49140, 3)
    assert not heavy["ok"] and heavy["reason"] == "max_heavy_processes"
    assert c.gpu_guard_decision(1000, 49140, 2)["ok"]
    with pytest.raises(ValueError):
        c.gpu_guard_decision(1, 0, 0)


def test_choose_train_steps_default_fit_and_floor():
    fast = c.choose_train_steps(20.0)  # 100k/20/3600 = 1.39 h
    assert fast["steps"] == 100000 and not fast["deviation"]
    slow = c.choose_train_steps(4.0)  # 6.94 h -> 3.5 h = 50400 steps
    assert slow["deviation"] and slow["steps"] == 50400
    assert math.isclose(slow["projected_hours"], 3.5)
    floor = c.choose_train_steps(1.0)  # 3.5 h = 12600 -> floor 40000
    assert floor["deviation"] and floor["steps"] == 40000
    with pytest.raises(ValueError):
        c.choose_train_steps(0.0)


def test_wilson_summary_uses_repo_interval():
    good = c.wilson_summary(128, 128)
    assert good["rate"] == 1.0 and good["wilson_lo"] > 0.9 and good["wilson_hi"] == pytest.approx(1.0)
    mid = c.wilson_summary(64, 128)
    assert math.isclose(mid["rate"], 0.5)
    assert 0.41 < mid["wilson_lo"] < 0.5 < mid["wilson_hi"] < 0.59
    empty = c.wilson_summary(0, 0)
    assert empty["rate"] == 0.0 and empty["wilson_lo"] == 0.0 and empty["wilson_hi"] == 1.0


def test_p3_conditions_and_flag_resolution():
    assert list(c.P3_CONDITION_ORDER) == [
        "A_legacy", "B_all_fixes", "C_dcpc_pair", "D_leg_rate_50hz", "E_arm_obs_rate", "F_depth_delay",
    ]
    a = c.resolve_p3_flags(c.P3_CONDITIONS["A_legacy"])
    assert all(v is False for v in a.values())
    b = c.resolve_p3_flags(c.P3_CONDITIONS["B_all_fixes"])
    assert all(v is True for v in b.values())
    cl = c.resolve_p3_flags(c.P3_CONDITIONS["C_dcpc_pair"])
    assert cl["fix_dcpc_order"] and cl["dcpc_goal_commanded"]
    assert not cl["leg_rate_50hz"] and not cl["arm_lidar_mask"]
    dl = c.resolve_p3_flags(c.P3_CONDITIONS["D_leg_rate_50hz"])
    assert dl["leg_rate_50hz"] and not dl["fix_dcpc_order"]
    el = c.resolve_p3_flags(c.P3_CONDITIONS["E_arm_obs_rate"])
    assert el["arm_lidar_mask"] and el["arm_target_rate_limit"] and not el["depth_delay"]
    fl = c.resolve_p3_flags(c.P3_CONDITIONS["F_depth_delay"])
    assert fl["depth_delay"] and not fl["arm_lidar_mask"]


def test_p2_extend_rule():
    assert c.p2_extend_decision(9.99) is True
    assert c.p2_extend_decision(10.0) is False
    assert c.p2_extend_decision(10.01) is False


def test_tilt_and_fall_helpers():
    assert c.tilt_deg_from_quat_xyzw([0, 0, 0, 1]) == 0.0
    q90 = [math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)]
    assert abs(float(c.tilt_deg_from_quat_xyzw(q90)) - 90.0) < 1e-6
    q45 = [math.sin(math.pi / 8), 0.0, 0.0, math.cos(math.pi / 8)]
    assert abs(float(c.tilt_deg_from_quat_xyzw(q45)) - 45.0) < 1e-6
    qs = np.array([[0, 0, 0, 1], [math.sin(math.pi / 4), 0, 0, math.cos(math.pi / 4)]])
    assert np.allclose(c.tilt_deg_from_quat_xyzw(qs), [0.0, 90.0])
    flags = c.fall_flags([0.33, 0.33, 0.10], [0.0, 50.0, 0.0], initial_z=0.33)
    assert flags.tolist() == [False, True, True]


def test_tilt_percentiles():
    p = c.tilt_percentiles([0, 10, 20, 30, 40])
    assert p["p50"] == 20.0 and p["p100"] == 40.0 and p["p95"] >= 38.0
    assert all(v == 0.0 for v in c.tilt_percentiles([]).values())


def test_force_windows_and_vectors():
    start, end, angles = c.force_windows(256, 0.02, start_s=(5.0, 15.0), duration_s=2.0, seed=42)
    assert start.shape == end.shape == angles.shape == (256,)
    assert int(start.min()) >= 250 and int(start.max()) <= 750
    assert np.all(end - start == 100)
    vectors = c.horizontal_force_vectors(angles, 20.0)
    assert vectors.shape == (256, 3)
    assert np.allclose(np.linalg.norm(vectors[:, :2], axis=1), 20.0)
    assert np.all(vectors[:, 2] == 0.0)
    s2, e2, _ = c.force_windows(256, 0.02, start_s=(5.0, 15.0), duration_s=2.0, seed=42)
    assert np.array_equal(start, s2) and np.array_equal(end, e2)
    with pytest.raises(ValueError):
        c.force_windows(0, 0.02, start_s=(5.0, 15.0), duration_s=2.0, seed=1)


def test_log_parsing_and_checkpoint_discovery(tmp_path):
    assert c.parse_steps_from_log_line("step: 30000 loss=0.1") == 30000
    assert c.parse_steps_from_log_line("step=12,345") == 12345
    assert c.parse_steps_from_log_line("nothing") is None
    assert math.isclose(c.parse_steps_per_sec("12.5 steps/s", 200, 20.0), 12.5)
    assert math.isclose(c.parse_steps_per_sec("no speed", 200, 20.0), 10.0)
    root = tmp_path / "train"
    pm1 = root / "checkpoints" / "020000" / "pretrained_model"
    pm2 = root / "checkpoints" / "040000" / "pretrained_model"
    pm1.mkdir(parents=True); pm2.mkdir(parents=True)
    (pm1 / "config.json").write_text("{}")
    (pm2 / "config.json").write_text("{}")
    found = c.find_pretrained_model_dir(root)
    assert found is not None and found.parent.name in {"020000", "040000"}


def test_drawer_variants_and_usable(tmp_path):
    base = {"recipe": {"switches": {"success_termination": False, "stage_gating": False}}}
    cfg = c.drawer_variant_config(base, "L1_success_term")
    sw = cfg["recipe"]["switches"]
    assert sw["success_termination"] and not sw["stage_gating"] and not sw["staged_reset_buffer"]
    assert not sw["start_open_curriculum"] and not sw["push_or_hook"]
    assert base["recipe"]["switches"]["success_termination"] is False  # not mutated
    l3 = c.drawer_variant_config(base, "L3_staged_reset")["recipe"]["switches"]
    assert l3["success_termination"] and l3["stage_gating"] and l3["staged_reset_buffer"]
    with pytest.raises(ValueError):
        c.drawer_variant_config(base, "L9")
    payload = {"modes": {"deterministic": {"predicate_33": {"success_rate_33": 0.5}}}}
    assert c.drawer_usable(payload) is True
    payload["modes"]["deterministic"]["predicate_33"]["success_rate_33"] = 0.49
    assert c.drawer_usable(payload) is False
    assert c.drawer_usable({}) is False
    run = tmp_path / "run"
    run.mkdir()
    (run / "model_50.pt").write_text("a")
    assert c.next_checkpoint_file(run, ["model_50.pt"]) is None
    (run / "model_100.pt").write_text("b")
    nxt = c.next_checkpoint_file(run, ["model_50.pt"])
    assert nxt is not None and nxt.name == "model_100.pt"
