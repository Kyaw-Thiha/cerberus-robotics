"""CPU tests for scripts/box_g pure helpers (no simulator, no heavy imports)."""

from __future__ import annotations

import math
import subprocess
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
        "A_legacy", "B_arm_fixed", "C_arm_fixed_leg_rate",
        "D_arm_leg_rate_dcpc", "E_arm_lidar_mask", "F_all_fixes",
    ]
    a = c.resolve_p3_flags(c.P3_CONDITIONS["A_legacy"])
    b = c.resolve_p3_flags(c.P3_CONDITIONS["B_arm_fixed"])
    cl = c.resolve_p3_flags(c.P3_CONDITIONS["C_arm_fixed_leg_rate"])
    dl = c.resolve_p3_flags(c.P3_CONDITIONS["D_arm_leg_rate_dcpc"])
    el = c.resolve_p3_flags(c.P3_CONDITIONS["E_arm_lidar_mask"])
    fl = c.resolve_p3_flags(c.P3_CONDITIONS["F_all_fixes"])
    assert all(v is False for v in a.values()) and all(v is False for v in b.values())
    assert cl["leg_rate_50hz"] and sum(cl.values()) == 1
    assert dl["leg_rate_50hz"] and dl["fix_dcpc_order"] and sum(dl.values()) == 2
    assert el["leg_rate_50hz"] and el["fix_dcpc_order"] and el["arm_lidar_mask"]
    assert sum(el.values()) == 3
    assert all(fl.values())
    assert [c.P3_CONDITIONS[k]["arm_action"] for k in c.P3_CONDITION_ORDER] == [
        "random", "zero", "zero", "random", "random", "random",
    ]
    actions = np.ones((4, 2, 10), dtype=np.float32)
    zeroed = c.apply_p3_arm_action(actions, c.P3_CONDITIONS["B_arm_fixed"])
    assert np.all(zeroed[..., :6] == 0.0)
    assert np.array_equal(zeroed[..., 6:], actions[..., 6:])
    assert np.array_equal(actions, np.ones((4, 2, 10), dtype=np.float32))  # input not mutated
    assert np.array_equal(c.apply_p3_arm_action(actions, c.P3_CONDITIONS["A_legacy"]), actions)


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
    l0 = c.drawer_variant_config(base, "L0_lab")["recipe"]["switches"]
    l1 = c.drawer_variant_config(base, "L1_staged_reset")["recipe"]["switches"]
    l2 = c.drawer_variant_config(base, "L2_start_open")["recipe"]["switches"]
    l2_eval = c.drawer_variant_config(base, "L2_start_open", eval_closed_start=True)["recipe"]["switches"]
    l3_cfg = c.drawer_variant_config(base, "L3_hook_zero_friction")
    l3 = l3_cfg["recipe"]["switches"]
    l3_eval = c.drawer_variant_config(base, "L3_hook_zero_friction", eval_closed_start=True)["recipe"]["switches"]
    assert all(v is False for v in l0.values())
    assert l1["staged_reset_buffer"] and not l1["start_open_curriculum"] and not l1["push_or_hook"]
    assert l2["staged_reset_buffer"] and l2["start_open_curriculum"] and not l2["push_or_hook"]
    assert l2_eval["staged_reset_buffer"] and not l2_eval["start_open_curriculum"]
    assert l3["staged_reset_buffer"] and l3["start_open_curriculum"] and l3["push_or_hook"]
    assert not l3["success_termination"] and not l3["stage_gating"]
    assert l3_eval["push_or_hook"] and not l3_eval["start_open_curriculum"]
    assert c.zero_handle_friction_requested(l3_cfg)
    assert base["recipe"]["switches"]["success_termination"] is False  # not mutated
    with pytest.raises(ValueError):
        c.drawer_variant_config(base, "L9")
    assert c.l3_gripper_unholdable_from_evidence({"gripper_cannot_hold_handle": True})
    assert c.l3_gripper_unholdable_from_evidence({"p1": {"verdict": "cannot_hold"}})
    assert not c.l3_gripper_unholdable_from_evidence({"gripper_cannot_hold_handle": False})
    assert not c.l3_gripper_unholdable_from_evidence({})
    from types import SimpleNamespace

    event = SimpleNamespace(params={"static_friction_range": (1.0, 1.25),
                                    "dynamic_friction_range": (1.25, 1.5)})
    cfg = SimpleNamespace(events=SimpleNamespace(cabinet_physics_material=event))
    assert c.zero_out_handle_friction_cfg(cfg)
    assert event.params["static_friction_range"] == (0.0, 0.0)
    assert event.params["dynamic_friction_range"] == (0.0, 0.0)
    assert not c.zero_out_handle_friction_cfg(SimpleNamespace(events=SimpleNamespace()))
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


def test_host_import_without_numpy_and_gpu_guard(tmp_path):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); sys.modules['numpy'] = None; "
        "from scripts.box_g import boxg_common as c; "
        "d = c.gpu_guard_decision(1000, 49140, 1); "
        "print('ok' if d['ok'] else 'wait:' + d['reason'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(_REPO)], capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_log_traceback_since_offset(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("old Traceback (most recent call last):\n")
    offset = c.log_offset(log)
    assert not c.log_has_traceback_since(log, offset)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("new line\nTraceback (most recent call last):\n")
    assert c.log_has_traceback_since(log, offset)
    assert not c.log_has_traceback_since(tmp_path / "missing.log", 0)


def test_fall_flags_per_env_initial_z_and_post_sim_aggregation():
    # Sim-style time-major arrays (T, N) with per-env initial heights (N,).
    t_steps, n_envs = 5, 4
    root_z = np.full((t_steps, n_envs), 0.33, dtype=np.float64)
    tilt = np.zeros((t_steps, n_envs), dtype=np.float64)
    initial_z = np.array([0.33, 0.40, 0.33, 0.33], dtype=np.float64)
    root_z[2, 1] = 0.10  # env 1 drops > 0.15 below its own initial 0.40
    tilt[4, 2] = 60.0  # env 2 tilts > 45 deg
    flat = c.fall_flags(root_z, tilt, initial_z=initial_z, max_tilt_deg=45.0, max_drop_m=0.15)
    assert flat.shape == (t_steps, n_envs)
    fallen = flat.any(axis=0)
    assert fallen.tolist() == [False, True, True, False]
    no_fall = int((~fallen).sum())
    assert no_fall == 2
    summary = c.wilson_summary(no_fall, n_envs)
    assert 0.0 < summary["rate"] < 1.0 and summary["wilson_lo"] < summary["rate"] < summary["wilson_hi"]
    pct = c.tilt_percentiles(tilt.max(axis=0))
    assert pct["p100"] == 60.0
    # Per-step (N,) accumulation with per-env initial_z, as in the probe loops.
    accumulated = np.zeros(n_envs, dtype=bool)
    for step in range(t_steps):
        accumulated |= c.fall_flags(root_z[step], tilt[step], initial_z=initial_z)
    assert accumulated.tolist() == fallen.tolist()
    # Scalar initial_z still works.
    scalar = c.fall_flags([0.33, 0.33, 0.10], [0.0, 50.0, 0.0], initial_z=0.33)
    assert scalar.tolist() == [False, True, True]
    with pytest.raises(ValueError):
        c.fall_flags(np.zeros((2, 3)), np.zeros((2, 2)), initial_z=0.33)
