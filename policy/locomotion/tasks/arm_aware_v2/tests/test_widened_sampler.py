"""CPU tests for the v2.1 widened arm sampler (pure numpy; no simulator)."""

from __future__ import annotations

import copy
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parents[1]
_PATH = _HERE / "widened_sampler.py"
_spec = importlib.util.spec_from_file_location("_widened_sampler_under_test", _PATH)
ws = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ws
_spec.loader.exec_module(ws)

CONFIG = ws.load_config()
LIMITS = np.array(ws.default_step_limits_rad())


def _poses(n: int = 12) -> np.ndarray:
    low, high = ws.spec_limits_rad()
    lo = np.maximum(low, np.array([-1.0, 0.3, 0.3, -0.8, -0.9, -0.8]))
    hi = np.minimum(high, np.array([1.0, 2.0, 2.0, 0.8, 0.9, 0.8]))
    rng = np.random.default_rng(7)
    return rng.uniform(lo, hi, size=(n, 6))


def _demos() -> list[np.ndarray]:
    t = np.arange(10, dtype=float)
    base = np.stack(
        [
            0.01 * t,
            0.8 + 0.005 * t,
            0.9 + 0.004 * t,
            -0.2 + 0.003 * t,
            0.3 - 0.002 * t,
            0.1 + 0.001 * t,
        ],
        axis=1,
    )
    return [base, base + 0.02]


def _cfg(weights: dict[str, float] | None = None, **updates):
    cfg = copy.deepcopy(CONFIG)
    if weights is not None:
        cfg["mixture"]["weights"].update(weights)
    for dotted, value in updates.items():
        node = cfg
        parts = dotted.split(".")
        for key in parts[:-1]:
            node = node[key]
        node[parts[-1]] = value
    return cfg


def _sampler(cfg=None, *, num_envs=1, seed=11, demos=None, poses=None):
    return ws.WidenedArmSampler(
        cfg or CONFIG,
        num_envs=num_envs,
        seed=seed,
        poses=_poses() if poses is None else poses,
        ee_positions=None,
        demos=_demos() if demos is None else demos,
    )


class _Dataset:
    def __init__(self, array):
        self._array = np.asarray(array)

    def __array__(self, dtype=None, copy=None):
        arr = np.asarray(self._array, dtype=dtype)
        return arr.copy() if copy else arr


class _Group:
    def __init__(self, items, attrs=None):
        self._items = items
        self.attrs = {} if attrs is None else attrs

    def keys(self):
        return list(self._items)

    def __contains__(self, key):
        return key in self._items

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, key):
        if key not in self._items:
            raise KeyError(key)
        return self._items[key]


def _fake_h5py(monkeypatch, groups_by_path: dict[str, _Group]):
    class _File(_Group):
        def __init__(self, path, mode):
            self._path = str(path)
            super().__init__(groups_by_path[self._path])
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.closed = True
            return False

    monkeypatch.setitem(sys.modules, "h5py", types.SimpleNamespace(File=_File))


def test_config_contract_and_warm_start():
    ws.validate_config(CONFIG)
    assert CONFIG["mixture"]["weights"] == {
        "ik_goals": 0.35,
        "demo_replay": 0.25,
        "joint_target_jumps": 0.10,
        "ee_pushes": 0.10,
        "carry": 0.20,
    }
    assert abs(sum(CONFIG["mixture"]["weights"].values()) - 1.0) < 1e-12
    warm = CONFIG["warm_start"]
    assert warm["policy"] == "arm_aware_v2" and warm["iteration"] == 18965 and warm["not_v1"] is True
    assert CONFIG["ee_pushes"]["interval_s"] == [2.0, 4.0]
    assert CONFIG["ee_pushes"]["magnitude_n"] == [0.0, 20.0]
    assert CONFIG["demo_replay"]["arm_joint_indices"] == [8, 13, 14, 15, 16, 17]
    assert CONFIG["demo_replay"]["obs_path"] == "obs/joint_pos"
    assert CONFIG["demo_replay"]["sources"][0]["optional"] is False
    assert CONFIG["demo_replay"]["sources"][1]["name"] == "drawer_demos"
    assert CONFIG["demo_replay"]["sources"][1]["optional"] is True
    np.testing.assert_array_equal(
        np.array(ws.default_step_limits_rad()), np.array([0.1921, 0.1692, 0.2928, 0.2248, 0.1824, 0.2073])
    )
    assert ws._load_leg_bridge().ArmTargetRateLimiter is not None


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda c: c["mixture"]["weights"].update(ik_goals=0.5), "sum to 1.0"),
        (lambda c: c["warm_start"].update(policy="arm_aware_v1"), "warm_start.policy"),
        (lambda c: c["warm_start"].update(iteration=15000), "warm_start.iteration"),
        (lambda c: c["warm_start"].update(not_v1=False), "not_v1"),
        (lambda c: c["carry"].update(arm_joint_pos_rad=[0.0, 1.0]), "carry.arm_joint_pos_rad"),
        (lambda c: c["carry"].update(arm_joint_pos_rad=[0.0, 0.05, 1.3, -0.95, 0.0, 0.28]), "narrowed"),
        (lambda c: c["carry"].update(object_held=False), "object_held"),
        (lambda c: c["carry"].update(capability_config="configs/capabilities/absent.yaml"), "not found"),
        (lambda c: c["carry"].update(speed_names=["min", "max"]), "speed_names"),
        (lambda c: c["ee_pushes"].update(magnitude_n=[0.0, 25.0]), "magnitude_n"),
        (lambda c: c["ee_pushes"].update(interval_s=[1.0, 4.0]), "interval_s"),
        (lambda c: c["ee_pushes"].update(duration_s=-0.1), "duration_s"),
        (lambda c: c["joint_target_jumps"]["joint_ranges_rad"].update(joint4=[-2.0, 2.0]), "outside ARX5"),
        (lambda c: c["joint_target_jumps"].update(step_limits_rad=[0.1]), "step_limits_rad"),
        (lambda c: c["demo_replay"].update(arm_joint_indices=[0, 1, 2, 3, 4, 20]), "outside width"),
        (lambda c: c["demo_replay"].update(arm_joint_indices=[0, 1, 2, 3, 4, 5]), ""),
        (lambda c: c["demo_replay"]["sources"][0].update(optional=False, hdf5_path=""), "hdf5_path"),
    ],
)
def test_config_validation_rejects_bad_values(mutate, match):
    cfg = copy.deepcopy(CONFIG)
    mutate(cfg)
    if match == "outside width":
        pass
    if match == "":
        # Valid alternate indices (unique in range) is accepted, not rejected.
        ws.validate_config(cfg)
        return
    with pytest.raises(ValueError, match=match):
        ws.validate_config(cfg)


def test_load_pose_set_roundtrip_and_missing(tmp_path):
    poses = _poses()
    ee = np.zeros((len(poses), 3))
    npz = tmp_path / "poses.npz"
    np.savez(npz, poses=poses, ee_positions=ee)
    got_poses, got_ee = ws.load_pose_set(npz)
    np.testing.assert_allclose(got_poses, poses)
    np.testing.assert_allclose(got_ee, ee)
    with pytest.raises(FileNotFoundError):
        ws.load_pose_set(tmp_path / "missing.npz")
    bad = tmp_path / "bad.npz"
    np.savez(bad, poses=poses[:2, :5], ee_positions=ee[:2])
    with pytest.raises(ValueError, match="shape"):
        ws.load_pose_set(bad)


def test_hdf5_demo_loader_reads_inventory_layout(monkeypatch, tmp_path):
    path = tmp_path / "demos.hdf5"
    path.write_bytes(b"fake")
    rows = 8
    nat = np.zeros((rows, 20), dtype=np.float64)
    safe = np.array([0.1, 0.8, 0.9, -0.2, 0.3, 0.1])
    nat[:, [8, 13, 14, 15, 16, 17]] = safe + np.arange(rows)[:, None] * 0.01
    failed = np.full((rows, 20), 0.5)
    outlier = nat.copy()
    outlier[0, 8] = 99.0  # outside ARX5 joint1 limits -> clipped (counted)
    data = _Group(
        {
            "demo_10": _Group({"obs": _Group({"joint_pos": _Dataset(nat)})}, {"success": True}),
            "demo_2": _Group({"obs": _Group({"joint_pos": _Dataset(outlier)})}, {"success": True}),
            "demo_3": _Group({"obs": _Group({"joint_pos": _Dataset(failed)})}, {"success": False}),
        }
    )
    _fake_h5py(monkeypatch, {str(path): _Group({"data": data})})
    loaded = ws.load_demo_trajectories_hdf5(path)
    assert loaded["names"] == ["demo_2", "demo_10"]
    assert loaded["frames"] == 2 * rows
    assert loaded["clipped_values"] == 1
    np.testing.assert_allclose(loaded["trajectories"][1][:, 0], 0.1 + np.arange(rows) * 0.01)
    np.testing.assert_allclose(loaded["trajectories"][1][:, 5], 0.1 + np.arange(rows) * 0.01)
    low, high = ws.spec_limits_rad()
    assert loaded["trajectories"][0][0, 0] == pytest.approx(high[0])
    all_loaded = ws.load_demo_trajectories_hdf5(path, include_failed=True)
    assert all_loaded["names"] == ["demo_2", "demo_3", "demo_10"]
    with pytest.raises(ValueError, match="missing obs"):
        ws.load_demo_trajectories_hdf5(path, obs_path="obs/nope")


def test_load_demo_sources_optional_and_required(monkeypatch, tmp_path):
    path = tmp_path / "loaded.hdf5"
    path.write_bytes(b"fake")
    q = _demos()[0]
    nat = np.zeros((len(q), 20))
    nat[:, [8, 13, 14, 15, 16, 17]] = q
    data = _Group({"demo_0": _Group({"obs": _Group({"joint_pos": _Dataset(nat)})}, {})})
    _fake_h5py(monkeypatch, {str(path): _Group({"data": data})})
    sources = [
        {"name": "pick", "hdf5_path": str(path), "weight": 0.7, "optional": False},
        {"name": "drawer", "hdf5_path": str(tmp_path / "absent.hdf5"), "weight": 0.3, "optional": True},
    ]
    loaded = ws.load_demo_sources(sources)
    assert len(loaded["trajectories"]) == 1
    assert loaded["source_weights"] == {"pick": 0.7}
    by_name = {m["name"]: m for m in loaded["source_meta"]}
    assert by_name["pick"]["status"] == "loaded" and by_name["pick"]["demos"] == 1
    assert by_name["drawer"]["status"] == "skipped_missing"
    with pytest.raises(FileNotFoundError):
        ws.load_demo_sources(
            [{"name": "pick", "hdf5_path": str(tmp_path / "absent.hdf5"), "weight": 1.0, "optional": False}]
        )


def test_mode_mixture_selection_and_determinism():
    n = 4000
    a = _sampler(CONFIG, num_envs=n, seed=123)
    out_a = a.reset()
    b = _sampler(CONFIG, num_envs=n, seed=123)
    out_b = b.reset()
    np.testing.assert_array_equal(out_a["arm_goal_q"], out_b["arm_goal_q"])
    np.testing.assert_array_equal(out_a["mode_id"], out_b["mode_id"])
    c = _sampler(CONFIG, num_envs=n, seed=124)
    assert not np.array_equal(out_a["mode_id"], c.reset()["mode_id"])
    for i, name in enumerate(ws.MODE_NAMES):
        freq = float(np.mean(out_a["mode_id"] == i))
        assert freq == pytest.approx(CONFIG["mixture"]["weights"][name], abs=0.03), (name, freq)
    assert set(out_a) == {
        "arm_goal_q", "mode", "mode_id", "ee_push_active", "ee_push_force_n", "base_vel_cmd",
    }
    assert out_a["arm_goal_q"].shape == (n, 6)
    assert out_a["ee_push_force_n"].shape == (n, 3)
    assert out_a["base_vel_cmd"].shape == (n, 3)
    non_carry = out_a["mode"] != "carry"
    np.testing.assert_array_equal(out_a["base_vel_cmd"][non_carry], 0.0)


def test_reset_subset_does_not_change_other_envs():
    s = _sampler(_cfg({"ik_goals": 1.0, "demo_replay": 0.0, "joint_target_jumps": 0.0, "ee_pushes": 0.0, "carry": 0.0}), num_envs=3)
    first = s.reset(now_s=0.0)
    s.step(0.02)
    only = s.reset([1], now_s=0.04)
    assert only["arm_goal_q"].shape == (1, 6)
    after = s.step(0.04)
    assert after["mode"][0] == first["mode"][0]
    assert after["mode"][2] == first["mode"][2]
    with pytest.raises(ValueError, match="out of range"):
        s.step(0.06, env_ids=[3])


def test_ik_mode_uses_pose_set_and_resamples_in_3_to_6_seconds():
    cfg = _cfg({"ik_goals": 1.0, "demo_replay": 0.0, "joint_target_jumps": 0.0, "ee_pushes": 0.0, "carry": 0.0})
    poses = _poses(6)
    s = _sampler(cfg, poses=poses)
    out = s.reset(now_s=0.0)
    assert out["mode"][0] == "ik_goals"
    assert any(np.allclose(out["arm_goal_q"][0], p) for p in poses)
    t = 0.0
    prev = out["arm_goal_q"][0].copy()
    change_t = None
    for _ in range(400):  # up to 8 s at 50 Hz
        t = round(t + 0.02, 10)
        cur = s.step(t)["arm_goal_q"][0]
        if not np.allclose(cur, prev):
            change_t = t
            break
    assert change_t is not None and 3.0 <= change_t <= 6.0 + 0.02
    assert any(np.allclose(cur, p) for p in poses)


def test_demo_replay_holds_20hz_trajectory_and_rate_limits_by_default():
    cfg = _cfg({"ik_goals": 0.0, "demo_replay": 1.0, "joint_target_jumps": 0.0, "ee_pushes": 0.0, "carry": 0.0})
    demo = _demos()[0]
    # Un-rate-limited replay: 50 Hz samples hold the 20 Hz demo frame (hold at 0.05 s steps).
    cfg_raw = copy.deepcopy(cfg)
    cfg_raw["demo_replay"]["rate_limited"] = False
    s_raw = _sampler(cfg_raw, demos=[demo])
    out = s_raw.reset(now_s=0.0)
    start_idx = int(s_raw._states[0].demo_start_idx)
    np.testing.assert_allclose(out["arm_goal_q"][0], demo[start_idx], atol=1e-12)
    t = 0.0
    for k in range(20):
        t = round(t + 0.02, 10)
        q = s_raw.step(t)["arm_goal_q"][0]
        idx = start_idx + int(np.floor(t / 0.05 + 1e-9))
        if idx >= len(demo):
            break
        np.testing.assert_allclose(q, demo[idx], atol=1e-12)

    # Default rate-limited replay: a synthetic large jump between frames stays within step limits.
    jumpy = demo.copy()
    jumpy[1:, 0] += 2.0
    spec_low, spec_high = ws.spec_limits_rad()
    jumpy = np.clip(jumpy, spec_low[None, :], spec_high[None, :])
    s = _sampler(cfg, demos=[jumpy])
    out = s.reset(now_s=0.0)
    prev = out["arm_goal_q"][0].copy()
    assert np.all(np.abs(prev - np.array(cfg["sampler"]["initial_joint_pos_rad"])) <= LIMITS + 1e-9)
    t = 0.0
    max_step = np.zeros(6)
    for _ in range(100):
        t = round(t + 0.02, 10)
        q = s.step(t)["arm_goal_q"][0]
        delta = np.abs(q - prev)
        assert np.all(delta <= LIMITS + 1e-9)
        max_step = np.maximum(max_step, delta)
        prev = q
    assert max_step.max() > 0.0
    # At t >= 0.05 the target is frame 1 (jumpy), approached monotonically enough to move.
    out_t = s.step(0.22)["arm_goal_q"][0]
    assert np.all(np.isfinite(out_t))


def test_joint_target_jumps_within_ranges_and_rate_limited():
    cfg = _cfg({"ik_goals": 0.0, "demo_replay": 0.0, "joint_target_jumps": 1.0, "ee_pushes": 0.0, "carry": 0.0})
    s = _sampler(cfg)
    out = s.reset(now_s=0.0)
    assert out["mode"][0] == "joint_target_jumps"
    st = s._states[0]
    lo, hi = s._jump_low, s._jump_high
    assert np.all(st.jump_target >= lo - 1e-12) and np.all(st.jump_target <= hi + 1e-12)
    gap = st.next_jump_s - 0.0
    assert 0.5 <= gap <= 2.0
    t = 0.0
    prev = out["arm_goal_q"][0].copy()
    seen_targets = {tuple(np.round(st.jump_target, 12))}
    for _ in range(1000):  # 20 s
        t = round(t + 0.02, 10)
        q = s.step(t)["arm_goal_q"][0]
        assert np.all(np.abs(q - prev) <= LIMITS + 1e-9), "rate limiter step exceeded"
        st = s._states[0]
        seen_targets.add(tuple(np.round(st.jump_target, 12)))
        assert np.all(st.jump_target >= lo - 1e-12) and np.all(st.jump_target <= hi + 1e-12)
        spec_lo, spec_hi = ws.spec_limits_rad()
        assert np.all(q >= spec_lo - 1e-9) and np.all(q <= spec_hi + 1e-9)
        prev = q
    assert len(seen_targets) > 5  # jumps resampled every 0.5-2 s


def test_ee_push_mode_schedule_force_bounds_and_duration():
    cfg = _cfg({"ik_goals": 0.0, "demo_replay": 0.0, "joint_target_jumps": 0.0, "ee_pushes": 1.0, "carry": 0.0})
    s = _sampler(cfg)
    s.reset(now_s=0.0)
    st = s._states[0]
    assert 2.0 <= st.next_push_s <= 4.0
    t = 0.0
    active_ticks = 0
    events = []
    in_event = False
    prev_active = False
    max_mag = 0.0
    min_nz_mag = 1e9
    for _ in range(3000):  # 60 s at 50 Hz
        t = round(t + 0.02, 10)
        out = s.step(t)
        active = bool(out["ee_push_active"][0])
        force = out["ee_push_force_n"][0]
        mode = out["mode"][0]
        assert mode == "ee_pushes"
        if active:
            active_ticks += 1
            mag = float(np.linalg.norm(force))
            assert 0.0 <= mag <= 20.0 + 1e-9
            max_mag = max(max_mag, mag)
            if mag > 1e-9:
                min_nz_mag = min(min_nz_mag, mag)
            if not in_event:
                events.append(t)
                in_event = True
        else:
            np.testing.assert_array_equal(force, np.zeros(3))
            if in_event:
                in_event = False
        prev_active = active
    assert not prev_active or in_event
    assert len(events) >= 12
    gaps = np.diff(events)
    assert np.all((gaps >= 2.0 - 0.021) & (gaps <= 4.0 + 0.021)), gaps
    assert active_ticks == len(events) * 5  # 0.10 s held at 50 Hz = 5 ticks
    assert max_mag <= 20.0 and max_mag > 10.0
    assert min_nz_mag >= 0.0


def test_invalid_reset_and_step_inputs():
    s = _sampler()
    with pytest.raises(ValueError, match="out of range"):
        s.reset([99])
    with pytest.raises(ValueError, match="finite"):
        s.reset(now_s=float("nan"))
    with pytest.raises(RuntimeError, match="reset"):
        s.step(0.02)
    s.reset()
    with pytest.raises(ValueError, match="finite"):
        s.step(float("inf"))
    with pytest.raises(ValueError, match="initial_q shape"):
        s.reset(initial_q=np.zeros((2, 3)))
    s2 = _sampler(poses=_poses(4), demos=[])
    with pytest.raises(ValueError):
        # force demo mode with no demos
        cfg = _cfg({"ik_goals": 0.0, "demo_replay": 1.0, "joint_target_jumps": 0.0, "ee_pushes": 0.0, "carry": 0.0})
        ws.WidenedArmSampler(cfg, num_envs=1, poses=_poses(), seed=1, demos=[]).reset()


def test_manifest_reports_sources_limits_and_no_sim_claim():
    s = _sampler(num_envs=4, demos={"pick_place_scripted": _demos(), "drawer_demos": _demos()})
    m = s.manifest()
    assert m["schema"] == "cerberus.arm_aware_v2_1.widened_sampler/1"
    assert m["status"] == "CPU_PREP_NOT_RUN"
    assert "UNTESTED IN SIMULATOR" in m["note"]
    assert m["num_envs"] == 4 and m["demo_trajectories"] == 4
    assert m["step_limits_rad"] == [0.1921, 0.1692, 0.2928, 0.2248, 0.1824, 0.2073]
    assert m["warm_start"]["iteration"] == 18965
    assert set(m["joint_ranges_rad"]) == {"joint1", "joint2", "joint3", "joint4", "joint5", "joint6"}
    assert {d["name"] for d in m["demo_sources"]} == {"pick_place_scripted", "drawer_demos"}


def test_carry_speeds_match_capability_and_carry_pose_in_narrowed_ranges():
    speeds = ws.capability_carry_speeds(CONFIG["carry"]["capability_config"])
    assert speeds == pytest.approx({"min": 0.5, "midpoint": 0.75, "max": 1.0})
    pose = np.asarray(CONFIG["carry"]["arm_joint_pos_rad"], dtype=float)
    low, high = ws.spec_limits_rad()
    assert pose.shape == (6,) and np.all(pose >= low) and np.all(pose <= high)
    s = _sampler()
    lo, hi = s._jump_low, s._jump_high
    assert np.all(pose >= lo - 1e-12) and np.all(pose <= hi + 1e-12)


def test_carry_mode_folds_arm_rate_limited_holds_pose_and_commands_speeds():
    cfg = _cfg({"ik_goals": 0.0, "demo_replay": 0.0, "joint_target_jumps": 0.0, "ee_pushes": 0.0, "carry": 1.0})
    s = _sampler(cfg, num_envs=64, seed=5)
    out = s.reset(now_s=0.0)
    assert set(out["mode"]) == {"carry"}
    carry_pose = np.asarray(cfg["carry"]["arm_joint_pos_rad"], dtype=float)
    speeds = ws.capability_carry_speeds(cfg["carry"]["capability_config"])
    allowed = {round(speeds[k], 12) for k in ws.CARRY_SPEED_NAMES}
    seen_speeds = {round(float(v), 12) for v in out["base_vel_cmd"][:, 0]}
    assert seen_speeds <= allowed and len(seen_speeds) >= 2
    np.testing.assert_array_equal(out["base_vel_cmd"][:, 1:], 0.0)
    prev = out["arm_goal_q"].copy()
    assert np.all(np.abs(prev - np.asarray(cfg["sampler"]["initial_joint_pos_rad"])) <= LIMITS + 1e-9)
    t = 0.0
    for _ in range(400):  # 8 s at 50 Hz
        t = round(t + 0.02, 10)
        cur = s.step(t)
        q = cur["arm_goal_q"]
        assert np.all(np.abs(q - prev) <= LIMITS + 1e-9), "carry target step exceeded limiter"
        np.testing.assert_array_equal(cur["base_vel_cmd"][:, 0], out["base_vel_cmd"][:, 0])
        prev = q
    np.testing.assert_allclose(prev, np.tile(carry_pose, (64, 1)), atol=1e-12)
    # Reset re-samples the episode speed per env.
    again = s.reset([0, 1], now_s=9.0)
    assert set(again["mode"]) == {"carry"}


def test_manifest_reports_carry_configuration():
    s = _sampler(num_envs=2)
    carry = s.manifest()["carry"]
    assert carry["object_held"] is True
    assert carry["arm_joint_pos_rad"] == [0.0, 1.94, 1.3, -0.95, 0.0, 0.28]
    assert carry["speeds_mps"] == {"min": 0.5, "midpoint": 0.75, "max": 1.0}
    assert carry["capability_config"] == "configs/capabilities/jeplo_adapted.yaml"
