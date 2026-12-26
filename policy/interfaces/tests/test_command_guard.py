"""CPU tests for the batched command guard (S24 reach map, speed/turn limits, reset, seeding)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_SPEC = importlib.util.spec_from_file_location(
    "_command_guard_under_test", _REPO / "policy/interfaces/command_guard.py"
)
guard_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = guard_mod
_SPEC.loader.exec_module(guard_mod)


def _identity(n: int, flip: bool = False) -> np.ndarray:
    q = np.zeros((n, 4))
    q[:, 3] = 1.0 if not flip else -1.0
    return q


def _synthetic_config() -> guard_mod.CommandGuardConfig:
    band = guard_mod.PoolBand(
        z_grid=np.array([-0.4, 0.0]),
        psi_grid=np.array([-90.0, 0.0, 90.0]),
        psi_limit_deg=np.array([60.0, 60.0]),
        r_min=np.full((2, 3), 0.3),
        r_max=np.full((2, 3), 0.7),
    )
    return guard_mod.CommandGuardConfig(
        normal_centers=np.array([[0.5, 0.0, 0.2], [0.6, 0.1, 0.2]], dtype=np.float64),
        normal_radius_m=0.05,
        normal_softmin_m=0.005,
        pool_bands=(band,),
        skill_boxes=(("pick", np.array([[0.3, -0.1, -0.05], [0.5, 0.1, 0.05]])),),
        component_softmin_m=0.002,
        max_hand_speed_mps=0.8,
        max_turn_rate_rad_s=2.0,
    )


def _distance_to_union(pts: np.ndarray, cfg: guard_mod.CommandGuardConfig) -> np.ndarray:
    cands = [guard_mod._normal_candidate(pts, cfg.normal_centers, cfg.normal_radius_m, cfg.normal_softmin_m)]
    cands += [guard_mod._pool_candidate(pts, band) for band in cfg.pool_bands]
    cands += [guard_mod._box_candidate(pts, box) for _, box in cfg.skill_boxes]
    return np.min(np.stack([np.linalg.norm(pts - c, axis=1) for c in cands], axis=1), axis=1)


def test_real_config_loads_and_validates(tmp_path):
    cfg = guard_mod.load_config()
    assert cfg.normal_centers.ndim == 2 and cfg.normal_centers.shape[1] == 3
    assert cfg.normal_centers.shape[0] > 100 and cfg.pool_bands and cfg.skill_boxes
    assert cfg.normal_radius_m > 0 and cfg.component_softmin_m > 0
    # Every stored normal center is a fixed point of the map.
    out = guard_mod._pull_reachable(cfg.normal_centers, cfg)
    assert np.max(np.linalg.norm(out - cfg.normal_centers, axis=1)) < 1e-3
    # A pick_place table-height target is effectively untouched (blend moves it < 1 mm).
    pts = np.array([[0.36, -0.10, -0.045], [0.38, 0.08, -0.06], [0.32, 0.04, -0.064]])
    assert np.max(np.abs(guard_mod._pull_reachable(pts, cfg) - pts)) < 1e-3
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "reachable:\n"
        "  normal: {radius_m: 0.04, softmin_m: 0.001, centers_m: [[0.5, 0, 0.2]]}\n"
        "  pool_bands: []\n"
        "  component_softmin_m: 0.002\n"
        "  skill_boxes: []\n"
        "limits: {max_hand_speed_mps: 1, max_turn_rate_rad_s: 1}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pool_bands"):
        guard_mod.load_config(bad)
    bad_box = tmp_path / "bad_box.yaml"
    bad_box.write_text(
        "reachable:\n"
        "  normal: {radius_m: 0.04, softmin_m: 0.001, centers_m: [[0.5, 0, 0.2]]}\n"
        "  pool_bands:\n"
        "  - {name: b, z_grid_m: [-1, 0], psi_grid_deg: [-9, 9], psi_limit_deg: [8, 8],"
        "     r_min_m: [[0.1, 0.1], [0.1, 0.1]], r_max_m: [[0.2, 0.2], [0.2, 0.2]]}\n"
        "  component_softmin_m: 0.002\n"
        "  skill_boxes:\n"
        "  - {name: box, x_min_m: 1, x_max_m: 0, y_min_m: 0, y_max_m: 1, z_min_m: 0, z_max_m: 1}\n"
        "limits: {max_hand_speed_mps: 1, max_turn_rate_rad_s: 1}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="skill box"):
        guard_mod.load_config(bad_box)


def test_synthetic_map_leaves_inside_points_untouched_and_pulls_outside():
    cfg = _synthetic_config()
    inside = np.array(
        [
            [0.5, 0.0, 0.2],    # normal center
            [0.52, 0.01, 0.2],  # inside normal ball
            [0.4, 0.1, -0.2],   # inside pool band (r~0.41, psi~14 deg)
            [0.4, 0.0, 0.0],    # inside skill box
        ]
    )
    out = guard_mod._pull_reachable(inside, cfg)
    assert np.max(np.abs(out - inside)) < 1e-9
    # Outside the normal ball above its center: pulled onto the ball surface.
    above = np.array([[0.5, 0.0, 0.8]])
    pulled = guard_mod._pull_reachable(above, cfg)[0]
    assert np.linalg.norm(pulled - np.array([0.5, 0.0, 0.25])) < 0.005
    # Behind and far outside: pulled close to the union of components.
    T = np.array([[-1.0, 0.0, -0.2], [5.0, 5.0, 2.0], [0.5, 0.0, 0.8]])
    O = guard_mod._pull_reachable(T, cfg)
    assert np.all(_distance_to_union(O, cfg) < 0.01)

    # Random targets never get farther from the union than they started.
    rng = np.random.default_rng(0)
    T = rng.uniform([-0.5, -0.5, -0.5], [1.0, 0.5, 0.6], size=(400, 3))
    O = guard_mod._pull_reachable(T, cfg)
    assert np.all(np.isfinite(O))
    assert np.all(_distance_to_union(O, cfg) <= _distance_to_union(T, cfg) + 1e-6)


def test_guard_is_smooth_on_slow_paths_along_edges():
    cfg = guard_mod.load_config()
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(25):
        c0 = cfg.normal_centers[rng.integers(cfg.normal_centers.shape[0])]
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        step = 0.0005
        pts = np.empty((80, 3))
        radius = cfg.normal_radius_m + 0.005
        for k in range(80):
            ang = (k - 40) * (step / radius)
            v = u * math.cos(ang) + np.cross(ax, u) * math.sin(ang) + ax * np.dot(ax, u) * (1.0 - math.cos(ang))
            pts[k] = c0 + radius * v
        out = guard_mod._pull_reachable(pts, cfg)
        worst = max(worst, float(np.max(np.linalg.norm(np.diff(out, axis=0), axis=1))))
    assert worst < 0.002
    # A slow radial path across the pool edge (0.5 mm steps) has no jump either.
    pts = np.stack(
        [np.linspace(0.6, 0.8, 401), np.zeros(401), np.full(401, -0.2)], axis=1
    )
    out = guard_mod._pull_reachable(pts, cfg)
    assert float(np.max(np.linalg.norm(np.diff(out, axis=0), axis=1))) < 0.002


def test_speed_limit_batch_and_independent_rows():
    cfg = _synthetic_config()
    guard = guard_mod.CommandGuard(cfg)
    dt = 0.02
    start = np.array([[0.5, 0.0, 0.85], [0.5, 0.0, 0.85]])
    guard.reset(hand_pos=start, hand_quat=_identity(2))
    target = np.array([[0.5, 0.0, 0.85], [0.5, 0.0, 0.82]])  # both outside; row 0 farther
    out, _ = guard.apply(target, _identity(2), dt=dt)
    limit = cfg.max_hand_speed_mps * dt
    assert np.linalg.norm(out[0] - start[0]) <= limit + 1e-9
    assert np.linalg.norm(out[1] - start[1]) <= limit + 1e-9
    prev = out.copy()
    for _ in range(5):
        nxt, _ = guard.apply(target, _identity(2), dt=dt)
        step = np.linalg.norm(nxt - prev, axis=1)
        assert np.all(step <= limit + 1e-9)
        prev = nxt
    want = guard_mod._pull_reachable(target, cfg)
    for _ in range(300):
        final, _ = guard.apply(target, _identity(2), dt=dt)
        if np.max(np.linalg.norm(final - want, axis=1)) < 1e-9:
            break
    assert np.max(np.linalg.norm(final - want, axis=1)) < 1e-9
    # Identical raw input reuses the cached region target without moving once reached.
    again, _ = guard.apply(target, _identity(2), dt=dt)
    assert np.allclose(again, want)


def test_turn_rate_limit_and_quat_sign():
    cfg = _synthetic_config()
    guard = guard_mod.CommandGuard(cfg)
    dt = 0.02
    q0 = _identity(1)
    target = np.array([[0.0, 0.0, math.sin(math.pi / 2.0), math.cos(math.pi / 2.0)]])
    guard.reset(hand_pos=np.array([[0.5, 0.0, 0.2]]), hand_quat=q0)
    _, out_q = guard.apply(np.array([[0.5, 0.0, 0.2]]), target, dt=dt)
    moved = 2.0 * math.acos(min(1.0, abs(float(np.dot(out_q[0], q0[0])))))
    assert moved <= cfg.max_turn_rate_rad_s * dt + 1e-6
    assert np.linalg.norm(out_q[0]) == pytest.approx(1.0)
    guard.reset(hand_pos=np.array([[0.5, 0.0, 0.2]]), hand_quat=q0)
    _, same = guard.apply(np.array([[0.5, 0.0, 0.2]]), -q0, dt=dt)
    assert np.allclose(np.abs(np.sum(same * q0, axis=-1)), 1.0, atol=1e-6)


def test_reset_before_first_batch_empty_ids_and_seeding():
    cfg = _synthetic_config()
    guard = guard_mod.CommandGuard(cfg)
    # Reset before any batch seen must not raise, and the first command is unseeded (no speed limit).
    guard.reset([0, 1])
    first, _ = guard.apply(np.array([[0.5, 0.0, 0.8], [0.5, 0.0, 0.8]]), _identity(2), dt=0.02)
    assert np.allclose(first[:, 2], 0.25, atol=0.01)
    # Empty id list clears none: state stays seeded and rate-limited.
    guard.reset(hand_pos=np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), hand_quat=_identity(2))
    guard.reset([])
    after, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    # Still rate-limited from the 0.9 seed toward the ball top at 0.25.
    assert after[0, 2] == pytest.approx(0.9 - 0.8 * 0.02, abs=1e-3)
    assert after[1, 2] == pytest.approx(0.9 - 0.8 * 0.02, abs=1e-3)
    # Clearing one row re-seeds it with its measured pose; other rows keep their state.
    guard.reset([1], hand_pos=np.array([[0.5, 0.0, 0.2]]), hand_quat=_identity(1))
    row1, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    assert row1[1, 2] == pytest.approx(0.2 + 0.8 * 0.02, abs=1e-3)
    assert row1[0, 2] == pytest.approx(after[0, 2] - 0.8 * 0.02, abs=1e-3)
    # Clearing a row with no seed accepts its next target without a speed limit.
    guard.reset([1])
    cleared, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    assert cleared[1, 2] == pytest.approx(0.25, abs=0.01)
    guard.reset()
    cleared_all, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    assert np.allclose(cleared_all[:, 2], 0.25, atol=0.01)


def test_torch_and_single_row_shapes():
    torch = pytest.importorskip("torch")
    cfg = _synthetic_config()
    guard = guard_mod.CommandGuard(cfg)
    pos = torch.tensor([[0.5, 0.0, 0.8]], dtype=torch.float32)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    out_pos, out_quat = guard.apply(pos, quat, dt=0.02)
    assert isinstance(out_pos, torch.Tensor) and out_pos.dtype == torch.float32
    assert out_pos.shape == (1, 3) and out_quat.shape == (1, 4)
    one_pos, one_quat = guard_mod.CommandGuard(cfg).apply(
        torch.tensor([0.5, 0.0, 0.8], dtype=torch.float64),
        torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64),
        dt=0.02,
    )
    assert one_pos.shape == (3,) and one_quat.shape == (4,)


def test_invalid_inputs_raise():
    guard = guard_mod.CommandGuard(_synthetic_config())
    with pytest.raises(ValueError, match="dt"):
        guard.apply(np.zeros((1, 3)), _identity(1), dt=0.0)
    with pytest.raises(ValueError, match="last dim"):
        guard.apply(np.zeros((2, 2)), _identity(2), dt=0.02)
    with pytest.raises(ValueError, match="batch"):
        guard.apply(np.zeros((2, 3)), _identity(3), dt=0.02)
    with pytest.raises(ValueError, match="non-finite"):
        guard.apply(np.array([[np.nan, 0.0, 0.0]]), _identity(1), dt=0.02)
    with pytest.raises(ValueError, match="zero length"):
        guard.apply(np.zeros((1, 3)), np.zeros((1, 4)), dt=0.02)
    with pytest.raises(ValueError, match="together"):
        guard.reset(hand_pos=np.zeros((1, 3)))


def test_s24_rates_when_pool_and_pose_set_are_present():
    pool_path = _REPO / "outputs/whole_body_v3/target_pool.npz"
    poses_path = _REPO / "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
    if not (pool_path.is_file() and poses_path.is_file()):
        pytest.skip("S24 target pool / reachable pose set are not in this checkout")
    torch = pytest.importorskip("torch")
    cfg = guard_mod.load_config()
    data = np.load(pool_path)
    pool = np.concatenate([data[f + "_pos"] for f in ("low", "high", "floor")]).astype(np.float64)
    assert int((np.linalg.norm(guard_mod._pull_reachable(pool, cfg) - pool, axis=1) > 1e-3).sum()) == 0
    spec = importlib.util.spec_from_file_location(
        "_guard_torch_ops", _REPO / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py"
    )
    ops = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ops
    spec.loader.exec_module(ops)
    poses = np.load(poses_path)["poses"]
    rp = ops.forward_kinematics(torch.tensor(poses, dtype=torch.float32))[0].numpy().astype(np.float64)
    assert float((np.linalg.norm(guard_mod._pull_reachable(rp, cfg) - rp, axis=1) > 1e-3).mean()) < 0.01
    rng = np.random.default_rng(0)
    T = np.c_[rng.uniform(-0.3, 1.3, 4000), rng.uniform(-1.0, 1.0, 4000), rng.uniform(-0.6, 0.8, 4000)]
    O = guard_mod._pull_reachable(T, cfg)
    pool_t = torch.tensor(pool, dtype=torch.float32)
    rp_t = torch.tensor(rp, dtype=torch.float32)
    D = []
    for chunk in np.array_split(O, 40):
        q = torch.tensor(chunk, dtype=torch.float32)
        d1 = torch.cdist(q, pool_t).min(1).values.numpy()
        d2 = torch.cdist(q, rp_t).min(1).values.numpy()
        D.append(np.minimum(d1, d2))
    D = np.concatenate(D)
    assert float((D > 0.05).mean()) <= 0.05
