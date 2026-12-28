"""CPU tests for the batched command guard (single reach table, speed/turn limits, reset, seeding)."""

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


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


guard_mod = _load("_command_guard_under_test", _REPO / "policy/interfaces/command_guard.py")
_BUILDER_PATH = _REPO / "policy/locomotion/bodies/build_command_guard.py"


@pytest.fixture(scope="module")
def builder():
    return _load("_guard_builder_for_tests", _BUILDER_PATH)


@pytest.fixture(scope="module")
def guard_cfg():
    return guard_mod.load_config()


def _identity(n: int, flip: bool = False) -> np.ndarray:
    q = np.zeros((n, 4))
    q[:, 3] = 1.0 if not flip else -1.0
    return q


def _synthetic_config() -> guard_mod.CommandGuardConfig:
    z = np.array([-0.4, 0.2, 0.8])
    psi = np.array([-90.0, 0.0, 90.0])
    return guard_mod.CommandGuardConfig(
        z_grid=z,
        psi_grid=psi,
        psi_min_deg=np.full(3, -90.0),
        psi_max_deg=np.full(3, 90.0),
        r_min=np.full((3, 3), 0.3),
        r_max=np.full((3, 3), 0.7),
        max_hand_speed_mps=0.8,
        max_turn_rate_rad_s=2.0,
    )


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> list[float]:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def _shifts(points: np.ndarray, cfg: guard_mod.CommandGuardConfig) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    return np.linalg.norm(guard_mod._pull_reachable(pts, cfg) - pts, axis=1)


def test_real_config_loads_validates_and_is_small():
    assert _BUILDER_PATH.is_file()
    raw = guard_mod.CONFIG_PATH.read_text(encoding="utf-8")
    assert guard_mod.CONFIG_PATH.stat().st_size < 30_000
    assert "scratch" not in raw.lower()
    cfg = guard_mod.load_config()
    assert cfg.r_min.shape == cfg.r_max.shape == (cfg.z_grid.size, cfg.psi_grid.size)
    assert cfg.psi_min_deg.shape == cfg.psi_max_deg.shape == (cfg.z_grid.size,)
    assert cfg.r_min.shape[0] >= 15 and cfg.r_min.shape[1] >= 15
    assert np.all(np.isfinite(cfg.r_min)) and np.all(np.isfinite(cfg.r_max))
    assert np.all(np.isfinite(cfg.psi_min_deg)) and np.all(np.isfinite(cfg.psi_max_deg))
    assert np.all(cfg.r_min >= 0.10 - 1e-9) and np.all(cfg.r_min <= cfg.r_max)
    assert np.all(cfg.psi_min_deg <= cfg.psi_max_deg)
    assert cfg.max_hand_speed_mps > 0.0 and cfg.max_turn_rate_rad_s > 0.0
    # Inside training-derived targets stay put; far targets are clamped into the map.
    inside = np.array([[0.319, -0.0005, 0.415], [0.248, -0.0005, 0.226]])
    assert np.max(np.abs(guard_mod._pull_reachable(inside, cfg) - inside)) < 1e-3
    far = np.array([[5.0, 0.0, 0.2], [-0.4, 0.0, 0.1], [0.0, 0.0, 0.0]])
    out = guard_mod._pull_reachable(far, cfg)
    assert np.linalg.norm(out[0] - far[0]) > 1.0
    assert np.hypot(out[2, 0], out[2, 1]) >= 0.10 - 1e-9
    assert abs(out[1, 0]) < 0.55  # behind training directions (not left at -0.4 x)


def test_config_is_built_from_training_targets_only():
    raw = guard_mod.CONFIG_PATH.read_text(encoding="utf-8")
    assert "training targets only" in raw
    assert "pts outside" not in raw
    assert "_extend_for_skills" not in _BUILDER_PATH.read_text(encoding="utf-8")


def test_config_validation_rejects_bad_tables(tmp_path):
    good = (
        "schema: 2\n"
        "reachable:\n"
        "  z_grid_m: [-0.4, 0.0, 0.4]\n"
        "  psi_grid_deg: [-90, 0, 90]\n"
        "  psi_min_deg: [-90, -90, -90]\n"
        "  psi_max_deg: [90, 90, 90]\n"
        "  r_min_m: [[0.3, 0.3, 0.3], [0.3, 0.3, 0.3], [0.3, 0.3, 0.3]]\n"
        "  r_max_m: [[0.7, 0.7, 0.7], [0.7, 0.7, 0.7], [0.7, 0.7, 0.7]]\n"
        "limits: {max_hand_speed_mps: 0.8, max_turn_rate_rad_s: 2.0}\n"
    )
    path = tmp_path / "good.yaml"
    path.write_text(good, encoding="utf-8")
    assert guard_mod.load_config(path).r_max.shape == (3, 3)
    cases = [
        ("z_grid_m", good.replace("z_grid_m: [-0.4, 0.0, 0.4]", "z_grid_m: [0.0, 0.0, -0.4]")),
        ("straddle", good.replace("psi_grid_deg: [-90, 0, 90]", "psi_grid_deg: [10, 20, 90]")),
        ("r_min_m/r_max_m", good.replace(
            "r_min_m: [[0.3, 0.3, 0.3], [0.3, 0.3, 0.3], [0.3, 0.3, 0.3]]",
            "r_min_m: [[0.3, 0.3], [0.3, 0.3], [0.3, 0.3]]",
        )),
        ("radial bounds", good.replace("r_min_m: [[0.3, 0.3, 0.3]", "r_min_m: [[0.8, 0.3, 0.3]")),
        ("limits", good.replace("max_hand_speed_mps: 0.8", "max_hand_speed_mps: 0.0")),
        ("direction limits", good.replace("psi_min_deg: [-90, -90, -90]", "psi_min_deg: [-90, 0, 0]").replace("psi_max_deg: [90, 90, 90]", "psi_max_deg: [90, -10, 90]")),
        ("direction limits", good.replace("psi_min_deg: [-90, -90, -90]", "psi_min_deg: [-120, -120, -120]").replace("psi_max_deg: [90, 90, 90]", "psi_max_deg: [120, 120, 120]")),
        ("reachable section", "limits: {max_hand_speed_mps: 1, max_turn_rate_rad_s: 1}\n"),
    ]
    for i, (match, text) in enumerate(cases):
        bad = tmp_path / f"bad_{i}.yaml"
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            guard_mod.load_config(bad)


def test_synthetic_table_clamps_and_leaves_inside_untouched():
    cfg = _synthetic_config()
    inside = np.array(
        [[0.5, 0.0, 0.0], [0.4, 0.2, 0.2], [0.6, -0.2, -0.3], [0.0, 0.5, 0.1]]
    )
    assert np.max(np.abs(guard_mod._pull_reachable(inside, cfg) - inside)) < 1e-12
    out = guard_mod._pull_reachable(np.array([[0.5, 0.0, 1.2], [1.2, 0.0, 0.2], [0.1, 0.0, 0.0], [-0.5, 0.0, 0.0]]), cfg)
    assert np.allclose(out[0], [0.5, 0.0, 0.8])
    assert np.allclose(out[1], [0.7, 0.0, 0.2])
    assert np.allclose(out[2], [0.3, 0.0, 0.0])
    assert np.allclose(out[3], [0.0, 0.5, 0.0])
    assert np.max(np.abs(guard_mod._pull_reachable(out, cfg) - out)) < 1e-12
    rng = np.random.default_rng(0)
    T = np.c_[rng.uniform(-1.0, 1.5, 500), rng.uniform(-1.0, 1.0, 500), rng.uniform(-0.8, 1.2, 500)]
    O = guard_mod._pull_reachable(T, cfg)
    assert np.all(np.isfinite(O)) and np.max(np.abs(guard_mod._pull_reachable(O, cfg) - O)) < 1e-12
    assert np.all((O[:, 2] >= -0.4 - 1e-12) & (O[:, 2] <= 0.8 + 1e-12))
    r = np.hypot(O[:, 0], O[:, 1])
    assert np.all((r >= 0.3 - 1e-9) & (r <= 0.7 + 1e-9))


def test_guard_is_smooth_on_slow_paths_along_edges(guard_cfg):
    cfg = guard_cfg

    def max_step(points: np.ndarray) -> float:
        out = guard_mod._pull_reachable(points, cfg)
        return float(np.max(np.linalg.norm(np.diff(out, axis=0), axis=1)))

    def bound(mat, z: float, psi: float) -> float:
        return float(guard_mod._bilinear(mat, cfg.z_grid, cfg.psi_grid, np.array([z]), np.array([psi]))[0])

    worst = 0.0
    # Radial sweeps across the least/greatest radius edges (0.5 mm steps).
    for z in cfg.z_grid[::3]:
        for psi in cfg.psi_grid[::3]:
            for mat in (cfg.r_min, cfg.r_max):
                r0 = bound(mat, z, psi)
                if r0 < 0.04:
                    continue
                rr = np.linspace(r0 - 0.02, r0 + 0.02, 81)
                pts = np.stack([rr * math.cos(math.radians(psi)), rr * math.sin(math.radians(psi)), np.full_like(rr, z)], 1)
                worst = max(worst, max_step(pts))
    # Tangential sweeps at every height (0.5 mm steps), including near direction limits.
    for z in cfg.z_grid:
        for r in (0.2, 0.35, 0.55, 0.75):
            dp = math.degrees(0.0005 / r)
            pp = np.arange(-95.0, 95.0, dp)
            pts = np.stack([r * np.cos(np.radians(pp)), r * np.sin(np.radians(pp)), np.full_like(pp, z)], 1)
            worst = max(worst, max_step(pts))
    # Height sweeps through the height grid ends and gap (0.5 mm steps).
    for psi in (-75.0, -45.0, -15.0, 15.0, 45.0, 75.0):
        for r in (0.25, 0.45, 0.7):
            zz = np.linspace(-0.4, 0.68, 2161)
            pts = np.stack([r * math.cos(math.radians(psi)) * np.ones_like(zz),
                            r * math.sin(math.radians(psi)) * np.ones_like(zz), zz], 1)
            worst = max(worst, max_step(pts))
    # Small circles straddling both radial edges at random front points.
    rng = np.random.default_rng(2)
    for _ in range(30):
        z = rng.uniform(-0.34, 0.62)
        psi = rng.uniform(-80.0, 80.0)
        r = bound(cfg.r_max if rng.random() < 0.8 else cfg.r_min, z, psi)
        if r < 0.08:
            continue
        c0 = np.array([r * math.cos(math.radians(psi)), r * math.sin(math.radians(psi)), z])
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        ang = np.arange(-40, 40) * 0.0005 / max(r, 0.2)
        pts = c0 + (u * np.cos(ang)[:, None] + np.cross(ax, u) * np.sin(ang)[:, None]) * 0.05
        worst = max(worst, max_step(pts))
    assert worst < 0.002, f"largest output step on a 0.5 mm path: {worst:.4f} m"

def test_training_targets_every_family_look_stowed_zero_untouched(builder, guard_cfg):
    torch = pytest.importorskip("torch")
    pool_path = _REPO / "outputs/whole_body_v3/target_pool.npz"
    poses_path = _REPO / "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
    if not (pool_path.is_file() and poses_path.is_file()):
        pytest.skip("training target pool / reachable pose set are not in this checkout")
    cfg = guard_cfg
    for name, pts in builder.training_points().items():
        moved = _shifts(pts, cfg)
        assert float(moved.max()) <= 0.01, (name, float(moved.max()), int((moved > 0.01).sum()))
    bc = builder._load("_guard_body_common", "policy/locomotion/eval/body_common.py")
    ht = builder._load("_guard_hand_targets", "policy/locomotion/tasks/whole_body_v1/hand_targets.py")
    task_cfg = bc.task_config("joint_body_v4")
    poses = torch.tensor(np.load(poses_path)["poses"], dtype=torch.float32)
    kin = bc.arm_kinematics()

    def fk_fn(q):
        arr = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
        pos, rot = kin.forward_kinematics(np.asarray(arr, dtype=float))
        quat = np.asarray(bc.quat_xyzw_from_matrix(rot), dtype=np.float32)
        return torch.tensor(pos, dtype=torch.float32), torch.tensor(quat, dtype=torch.float32)

    sampler = ht.HandTargetSampler(
        task_cfg, poses, fk_fn, 8, "cpu", generator=torch.Generator().manual_seed(7),
        default_arm_q=torch.zeros(6),
    )
    for family in ("reachable", "low", "high", "floor", "look", "stowed"):
        pos, _ = sampler._draw_family(ht.FAMILIES.index(family), 3000)
        moved = _shifts(pos.numpy(), cfg)
        assert int((moved > 0.01).sum()) == 0, (family, float(moved.max()), int((moved > 0.01).sum()))
    zero = np.asarray(bc.stowed_hand_pose(np.zeros(6))[0], dtype=float).reshape(1, 3)
    assert float(_shifts(zero, cfg).max()) <= 0.01


def test_all_skills_all_variants_and_50_counted_seeds_within_5mm(builder, guard_cfg):
    from policy.manipulation.skills.articulated_open import drawer_demo
    from policy.manipulation.skills.object_lift import expert as lift_expert

    cfg = guard_cfg
    targets = builder.skill_targets()
    expected = {(skill, variant) for skill in ("floor_pick", "counter_pick", "pick_place")
                for variant in lift_expert.variant_names(skill)}
    expected |= {("drawer", variant) for variant in drawer_demo.variant_names()}
    assert set(targets) == expected
    worst = 0.0
    failures = []
    for key, groups in targets.items():
        for name, pts in groups.items():
            moved = _shifts(pts, cfg)
            m = float(moved.max())
            worst = max(worst, m)
            if int((moved > 0.005).sum()):
                failures.append((key, name, m, int((moved > 0.005).sum())))
    assert not failures, failures
    assert worst <= 0.005
    for name in ("pregrasp", "grasp", "pull"):
        assert name in targets[("drawer", "script")]


def test_random_outputs_safety_training_distance_and_live_ik(guard_cfg, builder):
    torch = pytest.importorskip("torch")
    from policy.ik.live_ik import LiveBodyIK

    pool_path = _REPO / "outputs/whole_body_v3/target_pool.npz"
    poses_path = _REPO / "outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
    if not (pool_path.is_file() and poses_path.is_file()):
        pytest.skip("training target pool / reachable pose set are not in this checkout")
    cfg = guard_cfg
    training = np.vstack(list(builder.training_points().values()))
    z_train = training[:, 2]
    r_train = np.hypot(training[:, 0], training[:, 1])
    psi_train = np.degrees(np.arctan2(training[:, 1], training[:, 0]))

    rng = np.random.default_rng(0)
    targets = np.c_[rng.uniform(-0.3, 1.3, 4000), rng.uniform(-1.0, 1.0, 4000), rng.uniform(-0.6, 0.8, 4000)]
    outputs = guard_mod._pull_reachable(targets, cfg)
    r_out = np.hypot(outputs[:, 0], outputs[:, 1])
    psi_out = np.degrees(np.arctan2(outputs[:, 1], outputs[:, 0]))
    # No output inside the body/minimum axis radius, behind training directions or beyond training height.
    assert float(r_out.min()) >= 0.10 - 1e-9
    assert float(r_out.min()) >= float(r_train.min()) - 1e-9
    assert np.all(outputs[:, 2] >= z_train.min() - 1e-6)
    assert np.all(outputs[:, 2] <= z_train.max() + 1e-6)
    assert np.all(psi_out >= psi_train.min() - 1e-3)
    assert np.all(psi_out <= psi_train.max() + 1e-3)
    # Random outputs stay near the known training targets (coordinator metric script).
    pool = np.concatenate([np.load(pool_path)[f"{f}_pos"] for f in ("low", "high", "floor")]).astype(float)
    poses = np.load(poses_path)["poses"]
    ops = builder._load(
        "_guard_torch_ops", "policy/locomotion/tasks/arm_aware_v2/torch_ops.py"
    )
    pose_pos = ops.forward_kinematics(torch.tensor(poses, dtype=torch.float32))[0].numpy().astype(float)
    q = torch.tensor(outputs, dtype=torch.float32)
    d_pool = torch.cdist(q, torch.tensor(pool, dtype=torch.float32)).min(1).values.numpy()
    d_pose = torch.cdist(q, torch.tensor(pose_pos, dtype=torch.float32)).min(1).values.numpy()
    dist = np.minimum(d_pool, d_pose)
    far_share = float((dist > 0.10).mean())
    assert far_share <= 0.10, f"{far_share:.3f} of random outputs are >10 cm from a training target"

    # At least 95% of guarded random outputs are solved by live IK within 5 cm for some hand angle.
    subset = outputs[:120]
    quats = np.array([
        _quat_from_rpy(0.0, pitch, yaw)
        for yaw in np.deg2rad(np.arange(0.0, 360.0, 45.0))
        for pitch in np.deg2rad([-30.0, 0.0, 30.0, 60.0, 90.0])
    ])
    n, m = subset.shape[0], quats.shape[0]
    pos_t = torch.tensor(np.repeat(subset, m, axis=0), dtype=torch.float32)
    quat_t = torch.tensor(np.tile(quats, (n, 1)), dtype=torch.float32)
    ik = LiveBodyIK(task_config="joint_body_v4")
    count = pos_t.shape[0]
    roll = torch.zeros(count)
    pitch = torch.zeros(count)
    height = torch.full((count,), ik.nominal_height)
    best = np.full(count, 9.0)
    with torch.no_grad():
        for _ in range(80):
            res = ik.solve(pos_t, quat_t, roll, pitch, height)
            roll, pitch, height = res["body_roll"], res["body_pitch"], res["body_height"]
            best = np.minimum(best, res["ik_pos_error"].numpy())
    best = best.reshape(n, m)
    reachable = (best <= 0.05).any(axis=1)
    share = float(reachable.mean())
    assert share >= 0.95, f"only {reachable.sum()}/{n} guarded random targets solved within 5 cm"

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
    first, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    assert np.allclose(first[:, 2], 0.8, atol=1e-9)
    # Empty id list clears none: state stays seeded and rate-limited.
    guard.reset(hand_pos=np.array([[0.5, 0.0, 0.95], [0.5, 0.0, 0.95]]), hand_quat=_identity(2))
    guard.reset([])
    after, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    assert after[0, 2] == pytest.approx(0.95 - 0.8 * 0.02, abs=1e-9)
    assert after[1, 2] == pytest.approx(0.95 - 0.8 * 0.02, abs=1e-9)
    # Clearing one row re-seeds it with its measured pose; other rows keep their state.
    guard.reset([1], hand_pos=np.array([[0.5, 0.0, 0.2]]), hand_quat=_identity(1))
    row1, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    assert row1[1, 2] == pytest.approx(0.2 + 0.8 * 0.02, abs=1e-9)
    assert row1[0, 2] == pytest.approx(after[0, 2] - 0.8 * 0.02, abs=1e-9)
    # Clearing a row with no seed accepts its next target without a speed limit.
    guard.reset([1])
    cleared, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    assert cleared[1, 2] == pytest.approx(0.8, abs=1e-9)
    guard.reset()
    cleared_all, _ = guard.apply(np.array([[0.5, 0.0, 0.9], [0.5, 0.0, 0.9]]), _identity(2), dt=0.02)
    assert np.allclose(cleared_all[:, 2], 0.8, atol=1e-9)


def test_torch_and_single_row_shapes():
    torch = pytest.importorskip("torch")
    cfg = _synthetic_config()
    guard = guard_mod.CommandGuard(cfg)
    pos = torch.tensor([[0.5, 0.0, 0.9]], dtype=torch.float32)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    out_pos, out_quat = guard.apply(pos, quat, dt=0.02)
    assert isinstance(out_pos, torch.Tensor) and out_pos.dtype == torch.float32
    assert out_pos.shape == (1, 3) and out_quat.shape == (1, 4)
    one_pos, one_quat = guard_mod.CommandGuard(cfg).apply(
        torch.tensor([0.5, 0.0, 0.9], dtype=torch.float64),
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
