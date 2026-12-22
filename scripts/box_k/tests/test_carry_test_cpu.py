"""CPU tests for the K1.5 carry_test batched leg policy, progress logging and smoke CLI."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_TESTS = Path(__file__).resolve().parent
_REPO = _TESTS.parents[2]
_CARRY = _REPO / "scripts" / "carry_test.py"


def _load_carry():
    spec = importlib.util.spec_from_file_location("_carry_test_cpu_mod", _CARRY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


carry = _load_carry()


def _fake_sessions():
    """Deterministic row-wise ONNX-like sessions for batched and single-row inference."""

    class _Encoder:
        def run(self, output_names, feeds):
            assert list(output_names) == ["feature", "hidden_out"]
            hist = np.asarray(feeds["prop_hist"], dtype=np.float32)
            hidden = np.asarray(feeds["hidden_in"], dtype=np.float32)
            depth = np.asarray(feeds["depth_stack"], dtype=np.float32)
            n = hist.shape[0]
            assert depth.shape == (n, 2, 25, 60)
            assert hidden.shape == (n, 512)
            base = hist[:, :1] * 0.01 + hist[:, -1:] * 0.02 + depth.reshape(n, -1)[:, :1].mean(axis=1, keepdims=True) * 0.03
            feature = np.tile(base, (1, 512)).astype(np.float32) + hidden * 0.1
            hidden_out = (hidden * 0.5 + base).astype(np.float32)
            return [feature, hidden_out]

    class _Actor:
        def run(self, output_names, feeds):
            assert list(output_names) == ["actions"]
            hist = np.asarray(feeds["proprio_hist"], dtype=np.float32)
            feat = np.asarray(feeds["high_feat"], dtype=np.float32)
            n = hist.shape[0]
            actions = np.empty((n, 12), dtype=np.float32)
            for j in range(12):
                actions[:, j] = np.tanh(hist[:, j] * 0.05 + hist[:, -12 + j] * 0.02 + feat[:, 0] * 0.03)
            return [actions]

    return _Encoder(), _Actor()


class _CountingActor:
    def __init__(self, inner):
        self.inner = inner
        self.batch_shapes = []

    def run(self, output_names, feeds):
        batch = np.asarray(feeds["proprio_hist"]).shape[0]
        self.batch_shapes.append(batch)
        return self.inner.run(output_names, feeds)


class _CountingEncoder:
    def __init__(self, inner):
        self.inner = inner
        self.batch_shapes = []

    def run(self, output_names, feeds):
        batch = np.asarray(feeds["prop_hist"]).shape[0]
        self.batch_shapes.append(batch)
        return self.inner.run(output_names, feeds)


def _legacy_runner(sessions, *, default_leg, default_arm):
    bridge = carry.core._leg_bridge()
    je, _ = bridge._import_deploy()
    enc, act = sessions
    # arm_occlusion=False is exactly the constant-no-hit-depth identity mask the carry env has.
    return je.LegPolicyRunner(
        enc,
        act,
        default_joint_pos={n: float(v) for n, v in zip(je.JOINT_ORDER, default_leg)},
        arm_default_joint_pos={n: float(v) for n, v in zip(je.ARM_JOINT_NAMES, default_arm)},
        arm_aware=True,
        arm_occlusion=False,
        depth_delay_frames=1,
    )


def test_batched_fk_jac_matches_arm_kinematics_batch():
    bridge = carry.core._leg_bridge()
    kin = bridge._arm_kinematics()
    chain = carry._build_arm_chain(kin)
    rng = np.random.default_rng(7)
    q = rng.uniform(-1.2, 1.2, size=(9, 6))
    pos, jac = carry._arm_fk_jac_batch(chain, q)
    assert pos.shape == (9, 3) and jac.shape == (9, 6, 6)
    for i in range(q.shape[0]):
        p_ref, _ = kin.forward_kinematics(q[i])
        j_ref = kin.geometric_jacobian(q[i])
        np.testing.assert_allclose(pos[i], p_ref, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(jac[i], j_ref, atol=1e-12, rtol=1e-12)
    # Batch FK/Jac is one vectorized call regardless of env count.
    assert carry._arm_fk_jac_batch(chain, q[:1])[0].shape == (1, 3)


def test_batched_policy_matches_legacy_runner_with_constant_no_hit_depth():
    bridge = carry.core._leg_bridge()
    je, _ = bridge._import_deploy()
    kin = bridge._arm_kinematics()
    n = 3
    leg_ids = list(range(12))
    arm_ids = list(range(12, 18))
    default_leg = np.linspace(0.1, 0.9, 12, dtype=np.float32)
    default_arm = np.zeros(6, dtype=np.float32)
    fake = _fake_sessions()
    legacy_enc = _CountingEncoder(fake[0])
    legacy_act = _CountingActor(fake[1])
    legacy = _legacy_runner((legacy_enc, legacy_act), default_leg=default_leg, default_arm=default_arm)
    # One stateful Legacy runner per env (FrozenLegBridge builds one runner per env).
    legacy_runners = [legacy] + [
        _legacy_runner(_fake_sessions(), default_leg=default_leg, default_arm=default_arm)
        for _ in range(n - 1)
    ]
    enc = _CountingEncoder(_fake_sessions()[0])
    act = _CountingActor(_fake_sessions()[1])
    policy = carry._BatchedLegPolicy(
        "/unused",
        n,
        leg_ids=leg_ids,
        arm_ids=arm_ids,
        default_leg=default_leg,
        default_arm=default_arm,
        sessions=(enc, act),
        num_workers=2,
    )
    rng = np.random.default_rng(11)
    q_all = rng.uniform(-0.5, 0.5, size=(n, 18))
    qd_all = rng.uniform(-0.3, 0.3, size=(n, 18))
    ang_vel = rng.uniform(-0.2, 0.2, size=(n, 3))
    pg = rng.uniform(-0.8, 0.8, size=(n, 3))
    cmd = rng.uniform(-0.5, 0.5, size=(n, 3))
    arm_goal = rng.uniform(-0.5, 0.5, size=(n, 6))
    depth = np.ones((n, 25, 60), dtype=np.float32)
    try:
        for tick in range(12):
            context = policy.prepare(q_all, qd_all, ang_vel, pg, cmd, arm_goal)
            new_targets = policy.infer(context)  # constant no-hit depth -> identity occlusion
            expected = np.zeros((n, 12), dtype=np.float32)
            for i in range(n):
                pos_goal, _ = kin.forward_kinematics(arm_goal[i])
                pos_cur, _ = kin.forward_kinematics(q_all[i, arm_ids])
                jac = kin.geometric_jacobian(q_all[i, arm_ids])
                dcpc = bridge.bridge_dcpc(pos_goal, pos_cur, jac)
                obs = bridge.leg_observation(
                    base_ang_vel=ang_vel[i],
                    projected_gravity=pg[i],
                    command_xyz=cmd[i],
                    leg_pos={name: float(q_all[i, j]) for name, j in zip(je.JOINT_ORDER, leg_ids)},
                    leg_vel={name: float(qd_all[i, j]) for name, j in zip(je.JOINT_ORDER, leg_ids)},
                    arm_pos={name: float(q_all[i, j]) for name, j in zip(je.ARM_JOINT_NAMES, arm_ids)},
                    arm_vel={name: float(qd_all[i, j]) for name, j in zip(je.ARM_JOINT_NAMES, arm_ids)},
                    dcpc=dcpc,
                    depth=depth[i],
                )
                expected[i] = legacy_runners[i].act(obs)["joint_targets_array"]
            np.testing.assert_allclose(new_targets, expected, atol=2e-4, rtol=2e-4)
            if tick % 3 == 0:
                q_all = rng.uniform(-0.5, 0.5, size=(n, 18))
    finally:
        policy.close()

    # 12 batched actor calls vs 12*n legacy per-env calls; encoder 12/5 (ticks 0,5,10) x n rows.
    assert act.batch_shapes == [n] * 12
    # legacy_enc/act only cover runner 0; the other runners have their own fake sessions.
    assert len(legacy_act.batch_shapes) == 12
    assert len(enc.batch_shapes) == 3 * n and set(enc.batch_shapes) == {1}
    assert policy.actor_calls == 12
    assert policy.encoder_calls == 3 * n
    assert legacy.estimator_calls == 3 and legacy.actor_calls == 12
    assert sum(r.actor_calls for r in legacy_runners) == 12 * n
    assert sum(r.estimator_calls for r in legacy_runners) == 3 * n


def test_batched_policy_actor_fallback_on_fixed_batch_error():
    n = 2
    fake = _fake_sessions()

    class _FixedBatchActor:
        def __init__(self):
            self.calls = 0

        def run(self, output_names, feeds):
            self.calls += 1
            if np.asarray(feeds["proprio_hist"]).shape[0] != 1:
                raise RuntimeError("batch dim got N expected 1")
            return fake[1].run(output_names, feeds)

    actor = _FixedBatchActor()
    policy = carry._BatchedLegPolicy(
        "/unused", n, leg_ids=list(range(12)), arm_ids=list(range(12, 18)),
        default_leg=np.zeros(12), default_arm=np.zeros(6),
        sessions=(fake[0], actor), num_workers=1,
    )
    try:
        q = np.zeros((n, 18))
        ctx = policy.prepare(q, q, np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3)), None)
        targets = policy.infer(ctx)
        assert targets.shape == (n, 12)
        # 1 failed batched attempt + n per-env calls
        assert actor.calls == 1 + n
        assert policy._batch_actor is False
    finally:
        policy.close()


def test_progress_logger_flushes_file_and_stdout(tmp_path, capsys):
    path = tmp_path / "progress.log"
    log = carry._ProgressLogger(path)
    log.log("phase=pick step=100/400 elapsed_s=1.000 step_s=0.0100")
    out = capsys.readouterr().out
    assert "phase=pick step=100/400" in out
    assert path.read_text(encoding="utf-8").strip().endswith("elapsed_s=1.000 step_s=0.0100")
    log.log("phase=done")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    log.close()


def test_speed_name_normalization_and_validation():
    assert carry._normalize_speed_names(None) is None
    assert carry._normalize_speed_names(["min", "midpoint,max"]) == ["min", "midpoint", "max"]
    assert carry._normalize_speed_names(["min,", " "]) == ["min"]
    assert carry._validate_speed_names(None) == ["min", "midpoint", "max"]
    assert carry._validate_speed_names(["max"]) == ["max"]
    with pytest.raises(SystemExit, match="unknown speed name"):
        carry._validate_speed_names(["turbo"])


def test_smoke_cli_aliases_and_dry_run_plan(tmp_path):
    proc = subprocess.run(
        [
            sys.executable, str(_CARRY), "--dry-run",
            "--leg_models", "/nonexistent/leg_v2", "--out_dir", str(tmp_path / "out"),
            "--episodes", "8", "--speeds", "min", "--source", "attached_cube",
        ],
        cwd=_REPO, capture_output=True, text=True, check=False, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["episodes_per_speed"] == 8
    assert plan["episodes_cli"] == 8
    assert plan["selected_speed_names"] == ["min"]
    assert plan["speed_names"] == ["min", "midpoint", "max"]
    assert plan["progress_every_steps"] == 100
    assert plan["progress_log"].endswith("progress.log")
    assert len(plan["synthetic"]["synthetic_rows"]) == 1
    assert plan["synthetic"]["synthetic_rows"][0]["speed_name"] == "min"
    assert not (tmp_path / "out").exists()
    # Existing flags keep working.
    parser = carry.build_parser()
    ns = parser.parse_args([
        "--leg_models", "/x", "--out_dir", "/tmp/o", "--num-episodes", "64",
        "--speed-names", "min", "max",
    ])
    assert ns.num_episodes == 64 and ns.speed_names == ["min", "max"]


def test_attached_cube_metric_valid_in_env_frame_and_reproduces_old_grid_bug():
    # Reproduce the Box K results pattern: env origins on a grid (100-148 m); writing env-frame eef_pos
    # directly as world pose makes (world - env_origin) differ by -env_origin.
    origins = np.array(
        [[15.0, 15.0, 0.0], [45.0, 45.0, 0.0], [64.5, 64.5, 0.0], [105.0, 105.0, 0.0]],
        dtype=np.float32,
    )
    eef_pos = np.array(
        [[0.38, 0.08, 0.42], [0.39, 0.07, 0.43], [0.40, 0.06, 0.44], [0.41, 0.05, 0.45]],
        dtype=np.float32,
    )
    eef_quat = np.tile(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (4, 1))
    world_pose = carry._attached_cube_world_pose(eef_pos, eef_quat, origins)
    assert world_pose.shape == (4, 7)
    np.testing.assert_allclose(world_pose[:, :3], eef_pos + origins, atol=1e-5)
    cube_pos_env = world_pose[:, :3] - origins
    dist, retained = carry.core.carry_object_retained(cube_pos_env, eef_pos)
    np.testing.assert_allclose(dist, 0.0, atol=1e-5)
    assert retained.all()

    # Old behavior: env-frame eef_pos written as world pose.
    old_cube_pos_env = eef_pos - origins
    old_dist, old_retained = carry.core.carry_object_retained(old_cube_pos_env, eef_pos)
    np.testing.assert_allclose(old_dist, np.linalg.norm(origins, axis=1), atol=1e-4)
    assert old_dist.min() >= 21.0 and not old_retained.any()
    assert old_dist.max() == pytest.approx(148.49243, abs=1e-4)


def test_attach_cube_to_pads_writes_world_pose_and_retains(monkeypatch):
    class _FakeTorch:
        float32 = np.float32

        @staticmethod
        def as_tensor(data, device=None, dtype=None):
            return np.asarray(data, dtype=dtype)

        @staticmethod
        def zeros(shape, device=None, dtype=None):
            return np.zeros(shape, dtype=dtype)

    import sys as _sys

    monkeypatch.setitem(_sys.modules, "torch", _FakeTorch)

    origins = np.array([[15.0, 15.0, 0.0], [90.0, 90.0, 0.0]], dtype=np.float32)
    eef_pos = np.array([[0.38, 0.08, 0.42], [0.41, -0.05, 0.46]], dtype=np.float32)
    eef_quat = np.tile(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (2, 1))

    class _Cube:
        def __init__(self):
            self.pose = None
            self.vel = None

        def write_root_pose_to_sim(self, pose):
            self.pose = np.array(pose, copy=True)

        def write_root_velocity_to_sim(self, vel):
            self.vel = np.array(vel, copy=True)

    cube = _Cube()

    class _Scene:
        env_origins = origins

        def __getitem__(self, name):
            assert name == "cube_obj"
            return cube

    env = type("_Env", (), {"scene": _Scene(), "device": "cpu"})()
    carry._attach_cube_to_pads(env, "cube_obj", eef_pos, eef_quat)
    np.testing.assert_allclose(cube.pose[:, :3], eef_pos + origins, atol=1e-5)
    np.testing.assert_allclose(cube.pose[:, 3:], eef_quat, atol=1e-6)
    np.testing.assert_allclose(cube.vel, 0.0)
    cube_env = cube.pose[:, :3] - origins
    dist, retained = carry.core.carry_object_retained(cube_env, eef_pos)
    assert retained.all() and float(dist.max()) <= 1e-5

    obs = {
        "eef_pos": eef_pos,
        "eef_quat": eef_quat,
        "cube_pos": (old_cube := (eef_pos - origins)),
        "cube_vel": np.ones_like(eef_pos),
        "cube_quat": np.zeros_like(eef_quat),
        "cube_pose": np.concatenate([old_cube, np.zeros_like(eef_quat)], axis=1),
    }
    out = carry._bind_attached_cube_obs(obs, eef_pos, eef_quat)
    dist2, retained2 = carry.core.carry_object_retained(out["cube_pos"], out["eef_pos"])
    assert retained2.all() and float(dist2.max()) == 0.0
    assert np.all(out["cube_vel"] == 0.0)
    np.testing.assert_allclose(out["cube_pose"][:, :3], eef_pos)


def test_drive_carry_attached_cube_retention_is_valid_through_driver(monkeypatch):
    class _FakeTorch:
        float32 = np.float32

        @staticmethod
        def as_tensor(data, device=None, dtype=None):
            return np.asarray(data, dtype=dtype)

        @staticmethod
        def zeros(shape, device=None, dtype=None):
            return np.zeros(shape, dtype=dtype)

    import sys as _sys
    from types import SimpleNamespace

    monkeypatch.setitem(_sys.modules, "torch", _FakeTorch)

    n = 3
    origins = np.array(
        [[15.0, 15.0, 0.0], [45.0, 45.0, 0.0], [105.0, 105.0, 0.0]], dtype=np.float32
    )

    class _Tensorish:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float64)

        def __getitem__(self, key):
            return _Tensorish(self._arr[key])

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _Cube:
        def __init__(self):
            self.pose = None

        def write_root_pose_to_sim(self, pose):
            self.pose = np.array(pose, copy=True)

        def write_root_velocity_to_sim(self, vel):
            self.vel = np.array(vel, copy=True)

    cube = _Cube()

    class _RobotData:
        root_pos_w = _Tensorish(np.tile(np.array([0.0, 0.0, 0.335]), (n, 1)) + origins)
        root_quat_w = _Tensorish(np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1)))

    robot = SimpleNamespace(data=_RobotData())

    class _Scene:
        env_origins = origins

        def __getitem__(self, name):
            if name == "robot":
                return robot
            assert name == "pick_obj"
            return cube

    raw_env = SimpleNamespace(scene=_Scene(), device="cpu")

    class _Adapter:
        def __init__(self):
            self.step_count = 0

        def _obs(self):
            self.step_count += 1
            eef = np.tile(np.array([0.38, 0.08, 0.42]), (n, 1)).astype(np.float32)
            # Simulate adapter.step returning the pre-attachment (one-step-slipped) cube pose:
            # the bind helper must update it after re-writing the attached pose.
            old_cube = eef - origins
            return {
                "eef_pos": eef,
                "eef_quat": np.tile(np.array([0.0, 1.0, 0.0, 0.0]), (n, 1)).astype(np.float32),
                "cube_pos": old_cube,
                "cube_vel": np.ones_like(eef),
                "cube_quat": np.zeros((n, 4), dtype=np.float32),
                "cube_pose": np.concatenate([old_cube, np.zeros((n, 4), dtype=np.float32)], axis=1),
            }

        def reset_slots(self, slots, seeds):
            return self._obs()

        def step(self, actions):
            return self._obs()

    class _LegDriver:
        def reset(self):
            pass

        def act(self, command, *, arm_goal_q=None):
            return None

    args = SimpleNamespace(
        source="attached_cube", seed=42, num_episodes=n, carry_seconds=0.1, dt=0.05,
        max_pick_steps=4,
    )
    raw = carry._drive_carry(
        args,
        adapter=_Adapter(),
        raw_env=raw_env,
        leg_driver=_LegDriver(),
        pick_name="pick_obj",
        speed_mps=0.5,
        arm_hold="min",
        carry_steps=2,
        dt=0.05,
        speed_name="min",
        progress=None,
    )
    assert raw["status"] == "MEASURED"
    assert raw["retained_count"] == n
    assert raw["no_fall_count"] == n
    np.testing.assert_allclose(raw["final_cube_pad_distance_m"], 0.0, atol=1e-5)
