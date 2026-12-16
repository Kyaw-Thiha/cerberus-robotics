"""CPU tests for the JEPLO v1 inference wrapper and LegPolicyRunner (fake/numpy sessions; lazy onnxruntime)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]  # policy/locomotion/plugins/jeplo_lab3
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from deploy import jepa_encoder_infer as je


def _obs(command=(0.0, 0.0, 0.0), *, joint_pos=None, joint_vel=None, depth=None, ang=(0.0, 0.0, 0.0)):
    if joint_pos is None:
        joint_pos = {name: je.DEFAULT_JOINT_POS[name] for name in je.JOINT_ORDER}
    if joint_vel is None:
        joint_vel = {name: 0.0 for name in je.JOINT_ORDER}
    return {
        "base_ang_vel": np.asarray(ang, dtype=np.float32),
        "projected_gravity": np.array([0.0, 0.0, -1.0], dtype=np.float32),
        "command": {"vx": command[0], "vy": command[1], "wz": command[2]},
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "depth": np.full((je.DEPTH_H, je.DEPTH_W), 0.75, dtype=np.float32)
        if depth is None
        else depth,
    }


class _RecordingSessions:
    def __init__(self):
        self.encoder_feeds: list[dict[str, np.ndarray]] = []
        self.actor_feeds: list[dict[str, np.ndarray]] = []
        self.hidden_gain = 1.0

        def encoder_fn(feeds):
            self.encoder_feeds.append({k: v.copy() for k, v in feeds.items()})
            prop = feeds["prop_hist"]
            feature = np.full((1, je.FEATURE_DIM), float(prop[0, 0]), dtype=np.float32)
            hidden_out = feeds["hidden_in"] + 1.0
            return {"feature": feature, "hidden_out": hidden_out}

        def actor_fn(feeds):
            self.actor_feeds.append({k: v.copy() for k, v in feeds.items()})
            actions = np.linspace(-1.0, 1.0, 12, dtype=np.float32)
            actions[0] = feeds["high_feat"][0, 0] * 0.0 + actions[0]
            return {"actions": actions.reshape(1, 12)}

        self.encoder = je.NumpySession(encoder_fn)
        self.actor = je.NumpySession(actor_fn)


def test_build_proprio_frame_layout_scales_and_clip():
    pos = {name: je.DEFAULT_JOINT_POS[name] + 0.01 * i for i, name in enumerate(je.JOINT_ORDER)}
    vel = {name: 0.1 * i for i, name in enumerate(je.JOINT_ORDER)}
    obs = _obs((0.6, -0.2, 0.4), joint_pos=pos, joint_vel=vel, ang=(1.0, -2.0, 0.4))
    last_action = np.arange(12, dtype=np.float32) * 0.5
    frame = je.build_proprio_frame(obs, last_action=last_action)
    assert frame.shape == (45,) and frame.dtype == np.float32
    np.testing.assert_allclose(frame[0:3], [0.25, -0.5, 0.1], atol=1e-6)
    np.testing.assert_allclose(frame[3:6], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(frame[6:9], [1.2, -0.4, 0.1], atol=1e-6)
    np.testing.assert_allclose(frame[9:21], 0.01 * np.arange(12), atol=1e-6)
    np.testing.assert_allclose(frame[21:33], 0.1 * np.arange(12) * 0.05, atol=1e-6)
    np.testing.assert_allclose(frame[33:45], np.arange(12) * 0.5 * 0.1, atol=1e-6)

    raw = je.build_proprio_frame(obs, last_action=last_action, scales=je.obs_scales("none"))
    np.testing.assert_allclose(raw[0:3], [1.0, -2.0, 0.4], atol=1e-6)
    np.testing.assert_allclose(raw[6:9], [0.6, -0.2, 0.4], atol=1e-6)
    np.testing.assert_allclose(raw[33:45], np.arange(12) * 0.5, atol=1e-6)

    clipped = je.build_proprio_frame(_obs(), last_action=np.full(12, 5000.0), clip=100.0)
    np.testing.assert_allclose(clipped[33:45], 100.0)
    labels = je.proprio_frame_labels()
    assert len(labels) == 45 and labels[0].startswith("base_ang_vel_b")
    with pytest.raises(ValueError):
        je.obs_scales("bogus")


def test_runner_estimator_every_five_steps_actor_every_step():
    sessions = _RecordingSessions()
    runner = je.LegPolicyRunner(sessions.encoder, sessions.actor)
    obs = _obs((0.6, 0.0, 0.0))
    results = [runner.act(obs) for _ in range(12)]
    assert runner.estimator_calls == 3  # steps 0, 5, 10 at 50 Hz = 10 Hz estimator
    assert runner.actor_calls == 12
    assert [r["estimator_ran"] for r in results] == [i % 5 == 0 for i in range(12)]
    assert len(sessions.encoder_feeds) == 3 and len(sessions.actor_feeds) == 12
    for i, r in enumerate(results):
        assert r["actions"].shape == (12,)
        assert r["feature"].shape == (1, je.FEATURE_DIM)
        assert r["hidden"].shape == (1, je.HIDDEN_DIM)
        assert r["proprio_hist"].shape == (1, 450)
        assert r["depth_stack"].shape == (1, 2, je.DEPTH_H, je.DEPTH_W)
        assert len(r["joint_targets"]) == 12
        assert r["actions"].dtype == np.float32 and r["proprio_hist"].dtype == np.float32
    # hidden state carries across estimator calls: call 2's hidden_in is call 1's hidden_out
    np.testing.assert_allclose(sessions.encoder_feeds[1]["hidden_in"], np.ones((1, 512)))
    np.testing.assert_allclose(sessions.encoder_feeds[2]["hidden_in"], np.full((1, 512), 2.0))
    # actor always sees the same cached feature between estimator calls
    for i in (1, 2, 3, 4):
        np.testing.assert_allclose(sessions.actor_feeds[i]["high_feat"], sessions.actor_feeds[0]["high_feat"])
    # encoder depth_stack channels: identical on the first call, prev/current afterwards
    first_stack = sessions.encoder_feeds[0]["depth_stack"]
    np.testing.assert_allclose(first_stack[0, 0], first_stack[0, 1])
    # inputs to the estimator have exact shapes
    feed0 = sessions.encoder_feeds[0]
    assert feed0["prop_hist"].shape == (1, 450)
    assert feed0["depth_stack"].shape == (1, 2, 25, 60)
    assert feed0["hidden_in"].shape == (1, 512)
    assert sessions.actor_feeds[0]["proprio_hist"].shape == (1, 450)
    assert sessions.actor_feeds[0]["high_feat"].shape == (1, 512)


def test_runner_history_newest_first_and_zero_padded():
    sessions = _RecordingSessions()
    runner = je.LegPolicyRunner(sessions.encoder, sessions.actor)
    f0 = runner.act(_obs((0.1, 0.0, 0.0), ang=(1.0, 0.0, 0.0)))["proprio_frame"]
    hist0 = runner.proprio_history
    assert hist0.shape == (1, 450)
    np.testing.assert_allclose(hist0[0, :45], f0, atol=0.0)
    np.testing.assert_allclose(hist0[0, 45:], 0.0, atol=0.0)
    f1 = runner.act(_obs((0.9, 0.0, 0.0), ang=(-1.0, 0.0, 0.0)))["proprio_frame"]
    hist1 = runner.proprio_history
    np.testing.assert_allclose(hist1[0, :45], f1, atol=0.0)
    np.testing.assert_allclose(hist1[0, 45:90], f0, atol=0.0)
    np.testing.assert_allclose(hist1[0, 90:], 0.0, atol=0.0)
    for step in range(10):
        runner.act(_obs((0.5, 0.0, 0.0)))
    hist = runner.proprio_history
    assert hist.shape == (1, 450)
    expected_newest = runner.act(_obs((0.7, 0.0, 0.0)))["proprio_frame"]
    np.testing.assert_allclose(runner.proprio_history[0, :45], expected_newest, atol=0.0)


def test_runner_joint_targets_by_name_and_runtime_mapping():
    sessions = _RecordingSessions()
    runner = je.LegPolicyRunner(sessions.encoder, sessions.actor)
    result = runner.act(_obs((0.6, 0.0, 0.0)))
    raw_actions = np.linspace(-1.0, 1.0, 12, dtype=np.float32)
    for i, name in enumerate(je.JOINT_ORDER):
        assert result["joint_targets"][name] == pytest.approx(
            je.DEFAULT_JOINT_POS[name] + 0.25 * float(raw_actions[i]), abs=1e-6
        )
    np.testing.assert_allclose(result["joint_targets_array"], [
        je.DEFAULT_JOINT_POS[name] + 0.25 * float(raw_actions[i])
        for i, name in enumerate(je.JOINT_ORDER)
    ], atol=1e-6)
    # runtime order interleaves arm joint1 between thighs and calves (docs/jeplo_deploy_half.md)
    runtime = [
        "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
        "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
        "joint1",
        "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
        "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "joint8",
    ]
    indices = je.runtime_leg_indices(runtime)
    assert indices.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
    # inputs keyed by runtime name: arm joints ignored, leg values selected by name (not position)
    joint_pos = {name: 0.0 for name in runtime}
    for i, name in enumerate(je.JOINT_ORDER):
        joint_pos[name] = je.DEFAULT_JOINT_POS[name] + i * 0.001
    joint_vel = {name: 0.0 for name in runtime}
    joint_pos["joint1"] = 99.0  # must not leak into the leg frame
    r2 = je.LegPolicyRunner(_RecordingSessions().encoder, _RecordingSessions().actor).act(
        _obs(joint_pos=joint_pos, joint_vel=joint_vel)
    )
    np.testing.assert_allclose(r2["proprio_frame"][9:21], 0.001 * np.arange(12), atol=1e-6)
    with pytest.raises(ValueError):
        je.runtime_leg_indices([name for name in runtime if name != "FL_calf_joint"])
    with pytest.raises(ValueError):
        je.joint_targets_to_array({"FL_hip_joint": 0.0})
    # action scale/offset override
    runner_zero = je.LegPolicyRunner(sessions.encoder, sessions.actor, action_scale=0.5, action_offset="zero")
    r3 = runner_zero.act(_obs())
    assert r3["joint_targets"][je.JOINT_ORDER[0]] == pytest.approx(0.5 * float(raw_actions[0]), abs=1e-6)


def test_runner_reset_errors_and_clip():
    sessions = _RecordingSessions()
    runner = je.LegPolicyRunner(sessions.encoder, sessions.actor)
    runner.act(_obs())
    assert runner.step_count == 1 and runner.estimator_calls == 1
    runner.reset()
    assert runner.step_count == 0
    np.testing.assert_allclose(runner.proprio_history, 0.0)
    runner.act(_obs())
    assert runner.estimator_calls == 2  # counters are cumulative; step resets to 0 so estimator runs

    bad = _obs()
    bad["height_scan"] = np.zeros(187, dtype=np.float32)
    with pytest.raises(je.JepaObservationError):
        runner.act(bad)
    bad_depth = _obs(depth=np.zeros((25, 60, 1), dtype=np.float32))
    with pytest.raises(je.JepaObservationError):
        runner.act(bad_depth)
    missing_joint = {name: 0.0 for name in je.JOINT_ORDER[:-1]}
    with pytest.raises(je.JepaObservationError):
        runner.act(_obs(joint_pos=missing_joint))
    with pytest.raises(ValueError):
        je.LegPolicyRunner(sessions.encoder, sessions.actor, estimator_every=0)

    # large actions are clipped to +/-100 before targets
    def big_actor(feeds):
        return {"actions": np.full((1, 12), 1.0e4, dtype=np.float32)}

    clipped_runner = je.LegPolicyRunner(sessions.encoder, je.NumpySession(big_actor))
    r = clipped_runner.act(_obs())
    np.testing.assert_allclose(r["actions"], 100.0)
    assert r["joint_targets"][je.JOINT_ORDER[0]] == pytest.approx(
        je.DEFAULT_JOINT_POS[je.JOINT_ORDER[0]] + 0.25 * 100.0
    )


def test_synthetic_tiny_onnx_matches_numpy_reference(tmp_path):
    onnx = pytest.importorskip(
        "onnx", reason="python `onnx` package not installed; synthetic ONNX build skipped"
    )
    pytest.importorskip("onnxruntime", reason="onnxruntime not installed; ONNX execution skipped")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(3)
    w_enc = rng.normal(0.0, 0.01, (450, 512)).astype(np.float32)
    w_pol = rng.normal(0.0, 0.01, (450, 12)).astype(np.float32)
    w_feat = rng.normal(0.0, 0.01, (512, 12)).astype(np.float32)

    enc_nodes = [
        helper.make_node("MatMul", ["prop_hist", "W_enc"], ["feature"]),
        helper.make_node("Identity", ["hidden_in"], ["hidden_out"]),
    ]
    enc_graph = helper.make_graph(
        enc_nodes,
        "tiny_estimator",
        [
            helper.make_tensor_value_info("prop_hist", TensorProto.FLOAT, [1, 450]),
            helper.make_tensor_value_info("depth_stack", TensorProto.FLOAT, [1, 2, 25, 60]),
            helper.make_tensor_value_info("hidden_in", TensorProto.FLOAT, [1, 512]),
        ],
        [
            helper.make_tensor_value_info("feature", TensorProto.FLOAT, [1, 512]),
            helper.make_tensor_value_info("hidden_out", TensorProto.FLOAT, [1, 512]),
        ],
        initializer=[numpy_helper.from_array(w_enc, name="W_enc")],
    )
    enc_model = helper.make_model(enc_graph, opset_imports=[helper.make_opsetid("", 13)])
    enc_model.ir_version = 8

    pol_nodes = [
        helper.make_node("MatMul", ["proprio_hist", "W_pol"], ["a"]),
        helper.make_node("MatMul", ["high_feat", "W_feat"], ["b"]),
        helper.make_node("Add", ["a", "b"], ["actions"]),
    ]
    pol_graph = helper.make_graph(
        pol_nodes,
        "tiny_policy",
        [
            helper.make_tensor_value_info("proprio_hist", TensorProto.FLOAT, [1, 450]),
            helper.make_tensor_value_info("high_feat", TensorProto.FLOAT, [1, 512]),
        ],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 12])],
        initializer=[
            numpy_helper.from_array(w_pol, name="W_pol"),
            numpy_helper.from_array(w_feat, name="W_feat"),
        ],
    )
    pol_model = helper.make_model(pol_graph, opset_imports=[helper.make_opsetid("", 13)])
    pol_model.ir_version = 8

    onnx.save_model(enc_model, tmp_path / "sensor_estimator.onnx")
    onnx.save_model(pol_model, tmp_path / "policy.onnx")

    encoder, actor = je.open_onnx_sessions(tmp_path)
    contract = je.validate_onnx_contract(encoder, actor)
    assert contract["estimator_inputs"]["depth_stack"] == [1, 2, 25, 60]
    runner = je.LegPolicyRunner(encoder, actor)
    obs = _obs((0.6, 0.0, 0.0), ang=(0.2, -0.1, 0.3))
    out = runner.act(obs)

    frame = je.build_proprio_frame(obs, last_action=np.zeros(12, dtype=np.float32))
    hist = np.concatenate([frame, np.zeros(405, dtype=np.float32)])[None]
    feature_ref = hist @ w_enc
    actions_ref = np.clip((hist @ w_pol + feature_ref @ w_feat)[0], -100.0, 100.0)
    np.testing.assert_allclose(out["feature"], feature_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(out["actions"], actions_ref, rtol=1e-4, atol=1e-5)
    for i, name in enumerate(je.JOINT_ORDER):
        assert out["joint_targets"][name] == pytest.approx(
            je.DEFAULT_JOINT_POS[name] + 0.25 * float(actions_ref[i]), abs=1e-5
        )


def test_open_onnx_sessions_missing_files(tmp_path):
    with pytest.raises(ValueError):
        je.open_onnx_sessions()
    with pytest.raises(FileNotFoundError):
        je.open_onnx_sessions(tmp_path)


def test_adapted_onnx_pair_smoke_when_env_set():
    pytest.importorskip("onnxruntime", reason="onnxruntime not installed")
    models = __import__("os").environ.get("JEPLO_ADAPTED_ONNX_DIR")
    if not models or not (Path(models) / "sensor_estimator.onnx").is_file():
        pytest.skip("JEPLO_ADAPTED_ONNX_DIR is not set or has no adapted ONNX pair")
    encoder, actor = je.open_onnx_sessions(models)
    runner = je.LegPolicyRunner(encoder, actor)
    obs = _obs((0.0, 0.0, 0.0))
    for _ in range(10):
        out = runner.act(obs)
    assert runner.estimator_calls == 2
    assert runner.actor_calls == 10
    assert out["actions"].shape == (12,) and np.isfinite(out["actions"]).all()
    assert out["feature"].shape == (1, 512)


def test_depth_delay_frames_matches_training_oldest_two_of_three():
    def obs(depth_value):
        return _obs((0.6, 0.0, 0.0), depth=np.full((je.DEPTH_H, je.DEPTH_W), depth_value, dtype=np.float32))

    # delay 0: deployment feeds [previous estimator frame, current]
    s0 = _RecordingSessions()
    r0 = je.LegPolicyRunner(s0.encoder, s0.actor, depth_delay_frames=0)
    for step in range(11):
        value = {0: 0.1, 5: 0.2, 10: 0.3}.get(step, 0.99)
        r0.act(obs(value))
    assert len(s0.encoder_feeds) == 3
    np.testing.assert_allclose(s0.encoder_feeds[0]["depth_stack"][0, :, 0, 0], [0.1, 0.1], atol=1e-6)
    np.testing.assert_allclose(s0.encoder_feeds[1]["depth_stack"][0, :, 0, 0], [0.1, 0.2], atol=1e-6)
    np.testing.assert_allclose(s0.encoder_feeds[2]["depth_stack"][0, :, 0, 0], [0.2, 0.3], atol=1e-6)

    # delay 1: training's buffer [D_{k-2}, D_{k-1}] (oldest two of three; current excluded)
    s1 = _RecordingSessions()
    r1 = je.LegPolicyRunner(s1.encoder, s1.actor, depth_delay_frames=1)
    for step in range(11):
        value = {0: 0.1, 5: 0.2, 10: 0.3}.get(step, 0.99)
        r1.act(obs(value))
    assert len(s1.encoder_feeds) == 3
    np.testing.assert_allclose(s1.encoder_feeds[2]["depth_stack"][0, :, 0, 0], [0.1, 0.2], atol=1e-6)
    # first call pads with the same delayed frame, second still [D0,D0]
    np.testing.assert_allclose(s1.encoder_feeds[0]["depth_stack"][0, :, 0, 0], [0.1, 0.1], atol=1e-6)
    np.testing.assert_allclose(s1.encoder_feeds[1]["depth_stack"][0, :, 0, 0], [0.1, 0.1], atol=1e-6)
    with pytest.raises(ValueError, match="depth_delay_frames"):
        je.LegPolicyRunner(s0.encoder, s0.actor, depth_delay_frames=-1)
