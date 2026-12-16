"""venv_cpu tests: untrained v2 export (checkpoint + ONNX pair) and deploy LegPolicyRunner contract.

Skips cleanly in the laptop default env (no torch). The deploy test first proves the unmodified
deploy module refuses the 62-D v2 pair (hardcoded v1 45/450 constants), then monkeypatches the
deploy module constants/frame builder to the requested v2 parameterization to verify the
exported pair really loads through ``LegPolicyRunner`` and yields a finite 12-D action for a
62-D-per-frame history. The monkeypatch lives only in the test; the deploy-side changes needed
are listed by ``export_untrained_v2.deploy_requests()``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
pytest.importorskip("lejepa")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

_TESTS = Path(__file__).resolve().parent
_EVAL_DIR = _TESTS.parent
_RL_DIR = _EVAL_DIR.parent
_PLUGIN_DIR = _RL_DIR.parent
_REPO = _EVAL_DIR.parents[5]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


export_mod = _load("_jeplo_export_untrained_v2_for_test", _RL_DIR / "export_untrained_v2.py")
checkpoint_io = _load("_jeplo_ckpt_io_export_test", _RL_DIR / "checkpoint_io.py")
deploy_mod = _load(
    "_jeplo_deploy_jepa_infer_for_export_test", _PLUGIN_DIR / "deploy" / "jepa_encoder_infer.py"
)
eval_mod = _load("_jeplo_eval_for_export_test", _EVAL_DIR / "eval_jeplo_lab3.py")


def _build_v2_frame(observation, *, joint_order, default_joint_pos=None, scales=None, clip=100.0, last_action=None):
    """Test-local 62-D frame builder = deploy's 45-D base logic + 17-D arm block (pos 6 + vel 6 + dcpc 5)."""
    je = deploy_mod
    defaults = je.DEFAULT_JOINT_POS if default_joint_pos is None else default_joint_pos
    sc = je.OBS_SCALES if scales is None else scales
    ang = je._vector(observation["base_ang_vel"], 3, "base_ang_vel") * float(sc["ang_vel"])
    grav = je._vector(observation["projected_gravity"], 3, "projected_gravity") * float(sc["gravity"])
    cmd = je._command_vec(observation.get("command"))
    cmd_scaled = np.array(
        [cmd[0] * float(sc["lin_cmd"]), cmd[1] * float(sc["lin_cmd"]), cmd[2] * float(sc["ang_cmd"])],
        dtype=np.float64,
    )
    joint_pos = je._joint_vec(observation["joint_pos"], joint_order, "joint_pos")
    joint_vel = je._joint_vec(observation["joint_vel"], joint_order, "joint_vel")
    pos_rel = np.array(
        [joint_pos[i] - float(defaults[name]) for i, name in enumerate(joint_order)], dtype=np.float64
    ) * float(sc["joint_pos"])
    vel_scaled = joint_vel * float(sc["joint_vel"])
    if last_action is None:
        last_action = np.zeros(len(joint_order), dtype=np.float64)
    act_scaled = je._vector(last_action, len(joint_order), "last_action") * float(sc["action"])
    base = np.concatenate([ang, grav, cmd_scaled, pos_rel, vel_scaled, act_scaled])
    assert base.size == 45
    arm_pos = je._vector(observation.get("arm_joint_pos", np.zeros(6)), 6, "arm_joint_pos")
    arm_vel = je._vector(observation.get("arm_joint_vel", np.zeros(6)), 6, "arm_joint_vel")
    dcpc = je._vector(observation.get("dcpc", np.zeros(5)), 5, "dcpc")
    frame = np.concatenate([base, arm_pos, arm_vel, dcpc])
    assert frame.size == 62
    if not np.isfinite(frame).all():
        raise FloatingPointError("v2 proprio frame not finite")
    return np.clip(frame, -float(clip), float(clip)).astype(np.float32)


def _obs():
    joint_pos = {name: deploy_mod.DEFAULT_JOINT_POS[name] + 0.01 * i for i, name in enumerate(deploy_mod.JOINT_ORDER)}
    joint_vel = {name: 0.05 * i for i, name in enumerate(deploy_mod.JOINT_ORDER)}
    return {
        "base_ang_vel": np.array([0.1, -0.2, 0.05], dtype=np.float32),
        "projected_gravity": np.array([0.0, 0.0, -1.0], dtype=np.float32),
        "command": {"vx": 0.6, "vy": 0.0, "wz": 0.2},
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "depth": np.full((deploy_mod.DEPTH_H, deploy_mod.DEPTH_W), 0.5, dtype=np.float32),
        "arm_joint_pos": np.array([0.1, 0.2, -0.1, 0.05, -0.05, 0.02], dtype=np.float32),
        "arm_joint_vel": np.array([0.01, -0.02, 0.01, 0.0, 0.0, 0.0], dtype=np.float32),
        "dcpc": np.array([0.1, 0.0, 0.05, 0.1118, 0.02], dtype=np.float32),
    }


def test_export_untrained_v2_outputs_checkpoint_onnx_and_manifest(tmp_path):
    out = tmp_path / "export"
    manifest = export_mod.export_untrained_v2(out, seed=3, opset=20)
    ckpt_path = out / export_mod.CHECKPOINT_FILENAME
    policy_path = out / export_mod.POLICY_ONNX
    est_path = out / export_mod.ESTIMATOR_ONNX
    manifest_path = out / export_mod.MANIFEST_FILENAME
    assert ckpt_path.is_file() and policy_path.is_file() and est_path.is_file() and manifest_path.is_file()
    disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk_manifest == json.loads(json.dumps(manifest))
    assert manifest["label"].startswith("UNTRAINED_FIXTURE")
    assert manifest["seed"] == 3
    assert manifest["num_actions"] == 12
    assert manifest["layout"]["frame_dim"] == 62
    assert manifest["layout"]["history_length"] == 10
    assert manifest["layout"]["proprio_hist_dim"] == 620
    assert manifest["layout"]["priv_dim"] == 69
    assert manifest["layout"]["total_obs_dim"] == 1051
    assert manifest["onnx_contract"]["policy.onnx"]["inputs"]["proprio_hist"] == [1, 620]
    assert manifest["onnx_contract"]["sensor_estimator.onnx"]["inputs"]["prop_hist"] == [1, 620]
    assert any("PROPRIO_DIM" in r["request"] for r in manifest["deploy_requests"])

    # checkpoint is a valid JEPLO CTS checkpoint with v2 shapes
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert checkpoint_io.classify_checkpoint(loaded) == checkpoint_io.JEPLO_FORMAT_CTS
    policy_sd = checkpoint_io.extract_policy_state_dict(loaded)
    estimator_sd = checkpoint_io.extract_estimator_state_dict(loaded)
    assert estimator_sd is not None
    assert policy_sd["actor.0.weight"].shape == (512, 254)
    assert policy_sd["critic.0.weight"].shape == (512, 1051)
    assert policy_sd["proprio_hist_encoder.0.weight"].shape[1] == 620
    assert policy_sd["priv_encoder.0.weight"].shape[1] == 69
    assert policy_sd["student_encoder.proprio_encoder.0.weight"].shape[1] == 620
    assert estimator_sd["prop_hist_encoder.0.weight"].shape[1] == 620
    layout = export_mod._LAYOUT_SPEC.arm_aware_layout()
    cfg = export_mod._CONFIG.load_config()
    policy_shapes, est_shapes = export_mod._expected_shapes(layout, cfg)
    assert checkpoint_io.validate_state_dict(policy_sd, policy_shapes)["ok"]
    assert checkpoint_io.validate_state_dict(estimator_sd, est_shapes)["ok"]
    assert "seed" in loaded["infos"] and loaded["completed_iterations"] == 0

    # ONNX names/shapes exactly JEPLO's with v2 widths
    policy_sess = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    est_sess = ort.InferenceSession(str(est_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in policy_sess.get_inputs()] == ["proprio_hist", "high_feat"]
    assert [o.name for o in policy_sess.get_outputs()] == ["actions"]
    assert [i.name for i in est_sess.get_inputs()] == ["prop_hist", "depth_stack", "hidden_in"]
    assert [o.name for o in est_sess.get_outputs()] == [
        "feature",
        "hidden_out",
        "depth_latent",
        "prop_hist_latent",
    ]
    assert [i.shape for i in policy_sess.get_inputs()] == [[1, 620], [1, 512]]
    assert [i.shape for i in est_sess.get_inputs()] == [[1, 620], [1, 2, 25, 60], [1, 512]]
    assert onnx.checker.check_model(str(policy_path)) is None
    assert onnx.checker.check_model(str(est_path)) is None

    # checkpoint loads into our evaluator inference and produces finite 12-D actions on v2 obs
    policy, estimator, interval = eval_mod._load_jepo_policy(str(ckpt_path), layout, cfg, "cpu")
    inference = eval_mod._JepoInferencePolicy(policy, estimator, interval, "cpu")
    obs = torch.randn(2, layout.observation_space)
    depth = torch.rand(2, 2, 25, 60)
    with torch.inference_mode():
        actions = inference({"policy": obs, "depth": depth})
    assert actions.shape == (2, 12) and torch.isfinite(actions).all()
    assert interval == 5


def test_exported_pair_through_deploy_LegPolicyRunner_with_v2_62d_history(tmp_path, monkeypatch):
    out = tmp_path / "export"
    export_mod.export_untrained_v2(out, seed=0, opset=20)

    # 1) Unmodified deploy refuses the v2 pair: its contract hardcodes v1 450-D history.
    with pytest.raises(ValueError, match="unexpected sensor_estimator inputs"):
        deploy_mod.open_onnx_sessions(out)

    # 2) Simulate the requested deploy-side parameterization (test-local monkeypatch only):
    #    PROPRIO_DIM 45 -> 62, HISTORY_DIM 450 -> 620, 62-D frame builder.
    monkeypatch.setattr(deploy_mod, "PROPRIO_DIM", 62)
    monkeypatch.setattr(deploy_mod, "HISTORY_DIM", 620)
    monkeypatch.setattr(deploy_mod, "build_proprio_frame", _build_v2_frame)
    contract = deploy_mod.validate_onnx_contract(
        *deploy_mod.open_onnx_sessions(out)
    )
    assert contract["estimator_inputs"]["prop_hist"] == [1, 620]
    assert contract["policy_inputs"]["proprio_hist"] == [1, 620]
    encoder, actor = deploy_mod.open_onnx_sessions(out)
    runner = deploy_mod.LegPolicyRunner(encoder, actor)
    assert runner.history_size == 10

    results = [runner.act(_obs()) for _ in range(10)]
    assert runner.actor_calls == 10
    assert runner.estimator_calls == 2  # steps 0 and 5 (10 Hz at 50 Hz policy)
    for res in results:
        assert res["actions"].shape == (12,)
        assert res["actions"].dtype == np.float32
        assert np.isfinite(res["actions"]).all()
        assert res["proprio_frame"].shape == (62,)
        assert res["proprio_hist"].shape == (1, 620)
        assert res["feature"].shape == (1, 512)
        assert res["hidden"].shape == (1, 512)
        assert res["depth_stack"].shape == (1, 2, deploy_mod.DEPTH_H, deploy_mod.DEPTH_W)
        assert len(res["joint_targets"]) == 12 and len(res["joint_targets_array"]) == 12
        assert np.isfinite(res["joint_targets_array"]).all()
    assert [r["estimator_ran"] for r in results] == [i % 5 == 0 for i in range(10)]
    # history is 10 frames of 62 dims, newest first
    hist = runner.proprio_history
    assert hist.shape == (1, 620)
    np.testing.assert_allclose(hist[0, :62], results[-1]["proprio_frame"], atol=1e-6)
    # reset clears history and step count
    runner.reset()
    assert runner.step_count == 0
    assert np.allclose(runner.proprio_history, 0.0)
    assert runner.act(_obs())["actions"].shape == (12,)


def test_cli_accepts_both_output_dir_and_out_dir_spellings():
    parser = export_mod.build_parser()
    assert parser.parse_args(["--output-dir", "/tmp/a"]).output_dir == "/tmp/a"
    assert parser.parse_args(["--out-dir", "/tmp/b"]).output_dir == "/tmp/b"
