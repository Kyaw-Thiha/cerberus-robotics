"""Pure-CPU tests for the torch-free JEPLO checkpoint key mapping and shape plans."""

from __future__ import annotations

import ast
import importlib.util
import py_compile
import sys
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[1]
_PATH = RL_DIR / "checkpoint_io.py"
_spec = importlib.util.spec_from_file_location("_checkpoint_io_under_test", _PATH)
cio = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cio
_spec.loader.exec_module(cio)


def v1_policy_shapes():
    return cio.expected_jeplo_policy_shapes(
        actor_input_dim=237,
        critic_input_dim=845,
        proprio_hist_dim=450,
        height_scan_dim=300,
        priv_dim=50,
        jepa_feature_dim=512,
        num_actions=12,
    )


def v2_policy_shapes():
    return cio.expected_jeplo_policy_shapes(
        actor_input_dim=254,
        critic_input_dim=1049,
        proprio_hist_dim=620,
        height_scan_dim=300,
        priv_dim=67,
        jepa_feature_dim=512,
        num_actions=12,
    )


def estimator_shapes(prop_hist_dim=450):
    return cio.expected_jeplo_estimator_shapes(
        prop_hist_dim=prop_hist_dim,
        num_depth_channels=2,
        action_hist_dim=60,
    )


def test_v1_policy_shape_plan_matches_real_jep_checkpoint_key_names():
    shapes = v1_policy_shapes()
    # Key names extracted from the real v1 checkpoint ckpt_model_16199.pt (pickle string scan).
    required = {
        "actor.0.weight",
        "actor.0.bias",
        "actor.6.weight",
        "critic.0.weight",
        "critic.6.bias",
        "proprio_hist_encoder.0.weight",
        "proprio_hist_encoder.4.bias",
        "height_map_encoder.0.weight",
        "priv_encoder.4.bias",
        "student_encoder.high_feat_encoder.0.weight",
        "student_encoder.high_feat_encoder.4.bias",
        "student_encoder.proprio_encoder.0.weight",
        "student_encoder.proprio_encoder.4.bias",
        "student_encoder.fusion.0.weight",
        "student_encoder.fusion.2.bias",
        "student_encoder.latent_heads.0.0.weight",
        "student_encoder.latent_heads.2.0.bias",
        "std",
    }
    assert required <= set(shapes)
    assert len(shapes) == 57
    assert shapes["actor.0.weight"] == (512, 237)
    assert shapes["actor.0.bias"] == (512,)
    assert shapes["actor.6.weight"] == (12, 128)
    assert shapes["critic.0.weight"] == (512, 845)
    assert shapes["critic.6.weight"] == (1, 128)
    assert shapes["proprio_hist_encoder.0.weight"] == (256, 450)
    assert shapes["height_map_encoder.0.weight"] == (256, 300)
    assert shapes["priv_encoder.0.weight"] == (256, 50)
    assert shapes["student_encoder.proprio_encoder.0.weight"] == (512, 450)
    assert shapes["student_encoder.fusion.0.weight"] == (512, 256)
    assert shapes["student_encoder.latent_heads.0.0.weight"] == (64, 256)
    assert shapes["std"] == (12,)


def test_v2_arm_aware_policy_shapes_change_only_the_expanded_inputs():
    old = v1_policy_shapes()
    new = v2_policy_shapes()
    assert set(old) == set(new)
    changed = {key for key in old if old[key] != new[key]}
    assert changed == {
        "actor.0.weight",
        "critic.0.weight",
        "proprio_hist_encoder.0.weight",
        "priv_encoder.0.weight",
        "student_encoder.proprio_encoder.0.weight",
    }
    assert new["actor.0.weight"] == (512, 254)
    assert new["critic.0.weight"] == (512, 1049)
    assert new["proprio_hist_encoder.0.weight"] == (256, 620)
    assert new["priv_encoder.0.weight"] == (256, 67)
    assert new["student_encoder.proprio_encoder.0.weight"] == (512, 620)
    # height encoder unchanged (height scan 300 is identical)
    assert old["height_map_encoder.0.weight"] == new["height_map_encoder.0.weight"]


def test_estimator_shape_plan_keys_and_arm_change():
    shapes = estimator_shapes(450)
    required = {
        "depth_encoder.patch_embed.weight",
        "depth_encoder.cls_token",
        "depth_encoder.blocks.0.qkv.weight",
        "depth_encoder.blocks.5.mlp.2.bias",
        "depth_encoder.norm.weight",
        "depth_encoder.head.0.weight",
        "depth_encoder.head.1.running_mean",
        "depth_encoder.head.1.num_batches_tracked",
        "prop_hist_encoder.0.weight",
        "prop_hist_encoder.4.bias",
        "action_hist_encoder.0.weight",
        "pred_gru.weight_ih",
        "pred_gru.weight_hh",
        "pred_gru.bias_ih",
        "pred_gru.bias_hh",
        "latent_predictor.0.weight",
        "latent_predictor.4.bias",
        "prop_latent_predictor.0.weight",
        "prop_latent_predictor.4.bias",
        "sigreg_loss.global_step",
        "sigreg_loss.univariate_test.t",
        "sigreg_loss.univariate_test.phi",
        "sigreg_loss.univariate_test.weights",
    }
    assert required <= set(shapes)
    assert shapes["depth_encoder.patch_embed.weight"] == (128, 2, 4, 8)
    assert shapes["depth_encoder.blocks.0.qkv.weight"] == (384, 128)
    assert shapes["depth_encoder.blocks.0.q_norm.weight"] == (32,)
    assert shapes["depth_encoder.head.1.running_mean"] == (64,)
    assert shapes["depth_encoder.head.1.num_batches_tracked"] == ()
    assert shapes["prop_hist_encoder.0.weight"] == (512, 450)
    assert shapes["pred_gru.weight_ih"] == (1536, 96)
    assert shapes["latent_predictor.0.weight"] == (512, 544)
    assert shapes["prop_latent_predictor.4.weight"] == (32, 256)
    assert shapes["sigreg_loss.univariate_test.t"] == (17,)

    expanded = estimator_shapes(620)
    changed = {key for key in shapes if shapes[key] != expanded[key]}
    assert changed == {"prop_hist_encoder.0.weight"}
    assert expanded["prop_hist_encoder.0.weight"] == (512, 620)


def test_split_merge_and_rsl_rl_split_roundtrip():
    policy_sd = {key: shape for key, shape in v1_policy_shapes().items()}
    groups = cio.split_jeplo_policy_state_dict(policy_sd)
    assert groups["actor"]["0.weight"] == (512, 237)
    assert groups["distribution"]["std"] == (12,)
    assert cio.merge_jeplo_policy_state_dict(groups) == policy_sd

    split = cio.jeplo_policy_to_rsl_rl_split(policy_sd)
    assert split["actor_state_dict"]["mlp.0.weight"] == (512, 237)
    assert split["actor_state_dict"]["distribution.std_param"] == (12,)
    assert split["critic_state_dict"]["mlp.6.bias"] == (1,)
    assert "proprio_hist_encoder.0.weight" in split["encoder_state_dict"]
    assert "student_encoder.proprio_encoder.0.weight" in split["student_encoder_state_dict"]

    restored = cio.rsl_rl_split_to_jeplo(split)
    assert restored == policy_sd


def test_classify_and_extract_both_formats():
    policy_sd = dict(v1_policy_shapes())
    estimator_sd = dict(estimator_shapes())
    cts = {
        "model_state_dict": policy_sd,
        "estimator_state_dict": estimator_sd,
        "student_encoder_optimizer_state_dict": {},
        "iter": 16199,
    }
    teacher = {"model_state_dict": {k: v for k, v in policy_sd.items() if not k.startswith("student_encoder.")}}
    split = cio.jeplo_policy_to_rsl_rl_split(policy_sd)
    split["iter"] = 3

    assert cio.classify_checkpoint(cts) == cio.JEPLO_FORMAT_CTS
    assert cio.classify_checkpoint(teacher) == cio.JEPLO_FORMAT_TEACHER
    assert cio.classify_checkpoint(split) == cio.RSL_RL_SPLIT
    assert cio.classify_checkpoint({"weird": 1}) == cio.FORMAT_UNKNOWN

    assert cio.extract_policy_state_dict(cts) == policy_sd
    assert cio.extract_policy_state_dict(split) == policy_sd
    assert cio.extract_estimator_state_dict(cts) == estimator_sd
    assert cio.extract_estimator_state_dict(split) is None
    with pytest.raises(cio.CheckpointFormatError):
        cio.extract_policy_state_dict({"weird": 1})


def test_rsl_rl_split_mlp_obs_normalizer_and_distillation_teacher():
    # a bare stock 5.5.1-style split dict (mlp + distribution + obs_normalizer keys)
    split = {
        "actor_state_dict": {
            "mlp.0.weight": (512, 237),
            "mlp.0.bias": (512,),
            "distribution.std_param": (12,),
            "obs_normalizer._mean": (237,),
        },
        "critic_state_dict": {"mlp.0.weight": (512, 845), "mlp.0.bias": (512,)},
    }
    out = cio.rsl_rl_split_to_jeplo(split)
    assert out["actor.0.weight"] == (512, 237)
    assert out["std"] == (12,)
    assert out["actor.obs_normalizer._mean"] == (237,)
    assert out["critic.0.weight"] == (512, 845)

    teacher_only = {
        "teacher_state_dict": {"mlp.0.weight": (512, 237), "distribution.std_param": (12,)},
        "student_state_dict": {},
        "iter": 0,
    }
    assert cio.classify_checkpoint(teacher_only) == cio.RSL_RL_SPLIT
    assert cio.rsl_rl_split_to_jeplo(teacher_only)["actor.0.weight"] == (512, 237)
    assert cio.rsl_rl_split_to_jeplo(teacher_only)["std"] == (12,)


def test_validate_and_assert_state_dict_matches():
    expected = v1_policy_shapes()
    actual = {k: (0,) for k in expected}  # wrong shapes everywhere
    report = cio.validate_state_dict(actual, expected)
    assert not report["ok"]
    assert len(report["shape_mismatches"]) == len(expected)
    with pytest.raises(cio.CheckpointShapeError, match="shape mismatches"):
        cio.assert_state_dict_matches(actual, expected)

    exact = dict(expected)
    report = cio.validate_state_dict(exact, expected)
    assert report["ok"] is True
    cio.assert_state_dict_matches(exact, expected)

    missing = dict(expected)
    del missing["std"]
    report = cio.validate_state_dict(missing, expected)
    assert report["missing"] == ["std"]
    with pytest.raises(cio.CheckpointShapeError, match="missing 1"):
        cio.assert_state_dict_matches(missing, expected)

    extra = dict(expected)
    extra["mystery.weight"] = (2,)
    report = cio.validate_state_dict(extra, expected)
    assert report["unexpected"] == ["mystery.weight"]


def test_shape_of_accepts_objects_with_shape():
    class FakeTensor:
        def __init__(self, shape):
            self.shape = shape

    assert cio.shape_of(FakeTensor((4, 5))) == (4, 5)
    assert cio.shape_of(()) == ()
    assert cio.shape_of([2, 3]) == (2, 3)
    with pytest.raises(TypeError):
        cio.shape_of("nope")


def test_all_rl_port_modules_compile_without_torch():
    files = sorted(p for p in RL_DIR.glob("*.py"))
    assert files, "no RL port modules found"
    for path in files:
        py_compile.compile(str(path), doraise=True)
        ast.parse(path.read_text(encoding="utf-8"))
