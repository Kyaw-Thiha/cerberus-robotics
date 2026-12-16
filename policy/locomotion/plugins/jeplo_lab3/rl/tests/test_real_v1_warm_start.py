"""venv_cpu test: real JEPLO v1 checkpoint -> arm-aware v2 warm-start expansion (1051/69 layout).

Requires torch/rsl_rl/lejepa (skips cleanly in the default env) and the real v1 checkpoint at the
main checkout path ``cerberus-robotics/outputs/scratch/s12/b/jeplo/ckpt_model_16199.pt`` (or
``JEPLO_V1_CHECKPOINT``). It verifies:

1. strict load of the real v1 checkpoint into the v1-layout (845/50) ActorCriticTeacherCTS +
   JepaEstimatorSensorSS;
2. first-layer expansion into the NEW arm-aware layout (1051 total, privileged 69 = 50 base +
   17 arm + 2 arm-contact, history 620, critic proprio 62): the 19 JEPLO-order contact-force
   slots keep their positions (Head links zero-padded in the env), the new 2 arm-contact
   columns and all other new arm columns get exactly zero weights, and strict load into the
   v2-layout models;
3. actor and critic outputs on old-layout inputs (new columns zero) match the v1 model to a
   stated tolerance: ``atol=rtol=1e-5`` (measured on this checkpoint: actor ~3.3e-6,
   critic ~4.1e-6; estimator feature ~6.7e-7). Weight expansion itself is exact (columns are
   copied bit-exact; new columns are exactly 0.0), while torch forward outputs are equal only
   to float tolerance because reduction order changes with the wider first layer.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")
pytest.importorskip("lejepa")

from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout, jeplo_v1_layout
from policy.locomotion.jeplo_layout.weight_expansion import (
    arm_aware_expansion_specs,
    first_layer_column_map,
    remap_state_dict_arrays,
)
from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io
from policy.locomotion.plugins.jeplo_lab3.rl import config as rl_config
from policy.locomotion.plugins.jeplo_lab3.rl.actor_critic_teacher_cts import (
    ActorCriticTeacherCTS,
)
from policy.locomotion.plugins.jeplo_lab3.rl.jepa_estimator_sensor_ss import (
    JepaEstimatorSensorSS,
)

_REPO = Path(__file__).resolve().parents[6]
_MAIN_CHECKOUT = _REPO.parent / "cerberus-robotics"
_REAL_V1 = _MAIN_CHECKOUT / "outputs" / "scratch" / "s12" / "b" / "jeplo" / "ckpt_model_16199.pt"
TOLERANCE = 1e-5


def _checkpoint_path() -> Path:
    override = os.environ.get("JEPLO_V1_CHECKPOINT")
    path = Path(override) if override else _REAL_V1
    if not path.is_file():
        pytest.skip(f"real v1 checkpoint not present: {path} (set JEPLO_V1_CHECKPOINT)")
    return path


def _shapes(layout, cfg):
    policy_cfg = cfg["policy"]
    est_cfg = cfg["estimator"]
    pshapes = checkpoint_io.expected_jeplo_policy_shapes(
        actor_input_dim=layout.teacher_actor_input_dim,
        critic_input_dim=layout.critic_input_dim,
        proprio_hist_dim=layout.proprio_hist_dim,
        height_scan_dim=layout.height_scan_dim,
        priv_dim=layout.priv_dim,
        jepa_feature_dim=layout.jepa_feature_dim,
        num_actions=12,
        actor_hidden_dims=tuple(policy_cfg["actor_hidden_dims"]),
        critic_hidden_dims=tuple(policy_cfg["critic_hidden_dims"]),
        noise_std_key=str(policy_cfg.get("noise_std_key", "std")),
    )
    eshapes = checkpoint_io.expected_jeplo_estimator_shapes(
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=int(est_cfg["num_depth_channels"]),
        action_hist_dim=12 * int(est_cfg["update_interval"]),
        sigreg_knots=int(est_cfg["sigreg_knots"]),
    )
    return pshapes, eshapes


def _make_models(layout, cfg):
    policy_cfg = cfg["policy"]
    est_cfg = cfg["estimator"]
    policy = ActorCriticTeacherCTS(
        num_actions=12,
        layout=layout,
        jepa_feature_dim=int(policy_cfg["jepa_feature_dim"]),
        actor_hidden_dims=tuple(int(v) for v in policy_cfg["actor_hidden_dims"]),
        critic_hidden_dims=tuple(int(v) for v in policy_cfg["critic_hidden_dims"]),
        init_noise_std=float(policy_cfg["init_noise_std"]),
    )
    estimator = JepaEstimatorSensorSS(
        temporal_steps=layout.history_length,
        num_one_step_obs=layout.frame_dim,
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=int(est_cfg["num_depth_channels"]),
        action_hist_dim=12 * int(est_cfg["update_interval"]),
        sigreg_num_slices=int(est_cfg["sigreg_num_slices"]),
        sigreg_coef=float(est_cfg["sigreg_coef"]),
    )
    return policy, estimator


def _to_numpy(state_dict):
    return {
        k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v))
        for k, v in state_dict.items()
    }


def _flat_observation_columns(layout):
    return (
        layout.proprio_history_columns().columns
        + layout.height_scan_columns().columns
        + layout.privileged_columns().columns
        + layout.critic_proprio_columns().columns
    )


def _embed_flat_obs(old_obs, old_layout, new_layout):
    old_cols = _flat_observation_columns(old_layout)
    new_cols = _flat_observation_columns(new_layout)
    assert len(old_cols) == old_layout.total_obs_dim
    assert len(new_cols) == new_layout.total_obs_dim
    new_index = {tag: i for i, tag in enumerate(new_cols)}
    missing = [tag for tag in old_cols if tag not in new_index]
    assert not missing, f"old tags missing from new layout: {missing[:5]}"
    new_obs = torch.zeros(old_obs.shape[0], new_layout.total_obs_dim, dtype=old_obs.dtype)
    for old_i, tag in enumerate(old_cols):
        new_obs[:, new_index[tag]] = old_obs[:, old_i]
    return new_obs


def _assert_expanded_columns_exact_and_new_zero(old_w, new_w, old_cols, new_cols):
    mapping = first_layer_column_map(old_cols, new_cols)
    for old_i, new_i in mapping.items():
        np.testing.assert_array_equal(new_w[:, new_i], old_w[:, old_i])
    matched_new = set(mapping.values())
    new_only = [i for i in range(new_cols.dim) if i not in matched_new]
    assert len(new_only) == new_cols.dim - old_cols.dim
    assert np.all(new_w[:, new_only] == 0.0)
    return new_only


def test_real_v1_checkpoint_strict_load_expand_and_output_tolerance():
    ckpt_path = _checkpoint_path()
    cfg = rl_config.load_config()
    old_layout = jeplo_v1_layout()
    new_layout = arm_aware_layout()
    assert old_layout.total_obs_dim == 845 and old_layout.priv_dim == 50
    assert new_layout.frame_dim == 62 and new_layout.proprio_hist_dim == 620
    assert new_layout.priv_dim == 69 and new_layout.total_obs_dim == 1051

    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert checkpoint_io.classify_checkpoint(loaded) == checkpoint_io.JEPLO_FORMAT_CTS
    # Real v1 checkpoint facts.
    assert int(loaded["completed_iterations"]) == 16200
    assert int(loaded["iter"]) == 16199
    assert "curriculum_state" in loaded
    policy_sd = checkpoint_io.extract_policy_state_dict(loaded)
    estimator_sd = checkpoint_io.extract_estimator_state_dict(loaded)
    assert estimator_sd is not None

    old_pshapes, old_eshapes = _shapes(old_layout, cfg)
    new_pshapes, new_eshapes = _shapes(new_layout, cfg)
    assert checkpoint_io.validate_state_dict(policy_sd, old_pshapes)["ok"]
    assert checkpoint_io.validate_state_dict(estimator_sd, old_eshapes)["ok"]
    assert policy_sd["actor.0.weight"].shape == (512, 237)
    assert policy_sd["critic.0.weight"].shape == (512, 845)
    assert policy_sd["priv_encoder.0.weight"].shape == (256, 50)

    # 1) strict load of the real v1 checkpoint into the v1-layout model
    policy_v1, estimator_v1 = _make_models(old_layout, cfg)
    policy_v1.load_state_dict(policy_sd, strict=True)
    estimator_v1.load_state_dict(estimator_sd, strict=True)

    # Plan + expand into the NEW v2 layout (1051 total / privileged 69)
    plan = checkpoint_io.plan_layout_warm_start(
        policy_sd,
        estimator_sd,
        old_policy_shapes=old_pshapes,
        new_policy_shapes=new_pshapes,
        old_estimator_shapes=old_eshapes,
        new_estimator_shapes=new_eshapes,
    )
    assert plan["mode"] == "expand"
    assert set(plan["expanded_keys"]) == {
        "actor.0.weight",
        "critic.0.weight",
        "proprio_hist_encoder.0.weight",
        "priv_encoder.0.weight",
        "student_encoder.proprio_encoder.0.weight",
    }
    assert plan["expanded_estimator_keys"] == ["prop_hist_encoder.0.weight"]

    specs = arm_aware_expansion_specs(old_layout, new_layout)
    policy_arrays = _to_numpy(policy_sd)
    estimator_arrays = _to_numpy(estimator_sd)
    expanded_policy, expanded_keys = remap_state_dict_arrays(
        policy_arrays, {k: spec for k, spec in specs.items() if k in policy_arrays}
    )
    expanded_estimator, expanded_est_keys = remap_state_dict_arrays(
        estimator_arrays, {k: spec for k, spec in specs.items() if k in estimator_arrays}
    )
    assert set(expanded_keys) == set(plan["expanded_keys"])
    assert expanded_est_keys == ["prop_hist_encoder.0.weight"]
    assert expanded_policy["actor.0.weight"].shape == (512, 254)
    assert expanded_policy["critic.0.weight"].shape == (512, 1051)
    assert expanded_policy["priv_encoder.0.weight"].shape == (256, 69)
    assert expanded_policy["proprio_hist_encoder.0.weight"].shape == (256, 620)
    assert expanded_policy["student_encoder.proprio_encoder.0.weight"].shape == (512, 620)
    assert expanded_estimator["prop_hist_encoder.0.weight"].shape == (512, 620)
    assert checkpoint_io.validate_state_dict(expanded_policy, new_pshapes)["ok"]
    assert checkpoint_io.validate_state_dict(expanded_estimator, new_eshapes)["ok"]

    # Exact weight checks: old columns copied bit-exact; new columns exactly zero.
    actor_new_cols = _assert_expanded_columns_exact_and_new_zero(
        policy_arrays["actor.0.weight"],
        expanded_policy["actor.0.weight"],
        old_layout.actor_input_columns(),
        new_layout.actor_input_columns(),
    )
    assert len(actor_new_cols) == 17  # current-frame arm pos/vel/DCPC
    critic_new_cols = _assert_expanded_columns_exact_and_new_zero(
        policy_arrays["critic.0.weight"],
        expanded_policy["critic.0.weight"],
        old_layout.critic_input_columns(),
        new_layout.critic_input_columns(),
    )
    # 170 history-arm + 19 privileged (17 arm + 2 arm-contact) + 17 critic-proprio arm
    assert len(critic_new_cols) == 206
    priv_new_cols = _assert_expanded_columns_exact_and_new_zero(
        policy_arrays["priv_encoder.0.weight"],
        expanded_policy["priv_encoder.0.weight"],
        old_layout.priv_encoder_input_columns(),
        new_layout.priv_encoder_input_columns(),
    )
    assert priv_new_cols == list(range(50, 69))
    prop_new_cols = _assert_expanded_columns_exact_and_new_zero(
        policy_arrays["proprio_hist_encoder.0.weight"],
        expanded_policy["proprio_hist_encoder.0.weight"],
        old_layout.proprio_encoder_input_columns(),
        new_layout.proprio_encoder_input_columns(),
    )
    assert len(prop_new_cols) == 170
    student_new_cols = _assert_expanded_columns_exact_and_new_zero(
        policy_arrays["student_encoder.proprio_encoder.0.weight"],
        expanded_policy["student_encoder.proprio_encoder.0.weight"],
        old_layout.proprio_encoder_input_columns(),
        new_layout.proprio_encoder_input_columns(),
    )
    assert len(student_new_cols) == 170
    est_new_cols = _assert_expanded_columns_exact_and_new_zero(
        estimator_arrays["prop_hist_encoder.0.weight"],
        expanded_estimator["prop_hist_encoder.0.weight"],
        old_layout.estimator_prop_hist_columns(),
        new_layout.estimator_prop_hist_columns(),
    )
    assert len(est_new_cols) == 170

    # The 19-slot JEPLO-order contact block keeps its tags/positions; the 2 arm-contact columns
    # are new privileged-only columns (67, 68) followed by zero weight columns.
    old_priv = old_layout.privileged_columns()
    new_priv = new_layout.privileged_columns()
    old_priv_index = old_priv.index()
    new_priv_index = new_priv.index()
    for i in range(19):
        tag = ("priv", "contact_forces", i)
        assert old_priv_index[tag] == new_priv_index[tag] == 13 + i
    arm_contact_tags = [("priv_arm", "arm_contact_forces", 0), ("priv_arm", "arm_contact_forces", 1)]
    assert all(tag in new_priv_index and tag not in old_priv_index for tag in arm_contact_tags)
    assert [new_priv_index[t] for t in arm_contact_tags] == [67, 68]
    assert np.all(expanded_policy["priv_encoder.0.weight"][:, [67, 68]] == 0.0)
    # critic privileged block starts at 620: arm-contact cols are 620+67, 620+68
    old_critic = old_layout.critic_input_columns()
    new_critic = new_layout.critic_input_columns()
    assert new_critic.index()[("priv", "contact_forces", 0)] == 620 + 13
    assert new_critic.index()[arm_contact_tags[0]] == 620 + 67
    assert {new_critic.index()[t] for t in arm_contact_tags} <= set(critic_new_cols)

    # 2) strict load of the expanded state dicts into the v2-layout model
    policy_v2, estimator_v2 = _make_models(new_layout, cfg)
    policy_v2.load_state_dict({k: torch.from_numpy(v) for k, v in expanded_policy.items()}, strict=True)
    estimator_v2.load_state_dict({k: torch.from_numpy(v) for k, v in expanded_estimator.items()}, strict=True)

    # 3) v2 reproduces v1 actor/critic outputs on old-layout inputs with new columns zero
    torch.manual_seed(20261216)
    obs_old = torch.randn(4, old_layout.total_obs_dim)
    obs_new = _embed_flat_obs(obs_old, old_layout, new_layout)
    # New arm columns in obs_new are exactly zero (all new tags never written).
    new_cols = set(_flat_observation_columns(new_layout)) - set(_flat_observation_columns(old_layout))
    new_obs_cols = [i for i, tag in enumerate(_flat_observation_columns(new_layout)) if tag in new_cols]
    assert len(new_obs_cols) == 1051 - 845
    assert obs_new[:, new_obs_cols].abs().max().item() == 0.0

    policy_v1.eval()
    policy_v2.eval()
    estimator_v1.eval()
    estimator_v2.eval()
    with torch.inference_mode():
        actor_v1 = policy_v1.act_inference(obs_old)
        actor_v2 = policy_v2.act_inference(obs_new)
        critic_v1 = policy_v1.evaluate(obs_old)
        critic_v2 = policy_v2.evaluate(obs_new)
        prop_old = policy_v1.extract_student_proprio_hist(obs_old)
        prop_new = policy_v2.extract_student_proprio_hist(obs_new)
        depth = torch.rand(4, 2, 25, 60)
        hidden = torch.zeros(4, estimator_v1.get_hidden_dim())
        feature_v1, _ = estimator_v1(prop_hist=prop_old, depth_stack=depth, hidden=hidden)
        feature_v2, _ = estimator_v2(prop_hist=prop_new, depth_stack=depth, hidden=hidden)

    actor_max_diff = float((actor_v1 - actor_v2).abs().max().item())
    critic_max_diff = float((critic_v1 - critic_v2).abs().max().item())
    feature_max_diff = float((feature_v1 - feature_v2).abs().max().item())
    assert actor_v1.shape == actor_v2.shape == (4, 12)
    assert critic_v1.shape == critic_v2.shape == (4, 1)
    assert torch.allclose(actor_v1, actor_v2, atol=TOLERANCE, rtol=TOLERANCE), (
        f"actor max|diff|={actor_max_diff} exceeds tolerance {TOLERANCE}"
    )
    assert torch.allclose(critic_v1, critic_v2, atol=TOLERANCE, rtol=TOLERANCE), (
        f"critic max|diff|={critic_max_diff} exceeds tolerance {TOLERANCE}"
    )
    assert torch.allclose(feature_v1, feature_v2, atol=TOLERANCE, rtol=TOLERANCE), (
        f"estimator feature max|diff|={feature_max_diff} exceeds tolerance {TOLERANCE}"
    )
