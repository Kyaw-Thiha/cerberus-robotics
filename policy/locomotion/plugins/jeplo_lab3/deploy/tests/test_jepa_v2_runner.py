"""CPU tests for the arm-aware v2 (62-D frame, 620-D history) LegPolicyRunner path."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from deploy import jepa_encoder_infer as je


def _obs():
    joint_pos = {name: je.DEFAULT_JOINT_POS[name] for name in je.JOINT_ORDER}
    joint_vel = {name: 0.0 for name in je.JOINT_ORDER}
    arm_default = {name: 0.1 * i for i, name in enumerate(je.ARM_JOINT_NAMES)}
    arm_pos = {name: arm_default[name] + 0.01 * i for i, name in enumerate(je.ARM_JOINT_NAMES)}
    arm_vel = {name: 0.2 * i for i, name in enumerate(je.ARM_JOINT_NAMES)}
    return {
        "base_ang_vel": np.zeros(3, dtype=np.float32),
        "projected_gravity": np.array([0.0, 0.0, -1.0], dtype=np.float32),
        "command": {"vx": 0.6, "vy": 0.0, "wz": 0.0},
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "arm_joint_pos": arm_pos,
        "arm_joint_vel": arm_vel,
        "dcpc": np.array([0.1, 0.0, 0.0, 0.1, 0.25], dtype=np.float32),
        "depth": np.full((je.DEPTH_H, je.DEPTH_W), 0.5, dtype=np.float32),
    }, arm_default


class _V2Sessions:
    def __init__(self):
        self.encoder_feeds = []
        self.actor_feeds = []

        def encoder_fn(feeds):
            assert feeds["prop_hist"].shape == (1, je.HISTORY_DIM_V2)
            self.encoder_feeds.append({k: v.copy() for k, v in feeds.items()})
            feature = np.full((1, je.FEATURE_DIM), 0.25, dtype=np.float32)
            return {"feature": feature, "hidden_out": feeds["hidden_in"] + 1.0}

        def actor_fn(feeds):
            assert feeds["proprio_hist"].shape == (1, je.HISTORY_DIM_V2)
            self.actor_feeds.append({k: v.copy() for k, v in feeds.items()})
            return {"actions": np.zeros((1, 12), dtype=np.float32)}

        self.encoder = je.NumpySession(encoder_fn)
        self.actor = je.NumpySession(actor_fn)


def test_build_arm_extra_layout_and_scales():
    obs, arm_default = _obs()
    block = je.build_arm_extra(obs, arm_default_joint_pos=arm_default)
    assert block.shape == (17,) and block.dtype == np.float32
    np.testing.assert_allclose(block[:6], 0.01 * np.arange(6), atol=1e-6)
    np.testing.assert_allclose(block[6:12], 0.2 * np.arange(6), atol=1e-6)
    np.testing.assert_allclose(block[12:17], obs["dcpc"], atol=1e-6)

    # Missing arm fields default to zeros (allows contract-only smoke tests).
    base_only = {k: v for k, v in obs.items() if k not in ("arm_joint_pos", "arm_joint_vel", "dcpc")}
    block0 = je.build_arm_extra(base_only)
    assert block0.shape == (17,)
    np.testing.assert_allclose(block0, 0.0)
    assert len(je.arm_extra_labels()) == 17


def test_v2_runner_620_history_and_62_frame():
    obs, arm_default = _obs()
    sessions = _V2Sessions()
    runner = je.LegPolicyRunner(
        sessions.encoder,
        sessions.actor,
        arm_aware=True,
        arm_default_joint_pos=arm_default,
    )
    result = runner.act(obs)
    assert result["proprio_frame"].shape == (62,)
    assert result["proprio_hist"].shape == (1, 620)
    assert sessions.encoder_feeds[0]["prop_hist"].shape == (1, 620)
    assert sessions.actor_feeds[0]["proprio_hist"].shape == (1, 620)
    np.testing.assert_allclose(result["proprio_hist"][0, :45], result["proprio_frame"][:45], atol=0.0)
    np.testing.assert_allclose(result["proprio_hist"][0, 45:62], result["proprio_frame"][45:62], atol=0.0)
    np.testing.assert_allclose(result["proprio_hist"][0, 62:], 0.0, atol=0.0)
    assert np.isfinite(result["actions"]).all()


class _FakeIO:
    def __init__(self, name, shape):
        self.name = name
        self.shape = list(shape)


class _FakeSession:
    def __init__(self, inputs, outputs):
        self._inputs = [_FakeIO(k, v) for k, v in inputs.items()]
        self._outputs = [_FakeIO(k, v) for k, v in outputs.items()]

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs


def test_validate_onnx_contract_arm_aware_requires_620():
    enc_in = {
        "prop_hist": (1, 620),
        "depth_stack": (1, 2, 25, 60),
        "hidden_in": (1, 512),
    }
    enc_out = {"feature": (1, 512), "hidden_out": (1, 512), "depth_latent": (1, 64), "prop_hist_latent": (1, 32)}
    pol_in = {"proprio_hist": (1, 620), "high_feat": (1, 512)}
    pol_out = {"actions": (1, 12)}
    enc = _FakeSession(enc_in, enc_out)
    pol = _FakeSession(pol_in, pol_out)
    contract = je.validate_onnx_contract(enc, pol, arm_aware=True)
    assert contract["policy_inputs"]["proprio_hist"] == [1, 620]

    # Same sessions must fail the v1 contract (450).
    import pytest

    with pytest.raises(ValueError, match="unexpected sensor_estimator inputs"):
        je.validate_onnx_contract(enc, pol, arm_aware=False)
