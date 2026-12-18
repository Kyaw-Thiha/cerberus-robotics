"""CPU tests for the frozen leg-policy bridge with NumpySession fakes (no onnxruntime)."""

from __future__ import annotations

import numpy as np
import pytest

from policy.manipulation.skills.articulated_open import leg_bridge as lb


def _sessions_factory():
    je, _ = lb._import_deploy()
    calls = {"encoder": 0, "actor": 0}

    def encoder_fn(feeds):
        calls["encoder"] += 1
        assert feeds["prop_hist"].shape == (1, je.HISTORY_DIM_V2)
        assert feeds["depth_stack"].shape == (1, je.DEPTH_STACK, je.DEPTH_H, je.DEPTH_W)
        return {
            "feature": np.full((1, je.FEATURE_DIM), 0.25, dtype=np.float32),
            "hidden_out": feeds["hidden_in"] + 1.0,
        }

    def actor_fn(feeds):
        calls["actor"] += 1
        assert feeds["proprio_hist"].shape == (1, je.HISTORY_DIM_V2)
        return {"actions": np.full((1, 12), 0.1, dtype=np.float32)}

    return je.NumpySession(encoder_fn), je.NumpySession(actor_fn), calls


def _obs(je):
    return lb.leg_observation(
        base_ang_vel=[0.0, 0.0, 0.0],
        projected_gravity=[0.0, 0.0, -1.0],
        command_xyz=[0.5, 0.0, 0.1],
        leg_pos={n: je.DEFAULT_JOINT_POS[n] for n in je.JOINT_ORDER},
        leg_vel={n: 0.0 for n in je.JOINT_ORDER},
        arm_pos={n: 0.1 for n in je.ARM_JOINT_NAMES},
        arm_vel={n: 0.0 for n in je.ARM_JOINT_NAMES},
        dcpc=[0.1, 0.0, 0.0, 0.1, 0.25],
        depth=np.full((je.DEPTH_H, je.DEPTH_W), 0.5, dtype=np.float32),
    )


def test_frozen_leg_bridge_runs_per_env_runners_and_resets():
    je, _ = lb._import_deploy()
    factory_box = {}

    def factory():
        enc, act, calls = _sessions_factory()
        factory_box["calls"] = calls
        return enc, act

    bridge = lb.FrozenLegBridge(None, 2, seed=5, sessions_factory=factory)
    obs = _obs(je)
    targets = bridge.act_many([obs, obs])
    assert targets.shape == (2, 12) and np.isfinite(targets).all()
    assert bridge.actor_calls == 2
    # encoder runs on step 0 for each env (every 5th step)
    assert bridge.estimator_calls == 2
    # joint target = default + 0.25 * raw action (0.1)
    names = list(je.JOINT_ORDER)
    idx = names.index("FL_hip_joint")
    assert targets[0, idx] == pytest.approx(
        je.DEFAULT_JOINT_POS["FL_hip_joint"] + je.ACTION_SCALE * 0.1, abs=1e-5
    )

    bridge.reset([0])
    bridge.act(1, obs)
    bridge.act(0, obs)
    assert bridge.actor_calls == 4  # reset does not touch the other env's runner

    depth = bridge.update_depth(
        0, np.array([[0.0, 0.0, -0.5], [0.1, -0.9, -0.5]]), [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 0
    )
    assert depth.shape == (je.DEPTH_H, je.DEPTH_W)
