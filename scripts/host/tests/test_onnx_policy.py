"""The ONNX actor adapter: observation layout, batch shape, and the loud refusal on a width mismatch."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.host.onnx_policy import OnnxVecPolicy


class FakeInput:
    def __init__(self, name="obs", shape=(1, 235)):
        self.name = name
        self.shape = shape


class FakeSession:
    def __init__(self, actions=None, shape=(1, 235)):
        self._input = FakeInput(shape=shape)
        self._actions = np.zeros((1, 12), dtype=np.float32) if actions is None else actions
        self.feeds: list[np.ndarray] = []

    def get_inputs(self):
        return [self._input]

    def run(self, _outputs, feeds):
        self.feeds.append(feeds[self._input.name])
        return [self._actions]


def test_a_mapping_feeds_the_policy_group_only():
    session = FakeSession()
    policy = OnnxVecPolicy("unused.onnx", session=session, obs_group="policy")
    obs = {"policy": np.arange(235, dtype=np.float32), "critic": np.zeros(99, dtype=np.float32)}
    actions = policy.run(obs)
    assert tuple(actions.shape) == (1, 12)
    assert session.feeds[0].shape == (1, 235)
    assert np.allclose(session.feeds[0][0, :3], [0.0, 1.0, 2.0])


def test_a_bare_tensor_is_fed_as_is():
    session = FakeSession()
    policy = OnnxVecPolicy("unused.onnx", session=session)
    policy.run(np.full(235, 0.5, dtype=np.float32))
    assert np.allclose(session.feeds[0], 0.5)


def test_a_width_mismatch_is_refused_before_inference():
    session = FakeSession()
    policy = OnnxVecPolicy("unused.onnx", session=session)
    with pytest.raises(ValueError, match="expects 235"):
        policy.run(np.zeros(233, dtype=np.float32))
    assert session.feeds == []


def test_the_action_width_comes_from_the_graph():
    session = FakeSession(actions=np.arange(12, dtype=np.float32).reshape(1, 12))
    policy = OnnxVecPolicy("unused.onnx", session=session)
    actions = policy.run(np.zeros(235, dtype=np.float32))
    assert np.allclose(actions.reshape(-1), np.arange(12))
