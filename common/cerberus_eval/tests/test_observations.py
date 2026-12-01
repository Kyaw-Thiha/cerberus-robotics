"""The nested-observation bug, pinned down as a test.

Session 17 D: ``observation_manager.compute()`` returns a group dict, sometimes with a term dict inside, and code that
called ``.clone()``/``.reshape()`` on it died on the FIRST observation while ``SimulationApp.close()`` swallowed the
traceback. These tests use plain lists (no torch, no Isaac) to prove the flatten handles every shape by NAME order.
"""

from __future__ import annotations

import pytest


def test_flat_tensor_passes_through():
    from common.cerberus_eval.observations import flatten_observation

    obs = [[1.0, 2.0, 3.0]]
    out = flatten_observation(obs, num_envs=1)
    assert list(out[0]) == [1.0, 2.0, 3.0]


def test_group_dict_is_unwrapped():
    from common.cerberus_eval.observations import flatten_observation

    obs = {"policy": [0.5, 0.4], "critic": [9.0, 9.0]}
    out = flatten_observation(obs, num_envs=1)
    assert list(out[0]) == [0.5, 0.4], "only the policy group belongs in the policy vector"


def test_nested_term_dict_is_concatenated_in_declared_order_not_dict_order():
    """The bug under test: a term dict, where insertion order is NOT the trained order."""
    from common.cerberus_eval.observations import flatten_observation

    obs = {"policy": {"velocity_commands": [0.6, 0.0, 0.0], "base_ang_vel": [1.0, 2.0, 3.0]}}
    declared = ["base_ang_vel", "velocity_commands"]  # trained order: ang vel first
    out = flatten_observation(obs, terms=declared, num_envs=1)
    assert list(out[0]) == [1.0, 2.0, 3.0, 0.6, 0.0, 0.0]
    # term order by NAME: the command block now sits where the spec says, not where the dict happened to put it
    assert out[0][-3:].tolist() == [0.6, 0.0, 0.0]


def test_unknown_term_name_is_skipped_not_misordered():
    from common.cerberus_eval.observations import flatten_observation

    obs = {"policy": {"a": [1.0], "b": [2.0]}}
    out = flatten_observation(obs, terms=["b", "missing", "a"], num_envs=1)
    assert list(out[0]) == [2.0, 1.0]


def test_multi_env_rows_keep_the_row_axis():
    from common.cerberus_eval.observations import flatten_observation

    obs = {"policy": {"a": [[1.0], [10.0]], "b": [[2.0], [20.0]]}}
    out = flatten_observation(obs, terms=["a", "b"], num_envs=2)
    assert out.shape[0] == 2
    assert out[0].tolist() == [1.0, 2.0]
    assert out[1].tolist() == [10.0, 20.0]


def test_empty_observation_raises_a_clear_error():
    from common.cerberus_eval.observations import flatten_observation

    with pytest.raises(TypeError, match="no terms"):
        flatten_observation({"policy": {}}, num_envs=1)
