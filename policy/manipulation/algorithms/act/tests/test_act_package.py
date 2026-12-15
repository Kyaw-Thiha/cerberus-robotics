"""Package-local contract test for the act adapter."""

from __future__ import annotations

from policy.manipulation.algorithms.act import ActAlgorithm
from policy.manipulation.datasets.schema import REQUIRED_FIELDS


def test_act_adapter_name_and_config():
    algo = ActAlgorithm()
    assert algo.name == "act"
    assert algo.required_dataset_fields() == REQUIRED_FIELDS
    assert algo.describe()["name"] == "act"
    assert callable(algo.build_eval_policy("ckpt"))
