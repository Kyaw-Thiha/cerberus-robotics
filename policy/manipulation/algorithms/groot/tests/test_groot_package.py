"""Package-local contract test for the groot adapter."""

from __future__ import annotations

from policy.manipulation.algorithms.groot import GrootAlgorithm
from policy.manipulation.datasets.schema import REQUIRED_FIELDS


def test_groot_adapter_name_and_config():
    algo = GrootAlgorithm()
    assert algo.name == "groot"
    assert algo.required_dataset_fields() == REQUIRED_FIELDS
    assert algo.describe()["name"] == "groot"
    assert callable(algo.build_eval_policy("ckpt"))
