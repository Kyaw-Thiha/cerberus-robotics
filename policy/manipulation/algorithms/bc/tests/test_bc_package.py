"""Package-local contract test for the bc adapter."""

from __future__ import annotations

from policy.manipulation.algorithms.bc import BcAlgorithm
from policy.manipulation.datasets.schema import REQUIRED_FIELDS


def test_bc_adapter_name_and_config():
    algo = BcAlgorithm()
    assert algo.name == "bc"
    assert algo.required_dataset_fields() == REQUIRED_FIELDS
    assert algo.describe()["name"] == "bc"
    assert callable(algo.build_eval_policy("ckpt"))
