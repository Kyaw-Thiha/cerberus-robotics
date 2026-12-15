"""Package-local contract test for the diffusion_policy adapter."""

from __future__ import annotations

from policy.manipulation.algorithms.diffusion_policy import DiffusionPolicyAlgorithm
from policy.manipulation.datasets.schema import REQUIRED_FIELDS


def test_diffusion_policy_adapter_name_and_config():
    algo = DiffusionPolicyAlgorithm()
    assert algo.name == "diffusion_policy"
    assert algo.required_dataset_fields() == REQUIRED_FIELDS
    assert algo.describe()["name"] == "diffusion_policy"
    assert callable(algo.build_eval_policy("ckpt"))
