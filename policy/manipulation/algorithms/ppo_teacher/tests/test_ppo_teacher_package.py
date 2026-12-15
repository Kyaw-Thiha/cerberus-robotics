"""Package-local contract test for the ppo_teacher adapter."""

from __future__ import annotations

from policy.manipulation.algorithms.ppo_teacher import PpoTeacherAlgorithm
from policy.manipulation.datasets.schema import REQUIRED_FIELDS


def test_ppo_teacher_adapter_name_and_config():
    algo = PpoTeacherAlgorithm()
    assert algo.name == "ppo_teacher"
    assert algo.required_dataset_fields() == REQUIRED_FIELDS
    assert algo.describe()["name"] == "ppo_teacher"
    assert callable(algo.build_eval_policy("ckpt"))
