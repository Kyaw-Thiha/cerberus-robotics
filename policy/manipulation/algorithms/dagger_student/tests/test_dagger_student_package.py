"""Package-local contract test for the dagger_student adapter."""

from __future__ import annotations

from policy.manipulation.algorithms.dagger_student import DaggerStudentAlgorithm
from policy.manipulation.datasets.schema import REQUIRED_FIELDS


def test_dagger_student_adapter_name_and_config():
    algo = DaggerStudentAlgorithm()
    assert algo.name == "dagger_student"
    assert algo.required_dataset_fields() == REQUIRED_FIELDS
    assert algo.describe()["name"] == "dagger_student"
    assert callable(algo.build_eval_policy("ckpt"))
