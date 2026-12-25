"""Scripted expert entry point for counter_pick."""

from __future__ import annotations

import numpy as np

from policy.manipulation.skills.object_lift.expert import ObjectLiftExpert, load_expert_config
from policy.manipulation.skills.counter_pick import success as skill_success


def make_expert(seed: int, initial_object_pos: np.ndarray | None = None) -> ObjectLiftExpert:
    return ObjectLiftExpert(
        load_expert_config(),
        skill_success.load_strict_success(),
        seed=seed,
        initial_object_pos=initial_object_pos,
    )
