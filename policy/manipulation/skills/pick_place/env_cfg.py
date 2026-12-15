"""Isaac Lab environment-config stub for the pick_place skill.

Reuse policy/manipulation/go2_arx5_stack/env_cfg.py (W2a table scene) or the Arena kitchen
embodiment rather than duplicating the robot setup. Heavy imports must stay lazy.
"""

from __future__ import annotations

from typing import Any


def make_env_cfg(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError(
        "pick_place env_cfg.py is a stub: build the skill env from "
        "policy/manipulation/go2_arx5_stack/env_cfg.py or common/cerberus_worlds/arena_assets/"
        "go2_arx5_embodiment.py, lazily importing isaaclab inside the builder."
    )
