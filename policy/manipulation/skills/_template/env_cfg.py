"""Isaac Lab environment-config stub for a new skill.

Instructions: replace ``make_env_cfg`` with a builder that lazily imports isaaclab/isaaclab_tasks
inside the function (keep this module importable on CPU). Reuse the existing Go2+ARX5 stack env
cfg under policy/manipulation/go2_arx5_stack/ where possible instead of copying robot setup.
"""

from __future__ import annotations

from typing import Any


def make_env_cfg(*args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError(
        "env_cfg.py is a template stub: implement make_env_cfg() by lazily importing the Isaac Lab "
        "task/embodiment config for this skill (see policy/manipulation/go2_arx5_stack/env_cfg.py), "
        "set the skill's env_task_id and success term, and keep heavy imports inside the function."
    )
