"""Isaac Lab environment-config stub for the articulated_open skill.

The six task variants share one predicate; build their env configs from the pinned
Isaac-Open-Drawer-Franka / DoorMan-style task once the articulation audit supplies the object
ranges. Keep isaaclab imports lazy inside the builder.
"""

from __future__ import annotations

from typing import Any


def make_env_cfg(task: str = "drawer", *args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError(
        "articulated_open env_cfg.py is a stub: implement the task builder for "
        f"task {task!r} (lazy isaaclab import), reusing the pinned Lab articulations and the "
        "articulation-audit ranges once available."
    )
