"""Expert/data-source slots for this skill.

Data sources are named only; implementations live in policy/manipulation/demo_collection/sources/.
"""

from __future__ import annotations

EXPERT_SOURCES: tuple[str, ...] = ("scripted", "rl_teacher", "mimic", "external")
