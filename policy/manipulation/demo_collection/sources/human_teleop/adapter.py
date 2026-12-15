"""Human teleoperation demo source slot (NOT RUN)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from policy.manipulation.demo_collection.sources.base import DemoSource


class HumanTeleopSource(DemoSource):
    name = "human_teleop"
    data_source = "human_teleop"

    def collect(self, skill: str, n: int, seed: int, out_dir: str | Path, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError(
            "human_teleop is a slot only (NOT RUN): no teleop hardware/recorder exists in this repo"
        )
