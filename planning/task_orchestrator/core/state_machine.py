"""Level 1: ordered steps, one at a time, retry then skip or stop. No search, no learning.

Steps are plain data (``[{"type": "navigate", "goal": [x, y]}, {"type": "pick", ...}]``) so an LLM can generate them
later. ``handlers`` maps a step type to a callable ``(step) -> bool``; ``navigate`` is the handler of the level below.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

log = logging.getLogger("planning.task")


class TaskStateMachine:
    name = "state_machine"

    def __init__(self, max_retries: int = 2, on_failure: str = "skip",
                 between_tries: Callable[[dict[str, Any], int], None] | None = None):
        if on_failure not in ("skip", "stop"):
            raise ValueError("on_failure must be 'skip' or 'stop'")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.max_retries, self.on_failure, self.between_tries = max_retries, on_failure, between_tries

    def run(self, steps: Sequence[dict[str, Any]], navigate: Callable[[dict[str, Any]], bool],
            handlers: dict[str, Callable[[dict[str, Any]], bool]] | None = None) -> dict[str, Any]:
        table = {"navigate": navigate, **(handlers or {})}
        report: list[dict[str, Any]] = []
        stopped = False
        for idx, step in enumerate(steps):
            kind = step.get("type")
            if stopped:
                report.append({"index": idx, "type": kind, "status": "not_run", "attempts": 0})
                continue
            handler = table.get(kind)
            if handler is None:
                raise KeyError(f"no handler for step type {kind!r}")
            status, attempts = "failed", 0
            for attempt in range(self.max_retries + 1):
                attempts += 1
                if handler(step):
                    status = "succeeded"
                    break
                log.warning("step %d (%s) failed, attempt %d/%d", idx, kind, attempt + 1, self.max_retries + 1)
                if attempt < self.max_retries and self.between_tries is not None:
                    self.between_tries(step, attempt)  # replan or back up before the next try
            report.append({"index": idx, "type": kind, "status": status, "attempts": attempts})
            if status == "failed":
                log.error("step %d (%s) marked failed after %d attempts; %s", idx, kind, attempts, self.on_failure)
                if self.on_failure == "stop":
                    stopped = True
        failed = [r["index"] for r in report if r["status"] == "failed"]
        return {"success": not failed and not stopped, "steps": report, "failed_steps": failed}
