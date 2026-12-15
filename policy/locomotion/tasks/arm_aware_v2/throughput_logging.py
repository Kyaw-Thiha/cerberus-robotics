"""Write the first-window env-steps/second throughput JSON (pure python, no torch/Isaac).

``ThroughputLogger`` is fed the cumulative env-steps count by the training/eval vector-env wrapper;
once the measurement window (default 5 minutes, from the YAML ``runbook.measure_throughput_minutes``)
has elapsed it atomically writes the JSON consumed by ``throughput_projection.py``. Injecting ``clock``
makes the window testable on CPU.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path


class ThroughputLogger:
    """Track env-steps/second and write it once after ``window_s`` seconds."""

    def __init__(
        self,
        path: str | Path,
        *,
        window_s: float,
        num_envs: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        if float(window_s) <= 0.0:
            raise ValueError(f"window_s must be > 0, got {window_s}")
        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        self.path = Path(path)
        self.window_s = float(window_s)
        self.num_envs = int(num_envs)
        self._clock = clock
        self._start = float(clock())
        self._env_steps = 0
        self._written: dict | None = None

    @property
    def written(self) -> bool:
        return self._written is not None

    @property
    def result(self) -> dict | None:
        return self._written

    def update(self, env_steps_increment: int) -> dict | None:
        """Record one vector-env step (``num_envs`` env-steps); write once at/after the window."""
        if int(env_steps_increment) < 0:
            raise ValueError("env_steps increment must be >= 0")
        self._env_steps += int(env_steps_increment)
        if self._written is not None:
            return None
        elapsed = float(self._clock()) - self._start
        if elapsed >= self.window_s:
            return self._write(elapsed)
        return None

    def finalize(self) -> dict | None:
        """Write the payload if the window elapsed at shutdown; never divides by a zero elapsed time."""
        if self._written is not None:
            return self._written
        elapsed = float(self._clock()) - self._start
        if elapsed <= 0.0:
            return None
        return self._write(elapsed)

    def _write(self, elapsed_s: float) -> dict:
        if elapsed_s <= 0.0:
            raise ValueError("cannot measure throughput over a non-positive elapsed time")
        payload = {
            "schema": "cerberus.arm_aware_v2.throughput/1",
            "label": "MEASURED",
            "wall_clock_s": elapsed_s,
            "window_s": self.window_s,
            "num_envs": self.num_envs,
            "env_steps": self._env_steps,
            "env_steps_per_second": self._env_steps / elapsed_s,
            "note": "window covers the first >= configured measurement window of the run (including env resets)",
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)
        self._written = payload
        print(f"[throughput] wrote {self.path}: {payload['env_steps_per_second']:.1f} env-steps/s "
              f"(num_envs={payload['num_envs']}, elapsed={elapsed_s:.1f}s)", flush=True)
        return payload


__all__ = ["ThroughputLogger"]
