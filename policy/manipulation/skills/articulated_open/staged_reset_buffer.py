"""DoorMan-style staged reset buffer for articulated-object RL teachers (arXiv 2512.01061).

Per stage the buffer keeps a rolling FIFO of state snapshots (the env fills an opaque dict of joint
states, object states and root pose) and samples one uniformly with a caller-provided numpy RNG.
The capacity comes from ``teacher.yaml`` (``staged_reset_buffer.capacity_per_stage``), never from
this module. Paper fact used as motivation (from the handoff): with 100 snapshots/stage the teacher
reached all stages in about 1,700 iterations, with 10 it took over 4,000, and with none it failed.

Pure python + numpy: no torch or isaaclab imports.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_TEACHER_CONFIG = Path(__file__).with_name("teacher.yaml")


def load_teacher_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``teacher.yaml`` (default: the sibling file) as a mapping."""
    p = Path(path) if path is not None else DEFAULT_TEACHER_CONFIG
    if not p.is_file():
        raise FileNotFoundError(f"teacher config not found at {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{p}: malformed YAML: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"{p}: teacher config must be a mapping")
    return dict(data)


def capacity_from_config(cfg: Mapping[str, Any]) -> int:
    """Read ``staged_reset_buffer.capacity_per_stage`` from a parsed teacher config."""
    block = cfg.get("staged_reset_buffer")
    if not isinstance(block, Mapping) or "capacity_per_stage" not in block:
        raise ValueError(
            "teacher config is missing staged_reset_buffer.capacity_per_stage"
        )
    value = block["capacity_per_stage"]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"staged_reset_buffer.capacity_per_stage must be a positive integer, got {value!r}"
        )
    return value


def _stage_names_from_config(cfg: Mapping[str, Any], task: str | None) -> tuple[str, ...] | None:
    if task is None:
        return None
    tasks = cfg.get("tasks")
    if not isinstance(tasks, Mapping) or task not in tasks:
        raise ValueError(f"unknown teacher task {task!r}; available: {sorted(tasks or {})}")
    entry = tasks[task]
    if not isinstance(entry, Mapping) or not isinstance(entry.get("stages"), Sequence):
        raise ValueError(f"teacher task {task!r} has no stages list")
    names: list[str] = []
    for stage in entry["stages"]:
        name = stage.get("name") if isinstance(stage, Mapping) else str(stage)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"teacher task {task!r} has a stage without a name")
        names.append(name.strip())
    if len(set(names)) != len(names):
        raise ValueError(f"teacher task {task!r} has duplicate stage names: {names}")
    return tuple(names)


class StagedResetBuffer:
    """One FIFO snapshot buffer per stage with a default-reset fallback."""

    def __init__(
        self,
        capacity_per_stage: int,
        stages: Sequence[str] | None = None,
        default_reset: Any = None,
    ) -> None:
        if (
            isinstance(capacity_per_stage, bool)
            or not isinstance(capacity_per_stage, int)
            or capacity_per_stage <= 0
        ):
            raise ValueError(
                f"capacity_per_stage must be a positive integer, got {capacity_per_stage!r}"
            )
        self.capacity_per_stage = capacity_per_stage
        self.default_reset = default_reset
        if stages is not None:
            names = tuple(str(s).strip() for s in stages)
            if not names or any(not name for name in names) or len(set(names)) != len(names):
                raise ValueError(f"stages must be non-empty unique names, got {stages!r}")
            self.stage_names: tuple[str, ...] | None = names
            self._buffers: dict[str, deque[dict[str, Any]]] = {
                name: deque(maxlen=capacity_per_stage) for name in names
            }
        else:
            self.stage_names = None
            self._buffers = {}
        self._stage_probs: dict[str, float] = {}

    @classmethod
    def from_teacher_yaml(
        cls,
        path: str | Path | None = None,
        *,
        task: str | None = None,
        default_reset: Any = None,
    ) -> StagedResetBuffer:
        """Build a buffer whose capacity (and optional stage names) come from teacher.yaml."""
        cfg = load_teacher_config(path)
        capacity = capacity_from_config(cfg)
        names = _stage_names_from_config(cfg, task)
        return cls(capacity, stages=names, default_reset=default_reset)

    def _buffer(self, stage: str, *, create: bool) -> deque[dict[str, Any]] | None:
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError(f"stage must be a non-empty string, got {stage!r}")
        key = stage.strip()
        if self.stage_names is not None and key not in self._buffers:
            raise ValueError(
                f"unknown stage {key!r}; known stages: {list(self.stage_names)}"
            )
        if key not in self._buffers:
            if not create:
                return None
            self._buffers[key] = deque(maxlen=self.capacity_per_stage)
        return self._buffers[key]

    def add(self, stage: str, snapshot: Mapping[str, Any]) -> None:
        """Append an opaque snapshot dict, evicting the oldest entry FIFO at capacity."""
        if not isinstance(snapshot, Mapping):
            raise TypeError(f"snapshot must be a mapping/dict, got {type(snapshot).__name__}")
        buf = self._buffer(stage, create=True)
        assert buf is not None
        buf.append(dict(snapshot))

    def sample(self, stage: str, rng: np.random.Generator) -> Any:
        """Uniformly sample a snapshot from ``stage``; empty stage returns ``default_reset``."""
        buf = self._buffer(stage, create=False)
        if not buf:
            return self.default_reset
        index = int(rng.integers(0, len(buf)))
        return buf[index]

    def snapshots(self, stage: str) -> list[dict[str, Any]]:
        """Return the current snapshots of ``stage`` oldest-first (copies of the top-level dicts)."""
        buf = self._buffer(stage, create=False)
        if not buf:
            return []
        return [dict(snapshot) for snapshot in buf]

    def count(self, stage: str) -> int:
        buf = self._buffer(stage, create=False)
        return 0 if not buf else len(buf)

    def stage_counts(self) -> dict[str, int]:
        return {name: len(buf) for name, buf in self._buffers.items()}

    @property
    def stage_probs(self) -> dict[str, float]:
        return dict(self._stage_probs)

    def reset_distribution(self, stage_probs: Mapping[str, float]) -> dict[str, float]:
        """Set and normalize the per-stage reset probabilities; returns the normalized mapping."""
        if not isinstance(stage_probs, Mapping):
            raise TypeError("stage_probs must be a mapping of stage name -> probability")
        if not stage_probs:
            self._stage_probs = {}
            return {}
        clean: dict[str, float] = {}
        for stage, value in stage_probs.items():
            if not isinstance(stage, str) or not stage.strip():
                raise ValueError(f"stage names must be non-empty strings, got {stage!r}")
            key = stage.strip()
            if self.stage_names is not None and key not in self._buffers:
                raise ValueError(
                    f"unknown stage {key!r} in reset_distribution; known stages: {list(self.stage_names)}"
                )
            try:
                prob = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"probability for {key!r} must be numeric, got {value!r}") from exc
            if not np.isfinite(prob) or prob < 0.0:
                raise ValueError(f"probability for {key!r} must be finite and >= 0, got {prob!r}")
            clean[key] = prob
        total = float(sum(clean.values()))
        if total <= 0.0:
            raise ValueError("stage_probs must have a positive sum")
        normalized = {stage: prob / total for stage, prob in clean.items()}
        self._stage_probs = normalized
        return dict(normalized)

    def sample_stage(self, rng: np.random.Generator) -> str | None:
        """Sample a stage name from the normalized reset distribution (None if unset)."""
        if not self._stage_probs:
            return None
        names = list(self._stage_probs)
        probs = np.array([self._stage_probs[name] for name in names], dtype=float)
        index = int(rng.choice(len(names), p=probs))
        return names[index]
