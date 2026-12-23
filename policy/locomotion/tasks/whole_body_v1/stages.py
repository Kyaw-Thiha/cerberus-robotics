"""Stage definitions and the serialisable stage clock."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

STAGES: tuple[str, ...] = ("short", "slow", "reach", "full")


def stage_spec(cfg: Mapping[str, Any], stage: str) -> Mapping[str, Any]:
    """Named stage block from the config."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    return cfg["stages"][stage]


def long_start(cfg: Mapping[str, Any]) -> str:
    """First stage of a long run: ``stages.long_start`` when set, else ``slow``."""
    stage = str(cfg["stages"].get("long_start", "slow"))
    if stage not in STAGES:
        raise ValueError(f"unknown stages.long_start {stage!r}; expected one of {STAGES}")
    return stage


def disturbances_allowed(
    cfg: Mapping[str, Any],
    stage: str,
    elapsed_s: float,
    time_budget_s: float | None = None,
) -> bool:
    """True only in the full stage once elapsed >= the configured fraction of the run budget."""
    if stage != "full" or time_budget_s is None or time_budget_s <= 0.0:
        return False
    fraction = float(cfg["stages"]["full_disturbance_start_fraction"])
    return float(elapsed_s) >= fraction * float(time_budget_s)


class StageClock:
    """Pure-python stage progression clock, serialisable to a dict."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        stage: str = "short",
        elapsed_stage_s: float = 0.0,
        elapsed_total_s: float = 0.0,
        time_budget_s: float | None = None,
    ) -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
        if elapsed_stage_s < 0.0 or elapsed_total_s < 0.0:
            raise ValueError("elapsed times must be non-negative")
        self._cfg = cfg
        self._stage = stage
        self._elapsed_stage_s = float(elapsed_stage_s)
        self._elapsed_total_s = float(elapsed_total_s)
        self._time_budget_s = None if time_budget_s is None else float(time_budget_s)

    @property
    def cfg(self) -> Mapping[str, Any]:
        return self._cfg

    @property
    def stage(self) -> str:
        return self._stage

    @property
    def elapsed_stage_s(self) -> float:
        return self._elapsed_stage_s

    @property
    def elapsed_total_s(self) -> float:
        return self._elapsed_total_s

    @property
    def time_budget_s(self) -> float | None:
        return self._time_budget_s

    def _advance(self) -> bool:
        index = STAGES.index(self._stage)
        if index >= len(STAGES) - 1:
            return False
        self._stage = STAGES[index + 1]
        self._elapsed_stage_s = 0.0
        return True

    def step(self, dt_s: float) -> bool:
        """Advance time; returns True when the stage advanced."""
        if dt_s < 0.0:
            raise ValueError("dt_s must be non-negative")
        self._elapsed_stage_s += float(dt_s)
        self._elapsed_total_s += float(dt_s)
        max_time_s = float(self._cfg["stages"]["max_stage_time_h"]) * 3600.0
        if self.stage != STAGES[-1] and self._elapsed_stage_s >= max_time_s:
            return self._advance()
        return False

    def observe_quick_test(self, no_fall_rates: Sequence[float] | Mapping[str, float]) -> bool:
        """Advance when the three no-fall rates are all >= the configured threshold; returns True if advanced."""
        if isinstance(no_fall_rates, Mapping):
            rates = [float(v) for v in no_fall_rates.values()]
        else:
            rates = [float(v) for v in no_fall_rates]
        if len(rates) != 3:
            raise ValueError(f"quick test expects three no-fall rates, got {len(rates)}")
        threshold = float(self._cfg["stages"]["advance_no_fall_rate"])
        if all(rate >= threshold for rate in rates):
            return self._advance()
        return False

    def disturbances_allowed(self) -> bool:
        """Whether pushes and hand forces are active now."""
        return disturbances_allowed(self._cfg, self._stage, self._elapsed_total_s, self._time_budget_s)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable state."""
        return {
            "stage": self._stage,
            "elapsed_stage_s": self._elapsed_stage_s,
            "elapsed_total_s": self._elapsed_total_s,
            "time_budget_s": self._time_budget_s,
        }

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any], data: Mapping[str, Any]) -> StageClock:
        """Rebuild from :meth:`to_dict`."""
        return cls(
            cfg,
            stage=str(data["stage"]),
            elapsed_stage_s=float(data["elapsed_stage_s"]),
            elapsed_total_s=float(data["elapsed_total_s"]),
            time_budget_s=None if data.get("time_budget_s") is None else float(data["time_budget_s"]),
        )


__all__ = ["STAGES", "StageClock", "disturbances_allowed", "long_start", "stage_spec"]
