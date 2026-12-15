"""Stage definitions and transition logic for the articulated_open RL teacher.

Stage names/descriptions/reward placeholders live in ``teacher.yaml`` (pure data). Entry conditions
are named in YAML and resolved to the callables below, each taking a plain state dict filled by the
env. Recognised state keys (all optional unless the named entry condition needs them):

  ee_at_handle: bool         # approach reached within the env's tolerance
  grasp_acquired: bool       # gripper closed on the handle, or hook engaged
  unlatched: bool            # door latch released / knob turned (door variant only)
  joint_fraction: float      # (joint_pos - joint_lower) / (joint_upper - joint_lower)
  open_threshold: float      # 0.33 from skill.yaml strict_success.open_threshold (env supplies)

Transitions are monotonic: a stage only advances forward when the next stage's entry condition holds
on the current state; no regression to an earlier stage is allowed within an episode.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
    load_teacher_config,
)

State = Mapping[str, Any]
EntryCondition = Callable[[State], bool]


def _always(state: State) -> bool:
    return True


def _ee_at_handle(state: State) -> bool:
    return bool(state.get("ee_at_handle", False))


def _grasp_acquired(state: State) -> bool:
    return bool(state.get("grasp_acquired", False))


def _unlatched(state: State) -> bool:
    return bool(state.get("unlatched", False))


def _reached_open_fraction(state: State) -> bool:
    if "joint_fraction" not in state or "open_threshold" not in state:
        return False
    try:
        fraction = float(state["joint_fraction"])
        threshold = float(state["open_threshold"])
    except (TypeError, ValueError):
        return False
    return fraction >= threshold - 1e-12


ENTRY_CONDITIONS: dict[str, EntryCondition] = {
    "always": _always,
    "ee_at_handle": _ee_at_handle,
    "grasp_acquired": _grasp_acquired,
    "unlatched": _unlatched,
    "reached_open_fraction": _reached_open_fraction,
}

_STAGE_KEYS = frozenset({"name", "description", "entry_condition", "reward_weights"})
_TASK_KEYS = frozenset({"skill", "variant", "stages"})


@dataclass(frozen=True)
class StageDefinition:
    """One stage of an articulated-open task."""

    name: str
    description: str
    entry_condition_name: str
    entry_condition: EntryCondition
    reward_weights: dict[str, Any]


@dataclass(frozen=True)
class StageMachine:
    """Ordered stages for one task variant with monotonic forward transitions."""

    task: str
    variant: str
    stages: tuple[StageDefinition, ...]

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError(f"task {self.task!r} must define at least one stage")

    @property
    def stage_names(self) -> tuple[str, ...]:
        return tuple(stage.name for stage in self.stages)

    def stage_index(self, state: State, current: int = 0) -> int:
        """Return the furthest stage reachable from ``current`` under ``state`` (monotonic)."""
        if isinstance(current, bool) or not isinstance(current, int):
            raise ValueError(f"current stage index must be an int, got {current!r}")
        if current < 0 or current >= len(self.stages):
            raise ValueError(
                f"current stage index {current} out of range for {len(self.stages)} stages"
            )
        index = current
        while index + 1 < len(self.stages) and self.stages[index + 1].entry_condition(state):
            index += 1
        return index

    def transition(self, current: int, state: State) -> tuple[int, bool]:
        """Return ``(new_index, changed)`` after applying the monotonic entry conditions."""
        new_index = self.stage_index(state, current)
        return new_index, new_index != current

    def stage_at(self, index: int) -> StageDefinition:
        if index < 0 or index >= len(self.stages):
            raise ValueError(f"stage index {index} out of range for {len(self.stages)} stages")
        return self.stages[index]

    def stage(self, name: str) -> StageDefinition:
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise ValueError(f"unknown stage {name!r}; stages: {list(self.stage_names)}")


def _validate_weight_value(stage: str, term: str, value: Any) -> None:
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"stage {stage!r} reward weight {term!r} is empty")
        if not value.strip().startswith("TODO_TUNE"):
            raise ValueError(
                f"stage {stage!r} reward weight {term!r} must be a TODO_TUNE placeholder or a number, got {value!r}"
            )
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"stage {stage!r} reward weight {term!r} must be TODO_TUNE or numeric, got {value!r}"
        )


def _parse_stage(raw: Any, task: str) -> StageDefinition:
    if not isinstance(raw, Mapping):
        raise ValueError(f"task {task!r}: stage entry must be a mapping")
    keys = set(raw)
    missing = sorted(_STAGE_KEYS - keys)
    unknown = sorted(keys - _STAGE_KEYS)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing keys {missing}")
        if unknown:
            parts.append(f"unknown keys {unknown}")
        raise ValueError(f"task {task!r}: invalid stage: {'; '.join(parts)}")
    name = raw["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"task {task!r}: stage name must be a non-empty string, got {name!r}")
    name = name.strip()
    description = raw["description"]
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"task {task!r} stage {name!r}: description must be a non-empty string")
    condition_name = raw["entry_condition"]
    if condition_name not in ENTRY_CONDITIONS:
        raise ValueError(
            f"task {task!r} stage {name!r}: unknown entry_condition {condition_name!r}; "
            f"known: {sorted(ENTRY_CONDITIONS)}"
        )
    weights = raw["reward_weights"]
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError(f"task {task!r} stage {name!r}: reward_weights must be a non-empty mapping")
    clean_weights: dict[str, Any] = {}
    for term, value in weights.items():
        if not isinstance(term, str) or not term.strip():
            raise ValueError(f"task {task!r} stage {name!r}: reward term names must be non-empty strings")
        _validate_weight_value(name, term, value)
        clean_weights[term.strip()] = value.strip() if isinstance(value, str) else value
    return StageDefinition(
        name=name,
        description=description.strip(),
        entry_condition_name=str(condition_name),
        entry_condition=ENTRY_CONDITIONS[str(condition_name)],
        reward_weights=clean_weights,
    )


def load_stage_machine(
    task: str, config: Mapping[str, Any] | None = None, path: str | Path | None = None
) -> StageMachine:
    """Build the StageMachine for ``task`` (``drawer`` or ``door``) from teacher.yaml."""
    cfg = dict(config) if config is not None else load_teacher_config(path)
    tasks = cfg.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("teacher config is missing the 'tasks' mapping")
    if task not in tasks:
        raise ValueError(f"unknown teacher task {task!r}; available: {sorted(tasks)}")
    entry = tasks[task]
    if not isinstance(entry, Mapping):
        raise ValueError(f"teacher task {task!r} must be a mapping")
    keys = set(entry)
    missing = sorted(_TASK_KEYS - keys)
    unknown = sorted(keys - _TASK_KEYS)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing keys {missing}")
        if unknown:
            parts.append(f"unknown keys {unknown}")
        raise ValueError(f"teacher task {task!r}: {'; '.join(parts)}")
    raw_stages = entry["stages"]
    if not isinstance(raw_stages, Sequence) or isinstance(raw_stages, (str, bytes)) or not raw_stages:
        raise ValueError(f"teacher task {task!r} must define a non-empty stages list")
    stages = tuple(_parse_stage(raw, task) for raw in raw_stages)
    names = [stage.name for stage in stages]
    if len(set(names)) != len(names):
        raise ValueError(f"teacher task {task!r} has duplicate stage names: {names}")
    variant = str(entry["variant"])
    if not variant.strip():
        raise ValueError(f"teacher task {task!r} variant must be non-empty")
    return StageMachine(task=task, variant=variant.strip(), stages=stages)


def load_all_stage_machines(
    config: Mapping[str, Any] | None = None, path: str | Path | None = None
) -> dict[str, StageMachine]:
    cfg = dict(config) if config is not None else load_teacher_config(path)
    tasks = cfg.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("teacher config is missing the 'tasks' mapping")
    return {str(task): load_stage_machine(str(task), cfg) for task in tasks}


def stage_definitions(
    task: str, config: Mapping[str, Any] | None = None, path: str | Path | None = None
) -> tuple[StageDefinition, ...]:
    """Convenience accessor returning just the ordered stage definitions."""
    return load_stage_machine(task, config, path).stages
