"""Pure (CPU-importable) helpers for the JEPLO Lab 3.0 push-recovery eval branch.

The generic ``push_recovery_eval.py`` drives the ManagerBased velocity tasks (command_manager +
event_manager + rsl-rl runner). The JEPLO Lab 3.0 v1/v2 policies live in a DirectRLEnv plugin with
its own CTS/JEPA checkpoint loader and no command_manager/rsl-rl entry point, so the push-recovery
script dispatches JEPLO task ids to a dedicated branch that reuses the same judge/CSV schema.

Task-id lookup evidence (two registries):
- plugin registry ``policy/locomotion/plugins/jeplo_lab3/env/register.py`` registers six ids
  ``Isaac-Go2-Arx5-JeploLab3-*`` (v1 uses ``-Play-v1``; v2 uses ``-ArmAware-Play-v2``);
- ``policy/locomotion/__init__.py`` auto-registers ``policy/locomotion/tasks/arm_aware_v2`` ids
  ``Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2`` (a different ManagerBased task).
``push_recovery_eval.py`` only imported ``policy.locomotion`` (so only the second registry was
loaded) and hydra/rsl-rl looked up the unregistered JEPLO id -> NameNotFound. The JEPLO branch
registers the plugin tasks itself and resolves short ``-Play`` aliases to the suffixed ids.

No torch / isaaclab / gymnasium imports at module level.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

JEPLO_TASK_PREFIX = "Isaac-Go2-Arx5-JeploLab3"
JEPLO_ROOT_BODY_NAME = "base"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def env_register_constants() -> dict[str, str]:
    """Read the six string task ids from env/register.py by AST (single source; no heavy import)."""
    path = _repo_root() / "policy/locomotion/plugins/jeplo_lab3/env/register.py"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if isinstance(value, str) and value.startswith(JEPLO_TASK_PREFIX):
                out[node.targets[0].id] = value
    return out


_CONSTANTS = env_register_constants()
_REGISTERED_JEPLO_IDS: tuple[str, ...] = tuple(sorted(set(_CONSTANTS.values())))

# Short aliases (e.g. an operator/tool dropping the version suffix) -> registered plugin ids.
_SHORT_ALIASES: dict[str, str] = {
    f"{JEPLO_TASK_PREFIX}-Play": _CONSTANTS.get("PLAY_TASK_ID_V1", f"{JEPLO_TASK_PREFIX}-Play-v1"),
    f"{JEPLO_TASK_PREFIX}-ArmAware-Play": _CONSTANTS.get(
        "PLAY_TASK_ID_ARM_AWARE_V2", f"{JEPLO_TASK_PREFIX}-ArmAware-Play-v2"
    ),
    JEPLO_TASK_PREFIX: _CONSTANTS.get("TRAIN_TASK_ID_V1", f"{JEPLO_TASK_PREFIX}-v1"),
    f"{JEPLO_TASK_PREFIX}-ArmAware": _CONSTANTS.get(
        "TRAIN_TASK_ID_ARM_AWARE_V2", f"{JEPLO_TASK_PREFIX}-ArmAware-v2"
    ),
}


def registered_jeplo_task_ids() -> tuple[str, ...]:
    return _REGISTERED_JEPLO_IDS


def is_jeplo_task_id(task_id: str | None) -> bool:
    """True for the JEPLO Lab 3.0 plugin task family (including short ``-Play`` aliases)."""
    return isinstance(task_id, str) and task_id.startswith(JEPLO_TASK_PREFIX)


def resolve_jeplo_task_id(task_id: str) -> str:
    """Resolve a JEPLO task id / short Play alias to a registered plugin task id."""
    if not is_jeplo_task_id(task_id):
        raise ValueError(f"{task_id!r} is not a JEPLO Lab 3.0 task id (expected prefix {JEPLO_TASK_PREFIX!r})")
    candidate = _SHORT_ALIASES.get(task_id, task_id)
    if candidate in _REGISTERED_JEPLO_IDS:
        return candidate
    for suffix in ("-v1", "-v2"):
        suffixed = candidate + suffix
        if suffixed in _REGISTERED_JEPLO_IDS:
            return suffixed
    raise ValueError(
        f"unknown JEPLO task id {task_id!r}; registered plugin ids: {list(_REGISTERED_JEPLO_IDS)}. "
        "Note: policy.locomotion registers arm_aware_v2 ManagerBased ids under "
        "'Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-...', which is a different task/stack."
    )


def jeplo_task_spec(task_id: str) -> dict[str, Any]:
    """Task -> policy/layout spec used by the JEPLO push-recovery branch."""
    resolved = resolve_jeplo_task_id(task_id)
    v1_ids = {
        _CONSTANTS.get("TRAIN_TASK_ID_V1"),
        _CONSTANTS.get("PLAY_TASK_ID_V1"),
    }
    arm_stowed_v1 = resolved in v1_ids
    joint_targets = resolved.endswith("-JointTargets")
    return {
        "task_id": resolved,
        "layout_mode": "v1" if arm_stowed_v1 else "v2",
        "arm_aware": not arm_stowed_v1,
        "arm_interface": "joint_targets" if joint_targets else "ee_ik",
    }


def build_grid(
    magnitudes: Sequence[float] | str,
    terrain_levels: Sequence[int] | None,
    trials: int,
) -> list[tuple[float, int | None]]:
    """Cells in (magnitude, terrain_level) order, each repeated ``trials`` times (baseline schema)."""
    if isinstance(magnitudes, str):
        mags = [float(x) for x in magnitudes.split(",") if x.strip()]
    else:
        mags = [float(x) for x in magnitudes]
    if not mags or any((not np.isfinite(m)) or m < 0.0 for m in mags):
        raise ValueError(f"magnitudes must be finite and >= 0, got {magnitudes!r}")
    t = int(trials)
    if t <= 0:
        raise ValueError(f"trials_per_cell must be > 0, got {trials!r}")
    if terrain_levels is None:
        return [(m, None) for m in mags]
    levels = [int(x) for x in terrain_levels]
    if not levels or any(lvl < 0 for lvl in levels):
        raise ValueError(f"terrain_levels must be non-negative ints, got {terrain_levels!r}")
    return [(m, lvl) for m in mags for lvl in levels]


def summarize_cells(
    cells: Sequence[tuple[float, int | None]],
    trials: int,
    recovered: Sequence[Any],
) -> list[dict[str, Any]]:
    """Per-cell summary rows with the exact push_recovery_eval.py CSV schema."""
    n = int(trials)
    if len(recovered) != len(cells) * n:
        raise ValueError(f"recovered has {len(recovered)} entries, expected {len(cells) * n}")
    rows: list[dict[str, Any]] = []
    for c, (mag, lvl) in enumerate(cells):
        block = recovered[c * n : (c + 1) * n]
        successes = int(sum(1 for v in block if bool(v)))
        terrain_label = lvl if lvl is not None else "flat"
        rows.append(
            {
                "magnitude_n": mag,
                "terrain_level": terrain_label,
                "trials": n,
                "successes": successes,
                "success_rate": successes / n,
            }
        )
    return rows


def sample_push_recovery_commands(
    num_envs: int,
    *,
    seed: int = 42,
    min_speed: float = 0.5,
    standing_fraction: float = 0.02,
) -> np.ndarray:
    """Uniform(-1,1) Go2-style velocity commands with the eval's xy speed floor (m/s).

    Mirrors the ManagerBased eval: UniformVelocityCommand ranges (-1,1) xyz, 2% standing envs,
    then the existing script's floor raises any xy magnitude below ``min_speed`` to ``min_speed``
    (direction preserved when sampled; fixed random direction for a near-zero sample).
    """
    n = int(num_envs)
    if n < 0:
        raise ValueError(f"num_envs must be >= 0, got {num_envs}")
    rng = np.random.default_rng(int(seed))
    cmds = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float64)
    if standing_fraction > 0.0:
        cmds[rng.random(n) < float(standing_fraction)] = 0.0
    if min_speed > 0.0 and n > 0:
        speed = np.linalg.norm(cmds[:, :2], axis=1)
        too_slow = speed < float(min_speed)
        if np.any(too_slow):
            random_dir = rng.normal(size=(n, 2))
            random_dir /= np.maximum(np.linalg.norm(random_dir, axis=1, keepdims=True), 1e-12)
            direction = np.where(
                (speed > 1e-6)[:, None],
                cmds[:, :2] / np.maximum(speed, 1e-6)[:, None],
                random_dir,
            )
            cmds[too_slow, :2] = direction[too_slow] * float(min_speed)
    return cmds


__all__ = [
    "JEPLO_ROOT_BODY_NAME",
    "JEPLO_TASK_PREFIX",
    "build_grid",
    "env_register_constants",
    "is_jeplo_task_id",
    "jeplo_task_spec",
    "registered_jeplo_task_ids",
    "resolve_jeplo_task_id",
    "sample_push_recovery_commands",
    "summarize_cells",
]
