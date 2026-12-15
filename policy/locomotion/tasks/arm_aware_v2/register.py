"""Gym registration for the arm-aware v2 tasks (pure until :func:`register_all` is called).

Uses the existing platform registry helper ``register_task`` so the ids and the play-entry-point
convention match every other Cerberus locomotion task.  The default call imports the RSL-RL agent cfg
object (only valid after the Isaac Lab app has launched); tests can pass a fake gym module and a dummy
agent cfg to exercise registration without gymnasium/isaaclab.
"""

from __future__ import annotations

from typing import Any

from policy.locomotion.core.platforms.registry import register_task
from policy.locomotion.tasks.arm_aware_v2.config import PLAY_TASK_ID, TRAIN_TASK_ID

ENV_ENTRY_POINT = "policy.locomotion.tasks.arm_aware_v2.env_runtime:ArmAwareGo2Arx5Env"
ENV_CFG_ENTRY_POINT = "policy.locomotion.tasks.arm_aware_v2.env_cfg:UnitreeGo2Arx5ArmAwareFlatCerberusEnvCfg"
AGENT_CFG_MODULE = "policy.locomotion.tasks.arm_aware_v2.agent_cfg"
AGENT_CFG_CLASS = "ArmAwareV2PPORunnerCfg"

TASK_IDS: tuple[str, ...] = (TRAIN_TASK_ID, PLAY_TASK_ID)
_REGISTERED = False


def task_specs(agent_cfg: Any) -> tuple[tuple[str, str, bool, Any], ...]:
    """(task_id, env_cfg_entry_point, play, agent_cfg) specs in registration order."""
    return (
        (TRAIN_TASK_ID, ENV_CFG_ENTRY_POINT, False, agent_cfg),
        (PLAY_TASK_ID, ENV_CFG_ENTRY_POINT, True, agent_cfg),
    )


def register_all(gym_module: Any = None, agent_cfg: Any = None) -> None:
    """Register both v2 tasks once; safe to call repeatedly in one process (needed by train/eval importers)."""
    global _REGISTERED
    if _REGISTERED:
        return
    if agent_cfg is None:
        import importlib

        module = importlib.import_module(AGENT_CFG_MODULE)
        agent_cfg = getattr(module, AGENT_CFG_CLASS)
    for task_id, cfg_entry, play, agent in task_specs(agent_cfg):
        register_task(
            task_id,
            cfg_entry,
            agent,
            entry_point=ENV_ENTRY_POINT,
            play=play,
            gym_module=gym_module,
        )
    _REGISTERED = True


def reset_registration_for_tests() -> None:
    global _REGISTERED
    _REGISTERED = False


__all__ = ["ENV_CFG_ENTRY_POINT", "ENV_ENTRY_POINT", "PLAY_TASK_ID", "TASK_IDS", "TRAIN_TASK_ID", "register_all"]
