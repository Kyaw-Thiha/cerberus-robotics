"""Gymnasium registration for the articulated_open teacher tasks (pure python; gym imported lazily).

Registration strings match the env cfg module attributes; nothing Isaac is imported until gym.make()
resolves the entry point after the Isaac app has launched.
"""

from __future__ import annotations

from typing import Any

PACKAGE = "policy.manipulation.skills.articulated_open"

TASK_ID_DRAWER = "Cerberus-Go2Arx5-ArticulatedOpen-v0"
TASK_ID_DOOR = "Cerberus-Go2Arx5-ArticulatedOpen-Door-v0"

# Starting PPO agent config reused directly from Isaac Lab's cabinet env (no new hyperparams invented).
PPO_AGENT_CFG_ENTRY_POINT = (
    "isaaclab_tasks.core.cabinet.config.franka.agents.rsl_rl_ppo_cfg:CabinetPPORunnerCfg"
)

TASKS: tuple[tuple[str, str, str, str], ...] = (
    (
        TASK_ID_DRAWER,
        "isaaclab.envs:ManagerBasedRLEnv",
        f"{PACKAGE}.env_cfg:ArticulatedOpenDrawerEnvCfg",
        PPO_AGENT_CFG_ENTRY_POINT,
    ),
    (
        TASK_ID_DOOR,
        "isaaclab.envs:ManagerBasedRLEnv",
        f"{PACKAGE}.env_cfg:ArticulatedOpenDoorEnvCfg",
        PPO_AGENT_CFG_ENTRY_POINT,
    ),
)


def task_ids() -> tuple[str, ...]:
    return tuple(task_id for task_id, _, _, _ in TASKS)


def register_all(gym_module: Any = None) -> None:
    """Register both articulated_open task ids; safe to call repeatedly."""
    if gym_module is None:
        import gymnasium as gym_module
    registry = getattr(gym_module, "registry", None)
    if registry is None:
        registry = getattr(getattr(gym_module, "envs", None), "registry", None)
    for task_id, entry_point, cfg_entry_point, agent_entry_point in TASKS:
        if registry is not None and task_id in registry:
            continue
        gym_module.register(
            id=task_id,
            entry_point=entry_point,
            kwargs={
                "env_cfg_entry_point": cfg_entry_point,
                "rsl_rl_cfg_entry_point": agent_entry_point,
                "default_agent": "rsl_rl",
            },
            disable_env_checker=True,
        )
