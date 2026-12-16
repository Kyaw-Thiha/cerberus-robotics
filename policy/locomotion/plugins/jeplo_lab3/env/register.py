# Copyright (c) 2026 Cerberus (glue; plugin GPL-3.0, see README.md).
"""Gym registration for the JEPLO Lab 3.0 env tasks (CPU-import-safe; no gymnasium/isaaclab imports).

Registration is CPU-tested with a fake gym; simulator launch is UNTESTED IN SIMULATOR.

Task ids align with ``policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml`` (rl track):
- flat arm-stowed reproduction: ``Isaac-Go2-Arx5-JeploLab3-v1`` (+ ``...-Play-v1``);
- arm-aware extension: ``Isaac-Go2-Arx5-JeploLab3-ArmAware-v2`` (+ ``...-ArmAware-Play-v2``);
- arm-aware joint-target interface variant:
  ``Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets`` (+ ``...-ArmAware-Play-v2-JointTargets``).

Play configs follow the repo convention used by ``arm_aware_v2/register.py``: ``play=True`` appends
``_PLAY`` to the env-cfg entry point string (``Go2LocoEnvCfg_PLAY`` / ``ArmAwareEnvCfg_PLAY``).
Registration goes through ``policy.locomotion.core.platforms.registry.register_task`` so task ids are
checked for uniqueness and gym kwargs use ``env_cfg_entry_point`` / ``rsl_rl_cfg_entry_point``.

``agent_cfg`` is optional (the rl track builds its own runner config from YAML); when supplied it is
stored as the task's ``rsl_rl_cfg_entry_point``.
"""

from __future__ import annotations

from typing import Any

from policy.locomotion.core.platforms.registry import register_task

#: Flat arm-stowed (v1 reproduction) task ids.
TRAIN_TASK_ID_V1 = "Isaac-Go2-Arx5-JeploLab3-v1"
PLAY_TASK_ID_V1 = "Isaac-Go2-Arx5-JeploLab3-Play-v1"
#: Arm-aware extension (v2) task ids.
TRAIN_TASK_ID_ARM_AWARE_V2 = "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2"
PLAY_TASK_ID_ARM_AWARE_V2 = "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2"
#: Arm-aware joint-target interface variant ids.
TRAIN_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS = (
    "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets"
)
PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS = (
    "Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2-JointTargets"
)

# Backwards-friendly aliases used in status notes.
TRAIN_TASK_ID = TRAIN_TASK_ID_V1
PLAY_TASK_ID = PLAY_TASK_ID_V1
TASK_IDS: tuple[str, ...] = (
    TRAIN_TASK_ID_V1,
    PLAY_TASK_ID_V1,
    TRAIN_TASK_ID_ARM_AWARE_V2,
    PLAY_TASK_ID_ARM_AWARE_V2,
    TRAIN_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS,
    PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS,
)

ENV_ENTRY_POINT_V1 = "policy.locomotion.plugins.jeplo_lab3.env.tasks.go2_loco_env:Go2LocoEnv"
ENV_CFG_ENTRY_POINT_V1 = (
    "policy.locomotion.plugins.jeplo_lab3.env.tasks.go2_loco_env_cfg:Go2LocoEnvCfg"
)
ENV_ENTRY_POINT_ARM_AWARE_V2 = (
    "policy.locomotion.plugins.jeplo_lab3.env.tasks.go2_loco_arm_aware:Go2LocoArmAwareEnv"
)
ENV_CFG_ENTRY_POINT_ARM_AWARE_V2 = (
    "policy.locomotion.plugins.jeplo_lab3.env.tasks.go2_loco_arm_aware:ArmAwareEnvCfg"
)
ENV_CFG_ENTRY_POINT_ARM_AWARE_V2_JOINT_TARGETS = (
    "policy.locomotion.plugins.jeplo_lab3.env.tasks.go2_loco_arm_aware:ArmAwareJointTargetsEnvCfg"
)

_REGISTERED = False


def task_specs(
    agent_cfg: Any = None,
) -> tuple[tuple[str, str, str, bool, Any], ...]:
    """(task_id, env entry point, env cfg entry point, play, agent_cfg) tuples in registration order."""
    return (
        (TRAIN_TASK_ID_V1, ENV_ENTRY_POINT_V1, ENV_CFG_ENTRY_POINT_V1, False, agent_cfg),
        (PLAY_TASK_ID_V1, ENV_ENTRY_POINT_V1, ENV_CFG_ENTRY_POINT_V1, True, agent_cfg),
        (
            TRAIN_TASK_ID_ARM_AWARE_V2,
            ENV_ENTRY_POINT_ARM_AWARE_V2,
            ENV_CFG_ENTRY_POINT_ARM_AWARE_V2,
            False,
            agent_cfg,
        ),
        (
            PLAY_TASK_ID_ARM_AWARE_V2,
            ENV_ENTRY_POINT_ARM_AWARE_V2,
            ENV_CFG_ENTRY_POINT_ARM_AWARE_V2,
            True,
            agent_cfg,
        ),
        (
            TRAIN_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS,
            ENV_ENTRY_POINT_ARM_AWARE_V2,
            ENV_CFG_ENTRY_POINT_ARM_AWARE_V2_JOINT_TARGETS,
            False,
            agent_cfg,
        ),
        (
            PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS,
            ENV_ENTRY_POINT_ARM_AWARE_V2,
            ENV_CFG_ENTRY_POINT_ARM_AWARE_V2_JOINT_TARGETS,
            True,
            agent_cfg,
        ),
    )


def register_all(gym_module: Any = None, agent_cfg: Any = None) -> None:
    """Register all four JEPLO Lab 3.0 tasks once (idempotent in one process)."""
    global _REGISTERED
    if _REGISTERED:
        return
    for task_id, env_entry, cfg_entry, play, agent in task_specs(agent_cfg):
        register_task(
            task_id,
            cfg_entry,
            agent,
            entry_point=env_entry,
            play=play,
            gym_module=gym_module,
        )
    _REGISTERED = True


def reset_registration_for_tests() -> None:
    global _REGISTERED
    _REGISTERED = False


__all__ = [
    "ENV_CFG_ENTRY_POINT_ARM_AWARE_V2",
    "ENV_CFG_ENTRY_POINT_ARM_AWARE_V2_JOINT_TARGETS",
    "ENV_CFG_ENTRY_POINT_V1",
    "ENV_ENTRY_POINT_ARM_AWARE_V2",
    "ENV_ENTRY_POINT_V1",
    "PLAY_TASK_ID",
    "PLAY_TASK_ID_ARM_AWARE_V2",
    "PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS",
    "PLAY_TASK_ID_V1",
    "TASK_IDS",
    "TRAIN_TASK_ID",
    "TRAIN_TASK_ID_ARM_AWARE_V2",
    "TRAIN_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS",
    "TRAIN_TASK_ID_V1",
    "register_all",
    "reset_registration_for_tests",
    "task_specs",
]
