"""RSL-RL PPO runner cfg for the arm-aware v2 task, values from ``configs/arm_aware_v2.yaml``.

Import after the Isaac Lab app launch (isaaclab_rl / isaaclab_tasks are imported lazily by Python anyway).
The linear 3e-4 -> 1e-6 learning-rate decay requested in the YAML is not supported by rsl-rl PPO
(only ``fixed``/``adaptive``), so this cfg uses ``fixed`` at ``lr_initial`` and records the note from
``config.apply_training_to_agent_cfg`` for the run params.
"""

from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
)

from policy.locomotion.tasks.arm_aware_v2.config import apply_training_to_agent_cfg


@configclass
class ArmAwareV2PPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.lr_schedule_note = apply_training_to_agent_cfg(self)


__all__ = ["ArmAwareV2PPORunnerCfg"]
