from policy.manipulation.skills.articulated_open import register


class FakeGym:
    def __init__(self):
        self.registry = {}
        self.calls = []

    def register(self, **kwargs):
        self.registry[kwargs["id"]] = kwargs
        self.calls.append(kwargs)


def test_register_all_ids_and_idempotent():
    gym = FakeGym()
    register.register_all(gym)
    assert gym.registry[register.TASK_ID_DRAWER]["kwargs"]["env_cfg_entry_point"] == (
        "policy.manipulation.skills.articulated_open.env_cfg:ArticulatedOpenDrawerEnvCfg"
    )
    assert gym.registry[register.TASK_ID_DOOR]["kwargs"]["env_cfg_entry_point"] == (
        "policy.manipulation.skills.articulated_open.env_cfg:ArticulatedOpenDoorEnvCfg"
    )
    assert gym.registry[register.TASK_ID_DRAWER]["entry_point"] == "isaaclab.envs:ManagerBasedRLEnv"
    assert (
        gym.registry[register.TASK_ID_DRAWER]["kwargs"]["rsl_rl_cfg_entry_point"]
        == register.PPO_AGENT_CFG_ENTRY_POINT
    )
    assert gym.registry[register.TASK_ID_DRAWER]["kwargs"]["default_agent"] == "rsl_rl"
    assert register.task_ids() == (register.TASK_ID_DRAWER, register.TASK_ID_DOOR)
    register.register_all(gym)
    assert len(gym.calls) == 2
