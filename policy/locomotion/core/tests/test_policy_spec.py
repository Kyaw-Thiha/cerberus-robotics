"""build_spec/write_spec against duck-typed fakes (no Isaac, no torch).

The point of these tests is that the dumper degrades to nulls instead of raising: on the pod it is
called inside a live env where a wrong attribute name must not kill a training run.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

_PATH = Path(__file__).resolve().parents[1] / "policy_spec.py"
_spec = importlib.util.spec_from_file_location("_policy_spec_under_test", _PATH)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

build_spec = _mod.build_spec
write_spec = _mod.write_spec
dump_policy_spec = _mod.dump_policy_spec
SPEC_SCHEMA = _mod.SPEC_SCHEMA


class _ActionTerm:
    def __init__(self):
        self._joint_names = ["FR_hip_joint", "FL_hip_joint"]
        self.cfg = SimpleNamespace(
            scale=0.25, offset=0.0, clip=(-1.0, 1.0), use_default_offset=True
        )


class _ObsTerm:
    def __init__(self):
        self.func = build_spec
        self.scale = [2.0, 2.0, 0.05]
        self.clip = 100.0
        self.history_length = 0
        self.noise = SimpleNamespace(operation="add", n_min=-0.1, n_max=0.1)


class _Env:
    def __init__(self):
        robot = SimpleNamespace(
            joint_names=["FR_hip_joint", "FL_hip_joint"],
            cfg=SimpleNamespace(
                init_state=SimpleNamespace(joint_pos={"FR_hip_joint": 0.1})
            ),
        )
        # Lab 3.0 shape: active_terms is {group: [names]}, cfgs live beside it, dims are per-term shapes.
        obs_manager = SimpleNamespace(
            active_terms={"policy": ["base_lin_vel", "joint_pos"]},
            _group_obs_term_cfgs={"policy": [_ObsTerm(), _ObsTerm()]},
            group_obs_term_dim={"policy": [(3,), (12,)]},
            group_obs_dim={"policy": (15,)},
            cfg=SimpleNamespace(policy=SimpleNamespace(history_length=None)),
        )
        self.unwrapped = SimpleNamespace(
            scene={"robot": robot},
            action_manager=SimpleNamespace(
                _terms={"joint_pos": _ActionTerm()}, total_action_dim=2
            ),
            observation_manager=obs_manager,
            command_manager=SimpleNamespace(
                _terms={
                    "base_velocity": SimpleNamespace(
                        cfg=SimpleNamespace(
                            ranges=SimpleNamespace(lin_vel_x=(-1.0, 1.0)),
                            resampling_time_range=(10.0, 10.0),
                        )
                    )
                }
            ),
        )


def _env_cfg():
    return SimpleNamespace(
        sim=SimpleNamespace(dt=0.005), decimation=4, episode_length_s=20.0
    )


def test_spec_carries_joint_names_in_policy_order_and_action_scale():
    spec = build_spec(
        env=_Env(),
        env_cfg=_env_cfg(),
        agent_cfg=SimpleNamespace(seed=42),
        task_id="Isaac-Velocity-Rough-Unitree-Go2-Cerberus-v0",
        checkpoint="/x/model.pt",
    )
    assert spec["schema"] == SPEC_SCHEMA
    assert spec["joint_names_policy_order"] == ["FR_hip_joint", "FL_hip_joint"]
    assert spec["num_joints"] == 2
    assert spec["action_terms"]["joint_pos"]["scale"] == 0.25
    assert spec["action_dim"] == 2
    assert spec["control"]["policy_dt_s"] == 0.02


def test_obs_terms_keep_order_scales_and_noise():
    spec = build_spec(
        env=_Env(), env_cfg=_env_cfg(), agent_cfg=SimpleNamespace(seed=0), task_id="t"
    )
    terms = spec["obs_groups"]["policy"]["terms"]
    assert [t["name"] for t in terms] == ["base_lin_vel", "joint_pos"]
    assert terms[0]["dim"] == 3 and terms[1]["dim"] == 12
    assert terms[0]["noise"] == {"operation": "add", "n_min": -0.1, "n_max": 0.1}


def test_missing_managers_degrade_to_null_instead_of_raising():
    bare = SimpleNamespace(unwrapped=SimpleNamespace())
    spec = build_spec(
        env=bare, env_cfg=SimpleNamespace(), agent_cfg=SimpleNamespace(), task_id="t"
    )
    assert spec["joint_names_policy_order"] == []
    assert spec["num_joints"] == 0
    assert "obs_groups" not in spec or spec.get("obs_error")


def test_payload_block_is_copied_when_given():
    payload = {"mass_range_kg": [1.2, 2.2]}
    spec = build_spec(
        env=_Env(),
        env_cfg=_env_cfg(),
        agent_cfg=SimpleNamespace(),
        task_id="t",
        payload=payload,
    )
    assert spec["payload"] == payload


def test_write_and_dump_round_trip(tmp_path):
    target = tmp_path / "nested" / "obs_spec.json"
    spec = dump_policy_spec(
        target,
        env=_Env(),
        env_cfg=_env_cfg(),
        agent_cfg=SimpleNamespace(seed=7),
        task_id="t",
    )
    assert target.is_file()
    assert json.loads(target.read_text())["num_joints"] == spec["num_joints"] == 2


def test_write_spec_creates_parent_dirs(tmp_path):
    target = write_spec(tmp_path / "a" / "b" / "spec.json", {"schema": SPEC_SCHEMA})
    assert target.is_file()


def test_runtime_body_mass_is_read_back_for_the_payload_check():
    env = _Env()
    env.unwrapped.scene["robot"].data = SimpleNamespace(
        body_mass=[[8.5, 0.5], [8.5, 0.5]]
    )
    spec = build_spec(
        env=env, env_cfg=_env_cfg(), agent_cfg=SimpleNamespace(), task_id="t"
    )
    assert spec["body_mass_kg"] == {
        "base_min": 8.5,
        "base_max": 8.5,
        "total_min": 9.0,
        "total_max": 9.0,
        "num_envs": 2,
    }


def test_lab2_tuple_shaped_active_terms_still_parse():
    """Lab 2.x hands (name, cfg) pairs; the dumper must read those too (the JEPLO stack is 2.3.2)."""
    env = _Env()
    env.unwrapped.observation_manager = SimpleNamespace(
        active_terms={
            "policy": [("base_lin_vel", _ObsTerm()), ("joint_pos", _ObsTerm())]
        },
        group_obs_term_dim={"policy": [(3,), (12,)]},
        group_obs_dim={"policy": (15,)},
        cfg=SimpleNamespace(policy=SimpleNamespace(history_length=None)),
    )
    terms = build_spec(
        env=env, env_cfg=_env_cfg(), agent_cfg=SimpleNamespace(), task_id="t"
    )["obs_groups"]["policy"]["terms"]
    assert [t["name"] for t in terms] == ["base_lin_vel", "joint_pos"]
    assert [t["dim"] for t in terms] == [3, 12]
