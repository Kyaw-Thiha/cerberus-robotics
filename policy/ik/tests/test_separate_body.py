"""CPU tests for the separate-body backend, card config wiring and sensor plumbing."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

_REPO = Path(__file__).resolve().parents[3]


def _install_stubs():
    if "rsl_rl" not in sys.modules and importlib.util.find_spec("rsl_rl") is None:
        rsl = types.ModuleType("rsl_rl")
        utils = types.ModuleType("rsl_rl.utils")
        utils.resolve_nn_activation = lambda name: {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU}.get(
            str(name).lower(), nn.ELU
        )()
        rsl.utils = utils
        sys.modules.update({"rsl_rl": rsl, "rsl_rl.utils": utils})
    if "lejepa" not in sys.modules and importlib.util.find_spec("lejepa") is None:
        lej = types.ModuleType("lejepa")
        univ = types.ModuleType("lejepa.univariate")
        mult = types.ModuleType("lejepa.multivariate")

        class EppsPulley(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.register_buffer("t", torch.zeros(17))
                self.register_buffer("phi", torch.zeros(17))
                self.register_buffer("weights", torch.zeros(17))

        class SlicingUnivariateTest(nn.Module):
            def __init__(self, univariate_test=None, num_slices=512, **kwargs):
                super().__init__()
                self.univariate_test = univariate_test
                self.num_slices = num_slices
                self.register_buffer("global_step", torch.tensor(0.0))

            def forward(self, x):
                return torch.zeros((), device=x.device)

        univ.EppsPulley = EppsPulley
        mult.SlicingUnivariateTest = SlicingUnivariateTest
        lej.univariate = univ
        lej.multivariate = mult
        sys.modules.update({"lejepa": lej, "lejepa.univariate": univ, "lejepa.multivariate": mult})


_install_stubs()
_EVAL = _REPO / "policy/locomotion/eval"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load("_separate_body_test_common", _EVAL / "body_common.py")
_install_stubs()
from policy.locomotion.bodies import body_config, register_bodies  # noqa: E402
from policy.locomotion.jeplo_layout.whole_body_layout import joint_body_layout  # noqa: E402


def test_card_loads_by_name_and_uses_separate_backend():
    names = register_bodies()
    assert "go2_arx5_separate_body_practice" in names
    card = common.load_card("go2_arx5_separate_body_practice")
    assert card["task_config"] == "separate_body_v2"
    assert card["backend"] == "policy.locomotion.bodies.separate_body:SeparateBody"
    cfg = body_config("go2_arx5_separate_body_practice")
    assert cfg["card_path"].endswith("go2_arx5_separate_body_practice.yaml")


def test_separate_body_act_shapes_lock_and_sensors():
    layout = joint_body_layout(history_length=10)
    n = 2
    policy_obs = torch.zeros(n, layout.total_obs_dim)
    # Reset arm pose / measured body: flat Identity with zero tilt; projected gravity -z.
    frame = torch.zeros(n, 77)
    frame[:, 3:6] = torch.tensor([0.0, 0.0, -1.0])
    policy_obs[:, :77] = frame
    pos = torch.tensor([[0.4, 0.0, 0.1], [0.35, 0.1, 0.0]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(n, 4).clone()
    command = torch.cat([pos, quat, torch.zeros(n, 3)], dim=-1)
    body = common.load_body_backend(
        "go2_arx5_separate_body_practice", checkpoint=None, device="cpu", random_init=True
    )
    assert body.drives_arm_directly is True
    assert body.uses_body_sensors is True
    body.reset(list(range(n)))
    sensors = {
        "body_roll": torch.zeros(n),
        "body_pitch": torch.zeros(n),
        "body_height": torch.full((n,), 0.38),
        "arm_locked": torch.zeros(n, dtype=torch.bool),
    }
    obs = {"policy": policy_obs, "sensors": sensors}
    targets = body.act(obs, command)
    assert targets.shape == (n, 18) and bool(torch.isfinite(targets).all())
    assert body.body_command.shape == (n, 3)
    assert body.last_ik is not None and body.last_ik["arm_joint_pos"].shape == (n, 6)
    # Locked rows keep the stowed pose; unlocked rows do not.
    locked = dict(sensors, arm_locked=torch.tensor([True, False]))
    targets_lock = body.act({"policy": policy_obs, "sensors": locked}, command)
    low = torch.as_tensor(common.action_mapping()["arm_soft_low"])
    high = torch.as_tensor(common.action_mapping()["arm_soft_high"])
    assert bool((targets_lock[:, 12:] >= low - 1e-5).all()) and bool((targets_lock[:, 12:] <= high + 1e-5).all())


def test_apply_card_config_sets_name_and_switches_and_errors_without_one():
    env_cfg = SimpleNamespace(
        config_name="joint_body_v1",
        body_config={"x": 1},
        hand_goal_seen=True,
        hand_rewards=True,
        arm_driver="policy",
        terrain_sensor="lidar",
        network="jeplo_cts",
        warm_start=True,
        reward_table="jeplo_plus_hand",
    )
    card = common.load_card("go2_arx5_separate_body_practice")
    common.apply_card_config(env_cfg, card)
    assert env_cfg.config_name == "separate_body_v2"
    assert env_cfg.body_config is None
    assert env_cfg.hand_goal_seen is False and env_cfg.hand_rewards is False
    assert env_cfg.arm_driver == "random"
    with pytest.raises(ValueError, match="task_config"):
        common.card_env_config_name({"name": "x"})


def test_body_sensors_measured_roll_pitch_height_and_lock_mask():
    n = 2
    # 5 deg roll and 5 deg pitch from the standard xyz extrinsic Euler convention.
    r, p = np.radians(5.0), np.radians(5.0)
    q = torch.tensor(
        [[0.5 * (np.sin(r) * np.cos(p)), 0.5 * (np.cos(r) * np.sin(p)), 0.0, 0.0]] * n,
        dtype=torch.float32,
    )
    # Build the exact xyzw quaternion for Rz(0) Ry(p) Rx(r) from the rotation matrix.
    cr, sr, cp, sp = np.cos(r), np.sin(r), np.cos(p), np.sin(p)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    m = torch.tensor((ry @ rx).astype(np.float32))
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    w = np.sqrt(max(1.0 + tr, 1e-12)) * 0.5
    quat = torch.tensor(
        [[float(m[2, 1] - m[1, 2]) / (4 * w), float(m[0, 2] - m[2, 0]) / (4 * w),
          float(m[1, 0] - m[0, 1]) / (4 * w), w]]
    ).expand(n, 4).clone()
    state = {
        "root_quat_w": quat,
        "root_pos_w": torch.tensor([[0.0, 0.0, 0.31], [0.0, 0.0, 0.38]]),
        "arm_joint_pos": torch.tensor([[0.0, 1.3, 1.0, 0.0, 0.0, 0.0], [0.1, 1.4, 1.2, -0.2, 0.1, 0.0]]),
    }

    class Raw:
        def _measured_base_height(self):
            return torch.tensor([0.31, 0.38])

        def arm_lock_mask(self):
            return torch.tensor([True, False])

    sensors = common.body_sensors(Raw(), torch, torch.device("cpu"), n, state)
    torch.testing.assert_close(sensors["body_roll"], torch.full((n,), r), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sensors["body_pitch"], torch.full((n,), p), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(sensors["body_height"], torch.tensor([0.31, 0.38]))
    assert sensors["arm_locked"].tolist() == [True, False]
    torch.testing.assert_close(sensors["arm_joint_pos"], state["arm_joint_pos"])




def test_run_eval_loop_plumbs_ik_arm_targets_body_command_and_sensors():
    tbfe = _load(
        "_separate_body_test_fake_env",
        _EVAL / "tests" / "test_body_fake_env.py",
    )
    card = common.load_card("go2_arx5_joint_body_v3")
    raw = tbfe.FakeEnv(2, card)
    wrapper = tbfe.Wrapper(raw)
    calls = {"arm": None, "body": None, "sensors": None}

    def _set_body_command(command, env_ids=None):
        calls["body"] = command.detach().clone()

    raw.set_body_command = _set_body_command
    raw.set_arm_joint_targets = lambda q, env_ids=None: calls.__setitem__("arm", q.detach().clone())
    raw.clear_arm_joint_targets = lambda env_ids=None: calls.__setitem__("cleared", env_ids)

    class IKBody:
        drives_arm_directly = True
        uses_body_sensors = True

        def __init__(self):
            self.body_command = torch.zeros(2, 3)
            self.body_command[:, 2] = 0.34

        def reset(self, env_ids=None):
            pass

        def act(self, obs, command):
            calls["sensors"] = obs.get("sensors")
            targets = torch.zeros(2, 18)
            targets[:, 12:] = torch.tensor([0.0, 1.4, 1.9, -1.4, 0.0, 0.0]).expand(2, 6)
            self.body_command = torch.tensor([[0.0, 0.0, 0.34], [0.02, 0.0, 0.36]])
            return targets

    body = IKBody()
    pos = torch.tensor([[0.4, 0.0, 0.1], [0.4, 0.0, 0.1]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(2, 4)
    command = {
        "hand_pos": pos.numpy(),
        "hand_quat": quat.numpy(),
        "base_lin_vel": np.zeros((2, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((2, 1), dtype=np.float32),
        "static_smooth": False,
        "payload_kg": 0.0,
    }
    common.run_eval_loop(
        wrapper,
        body,
        body_name="separate_test",
        node_kind="probe",
        node_id="probe",
        steps=3,
        n_score=2,
        dt=0.02,
        gains_spec=card["trained_leg_gains"],
        command=command,
        write_logs=False,
    )
    assert calls["sensors"] is not None
    assert {"body_roll", "body_pitch", "body_height", "arm_locked"} <= set(calls["sensors"])
    assert calls["body"] is not None
    torch.testing.assert_close(calls["body"], body.body_command)
    assert calls["arm"] is not None
    torch.testing.assert_close(calls["arm"], torch.tensor([0.0, 1.4, 1.9, -1.4, 0.0, 0.0]).expand(2, 6))


def test_separate_body_full_fake_env_loop_with_single_robot_reset():
    tbfe = _load("_separate_body_test_fake_env2", _EVAL / "tests" / "test_body_fake_env.py")
    card = common.load_card("go2_arx5_separate_body_practice")
    raw = tbfe.FakeEnv(2, card)
    _orig_step = raw.step

    def _step_with_done(actions):
        obs, rew, dones, extras = _orig_step(actions)
        dones = torch.zeros_like(dones)
        if raw.ticks == 1:
            dones[1] = True
        return obs, rew, dones, extras

    raw.step = _step_with_done
    wrapper = tbfe.Wrapper(raw)
    body_cmds = []
    cleared = []
    raw.set_body_command = lambda command, env_ids=None: body_cmds.append(command.detach().clone())
    raw.clear_arm_joint_targets = lambda env_ids=None: cleared.append(env_ids)
    body = common.load_body_backend(
        "go2_arx5_separate_body_practice", checkpoint=None, device="cpu", random_init=True
    )
    body.reset([0, 1])
    # Build a target from FK of a reachable pose in the heading frame.
    layout = joint_body_layout(history_length=10)
    pos = torch.tensor([[0.40, 0.05, 0.10], [0.35, -0.05, 0.0]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(2, 4).clone()
    command = {
        "hand_pos": pos.numpy(),
        "hand_quat": quat.numpy(),
        "base_lin_vel": np.zeros((2, 2), dtype=np.float32),
        "base_yaw_rate": np.zeros((2, 1), dtype=np.float32),
        "static_smooth": False,
        "payload_kg": 0.0,
    }
    reset_checks = []

    def _on_step(step, _raw):
        if step == 0:
            reset_checks.append((body._ik._fresh[0].item(), body._ik._fresh[1].item()))

    run = common.run_eval_loop(
        wrapper,
        body,
        body_name="go2_arx5_separate_body_practice",
        node_kind="probe",
        node_id="probe",
        steps=5,
        n_score=2,
        dt=0.02,
        gains_spec=card["trained_leg_gains"],
        command=command,
        write_logs=False,
        on_step=_on_step,
    )
    assert run["body_command_path"].shape == (5, 2, 3)
    assert len(body_cmds) == 5 and len(cleared) == 1
    assert reset_checks and reset_checks[0] == (False, True)
    assert bool(np.isfinite(run["body_command_path"]).all())
    assert body._ik._n == 2 and body._ik._arm.shape == (2, 6)


def test_separate_body_runs_through_body_test_scenario():
    tbfe = _load("_separate_body_test_fake_env3", _EVAL / "tests" / "test_body_fake_env.py")
    card = common.load_card("go2_arx5_separate_body_practice")
    raw = tbfe.FakeEnv(4, card)
    wrapper = tbfe.Wrapper(raw)
    raw.set_body_command = lambda command, env_ids=None: None
    raw.clear_arm_joint_targets = lambda env_ids=None: None
    body = common.load_body_backend(
        "go2_arx5_separate_body_practice", checkpoint=None, device="cpu", random_init=True
    )
    cfg = tbfe.common.load_eval_config("body_test.yaml")
    replay = tbfe._synthetic_replay()
    scenario = {
        "name": "low", "family": "low", "command": "standing", "n": 4, "steps": 120,
        "duration_s": 2.4, "seed": 202, "payload_kg": 0.0, "replay_speed": None,
        "speed_vs_recorded": None, "walking_speed_mps": 0.5, "target_task_config": "joint_body_v3",
    }
    row = tbfe.body_test.run_scenario(
        wrapper, body, card, scenario, cfg, replay,
        body_name="go2_arx5_separate_body_practice", write_logs=False, device=None,
    )
    assert row["n"] == 4
    errs = row.get("body_command_errors")
    assert errs is not None
    assert errs["command_source"].startswith("hand target -> live whole-body IK")
    assert errs["body_height_error_m"] is not None


def test_v21_card_runs_under_its_declared_default_env_config():
    card = common.load_card("go2_arx5_locomotion_v2_1")
    assert card["task_config"] == "arm_aware_v2"
    assert card["env_config"] == "joint_body_v1"
    assert common.card_env_config_name(card) == "joint_body_v1"
    env_cfg = SimpleNamespace(
        config_name="wrong",
        body_config=None,
        hand_goal_seen=False,
        hand_rewards=False,
        arm_driver="random",
        terrain_sensor="none",
        network="shared_mlp",
        warm_start=False,
        reward_table="paper",
    )
    body_cfg = common.apply_card_config(env_cfg, card)
    assert env_cfg.config_name == "joint_body_v1"
    assert env_cfg.hand_goal_seen is True and env_cfg.hand_rewards is True
    assert env_cfg.arm_driver == "policy" and env_cfg.terrain_sensor == "lidar"
    assert env_cfg.network == "jeplo_cts" and env_cfg.reward_table == "jeplo_plus_hand"
    assert body_cfg["name"] == "joint_body_v1"


def test_separate_body_legs_see_this_steps_ik_body_command_on_first_step():
    layout = joint_body_layout(history_length=10)
    n = 1
    policy_obs = torch.zeros(n, layout.total_obs_dim)
    frame = torch.zeros(n, 77)
    frame[:, 3:6] = torch.tensor([0.0, 0.0, -1.0])
    # A stale/random env body command that the leg network must not see on the first step.
    frame[:, 62:65] = torch.tensor([0.4, -0.3, 0.05])
    policy_obs[:, :77] = frame
    pos = torch.tensor([[0.40, 0.0, 0.10]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    command = torch.cat([pos, quat, torch.zeros(n, 3)], dim=-1)
    sensors = {
        "body_roll": torch.zeros(n),
        "body_pitch": torch.zeros(n),
        "body_height": torch.full((n,), 0.38),
        "arm_locked": torch.zeros(n, dtype=torch.bool),
        "arm_joint_pos": torch.tensor([[0.0, 1.42, 1.96, -1.42, 0.0, 0.0]]),
    }
    body = common.load_body_backend(
        "go2_arx5_separate_body_practice", checkpoint=None, device="cpu", random_init=True
    )
    body.reset([0])
    base_cls = type(body).__mro__[1]
    orig_act = base_cls.act
    seen = {}

    def fake_act(self, obs, command):
        seen["policy"] = obs["policy"].clone() if isinstance(obs, dict) else obs.clone()
        return torch.zeros(n, 18)

    base_cls.act = fake_act
    try:
        body.act({"policy": policy_obs, "sensors": sensors}, command)
    finally:
        base_cls.act = orig_act
    got = seen["policy"][:, 62:65]
    ik_cmd = body.last_ik
    expected = torch.stack(
        [ik_cmd["body_roll"], ik_cmd["body_pitch"], ik_cmd["body_height"] - body._nominal_height], dim=-1
    )
    torch.testing.assert_close(got, expected)
    # The current frame is replaced; older history frames are untouched.
    assert torch.allclose(seen["policy"][:, 77 + 62:77 + 65], torch.zeros(1, 3))


def test_separate_body_starts_from_measured_arm_on_first_step():
    layout = joint_body_layout(history_length=10)
    n = 1
    policy_obs = torch.zeros(n, layout.total_obs_dim)
    frame = torch.zeros(n, 77)
    frame[:, 3:6] = torch.tensor([0.0, 0.0, -1.0])
    policy_obs[:, :77] = frame
    q_look = torch.tensor([[0.0, 1.42, 1.96, -1.42, 0.0, 0.0]])
    ops = common.torch_ops_module()
    pos, rot = ops.forward_kinematics(q_look)
    quat = torch.as_tensor(common.quat_xyzw_from_matrix(rot.numpy()), dtype=torch.float32).reshape(n, 4)
    command = torch.cat([pos.detach(), quat, torch.zeros(n, 3)], dim=-1)
    sensors = {
        "body_roll": torch.zeros(n),
        "body_pitch": torch.zeros(n),
        "body_height": torch.full((n,), 0.38),
        "arm_locked": torch.zeros(n, dtype=torch.bool),
        "arm_joint_pos": q_look.clone(),
    }
    body = common.load_body_backend(
        "go2_arx5_separate_body_practice", checkpoint=None, device="cpu", random_init=True
    )
    body.reset([0])
    targets = body.act({"policy": policy_obs, "sensors": sensors}, command)
    # First output stays at the measured look pose (small IK/rate step), not the default arm pose.
    step = (targets[:, 12:] - q_look).abs().max().item()
    assert step <= 0.16 + 1e-5
    assert (targets[:, 12:] - body._ik.default_q).abs().max().item() > 0.3
