"""BLOCKER 2 regression: arm-aware env single-unwraps Lab 3.0 data (no ``as_tensor(x).torch``).

Static guard runs under any interpreter; the method-level test runs under the CPU torch venv and
executes the REAL ``go2_loco_arm_aware.py`` / ``go2_loco_env.py`` methods on Lab-3-shaped fake data
(ProxyArray look-alikes whose ``.torch`` property returns a torch.Tensor).  Simulator behaviour stays
UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

_ENV = Path(__file__).resolve().parent.parent
_REPO = Path(__file__).resolve().parents[6]
_PLUGIN = _ENV.parent


def _source_files():
    paths = sorted(_ENV.rglob("*.py"))
    paths += sorted((_REPO / "policy/locomotion/tasks/arm_aware_v2").glob("*.py"))
    return [p for p in paths if "tests" not in p.parts and "__pycache__" not in p.parts]


def test_static_guard_no_torch_attribute_on_as_tensor_results():
    offenders = []
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "torch"
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id in {"as_tensor", "_to_torch"}
            ):
                offenders.append(f"{path.relative_to(_REPO)}:{node.lineno}")
    assert not offenders, (
        "double unwrap `.torch` on an as_tensor()/_to_torch() result at: " + ", ".join(offenders)
    )


class _ProxyArray:
    """Lab 3.0 ProxyArray look-alike: ``.torch`` property returns a plain torch.Tensor."""

    def __init__(self, tensor):
        self._tensor = tensor

    @property
    def torch(self):
        return self._tensor


def _load(name: str, path: Path, package: bool = False):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if package:
        module.__path__ = [str(path.parent)]
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def arm_aware_module():
    pytest.importorskip("torch")
    added = []
    for name in (
        "isaaclab",
        "isaaclab.managers",
        "isaaclab.utils",
        "isaaclab.utils.math",
        "isaaclab.envs",
        "isaaclab.assets",
        "gymnasium",
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "isaaclab.managers":
                mod.EventTermCfg = type("EventTermCfg", (), {})
            elif name == "isaaclab.utils":
                mod.configclass = lambda cls=None, **kw: (cls if cls is not None else (lambda c: c))
            elif name == "isaaclab.utils.math":
                mod.__getattr__ = lambda attr: (lambda *a, **k: None)
            elif name == "isaaclab.envs":
                mod.DirectRLEnv = type("DirectRLEnv", (), {})
            elif name == "isaaclab.assets":
                mod.Articulation = type("Articulation", (), {})
            elif name == "gymnasium":
                mod.spaces = SimpleNamespace(flatdim=lambda space: 12)
            sys.modules[name] = mod
            added.append(name)

    pkg_name = "_jenv_unwrap_arm_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(_ENV)]
    sys.modules[pkg_name] = pkg
    sensor = types.ModuleType(f"{pkg_name}.sensor")
    sensor.__path__ = [str(_ENV / "sensor")]
    sys.modules[f"{pkg_name}.sensor"] = sensor
    tasks = types.ModuleType(f"{pkg_name}.tasks")
    tasks.__path__ = [str(_ENV / "tasks")]
    sys.modules[f"{pkg_name}.tasks"] = tasks

    _load(f"{pkg_name}.array_ops", _ENV / "array_ops.py")
    _load(f"{pkg_name}.joint_names", _ENV / "joint_names.py")
    _load(f"{pkg_name}.layout", _ENV / "layout.py")
    _load(f"{pkg_name}.sensor.lidar_math", _ENV / "sensor/lidar_math.py")
    _load(f"{pkg_name}.sensor.depth_noise", _ENV / "sensor/depth_noise.py")
    _load(f"{pkg_name}.sensor.arm_occlusion", _ENV / "sensor/arm_occlusion.py")
    _load(
        f"{pkg_name}.sensor.spherical_depth_generator",
        _ENV / "sensor/spherical_depth_generator.py",
    )
    _load(f"{pkg_name}.tasks.command_curriculum", _ENV / "tasks/command_curriculum.py")
    _load(f"{pkg_name}.tasks.go2_loco_rewards", _ENV / "tasks/go2_loco_rewards.py")
    _load(f"{pkg_name}.tasks.go2_loco_events", _ENV / "tasks/go2_loco_events.py")
    _load(f"{pkg_name}.tasks.height_scan_math", _ENV / "tasks/height_scan_math.py")

    cfg_stub = types.ModuleType(f"{pkg_name}.tasks.go2_loco_env_cfg")
    cfg_stub.Go2LocoEnvCfg = type("Go2LocoEnvCfg", (), {})
    cfg_stub._make_play = lambda cfg: None
    sys.modules[cfg_stub.__name__] = cfg_stub

    _load(f"{pkg_name}.tasks.go2_loco_env", _ENV / "tasks/go2_loco_env.py")
    arm_mod = _load(
        f"{pkg_name}.tasks.go2_loco_arm_aware", _ENV / "tasks/go2_loco_arm_aware.py"
    )
    yield arm_mod
    for name in added:
        sys.modules.pop(name, None)


def _make_env(torch, arm_mod, *, interface: str = "ik", n: int = 3):
    ops = _load(
        "_jenv_unwrap_torch_ops",
        _REPO / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py",
    )
    env = object.__new__(arm_mod.Go2LocoArmAwareEnv)
    device = torch.device("cpu")
    env.device = device
    env.num_envs = n
    env.common_step_counter = 1
    env.cfg = SimpleNamespace(
        observation_space=1051,
        depth_update_freq=5,
        num_depth_stack=2,
        num_obs_hist=10,
        obs_proprio_dim=62,
        arm_aware=True,
        is_play_env=True,
    )

    def proxy(t):
        return _ProxyArray(t)

    robot = types.SimpleNamespace()
    data = types.SimpleNamespace(
        joint_pos=proxy(torch.linspace(-0.2, 0.2, n * 20).reshape(n, 20)),
        default_joint_pos=proxy(torch.zeros(n, 20)),
        joint_vel=proxy(torch.zeros(n, 20)),
        applied_torque=proxy(torch.ones(n, 20) * 0.05),
        root_pos_w=proxy(torch.tensor([[0.0, 0.0, 0.4]]).repeat(n, 1)),
        root_quat_w=proxy(torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)),
        body_pos_w=proxy(torch.zeros(n, 27, 3)),
        body_quat_w=proxy(torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(n, 27, 1)),
        root_com_ang_vel_b=proxy(torch.zeros(n, 3)),
        root_com_lin_vel_b=proxy(torch.zeros(n, 3)),
        projected_gravity_b=proxy(torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)),
    )
    actuators = {
        "base_legs": SimpleNamespace(
            stiffness=proxy(torch.full((n, 12), 30.0)),
            damping=proxy(torch.full((n, 12), 1.0)),
        )
    }
    robot.data = data
    robot.actuators = actuators
    env._robot = robot
    env._eef_body_idx = 26
    env._leg_joint_ids_t = torch.arange(0, 12, device=device)
    env._arm_joint_ids_t = torch.arange(12, 18, device=device)
    env._feet_ids_cs = [0, 1, 2, 3]
    env._feet_ids_bd = [0, 1, 2, 3]

    contact_sensor = types.SimpleNamespace(
        data=SimpleNamespace(net_forces_w=proxy(torch.ones(n, 27, 3) * 0.5))
    )
    env._contact_sensor = contact_sensor
    env._height_scanner = types.SimpleNamespace(
        data=SimpleNamespace(ray_hits_w=proxy(torch.zeros(n, 300, 3)))
    )
    env._contact_force_valid = torch.tensor([0, 1], device=device)
    env._contact_force_src = torch.tensor([0, 1], device=device)
    env._arm_contact_force_valid = torch.tensor([0, 1], device=device)
    env._arm_contact_force_src = torch.tensor([1, 2], device=device)

    env._actions = torch.zeros(n, 12, device=device)
    env._num_actions = 12
    env._cmd_lin_vel = torch.zeros(n, 2, device=device)
    env._cmd_ang_vel = torch.zeros(n, 1, device=device)
    env._obs_buffer = torch.zeros(n, 10, 62, device=device)
    env._depth_buffer = torch.zeros(n, 3, 25, 60, device=device)
    env._flat_terrain_mask = torch.ones(n, dtype=torch.bool, device=device)
    env._foot_clearance = torch.zeros(n, 4, device=device)
    env._physics_parameters = torch.zeros(n, 3, device=device)
    env._delta_masses = torch.zeros(n, 1, device=device)
    env._spherical_depth_gen = SimpleNamespace(
        update=lambda counter: None,
        get_depth_image=lambda: torch.zeros(n, 25, 60, device=device),
    )

    env._torch_ops = ops
    env._arm_interface = interface
    env._arm_pos_scale = 1.0
    env._arm_vel_scale = 1.0
    env._dcpc_scale = 1.0
    env._arm_extra_dim = 17
    env._reference_manipulability = 0.02
    env._hit_cfg = {
        "rho_critical": 0.10,
        "rho_soft": 0.20,
        "kappa": 0.3,
        "lambda": 0.15,
    }
    env._tilt_cfg = {"enabled": True, "tolerance_rad": 0.3}
    env.arm_goal_q = torch.full((n, 6), 0.1, device=device)
    env.arm_goal_pos_b = torch.tensor([[0.4, 0.0, 0.2]]).repeat(n, 1)
    env.arm_goal_rot_b = torch.eye(3, device=device).repeat(n, 1, 1)
    env._arm_ik_scale = 0.5
    env._arm_max_step_m = 0.015
    env._arm_max_step_rad = 0.04

    class _Action:
        def __init__(self):
            self.processed = None
            self.applied = 0

        def process_actions(self, command):
            self.processed = command

        def apply_actions(self):
            self.applied += 1

    env._arm_action = _Action()
    return env, ops


@pytest.mark.parametrize("interface", ["ik", "joint_targets"])
def test_real_arm_aware_methods_on_lab_shaped_proxy_arrays(arm_aware_module, interface):
    torch = pytest.importorskip("torch")
    arm_mod = arm_aware_module
    env, ops = _make_env(torch, arm_mod, interface=interface, n=3)

    # single-unwrap helper accepts both a ProxyArray look-alike and a plain tensor
    proxy_val = _ProxyArray(torch.ones(2, 2))
    assert arm_mod._to_torch(proxy_val) is proxy_val.torch
    plain = torch.ones(2, 2)
    assert arm_mod._to_torch(plain) is plain

    block = env._arm_block_obs()
    assert tuple(block.shape) == (3, 17)
    assert torch.isfinite(block).all()

    # arm-contact privileged columns are scaled by 0.01 like the 19-slot JEPLO contact block
    priv_extra = env._privileged_extra()
    assert tuple(priv_extra.shape) == (3, 19)
    raw_contact = env._arm_contact_forces()
    assert torch.allclose(priv_extra[:, -2:], raw_contact * 0.01, atol=1e-7)
    assert float(priv_extra[:, -2:].abs().max()) < 0.05

    rates = env._extra_reward_rates()
    assert set(rates) == {"manipulability_penalty", "base_tilt_penalty"}
    for value in rates.values():
        assert tuple(value.shape) == (3,)
        assert torch.isfinite(value).all()

    env._arm_pre_physics_step()
    assert env._arm_action.processed is not None
    assert tuple(env._arm_action.processed.shape) == (3, 6)
    assert torch.isfinite(env._arm_action.processed).all()
    env._arm_apply_action()
    assert env._arm_action.applied == 1

    obs = env._get_observations()
    assert tuple(obs["policy"].shape) == (3, 1051)
    assert tuple(obs["depth"].shape) == (3, 2, 25, 60)
    assert torch.isfinite(obs["policy"]).all()
    assert torch.isfinite(obs["depth"]).all()
