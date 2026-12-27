"""Torch CPU tests for WholeBodyEnv on a faked simulator (no Isaac Lab / Isaac Sim).

UNTESTED IN SIMULATOR: these tests execute the real env methods against Lab-3.0-shaped fake
data (ProxyArray look-alikes, interleaved joint order) on the CPU torch interpreter.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import math
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_ENV = Path(__file__).resolve().parent.parent
_REPO = Path(__file__).resolve().parents[6]

_ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
_POLICY_JOINT_NAMES = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
)
# Runtime articulation order with arm joints interleaved between leg groups.
_RUNTIME_JOINT_NAMES = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "joint1",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
    "joint7",
    "joint8",
)
_LEG_RUNTIME_IDS = [0, 1, 2, 3, 5, 6, 7, 8, 14, 15, 16, 17]
_ARM_RUNTIME_IDS = [4, 9, 10, 11, 12, 13]


class _Proxy:
    """Lab 3.0 ProxyArray look-alike: .torch returns the tensor."""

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
def env_ctx():
    added = []
    for name in (
        "isaaclab",
        "isaaclab.managers",
        "isaaclab.utils",
        "isaaclab.utils.math",
        "isaaclab.envs",
        "isaaclab.assets",
        "gymnasium",
        "policy",
        "policy.interfaces",
        "policy.locomotion",
        "policy.locomotion.tasks",
        "policy.locomotion.tasks.whole_body_v1",
        "policy.locomotion.tasks.arm_aware_v2",
        "policy.locomotion.jeplo_layout",
    ):
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        if name == "isaaclab.managers":
            mod.EventTermCfg = type("EventTermCfg", (), {})
            mod.SceneEntityCfg = type("SceneEntityCfg", (), {})
            mod.ManagerTermBase = type("ManagerTermBase", (), {"__init__": lambda self, cfg, env: None})
        elif name == "isaaclab.utils":
            mod.configclass = lambda cls=None, **kw: (cls if cls is not None else (lambda c: c))
        elif name == "isaaclab.utils.math":
            def _sample_uniform(low, high, shape, device):
                lo = torch.as_tensor(low, device=device, dtype=torch.float32)
                hi = torch.as_tensor(high, device=device, dtype=torch.float32)
                return lo + torch.rand(shape, device=device) * (hi - lo)

            def _wrap_to_pi(angle):
                return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi

            def _quat_apply_inv(q, v):
                q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
                q_inv = torch.stack([-q[..., 0], -q[..., 1], -q[..., 2], q[..., 3]], dim=-1)
                u = q_inv[..., :3]
                w = q_inv[..., 3:4]
                t = 2.0 * torch.cross(u, v, dim=-1)
                return v + w * t + torch.cross(u, t, dim=-1)

            def _yaw_quat(q):
                q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
                x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
                yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
                zeros = torch.zeros_like(yaw)
                return torch.stack([zeros, zeros, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)], dim=-1)

            mod.sample_uniform = _sample_uniform
            mod.wrap_to_pi = _wrap_to_pi
            mod.quat_apply_inverse = _quat_apply_inv
            mod.quat_rotate_inverse = _quat_apply_inv
            mod.yaw_quat = _yaw_quat
            mod.__getattr__ = lambda attr: (lambda *a, **k: None)
        elif name == "isaaclab.envs":
            mod.DirectRLEnv = type("DirectRLEnv", (), {"_reset_idx": lambda self, ids: None})
        elif name == "isaaclab.assets":
            mod.Articulation = type("Articulation", (), {})
        elif name == "gymnasium":
            mod.spaces = SimpleNamespace(flatdim=lambda space: 18)
        elif name == "policy":
            mod.__path__ = [str(_REPO / "policy")]
        elif name == "policy.interfaces":
            mod.__path__ = [str(_REPO / "policy" / "interfaces")]
        elif name == "policy.locomotion":
            mod.__path__ = [str(_REPO / "policy" / "locomotion")]
        elif name == "policy.locomotion.tasks":
            mod.__path__ = [str(_REPO / "policy" / "locomotion" / "tasks")]
        elif name == "policy.locomotion.tasks.whole_body_v1":
            mod.__path__ = [str(_REPO / "policy" / "locomotion" / "tasks" / "whole_body_v1")]
        elif name == "policy.locomotion.tasks.arm_aware_v2":
            mod.__path__ = [str(_REPO / "policy" / "locomotion" / "tasks" / "arm_aware_v2")]
        elif name == "policy.locomotion.jeplo_layout":
            mod.__path__ = [str(_REPO / "policy" / "locomotion" / "jeplo_layout")]
        sys.modules[name] = mod
        added.append(name)

    pkg_name = "_jenv_wb_test_pkg"
    env_pkg = types.ModuleType(pkg_name)
    env_pkg.__path__ = [str(_ENV)]
    sys.modules[pkg_name] = env_pkg
    tasks_pkg = types.ModuleType(f"{pkg_name}.tasks")
    tasks_pkg.__path__ = [str(_ENV / "tasks")]
    sys.modules[f"{pkg_name}.tasks"] = tasks_pkg
    sensor_pkg = types.ModuleType(f"{pkg_name}.sensor")
    sensor_pkg.__path__ = [str(_ENV / "sensor")]
    sys.modules[f"{pkg_name}.sensor"] = sensor_pkg
    terrain_pkg = types.ModuleType(f"{pkg_name}.terrain")
    terrain_pkg.__path__ = [str(_ENV / "terrain")]
    sys.modules[f"{pkg_name}.terrain"] = terrain_pkg
    _load(f"{pkg_name}.joint_names", _ENV / "joint_names.py")
    _load(f"{pkg_name}.layout", _ENV / "layout.py")
    _load(f"{pkg_name}.array_ops", _ENV / "array_ops.py")
    for name, rel in (
        ("sensor.lidar_math", "sensor/lidar_math.py"),
        ("sensor.depth_noise", "sensor/depth_noise.py"),
        ("sensor.arm_occlusion", "sensor/arm_occlusion.py"),
        ("sensor.spherical_depth_generator", "sensor/spherical_depth_generator.py"),
        ("tasks.go2_loco_rewards", "tasks/go2_loco_rewards.py"),
        ("tasks.go2_loco_events", "tasks/go2_loco_events.py"),
        ("tasks.height_scan_math", "tasks/height_scan_math.py"),
    ):
        _load(f"{pkg_name}.{name}", _ENV / rel)
    cfg_stub = types.ModuleType(f"{pkg_name}.tasks.go2_loco_env_cfg")
    cfg_stub.Go2LocoEnvCfg = type("Go2LocoEnvCfg", (), {})
    cfg_stub._make_play = lambda cfg: None
    sys.modules[cfg_stub.__name__] = cfg_stub
    wb_cfg_stub = types.ModuleType(f"{pkg_name}.tasks.whole_body_env_cfg")
    wb_cfg_stub.WholeBodyEnvCfg = type("WholeBodyEnvCfg", (), {})
    sys.modules[wb_cfg_stub.__name__] = wb_cfg_stub
    _load(f"{pkg_name}.tasks.go2_loco_env", _ENV / "tasks/go2_loco_env.py")
    _load(f"{pkg_name}.tasks.go2_loco_arm_aware", _ENV / "tasks/go2_loco_arm_aware.py")
    torch_ops = _load(
        "_jenv_wb_torch_ops",
        _REPO / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py",
    )
    wb_events_mod = _load(f"{pkg_name}.tasks.whole_body_events", _ENV / "tasks/whole_body_events.py")
    wb_env_mod = _load(f"{pkg_name}.tasks.whole_body_env", _ENV / "tasks/whole_body_env.py")
    import numpy as np

    from policy.interfaces.body_command import HAND_POSE_BASE_VEL  # noqa: F401
    from policy.locomotion.jeplo_layout.whole_body_layout import joint_body_layout
    from policy.locomotion.tasks.arm_aware_v2.config import (
        load_config as load_arm_config,
    )
    from policy.locomotion.tasks.whole_body_v1 import (
        config as wb_config,
    )
    from policy.locomotion.tasks.whole_body_v1 import (
        observation as wb_observation,
    )
    from policy.locomotion.tasks.whole_body_v1 import (
        rewards as wb_rewards,
    )
    from policy.locomotion.tasks.whole_body_v1.hand_targets import quat_to_matrix

    pose_dir = Path(__file__).resolve().parents[6] /         ".pytest_whole_body_pose_tmp"

    tmp = tempfile.TemporaryDirectory(prefix="jenv_whole_body_")
    pose_npz = Path(tmp.name) / "reachable_pose_set.npz"
    poses = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.2, 1.3, 1.0, 0.1, -0.1, 0.3],
            [-0.3, 0.5, 0.4, -0.2, 0.2, -0.4],
            [0.4, 1.8, 1.4, 0.3, 0.0, -0.2],
            [-0.5, 2.2, 1.6, -0.1, 0.4, 0.1],
            [0.1, 0.8, 0.7, 0.0, -0.3, 0.5],
            [0.6, 1.0, 1.2, 0.4, 0.2, -0.1],
            [-0.2, 1.5, 0.9, -0.3, -0.2, 0.0],
        ],
        dtype=np.float32,
    )
    np.savez(pose_npz, poses=poses)
    pool_npz = Path(tmp.name) / "target_pool_placeholder.npz"
    rng = np.random.default_rng(11)
    pool_arrays = {}
    for family in ("low", "high", "floor"):
        pos = rng.uniform([0.3, -0.3, -0.2], [0.7, 0.3, 0.2], size=(32, 3)).astype(np.float32)
        quat = np.zeros((32, 4), dtype=np.float32)
        quat[:, 3] = 1.0
        pool_arrays[f"{family}_pos"] = pos
        pool_arrays[f"{family}_quat"] = quat
    np.savez(pool_npz, **pool_arrays)
    yield SimpleNamespace(
        mod=wb_env_mod,
        torch_ops=torch_ops,
        wb_config=wb_config,
        wb_observation=wb_observation,
        wb_rewards=wb_rewards,
        layout=joint_body_layout(),
        quat_to_matrix=quat_to_matrix,
        arm_config=load_arm_config(),
        pose_npz=pose_npz,
        pose_poses=poses,
        pool_npz=pool_npz,
        look_yaml=_REPO / "policy/manipulation/skills/policy_camera.yaml",
        go2_events=sys.modules[f"{pkg_name}.tasks.go2_loco_events"],
        whole_body_events=wb_events_mod,
        arm_tasks_dir=_REPO / "policy" / "locomotion" / "tasks" / "arm_aware_v2",
    )
    tmp.cleanup()
    for name in added:
        sys.modules.pop(name, None)


def _quat_from_euler(roll: float, pitch: float, yaw: float, device="cpu"):
    cr, sr = torch.cos(torch.tensor(roll / 2)), torch.sin(torch.tensor(roll / 2))
    cp, sp = torch.cos(torch.tensor(pitch / 2)), torch.sin(torch.tensor(pitch / 2))
    cy, sy = torch.cos(torch.tensor(yaw / 2)), torch.sin(torch.tensor(yaw / 2))
    qx = torch.tensor([sr, 0.0, 0.0, cr])
    qy = torch.tensor([0.0, sp, 0.0, cp])
    qz = torch.tensor([0.0, 0.0, sy, cy])

    def mul(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return torch.tensor(
            [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ]
        )

    return mul(mul(qz, qy), qx).to(device)


def _make_env(
    env_ctx,
    *,
    n: int = 3,
    config_name: str = "joint_body_v1",
    terrain_sensor: str | None = None,
    hand_goal_seen: bool | None = None,
    hand_rewards: bool | None = None,
    stage: str = "short",
    terrain_names: list[str] | None = None,
    arm_driver: str | None = None,
    body_commands: dict | None = None,
    supports_arm_replay: bool = False,
):
    cfg_dict = env_ctx.wb_config.load_config(config_name)
    import copy

    cfg_dict = copy.deepcopy(cfg_dict)
    if config_name.startswith(("joint_body_v3", "joint_body_v4")):
        cfg_dict["targets"]["pool_npz"] = str(env_ctx.pool_npz)
        cfg_dict["targets"]["look_pose_file"] = str(env_ctx.look_yaml)
    if terrain_sensor is not None:
        cfg_dict["switches"]["terrain_sensor"] = terrain_sensor
    if hand_goal_seen is not None:
        cfg_dict["switches"]["hand_goal_seen"] = hand_goal_seen
    if hand_rewards is not None:
        cfg_dict["switches"]["hand_rewards"] = hand_rewards
    if arm_driver is not None:
        cfg_dict["switches"]["arm_driver"] = arm_driver
    if body_commands is not None:
        cfg_dict["body_commands"] = copy.deepcopy(body_commands)
    env_ctx.wb_config.validate_config(cfg_dict)
    device = torch.device("cpu")
    n_bodies = 27
    eef_body = 26
    feet_bodies = [20, 21, 22, 23]
    cs_names = [
        "base",
        "base_link",
        "link1",
        "link2",
        "FL_foot",
        "FR_foot",
        "RL_foot",
        "RR_foot",
        "FL_thigh",
        "FL_calf",
        "eef_link",
    ]
    feet_cs = [4, 5, 6, 7]

    class _FakeEnv(env_ctx.mod.WholeBodyEnv):
        @property
        def device(self):
            return self._device

        @property
        def num_envs(self):
            return self._n

        @property
        def step_dt(self):
            return 0.02

        @property
        def physics_dt(self):
            return 0.005

        @property
        def max_episode_length_s(self):
            return 25.0

        @property
        def max_episode_length(self):
            return 1250

        def reset(self, seed=None, options=None):
            # Simulator reset stand-in: resample commands, reset arm pose, then reset all episodes.
            ids = torch.arange(self._n, device=self._device, dtype=torch.long)
            if getattr(self, "_use_reset_idx", False):
                self._reset_idx(ids)
                return self._get_observations(), {}
            self._reset_speed(torch.ones(self._n, dtype=torch.bool, device=self._device))
            self._arm_reset(ids)
            self._reset_episode(ids)
            return self._get_observations(), {}

    _FakeEnv.supports_arm_replay = supports_arm_replay
    env = object.__new__(_FakeEnv)
    env._device = device
    env._n = n
    env._layout = env_ctx.layout
    env._body_cfg = cfg_dict
    env._stage = stage
    env._disturbances_allowed = False
    env._quick_active = False
    env._quick_saved_stage = stage
    env._quick_saved_disturb = False
    env._torch_ops = env_ctx.torch_ops

    # ---- fake robot (interleaved runtime joint order) ----
    default_leg = torch.tensor([0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.05, -0.05, 0.0, 0.0])
    default_joint_pos = torch.zeros(n, 20)
    default_joint_pos[:, _LEG_RUNTIME_IDS] = default_leg

    class _Robot:
        def __init__(self):
            self.joint_names = list(_RUNTIME_JOINT_NAMES)
            self.data = SimpleNamespace(
                joint_pos=_Proxy(torch.zeros(n, 20)),
                default_joint_pos=_Proxy(default_joint_pos.clone()),
                joint_vel=_Proxy(torch.zeros(n, 20)),
                joint_acc=_Proxy(torch.zeros(n, 20)),
                applied_torque=_Proxy(torch.zeros(n, 20)),
                soft_joint_pos_limits=_Proxy(
                    torch.stack([torch.full((n, 20), -3.0), torch.full((n, 20), 3.0)], dim=-1)
                ),
                root_pos_w=_Proxy(torch.tensor([[0.0, 0.0, 0.38]]).repeat(n, 1)),
                root_quat_w=_Proxy(torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(n, 1)),
                root_lin_vel_b=_Proxy(torch.zeros(n, 3)),
                root_ang_vel_b=_Proxy(torch.zeros(n, 3)),
                root_com_lin_vel_b=_Proxy(torch.zeros(n, 3)),
                root_com_ang_vel_b=_Proxy(torch.zeros(n, 3)),
                projected_gravity_b=_Proxy(torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)),
                body_pos_w=_Proxy(torch.zeros(n, n_bodies, 3)),
                body_quat_w=_Proxy(torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(n, n_bodies, 1)),
                body_lin_vel_w=_Proxy(torch.zeros(n, n_bodies, 3)),
                body_mass=_Proxy(torch.ones(n, n_bodies)),
            )
            self.actuators = {
                "base_legs": SimpleNamespace(
                    stiffness=torch.full((n, 12), 30.0),
                    damping=torch.full((n, 12), 1.0),
                )
            }
            self.leg_targets = []
            self.effort_targets = []
            self.external_forces = []
            self.permanent_wrench_composer = None

        def set_joint_position_target_index(self, target, joint_ids):
            self.leg_targets.append((target.clone(), joint_ids.clone() if torch.is_tensor(joint_ids) else joint_ids))

        def set_joint_effort_target(self, target, joint_ids=None, env_ids=None):
            self.effort_targets.append((target.clone(), joint_ids, env_ids))

        def set_external_force_and_torque(self, forces, torques, body_ids=None, env_ids=None, is_global=False):
            self.external_forces.append((forces.clone(), torques.clone(), body_ids))

        def write_data_to_sim(self):
            return None

        def write_joint_position_to_sim_index(self, position, joint_ids, env_ids):
            joint_pos = self.data.joint_pos.torch.clone()
            joint_pos[env_ids[:, None], joint_ids[None, :]] = position
            self.data.joint_pos = _Proxy(joint_pos)

        def write_joint_velocity_to_sim_index(self, velocity, joint_ids, env_ids):
            joint_vel = self.data.joint_vel.torch.clone()
            joint_vel[env_ids[:, None], joint_ids[None, :]] = velocity
            self.data.joint_vel = _Proxy(joint_vel)

        def set_masses_index(self, masses, body_ids, env_ids):
            body_mass = self.data.body_mass.torch.clone()
            body_mass[env_ids[:, None], body_ids[None, :]] = masses
            self.data.body_mass = _Proxy(body_mass)

    robot = _Robot()
    env._robot = robot
    env._eef_body_idx = eef_body
    env._leg_joint_ids = list(_LEG_RUNTIME_IDS)
    env._leg_joint_ids_t = torch.tensor(_LEG_RUNTIME_IDS, dtype=torch.long)
    env._arm_joint_ids = list(_ARM_RUNTIME_IDS)
    env._arm_joint_ids_t = torch.tensor(_ARM_RUNTIME_IDS, dtype=torch.long)
    env._arm_joint_names = list(_ARM_JOINT_NAMES)
    env._hip_ids_jt = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    env._thigh_calf_ids_jt = torch.tensor([5, 6, 7, 8, 14, 15, 16, 17], dtype=torch.long)
    env._feet_ids_bd = list(feet_bodies)
    env._feet_ids_cs = list(feet_cs)
    env._base_id_cs = [0]
    env._undesired_contact_body_ids_cs = [8, 9]
    env._contact_force_map = [0, 1]
    env._contact_force_valid = torch.tensor([0, 1], dtype=torch.long)
    env._contact_force_src = torch.tensor([0, 1], dtype=torch.long)
    env._arm_contact_force_map = [0, 1]
    env._arm_contact_force_valid = torch.tensor([0, 1], dtype=torch.long)
    env._arm_contact_force_src = torch.tensor([1, 2], dtype=torch.long)

    class _ContactSensor:
        def __init__(self):
            self.body_names = list(cs_names)
            self.data = SimpleNamespace(
                net_forces_w=_Proxy(torch.zeros(n, len(cs_names), 3)),
                net_forces_w_history=_Proxy(torch.zeros(n, 3, len(cs_names), 3)),
                last_air_time=_Proxy(torch.zeros(n, len(cs_names))),
            )

    env._contact_sensor = _ContactSensor()

    height_hits = torch.zeros(n, 300, 3)
    height_hits_small = torch.zeros(n, 12, 3)
    env._height_scanner = SimpleNamespace(data=SimpleNamespace(ray_hits_w=_Proxy(height_hits)))
    env._height_scanner_small = SimpleNamespace(data=SimpleNamespace(ray_hits_w=_Proxy(height_hits_small)))

    env._actions = torch.zeros(n, 18)
    env._previous_actions = torch.zeros(n, 18)
    env._previous_previous_actions = torch.zeros(n, 18)
    env._num_actions = 12
    env._motor_zero_offset = torch.zeros(n, 12)
    env._obs_buffer = torch.zeros(n, 10, 77)
    env._depth_buffer = torch.zeros(n, 3, 25, 60)
    env._terminal_obs = torch.zeros(n, 1236)
    env._frame_dim = 77
    env._cmd_lin_vel = torch.zeros(n, 2)
    env._cmd_ang_vel = torch.zeros(n, 1)
    env._cmd_resample_intervals = torch.ones(n, 1)
    env._cmd_resample_accums = torch.zeros(n, 1)
    env._cmd_speed = torch.zeros(n, 1)
    env._cmd_goal_w = torch.zeros(n, 3)
    env._cmd_goal_b = torch.zeros(n, 3)
    env._cmd_in_place_rotation = torch.zeros(n, dtype=torch.bool)
    env._cmd_in_place_ang_vel = torch.zeros(n)
    env._fall_mask = torch.zeros(n, dtype=torch.bool)
    env._prev_feet_contact = torch.zeros(n, 4, dtype=torch.bool)
    env._reset_buf = torch.zeros(n, dtype=torch.bool)
    env._foot_clearance = torch.zeros(n, 4)
    env._physics_parameters = torch.zeros(n, 3)
    env._delta_masses = torch.zeros(n, 1)
    env._spherical_depth_gen = SimpleNamespace(
        update=lambda counter: None,
        get_depth_image=lambda: torch.zeros(n, 25, 60),
        set_occlusion_level=lambda ids, levels: None,
    )
    env._arm_occlusion_masker = SimpleNamespace(enabled=False)
    env._occlusion_level = torch.zeros(n)
    tiles = list(terrain_names) if terrain_names is not None else ["parkour_flat"] * n
    if len(tiles) != n:
        raise ValueError(f"terrain_names needs {n} entries, got {len(tiles)}")
    tile_array = np.array([[name] for name in tiles], dtype="<U32")
    env._env_terrain_names = tile_array
    is_flat = np.array([name == "parkour_flat" for name in tiles])
    direct_names = ("parkour_flat", "parkour_pyramid_stairs", "parkour_inverted_pyramid_stairs", "parkour_discrete_grid")
    is_direct = np.isin(tiles, direct_names)
    env._flat_terrain_mask = torch.tensor(is_flat, dtype=torch.bool)
    env._non_flat_terrain_mask = ~env._flat_terrain_mask
    env._gap_terrain_mask = torch.zeros(n, dtype=torch.bool)
    env._direct_command_terrain_mask = torch.tensor(is_direct, dtype=torch.bool)
    env._waypoint_command_terrain_mask = ~env._direct_command_terrain_mask
    num_rows = 4
    tile_rows = np.array(tiles, dtype="<U32")[None, :, None]
    terrain_class = SimpleNamespace(
        num_goals=4,
        terrain_names=np.tile(tile_rows, (num_rows, 1, 1)),
    )
    env._terrain = SimpleNamespace(
        terrain_generator_class=terrain_class,
        terrain_levels=torch.zeros(n, dtype=torch.long),
        env_origins=torch.zeros(n, 3),
        terrain_origins=torch.zeros(num_rows, n, 3),
    )
    env._env_terrain_cols = torch.arange(n, dtype=torch.long)
    env._terrain_goals = torch.zeros(num_rows, n, 4, 3)
    env._env_goals = torch.zeros(n, 4, 3)
    env._terrain_goal_y_shift_ranges = torch.zeros(num_rows, n, 4)
    env.num_terrain_rows = num_rows
    env._env_next_goals_idx = torch.zeros(n, dtype=torch.long)
    env._cmd_resample_interval = (4.0, 4.0)
    env._ui_in_place_rotation = torch.zeros(n, dtype=torch.bool)
    env._ui_in_place_ang_vel = torch.zeros(n)
    env._cmd_heading_offset = torch.zeros(n)
    env._cmd_commands_low = torch.tensor([0.5, 0.5, -2.0])
    env._cmd_commands_high = torch.tensor([1.0, 1.0, 2.0])
    env._cmd_not_zero_out_prob = torch.tensor([0.9, 0.75, 0.5])
    env._commands_xy_accumulation = torch.zeros(n, 2)
    env._max_move_distance = torch.zeros(n)
    env._invalidate_prob_scale = torch.ones(n)
    env._non_leg_joint_ids_t = torch.tensor([], dtype=torch.long)
    env.reset_terminated = torch.zeros(n, dtype=torch.bool)
    env.reset_time_outs = torch.zeros(n, dtype=torch.bool)
    env._first_reset = True
    env.episode_length_buf = torch.zeros(n, dtype=torch.long)
    env.common_step_counter = 0
    env.extras = {}
    env._arm_pos_scale = 1.0
    env._arm_vel_scale = 1.0
    env._dcpc_scale = 1.0
    env._arm_extra_dim = 17
    env._arm_interface = "joint_targets"

    class _ArmAction:
        def __init__(self):
            self.processed = None
            self.applied = 0
            self.resets = []

        def process_actions(self, command):
            self.processed = command.clone()

        def apply_actions(self):
            self.applied += 1

        def reset(self, env_ids):
            self.resets.append(env_ids)

    env._arm_action = _ArmAction()
    env.cfg = SimpleNamespace(
        terrain_sensor=cfg_dict["switches"]["terrain_sensor"],
        cmd_resample_interval=(4.0, 4.0),
        hand_goal_seen=cfg_dict["switches"]["hand_goal_seen"],
        arm_driver=cfg_dict["switches"]["arm_driver"],
        observation_space=1236,
        num_obs_hist=10,
        obs_proprio_dim=77,
        depth_update_freq=5,
        num_depth_stack=2,
        rewards=SimpleNamespace(undesired_contact_threshold=5.0, base_height_target=0.38),
        sim=SimpleNamespace(gravity=(0.0, 0.0, -9.81)),
        action_target_clip=(-100.0, 100.0),
        is_play_env=False,
        scene=SimpleNamespace(
            terrain=SimpleNamespace(
                terrain_generator=SimpleNamespace(
                    size=(9.0, 9.0),
                    sub_terrain_border_width=0.5,
                    sub_terrains={name: SimpleNamespace(proportion=1.0) for name in set(tiles)},
                )
            ),
            mid360=SimpleNamespace(
                pattern_cfg=SimpleNamespace(vertical_num_rays=25, horizontal_num_rays=60),
                max_distance=2.0,
            ),
        ),
    )
    arm_cfg = copy.deepcopy(env_ctx.arm_config)
    arm_cfg["reachable_pose_set"]["npz_path"] = str(env_ctx.pose_npz)
    env_ctx.mod.load_arm_aware_config = lambda: copy.deepcopy(arm_cfg)
    env._after_init()
    return env


def _set_state(env, *, root_pos=None, root_quat=None, joint_pos=None, hand_pos=None, hand_quat=None):
    n = env.num_envs
    robot = env._robot
    if root_pos is not None:
        root_pos_t = torch.as_tensor(root_pos, dtype=torch.float32)
        if root_pos_t.ndim == 1:
            root_pos_t = root_pos_t.repeat(n, 1)
        robot.data.root_pos_w = _Proxy(root_pos_t)
    if root_quat is not None:
        root_quat_t = torch.as_tensor(root_quat, dtype=torch.float32)
        if root_quat_t.ndim == 1:
            root_quat_t = root_quat_t.repeat(n, 1)
        robot.data.root_quat_w = _Proxy(root_quat_t)
    if joint_pos is not None:
        robot.data.joint_pos = _Proxy(torch.as_tensor(joint_pos, dtype=torch.float32))
    if hand_pos is not None:
        body_pos = robot.data.body_pos_w.torch.clone()
        hp = torch.as_tensor(hand_pos, dtype=torch.float32)
        if hp.ndim == 1:
            hp = hp.repeat(n, 1)
        body_pos[:, env._eef_body_idx] = hp
        robot.data.body_pos_w = _Proxy(body_pos)
    if hand_quat is not None:
        body_quat = robot.data.body_quat_w.torch.clone()
        hq = torch.as_tensor(hand_quat, dtype=torch.float32)
        if hq.ndim == 1:
            hq = hq.repeat(n, 1)
        body_quat[:, env._eef_body_idx] = hq
        robot.data.body_quat_w = _Proxy(body_quat)


def _init_episodes(env):
    ids = torch.arange(env.num_envs, dtype=torch.long)
    env._cmd_sampler.sample(ids, env._stage)
    lin, yaw = env._cmd_sampler.current()
    env._cmd_lin_vel.copy_(lin)
    env._cmd_ang_vel.copy_(yaw)
    env._reset_episode(ids)


# --------------------------------------------------------------------------- actions
def test_actions_split_by_name_with_interleaved_joint_order(env_ctx):
    env = _make_env(env_ctx, n=2)
    assert tuple(env._robot.joint_names) == _RUNTIME_JOINT_NAMES
    assert env._leg_joint_ids == _LEG_RUNTIME_IDS
    assert env._arm_joint_ids == _ARM_RUNTIME_IDS
    # core RobotGroups resolves action order by name on the interleaved runtime order
    assert env._robot_groups.leg_runtime_joint_ids.tolist() == _LEG_RUNTIME_IDS
    assert env._robot_groups.arm_runtime_joint_ids.tolist() == _ARM_RUNTIME_IDS

    default_leg = env._robot.data.default_joint_pos.torch[:, env._leg_joint_ids_t]
    nominal_arm = env._arm_offset_nominal

    # arm-only action moves only arm targets
    actions = torch.zeros(2, 18)
    actions[:, 12] = 1.5
    env._actions = torch.zeros(2, 18)
    env._pre_physics_step(actions)
    env._apply_action()
    leg_writes = env._robot.leg_targets[-1]
    assert torch.allclose(leg_writes[0], default_leg, atol=1e-6)
    assert leg_writes[1].tolist() == _LEG_RUNTIME_IDS
    arm_target = env._arm_action.processed
    assert arm_target is not None and arm_target.shape == (2, 6)
    expected_arm = nominal_arm.unsqueeze(0) + 0.20 * actions[:, 12:18]
    assert torch.allclose(arm_target, expected_arm, atol=1e-6)
    assert env._arm_action.applied == 1
    # leg targets written to the interleaved runtime leg ids (untouched by the arm action)
    assert leg_writes[0].shape == (2, 12)

    # leg-only action moves only leg targets
    actions = torch.zeros(2, 18)
    actions[:, 0] = 2.0
    env._actions = torch.zeros(2, 18)
    env._pre_physics_step(actions)
    env._apply_action()
    leg_target = env._robot.leg_targets[-1][0]
    expected_leg = default_leg.clone()
    expected_leg[:, 0] += 0.25 * 2.0
    assert torch.allclose(leg_target, expected_leg, atol=1e-6)
    assert torch.allclose(env._arm_action.processed, nominal_arm.unsqueeze(0).expand(2, 6), atol=1e-6)

    # arm target clipped to soft limits after offset + scale*action
    actions = torch.zeros(2, 18)
    actions[:, 12:18] = 100.0
    env._actions = torch.zeros(2, 18)
    env._pre_physics_step(actions)
    env._apply_action()
    assert torch.allclose(env._arm_action.processed, env._arm_soft_high.unsqueeze(0).expand(2, 6), atol=1e-6)
    actions[:, 12:18] = -100.0
    env._actions = torch.zeros(2, 18)
    env._pre_physics_step(actions)
    env._apply_action()
    assert torch.allclose(env._arm_action.processed, env._arm_soft_low.unsqueeze(0).expand(2, 6), atol=1e-6)


def test_action_targets_follow_runtime_name_order_in_observation(env_ctx):
    env = _make_env(env_ctx, n=1)
    _init_episodes(env)
    joint_pos = torch.arange(20, dtype=torch.float32).reshape(1, 20) * 0.01
    _set_state(env, joint_pos=joint_pos)
    frame = env._proprio_frame()
    default_leg = env._robot.data.default_joint_pos.torch[:, env._leg_joint_ids_t]
    # columns 9:21 leg joint pos relative default, in POLICY_JOINT_NAMES action order
    expected_leg = joint_pos[:, _LEG_RUNTIME_IDS] - default_leg
    assert torch.allclose(frame[:, 9:21], expected_leg, atol=1e-6)
    # columns 45:51 arm joint pos relative default (zeros), in ARM_JOINT_NAMES order
    assert torch.allclose(frame[:, 45:51], joint_pos[:, _ARM_RUNTIME_IDS], atol=1e-6)


# --------------------------------------------------------------------------- observation
def test_observation_total_size_and_named_slices(env_ctx):
    env = _make_env(env_ctx, n=2)
    _init_episodes(env)
    actions = torch.zeros(2, 18)
    actions[:, 0] = 0.4
    actions[:, 12] = 0.3
    env._pre_physics_step(actions)
    _set_state(
        env,
        root_pos=[0.0, 0.0, 0.38],
        root_quat=[0.0, 0.0, 0.0, 1.0],
        hand_pos=[0.5, 0.1, 0.1],
    )
    obs = env._get_observations()
    policy = obs["policy"]
    layout = env_ctx.layout
    assert tuple(policy.shape) == (2, layout.observation_space) == (2, 1236)
    assert tuple(obs["depth"].shape) == (2, 2, 25, 60)

    hist = policy[:, layout.obs_proprio_hist_range[0]:layout.obs_proprio_hist_range[1]].reshape(2, 10, 77)
    frame = hist[:, 0]
    # arm block lands in frame 45:62
    arm_block = env._arm_block_obs()
    assert torch.allclose(frame[:, 45:62], arm_block, atol=1e-5)
    # hand block lands in frame 62:77 and matches the core builder
    hand_block = env._hand_block_obs()
    assert hand_block.shape == (2, 15)
    assert torch.allclose(frame[:, 62:77], hand_block, atol=1e-5)
    assert torch.allclose(hand_block[:, 9:15], env._actions[:, 12:18] * 0.1, atol=1e-6)
    # height scan lands in 770:1070
    scan = policy[:, layout.obs_height_scan_range[0]:layout.obs_height_scan_range[1]]
    assert torch.isfinite(scan).all()
    # privileged block 1070:1159
    priv = policy[:, layout.obs_priv_range[0]:layout.obs_priv_range[1]]
    assert tuple(priv.shape) == (2, 89)
    assert torch.allclose(priv[:, 50:67], arm_block, atol=1e-5)
    assert torch.allclose(priv[:, 69:84], hand_block, atol=1e-5)
    assert torch.allclose(priv[:, 84], env.payload_mass(), atol=1e-5)
    assert torch.allclose(priv[:, 85:88], env._hand_force_base / 30.0, atol=1e-5)
    # mode = 1 standing (short stage is all standing)
    assert torch.allclose(priv[:, 88], torch.ones(2), atol=1e-5)
    # critic proprio block = noise-free current frame
    critic = policy[:, layout.obs_critic_proprio_range[0]:layout.obs_critic_proprio_range[1]]
    assert torch.allclose(critic, env._proprio_frame(), atol=1e-6)

    # newest-first history: second call shifts the previous newest into index 1
    prev_frame = frame.clone()
    _set_state(env, hand_pos=[0.45, 0.1, 0.15])
    obs2 = env._get_observations()
    hist2 = obs2["policy"][:, 0:770].reshape(2, 10, 77)
    assert torch.allclose(hist2[:, 1], prev_frame, atol=1e-5)
    assert torch.allclose(hist2[:, 9], torch.zeros(2, 77), atol=1e-6)


def test_hand_goal_seen_false_zeroes_only_hand_block(env_ctx):
    env_on = _make_env(env_ctx, n=2, hand_goal_seen=True)
    env_off = _make_env(env_ctx, n=2, hand_goal_seen=False)
    for env in (env_on, env_off):
        _init_episodes(env)
        env._pre_physics_step(torch.zeros(2, 18))
        _set_state(env, root_pos=[0.0, 0.0, 0.38], hand_pos=[0.5, 0.1, 0.1])
    torch.manual_seed(7)
    obs_on = env_on._get_observations()["policy"]
    torch.manual_seed(7)
    obs_off = env_off._get_observations()["policy"]
    layout = env_ctx.layout
    h_on = obs_on[:, 0:770].reshape(2, 10, 77)
    h_off = obs_off[:, 0:770].reshape(2, 10, 77)
    assert torch.allclose(h_off[:, :, 62:77], torch.zeros(2, 10, 15), atol=0.0)
    assert torch.allclose(h_off[:, :, :62], h_on[:, :, :62], atol=1e-6)
    assert (h_on[:, 0, 62:77].abs().sum() > 0)
    # privileged hand block zero, other privileged columns unchanged
    p_on = obs_on[:, 1070:1159]
    p_off = obs_off[:, 1070:1159]
    assert torch.allclose(p_off[:, 69:84], torch.zeros(2, 15), atol=0.0)
    assert torch.allclose(p_off[:, :69], p_on[:, :69], atol=1e-6)
    assert torch.allclose(p_off[:, 84:], p_on[:, 84:], atol=1e-6)
    # critic proprio hand block zero
    c_on = obs_on[:, 1159:1236]
    c_off = obs_off[:, 1159:1236]
    assert torch.allclose(c_off[:, 62:77], torch.zeros(2, 15), atol=0.0)
    assert torch.allclose(c_off[:, :62], c_on[:, :62], atol=1e-6)


def test_terrain_sensor_none_gives_zero_depth(env_ctx):
    env = _make_env(env_ctx, n=2, config_name="joint_body_debug", terrain_sensor="none")
    _init_episodes(env)
    env._pre_physics_step(torch.zeros(2, 18))
    obs = env._get_observations()
    assert tuple(obs["depth"].shape) == (2, 2, 25, 60)
    assert torch.all(obs["depth"] == 0.0)
    assert env._mid360 is None


# --------------------------------------------------------------------------- hand frame
def test_hand_error_heading_frame_invariance_and_tilt_sink_sensitivity(env_ctx):
    env = _make_env(env_ctx, n=1)
    _init_episodes(env)
    target_h = torch.tensor([[0.5, 0.1, 0.2]])
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    env.set_command(
        hand_pos=target_h,
        hand_quat=identity,
        base_lin_vel=[[0.0, 0.0]],
        base_yaw_rate=0.0,
    )
    root = torch.tensor([1.0, 2.0, 0.38])
    hand_local = target_h[0]
    # baseline: upright, nominal height, hand at target -> zero error
    _set_state(env, root_pos=root, root_quat=identity, hand_pos=root + hand_local, hand_quat=identity)
    pos0, rot0 = env.hand_error()
    assert pos0.item() == pytest.approx(0.0, abs=1e-6)
    assert rot0.item() == pytest.approx(0.0, abs=1e-6)

    # base translates: hand moves rigidly -> same error
    moved_root = root + torch.tensor([1.0, -0.5, 0.0])
    _set_state(env, root_pos=moved_root, root_quat=identity, hand_pos=moved_root + hand_local, hand_quat=identity)
    pos_m, rot_m = env.hand_error()
    assert pos_m.item() == pytest.approx(pos0.item(), abs=1e-6)
    assert rot_m.item() == pytest.approx(rot0.item(), abs=1e-6)

    # base yaws with the hand: target fixed in heading frame -> same error
    yaw = 0.7
    yaw_q = _quat_from_euler(0.0, 0.0, yaw)
    rot_yaw = env_ctx.quat_to_matrix(yaw_q)
    hand_w = root + (rot_yaw @ hand_local)
    _set_state(env, root_pos=root, root_quat=yaw_q, hand_pos=hand_w, hand_quat=yaw_q)
    pos_y, rot_y = env.hand_error()
    assert pos_y.item() == pytest.approx(pos0.item(), abs=1e-6)
    assert rot_y.item() == pytest.approx(rot0.item(), abs=1e-6)

    # base pitches with the hand: error changes
    pitch = 0.5
    pitch_q = _quat_from_euler(0.0, pitch, 0.0)
    rot_pitch = env_ctx.quat_to_matrix(pitch_q)
    hand_w = root + (rot_pitch @ hand_local)
    _set_state(env, root_pos=root, root_quat=pitch_q, hand_pos=hand_w, hand_quat=pitch_q)
    pos_p, rot_p = env.hand_error()
    assert pos_p.item() > 0.05
    assert rot_p.item() > 0.1

    # base sinks 0.1 m: target stays at ground + nominal height -> error changes (z)
    sunk_root = root - torch.tensor([0.0, 0.0, 0.1])
    _set_state(
        env,
        root_pos=sunk_root,
        root_quat=identity,
        hand_pos=sunk_root + hand_local,
        hand_quat=identity,
    )
    pos_s, rot_s = env.hand_error()
    assert pos_s.item() == pytest.approx(0.1, abs=1e-6)
    assert pos_s.item() != pytest.approx(pos0.item(), abs=1e-3)


def test_target_equal_to_current_hand_pose_gives_zero_angle_error_through_frames(env_ctx):
    env = _make_env(env_ctx, n=2)
    _init_episodes(env)
    hand_pos = torch.tensor([0.5, 0.1, 0.2]).repeat(2, 1)
    hand_quat = _quat_from_euler(0.3, -0.2, 0.4).expand(2, 4)
    _set_state(
        env,
        root_pos=torch.tensor([0.3, -0.2, 0.38]),
        root_quat=torch.tensor([0.0, 0.0, 0.0, 1.0]),
        hand_pos=hand_pos,
        hand_quat=hand_quat,
    )
    pos_h, quat_h = env.hand_state()
    env._target_pos_h.copy_(pos_h)
    env._target_quat_h.copy_(quat_h)
    frames = env._hand_and_target_frames()
    pos_err = torch.linalg.norm(frames["target_pos_b"] - frames["hand_pos_b"], dim=-1)
    rot_err = env_ctx.mod._quat_angle(frames["hand_quat_b"], frames["target_quat_b"])
    assert float(pos_err.max()) < 1e-5
    assert float(rot_err.max()) < 1e-6


# --------------------------------------------------------------------------- rewards
def test_reward_heads_sum_and_standing_height_and_posture_penalties(env_ctx):
    env = _make_env(env_ctx, n=3)
    env.begin_quick_test(1)  # env0 standing/reachable, env1 standing/low, env2 walking 0.5 m/s
    env._pre_physics_step(torch.zeros(3, 18))
    # base height 0.25 m (root z 0.25, flat ground z=0 in height scanner); non-zero leg posture
    joint_pos = torch.zeros(3, 20)
    joint_pos[:, env._leg_joint_ids_t] = 0.3
    _set_state(env, root_pos=[0.0, 0.0, 0.25], joint_pos=joint_pos)
    total = env._get_rewards()
    heads = env.extras["reward_heads"]
    assert tuple(heads.shape) == (3, 2)
    assert torch.allclose(heads.sum(dim=1), total, atol=1e-6)
    # per-term episode sums in log keys and equal to combined contributions
    for name in ("base_height_l2", "joint_pos_penalty_l1", "hip_pos_penalty_l1", "hand_pose_tracking"):
        assert name in env._episode_sums
    # env0 standing at 0.25 m (inside [0.20,0.42]): zero height and posture penalties
    assert env._episode_sums["base_height_l2"][0].item() == pytest.approx(0.0, abs=1e-9)
    assert env._episode_sums["joint_pos_penalty_l1"][0].item() == pytest.approx(0.0, abs=1e-9)
    assert env._episode_sums["hip_pos_penalty_l1"][0].item() == pytest.approx(0.0, abs=1e-9)
    # env2 walking at 0.25 m: same height and posture penalties are NOT zero
    assert env._episode_sums["base_height_l2"][2].item() < 0.0
    assert env._episode_sums["joint_pos_penalty_l1"][2].item() < 0.0
    assert env._episode_sums["hip_pos_penalty_l1"][2].item() < 0.0
    # hand head is zero when hand terms absent / zero? hand pose tracking is positive (not standing-specific)
    assert heads[0, 1].item() != 0.0


def test_v2_rewards_log_split_hand_terms_and_level_body(env_ctx):
    env = _make_env(env_ctx, n=3, config_name="joint_body_v2")
    _init_episodes(env)
    env._pre_physics_step(torch.zeros(3, 18))
    _set_state(env, root_pos=[0.0, 0.0, 0.38])
    env._get_rewards()
    for name in ("hand_position_tracking", "hand_angle_tracking", "level_body"):
        assert name in env._episode_sums, name
    assert "hand_position_tracking" in env._reward_weights and "hand_angle_tracking" in env._reward_weights
    assert env._reward_weights["level_body"] == -2.5


def test_rewards_without_hand_terms_and_debug_paper_table(env_ctx):
    env = _make_env(env_ctx, n=2, hand_rewards=False)
    _init_episodes(env)
    env._pre_physics_step(torch.zeros(2, 18))
    _set_state(env, root_pos=[0.0, 0.0, 0.38])
    total = env._get_rewards()
    heads = env.extras["reward_heads"]
    assert torch.allclose(heads[:, 1], torch.zeros(2), atol=0.0)
    assert torch.allclose(heads.sum(dim=1), total, atol=1e-6)
    assert "hand_pose_tracking" not in env._episode_sums
    assert "arm_contact" not in env._episode_sums

    env_dbg = _make_env(
        env_ctx, n=2, config_name="joint_body_debug", terrain_sensor="none"
    )
    _init_episodes(env_dbg)
    env_dbg._pre_physics_step(torch.zeros(2, 18))
    total_dbg = env_dbg._get_rewards()
    heads_dbg = env_dbg.extras["reward_heads"]
    assert torch.allclose(heads_dbg.sum(dim=1), total_dbg, atol=1e-6)
    assert torch.isfinite(total_dbg).all()


# --------------------------------------------------------------------------- quick test / commands
def test_quick_test_groups_commands_and_restore(env_ctx):
    env = _make_env(env_ctx, n=8)
    _init_episodes(env)
    # external command + payload on an env that will be in the walking quick-test group
    env.set_command(
        hand_pos=[[0.4, 0.0, 0.1]],
        hand_quat=[[0.0, 0.0, 0.0, 1.0]],
        base_lin_vel=[[0.2, 0.0]],
        base_yaw_rate=0.1,
        env_ids=[5],
    )
    external_cmd = env._external_cmd[5].clone()
    env.set_payload_mass(0.3, env_ids=[5])
    env.begin_quick_test(2)
    assert env.quick_test_groups.tolist() == [0, 0, 1, 1, 2, 2, -1, -1]
    # begin_quick_test resets ALL envs; targets start from the reset arm pose (no instant jump)
    for i in range(8):
        assert torch.allclose(env._target_pos_h[i], env._arm_reset_pos[i], atol=1e-6)
        assert torch.allclose(env._target_quat_h[i], env._arm_reset_quat[i], atol=1e-6)
        assert torch.allclose(env._target_pos_h[i], env._fk_pose(env._arm_reset_q[i : i + 1])[0][0], atol=1e-6)
    assert torch.allclose(env._cmd_lin_vel[:4], torch.zeros(4, 2), atol=0.0)
    assert torch.allclose(env._cmd_ang_vel[:4], torch.zeros(4, 1), atol=0.0)
    assert torch.allclose(env._cmd_lin_vel[4:6], torch.tensor([[0.5, 0.0]]).repeat(2, 1), atol=1e-6)
    assert torch.allclose(env._cmd_ang_vel[4:6], torch.zeros(2, 1), atol=0.0)
    assert env._standing_mask().tolist() == [True, True, True, True, False, False, True, True]
    # future resample families: group 0 reachable, group 1 low, group 2 reachable
    probs = env._hand_target_sampler._family_probs
    assert probs[0].argmax().item() == 0 and probs[1].argmax().item() == 0
    assert probs[2].argmax().item() == 1 and probs[3].argmax().item() == 1
    assert probs[4].argmax().item() == 0 and probs[5].argmax().item() == 0
    # payload zero for the three quick groups (all 6), untouched elsewhere
    assert torch.allclose(env.payload_mass()[:6], torch.zeros(6), atol=0.0)
    # subsequent step keeps quick groups' commands and turns disturbances off
    env.set_stage("full", True)
    assert env.disturbances_allowed() is True
    env._cmd_sampler.sample(torch.arange(8), "full")  # would be random; quick must win
    env._pre_physics_step(torch.zeros(8, 18))
    assert torch.allclose(env._cmd_lin_vel[:4], torch.zeros(4, 2), atol=0.0)
    assert torch.allclose(env._cmd_lin_vel[4:6], torch.tensor([[0.5, 0.0]]).repeat(2, 1), atol=1e-6)
    assert torch.allclose(env._hand_force_base, torch.zeros(8, 3), atol=0.0)
    # push event is off during the quick test
    before = len(env._robot.external_forces)
    env_ctx.whole_body_events.randomize_push_robot(
        env, None, {"x": (1.0, 1.0)}
    )
    assert len(env._robot.external_forces) == before

    env.set_stage("short", False)
    env.end_quick_test()
    assert env._quick_active is False
    assert env.quick_test_groups.tolist() == [-1] * 8
    assert env._stage == "short"
    assert env.disturbances_allowed() is False
    # reset all envs: quick commands gone, payload and external command restored on env 5
    assert torch.allclose(env._cmd_lin_vel[:5], torch.zeros(5, 2), atol=1e-6)
    assert torch.allclose(env._cmd_lin_vel[6:], torch.zeros(2, 2), atol=1e-6)
    assert torch.allclose(env._cmd_lin_vel[5], external_cmd[7:9], atol=1e-6)
    assert torch.allclose(env._cmd_ang_vel[5, 0], external_cmd[9], atol=1e-6)
    assert torch.allclose(env._target_pos_h[5], external_cmd[0:3], atol=1e-6)
    assert env._external_mask[5].item() is True
    assert env.payload_mass()[5].item() == pytest.approx(0.3, abs=1e-6)
    assert torch.allclose(env.payload_mass()[:5], torch.zeros(5), atol=0.0)


def test_stage_restore_and_disturbance_gate(env_ctx):
    env = _make_env(env_ctx, n=3)
    _init_episodes(env)
    env.set_stage("full", True)
    assert env.disturbances_allowed() is True
    env.begin_quick_test(1)
    assert env.disturbances_allowed() is True  # flag stays; quick test gates application
    env._pre_physics_step(torch.zeros(3, 18))
    assert torch.allclose(env._hand_force_base, torch.zeros(3, 3), atol=0.0)
    env.end_quick_test()
    assert env._stage == "full"
    assert env.disturbances_allowed() is True
    # short stage can never enable disturbances
    env.set_stage("short", True)
    assert env.disturbances_allowed() is False
    with pytest.raises(ValueError):
        env.set_stage("bogus", True)


def test_set_arm_joint_targets_and_release(env_ctx):
    env = _make_env(env_ctx, n=2)
    _init_episodes(env)
    q = torch.tensor([[0.2, 1.0, 0.8, 0.0, 0.0, 0.0], [0.1, 0.9, 0.7, 0.1, -0.1, 0.2]])
    env.set_arm_joint_targets(q, env_ids=[0, 1])
    env._pre_physics_step(torch.zeros(2, 18))
    expected = q.clamp(min=env._arm_soft_low, max=env._arm_soft_high)
    assert torch.allclose(env._arm_action.processed, expected, atol=1e-6)
    fk_pos, _ = env._fk_pose(expected)
    assert torch.allclose(env._dcpc_goal_pos_b(device=torch.device("cpu"), dtype=torch.float32), fk_pos, atol=1e-5)
    env.release_command()
    env._pre_physics_step(torch.zeros(2, 18))
    nominal = env._arm_offset_nominal.unsqueeze(0).expand(2, 6)
    assert torch.allclose(env._arm_action.processed, nominal, atol=1e-6)


def test_set_command_validation_and_release(env_ctx):
    env = _make_env(env_ctx, n=2)
    _init_episodes(env)
    with pytest.raises(ValueError):
        env.set_command(hand_pos=[2.0, 0.0, 0.0], hand_quat=[0, 0, 0, 1], base_lin_vel=[0, 0], base_yaw_rate=0)
    with pytest.raises(ValueError):
        env.set_command(hand_pos=[0.3, 0, 0], hand_quat=[0, 0, 0, 2], base_lin_vel=[0, 0], base_yaw_rate=0)
    env.set_command(
        hand_pos=[0.4, 0.1, 0.2], hand_quat=[0, 0, 0, 1], base_lin_vel=[0.3, -0.1], base_yaw_rate=0.2
    )
    assert env._external_mask.all()
    assert torch.allclose(env._cmd_lin_vel, torch.tensor([[0.3, -0.1]]).expand(2, 2), atol=1e-6)
    samplers_lin, samplers_yaw = env._cmd_sampler.current()
    env.release_command()
    assert not bool(env._external_mask.any())
    assert torch.allclose(env._cmd_lin_vel, samplers_lin, atol=1e-6)
    assert torch.allclose(env._cmd_ang_vel, samplers_yaw, atol=1e-6)


def test_fall_mask_base_height_and_set_payload_mass(env_ctx):
    env = _make_env(env_ctx, n=2)
    _init_episodes(env)
    env._pre_physics_step(torch.zeros(2, 18))
    _set_state(env, root_pos=[0.0, 0.0, 0.38])
    died, time_out = env._get_dones()
    assert not bool(died.any())
    assert not bool(env.fall_mask().any())
    # base height under 0.15 m is a test fall, not a training termination
    _set_state(env, root_pos=[0.0, 0.0, 0.12])
    died, _ = env._get_dones()
    assert not bool(died.any())
    assert bool(env.fall_mask().all())
    # payload setter works in play (fraction 0 means no startup mass)
    env2 = _make_env(env_ctx, n=2, terrain_sensor="none")
    env2._payload_term = None  # play-like: no startup event instance
    env2.set_payload_mass(0.3, env_ids=[1])
    assert env2.payload_mass()[1].item() == pytest.approx(0.3, abs=1e-6)
    assert env2.payload_mass()[0].item() == pytest.approx(0.0, abs=1e-6)
    assert env2._robot.data.body_mass.torch[1, env2._eef_body_idx].item() > 1.0


# --------------------------------------------------------------------------- rework1 additions
def test_leg_gains_single_setting_and_accessors(env_ctx):
    env = _make_env(env_ctx, n=3)
    # configured 25 / 0.5 +/- 10% applies in reset hook for all resets / Play
    assert env._leg_gain_stiffness == pytest.approx(25.0)
    assert env._leg_gain_damping == pytest.approx(0.5)
    assert env._leg_gain_relative_range == pytest.approx(0.1)
    env._write_leg_gains(torch.arange(3), torch.full((3, 12), 99.0), torch.full((3, 12), 9.0))
    stiffness, damping = env.leg_gains()
    assert stiffness.shape == (3, 12) and damping.shape == (3, 12)
    assert bool(((stiffness >= 25.0 * 0.9 - 1e-5) & (stiffness <= 25.0 * 1.1 + 1e-5)).all())
    assert bool(((damping >= 0.5 * 0.9 - 1e-5) & (damping <= 0.5 * 1.1 + 1e-5)).all())
    assert not torch.allclose(stiffness, torch.full_like(stiffness, 99.0))
    # exact set with relative_range=0 on chosen envs only
    env.set_leg_gains(30.0, 1.0, 0.0, env_ids=[0, 2])
    stiffness, damping = env.leg_gains()
    assert torch.allclose(stiffness[[0, 2]], torch.full((2, 12), 30.0), atol=1e-6)
    assert torch.allclose(damping[[0, 2]], torch.full((2, 12), 1.0), atol=1e-6)
    assert bool((stiffness[1] <= 25.0 * 1.1 + 1e-5).all())
    # privileged stiffness/damping inputs follow the actuator tensors
    _init_episodes(env)
    env._pre_physics_step(torch.zeros(3, 18))
    _set_state(env, root_pos=[0.0, 0.0, 0.38])
    obs = env._get_observations()["policy"]
    priv = obs[:, 1070:1159]
    assert torch.allclose(priv[0, 44], torch.tensor(30.0 * 0.01), atol=1e-6)
    assert torch.allclose(priv[0, 45], torch.tensor(1.0 * 0.25), atol=1e-6)
    # relative range validation
    with pytest.raises(ValueError):
        env.set_leg_gains(25.0, 0.5, 1.0)
    with pytest.raises(ValueError):
        env.set_leg_gains(0.0, 0.5, 0.1)


def test_reachable_pose_set_from_npz_and_errors(env_ctx):
    env = _make_env(env_ctx, n=2)
    assert torch.allclose(env._poses_q, torch.as_tensor(env_ctx.pose_poses))
    arm_cfg = copy.deepcopy(env_ctx.arm_config)
    arm_cfg["reachable_pose_set"]["npz_path"] = "/nonexistent/reachable_pose_set.npz"
    with pytest.raises(FileNotFoundError):
        env._build_reachable_poses(arm_cfg)
    import numpy as np

    bad = env_ctx.pose_npz.parent / "bad_pose_set.npz"
    np.savez(bad, poses=np.zeros((4, 5), dtype=np.float32))
    arm_cfg["reachable_pose_set"]["npz_path"] = str(bad)
    with pytest.raises(ValueError):
        env._build_reachable_poses(arm_cfg)
    empty = env_ctx.pose_npz.parent / "empty_pose_set.npz"
    np.savez(empty, poses=np.zeros((0, 6), dtype=np.float32))
    arm_cfg["reachable_pose_set"]["npz_path"] = str(empty)
    with pytest.raises(ValueError):
        env._build_reachable_poses(arm_cfg)


def test_trunk_geometry_built_from_arm_aware_config_and_errors(env_ctx):
    env = _make_env(env_ctx, n=2)
    geometry = env._trunk_geometry_data
    assert geometry is not None and len(geometry) == 9
    torch_mask, kin, capsules, box_min, box_max, gripper_m, excluded, clearance, enabled = geometry
    sc = env_ctx.arm_config["reachable_pose_set"]["self_collision_filter"]
    size = torch.tensor(sc["trunk_box_size_m"], dtype=torch.float64)
    center = torch.tensor(sc.get("trunk_box_center_m", (0.0, 0.0, 0.0)), dtype=torch.float64)
    assert torch.allclose(box_min, center - 0.5 * size, atol=1e-6)
    assert torch.allclose(box_max, center + 0.5 * size, atol=1e-6)
    assert excluded == set(sc.get("excluded_links", []))
    assert enabled is True and len(capsules) > 0
    overlap = env._arm_trunk_overlap_fn(torch.zeros(2, 6))
    assert overlap.shape == (2,) and overlap.dtype == torch.bool
    bad = copy.deepcopy(env_ctx.arm_config)
    bad["reachable_pose_set"]["self_collision_filter"]["capsule_config_path"] = "/nonexistent/cases.yaml"
    with pytest.raises(FileNotFoundError):
        env._build_trunk_geometry(bad)


def test_motor_zero_offset_event_survives_n_12(env_ctx):
    env = _make_env(env_ctx, n=3)
    assert env._num_actions == 12
    assert env._motor_zero_offset.shape == (3, 12)
    assert torch.allclose(env._motor_zero_offset, torch.zeros(3, 12))
    math_mod = sys.modules["isaaclab.utils.math"]

    def _sample_uniform(low, high, shape, device):
        return torch.rand(shape, device=device) * (high - low) + low

    math_mod.sample_uniform = _sample_uniform
    env_ctx.go2_events.randomize_motor_zero_offset(env, torch.tensor([0, 2], dtype=torch.long), (-0.035, 0.035))
    assert env._motor_zero_offset.shape == (3, 12)
    assert bool((env._motor_zero_offset[[0, 2]].abs() > 0).any())
    assert bool((env._motor_zero_offset[[0, 2]].abs() <= 0.035 + 1e-6).all())
    assert torch.allclose(env._motor_zero_offset[1], torch.zeros(12))


def test_play_task_points_to_play_cfg(env_ctx):
    spec = sys.modules["policy.locomotion.plugins.jeplo_lab3.env.register"] if False else None
    # load register with fake gym
    reg = _load("_jenv_wb_register_test", _ENV / "register.py")
    reg.reset_registration_for_tests()

    class _Gym:
        def __init__(self):
            self.registered = {}

        def register(self, **kw):
            self.registered[kw["id"]] = kw

    gym = _Gym()
    reg.register_whole_body(gym_module=gym)
    train = gym.registered[reg.WHOLE_BODY_TRAIN_TASK_ID]
    play = gym.registered[reg.WHOLE_BODY_PLAY_TASK_ID]
    assert train["kwargs"]["env_cfg_entry_point"].endswith(":WholeBodyEnvCfg")
    assert play["kwargs"]["env_cfg_entry_point"].endswith(":WholeBodyEnvCfg_PLAY")
    specs = reg.whole_body_task_specs()
    assert specs[0][2] == reg.ENV_CFG_ENTRY_POINT_WHOLE_BODY
    assert specs[1][2] == reg.ENV_CFG_ENTRY_POINT_WHOLE_BODY_PLAY


def test_stage_long_is_rejected(env_ctx):
    env = _make_env(env_ctx, n=2)
    with pytest.raises(ValueError):
        env.set_stage("long", True)


def test_set_payload_mass_writes_all_envs_in_one_call(env_ctx):
    n = 4
    base_mass = torch.ones(n, 5)
    base_mass[:, 1] = 2.0
    base_inertia = torch.ones(n, 5, 9) * 3.0
    base_inertia[:, 1, :] = torch.arange(9, dtype=torch.float32) + 1.0

    class _Asset:
        def __init__(self):
            self.mass_calls = []
            self.inertia_calls = []

        def set_masses_index(self, masses, body_ids, env_ids):
            self.mass_calls.append((masses.clone(), body_ids.clone(), env_ids.clone()))

        def set_inertias_index(self, inertias, body_ids, env_ids):
            assert inertias.shape == (env_ids.numel(), body_ids.numel(), 9)  # Lab's own check
            self.inertia_calls.append((inertias.clone(), body_ids.clone(), env_ids.clone()))

    asset = _Asset()
    term = object.__new__(env_ctx.whole_body_events.randomize_payload_mass)
    term._inner = SimpleNamespace(
        asset=asset,
        default_mass=base_mass.clone(),
        default_inertia=base_inertia.clone(),
    )
    term._asset_cfg = SimpleNamespace(body_ids=[1], body_names=("eef_link",))
    term.payload_mass = torch.zeros(n)
    env = SimpleNamespace(device=torch.device("cpu"), num_envs=n)
    payload = torch.tensor([0.0, 0.1, 0.35, 0.6])
    term.set_payload_mass(env, torch.arange(n), payload)
    assert len(asset.mass_calls) == 1
    assert len(asset.inertia_calls) == 1
    masses, body_ids, env_ids = asset.mass_calls[0]
    assert masses.shape == (n, 1)
    assert torch.allclose(masses[:, 0], base_mass[:, 1] + payload, atol=1e-6)
    assert body_ids.tolist() == [1] and env_ids.tolist() == [0, 1, 2, 3]
    inertias, body_ids_i, env_ids_i = asset.inertia_calls[0]
    ratios = ((base_mass[:, 1] + payload) / base_mass[:, 1]).unsqueeze(-1)
    expected_inertia = base_inertia[:, 1, :] * ratios
    assert torch.allclose(inertias[:, 0], expected_inertia, atol=1e-5)
    assert body_ids_i.tolist() == [1] and env_ids_i.tolist() == [0, 1, 2, 3]
    assert torch.allclose(term.payload_mass, payload, atol=1e-6)


# --------------------------------------------------------------------------- v3 mixed ground
_V3_MIXED = [
    "parkour_flat",
    "parkour_box",
    "parkour_flat",
    "parkour_discrete_grid",
    "parkour_pyramid_stairs",
    "parkour_flat",
    "parkour_discrete_obstacles",
    "parkour_inverted_pyramid_stairs",
]


def test_v3_hard_mask_quick_test_uses_flat_ids_only_and_keeps_hard_levels(env_ctx):
    tiles = ["parkour_box"] * 4 + ["parkour_flat"] * 4
    env = _make_env(env_ctx, n=8, config_name="joint_body_v3", terrain_names=tiles, stage="full")
    assert env.hard_ground_mask.tolist() == [True] * 4 + [False] * 4
    env._terrain.terrain_levels.copy_(torch.tensor([1, 2, 3, 0, 0, 0, 0, 0]))
    before = env._terrain.terrain_levels.clone()
    env.begin_quick_test(2)
    assert env.quick_test_groups.tolist() == [-1, -1, -1, -1, 0, 1, 2, -1]
    assert torch.equal(env._terrain.terrain_levels, before)
    env.end_quick_test()
    assert torch.equal(env._terrain.terrain_levels, before)


def test_v3_body_fixed_goal_and_base_frame_set_command(env_ctx):
    env = _make_env(
        env_ctx, n=2, config_name="joint_body_v3",
        terrain_names=["parkour_box", "parkour_flat"], stage="full",
    )
    env.reset()
    frames0 = env._hand_and_target_frames()
    hard_pos0 = frames0["target_pos_b"][0].clone()
    hard_quat0 = frames0["target_quat_b"][0].clone()
    flat_pos0 = frames0["target_pos_b"][1].clone()
    pitch_q = _quat_from_euler(0.0, 0.4, 0.0)
    _set_state(env, root_pos=[0.0, 0.0, 0.38], root_quat=pitch_q)
    frames1 = env._hand_and_target_frames()
    assert torch.allclose(frames1["target_pos_b"][0], hard_pos0, atol=1e-6)
    assert torch.allclose(frames1["target_quat_b"][0], hard_quat0, atol=1e-6)
    assert not torch.allclose(frames1["target_pos_b"][1], flat_pos0, atol=1e-4)
    # Hard robots read external hand poses in the base frame.
    env.set_command(
        hand_pos=[0.40, 0.10, 0.20], hand_quat=[0.0, 0.0, 0.0, 1.0],
        base_lin_vel=[0.0, 0.0], base_yaw_rate=0.0, env_ids=[0],
    )
    frames2 = env._hand_and_target_frames()
    assert torch.allclose(frames2["target_pos_b"][0], torch.tensor([0.40, 0.10, 0.20]), atol=1e-6)
    assert torch.allclose(frames2["target_quat_b"][0], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-6)
    _set_state(env, root_pos=[0.0, 0.0, 0.38], root_quat=_quat_from_euler(0.0, 0.7, 0.0))
    frames3 = env._hand_and_target_frames()
    assert torch.allclose(frames3["target_pos_b"][0], torch.tensor([0.40, 0.10, 0.20]), atol=1e-6)
    # Release returns the hard robot's hand goal to its reset (stowed+jitter) pose.
    env.release_command()
    frames4 = env._hand_and_target_frames()
    assert torch.allclose(frames4["target_pos_b"][0], env._arm_reset_pos[0], atol=1e-6)
    assert torch.allclose(frames4["target_quat_b"][0], env._arm_reset_quat[0], atol=1e-6)
    assert not hasattr(env, "_saved_hard_lin") and not hasattr(env, "_saved_hard_target_pos_b")


def test_v3_hard_dones_and_fall_mask(env_ctx):
    env = _make_env(
        env_ctx, n=2, config_name="joint_body_v3",
        terrain_names=["parkour_box", "parkour_flat"], stage="full",
    )
    _init_episodes(env)
    env._pre_physics_step(torch.zeros(2, 18))
    _set_state(env, root_pos=[0.0, 0.0, 0.38], root_quat=[0.0, 0.0, 0.0, 1.0])
    died, _ = env._get_dones()
    assert not bool(died.any()) and not bool(env.fall_mask().any())
    # Trunk contact ends flat episodes but not hard ones.
    forces = env._contact_sensor.data.net_forces_w.torch.clone()
    forces[:, 0, 2] = 10.0
    env._contact_sensor.data.net_forces_w = _Proxy(forces)
    died, _ = env._get_dones()
    assert died.tolist() == [False, True]
    forces[:, 0, 2] = 0.0
    env._contact_sensor.data.net_forces_w = _Proxy(forces)
    # Base height below 0.15 m is a flat fall only.
    _set_state(env, root_pos=[0.0, 0.0, 0.10])
    died, _ = env._get_dones()
    assert not bool(died.any())
    assert env.fall_mask().tolist() == [False, True]
    # Roll 1.2 rad: hard fall statistic on, episode continues; 1.6 rad ends both.
    _set_state(env, root_pos=[0.0, 0.0, 0.38], root_quat=_quat_from_euler(1.2, 0.0, 0.0))
    died, _ = env._get_dones()
    assert not bool(died.any())
    assert env.fall_mask().tolist() == [True, False]
    _set_state(env, root_pos=[0.0, 0.0, 0.38], root_quat=_quat_from_euler(1.6, 0.0, 0.0))
    died, _ = env._get_dones()
    assert died.tolist() == [True, True]


def test_v3_local_slope_aligned_roll_zero_and_pitch_free(env_ctx):
    env = _make_env(
        env_ctx, n=1, config_name="joint_body_v3", terrain_names=["parkour_box"], stage="full",
    )
    env.reset()
    root = torch.tensor([0.0, 0.0, 0.38])
    xs = torch.linspace(-0.8, 0.8, 20)
    ys = torch.linspace(-0.6, 0.6, 15)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")
    slope = 0.25
    hits = torch.zeros(300, 3)
    hits[:, 0] = grid_x.reshape(-1)
    hits[:, 1] = grid_y.reshape(-1)
    hits[:, 2] = torch.tan(torch.tensor(slope)) * hits[:, 1]
    env._height_scanner = SimpleNamespace(data=SimpleNamespace(ray_hits_w=_Proxy(hits.unsqueeze(0))))
    _set_state(env, root_pos=root, root_quat=[0.0, 0.0, 0.0, 1.0])
    ground_roll = env._local_ground_roll()
    assert float(ground_roll[0]) == pytest.approx(slope, abs=0.02)
    # Robot aligned with the side slope (roll = ground roll, any pitch) has zero hard roll penalty.
    _set_state(env, root_pos=root, root_quat=_quat_from_euler(slope, 0.4, 0.0))
    frames_inputs = env._reward_inputs()
    v3 = env._body_cfg
    rates = env_ctx.wb_rewards.added_reward_rates(frames_inputs, v3)
    assert float(rates["level_roll_hard"][0]) == pytest.approx(0.0, abs=1e-3)
    # Pure pitch on level ground is never punished by level_roll_hard.
    env._height_scanner = SimpleNamespace(
        data=SimpleNamespace(ray_hits_w=_Proxy(torch.zeros(1, 300, 3)))
    )
    _set_state(env, root_pos=root, root_quat=_quat_from_euler(0.0, 0.6, 0.0))
    rates = env_ctx.wb_rewards.added_reward_rates(env._reward_inputs(), v3)
    assert float(rates["level_roll_hard"][0]) == pytest.approx(0.0, abs=1e-6)


def test_v3_goal_reached_raises_hard_level_and_flat_stays_zero(env_ctx):
    env = _make_env(
        env_ctx, n=2, config_name="joint_body_v3",
        terrain_names=["parkour_box", "parkour_flat"], stage="full",
    )
    _init_episodes(env)
    env._first_reset = False
    env._env_next_goals_idx[0] = 4  # all waypoint goals covered
    env._env_next_goals_idx[1] = 4
    env._reset_idx(torch.tensor([0, 1]))
    assert env._terrain.terrain_levels.tolist() == [1, 0]


def test_v3_level_restore_per_terrain_type(env_ctx):
    tiles = ["parkour_flat", "parkour_box", "parkour_discrete_grid", "parkour_pyramid_stairs"]
    env = _make_env(env_ctx, n=4, config_name="joint_body_v3", terrain_names=tiles, stage="full")
    _init_episodes(env)
    saved = {
        "common_step_counter": 12,
        "terrain_levels": torch.tensor([1, 2, 3, 3]),
        "terrain_names": ["parkour_flat", "parkour_box", "parkour_box", "parkour_box"],
    }
    env.load_curriculum_state(saved)
    levels = env._terrain.terrain_levels.tolist()
    assert levels[0] == 1
    assert levels[1] in (2, 3)
    assert levels[2] == 0 and levels[3] == 0
    # A v2-style checkpoint (all flat, level 0) starts every hard robot at level 0.
    env.load_curriculum_state(
        {
            "common_step_counter": 0,
            "terrain_levels": torch.zeros(4, dtype=torch.long),
            "terrain_names": ["parkour_flat"] * 4,
        }
    )
    assert env._terrain.terrain_levels.tolist() == [0, 0, 0, 0]


def test_v3_terrain_assignment_share_over_10000_and_both_grounds_in_student_and_teacher(env_ctx):
    body_cfg = env_ctx.wb_config.load_config("joint_body_v3")
    proportions = env_ctx.wb_config.ground_terrain_proportions(body_cfg["ground"])
    assert proportions["parkour_flat"] == pytest.approx(0.5)
    for name in body_cfg["ground"]["hard_terrains"]:
        assert proportions[name] == pytest.approx(0.1)
    n = 10000
    sub_terrains = {
        name: SimpleNamespace(proportion=proportion) for name, proportion in proportions.items()
    }
    names = list(sub_terrains)
    per_type_columns = {name: 1000 for name in names}
    column_names = []
    for name in names:
        column_names.extend([name] * per_type_columns[name])
    terrain_names = np.stack([np.array(column_names, dtype="<U32")[:, None]], axis=0)
    terrain_class = SimpleNamespace(terrain_names=terrain_names)
    terrain = SimpleNamespace(
        terrain_generator_class=terrain_class,
        terrain_origins=torch.zeros(1, n, 3),
        env_origins=torch.zeros(n, 3),
        terrain_levels=torch.zeros(n, dtype=torch.long),
    )
    sensor = SimpleNamespace(data=SimpleNamespace(ray_hits_w=None))
    scene = SimpleNamespace(
        terrain=terrain,
        articulations={"robot": object()},
        sensors={
            "contact_sensor": object(),
            "height_scanner": sensor,
            "height_scanner_small": sensor,
            "mid360": sensor,
        },
    )
    cfg = SimpleNamespace(
        scene=SimpleNamespace(
            terrain=SimpleNamespace(
                terrain_generator=SimpleNamespace(
                    num_rows=1,
                    num_cols=n,
                    sub_terrains=sub_terrains,
                )
            ),
            height_scanner=SimpleNamespace(
                pattern_cfg=SimpleNamespace(size=(2.0, 1.5), resolution=0.1)
            ),
        )
    )
    fake = SimpleNamespace(
        cfg=cfg, scene=scene, num_envs=n, device=torch.device("cpu")
    )
    env_ctx.mod.Go2LocoEnv._setup_scene(fake)
    assigned_names = np.asarray(column_names)[fake._env_terrain_cols.numpy()]
    hard_share = float(np.mean(assigned_names != "parkour_flat"))
    assert hard_share == pytest.approx(0.5, abs=0.01)
    for name in body_cfg["ground"]["hard_terrains"]:
        assert float(np.mean(assigned_names == name)) == pytest.approx(0.1, abs=0.01)
    student = assigned_names[: n // 4]
    teacher = assigned_names[n // 4 :]
    assert bool((student == "parkour_flat").any()) and bool((student != "parkour_flat").any())
    assert bool((teacher == "parkour_flat").any()) and bool((teacher != "parkour_flat").any())


def test_v3_hard_counts_as_moving_stowed_jitter_and_no_family_resample(env_ctx):
    env = _make_env(
        env_ctx, n=2, config_name="joint_body_v3",
        terrain_names=["parkour_box", "parkour_flat"], stage="short",
    )
    env.reset()
    assert env._standing_mask().tolist() == [False, True]
    hard_q = env._arm_reset_q[0]
    assert float((hard_q - env._default_arm_q).abs().max()) <= env._stowed_jitter_rad + 1e-6
    assert bool(torch.isinf(env._hand_target_sampler._wait[0]))
    target0 = env._hand_and_target_frames()["target_pos_b"][0].clone()
    for _ in range(100):
        env._pre_physics_step(torch.zeros(2, 18))
    assert torch.allclose(env._hand_and_target_frames()["target_pos_b"][0], target0, atol=1e-6)
    assert int(env._current_target_family()[0]) == 3  # stowed, not resampled to another family
    inputs = env._reward_inputs()
    inputs["base_height"] = torch.tensor([0.5, 0.30])
    rate = env_ctx.wb_rewards.height_rate(inputs["base_height"], inputs["standing"], env._body_cfg)
    assert float(rate[0]) == pytest.approx(0.12**2, abs=1e-6)
    assert float(rate[1]) == pytest.approx(0.0, abs=1e-9)


def test_v3_quick_test_begin_and_end_do_not_move_hard_levels_after_first_reset(env_ctx):
    tiles = ["parkour_box", "parkour_discrete_grid"] + ["parkour_flat"] * 4
    env = _make_env(env_ctx, n=6, config_name="joint_body_v3", terrain_names=tiles, stage="full")
    env._use_reset_idx = True
    env._cmd_commands_low = torch.tensor([1.0, 1.0, 1.0])
    env._cmd_commands_high = torch.tensor([1.0, 1.0, 1.0])
    env._cmd_not_zero_out_prob = torch.ones(3)
    env.reset()  # real first reset: _first_reset becomes False
    assert env._first_reset is False
    env._terrain.terrain_levels.copy_(torch.tensor([2, 2, 0, 0, 0, 0]))
    env._env_next_goals_idx.zero_()
    env._commands_xy_accumulation.zero_()
    env._max_move_distance.zero_()
    before = env._terrain.terrain_levels.clone()
    env.begin_quick_test(1)
    assert torch.equal(env._terrain.terrain_levels, before)
    env.end_quick_test()
    assert torch.equal(env._terrain.terrain_levels, before)


def test_random_arm_driver_body_commands_and_replay_override(env_ctx):
    bc = {
        "roll_rad": [-0.4, 0.4],
        "pitch_rad": [-0.4, 0.4],
        "height_m": [0.20, 0.42],
        "resample_interval_s": [0.04, 0.04],
        "move_duration_s": 0.1,
    }
    env = _make_env(env_ctx, n=4, arm_driver="random", hand_goal_seen=False, body_commands=bc)
    env.reset()
    assert env._body_cmd_enabled and env._arm_driver == "random"
    for tensor, (lo, hi) in (
        (env.body_roll_cmd, (-0.4, 0.4)),
        (env.body_pitch_cmd, (-0.4, 0.4)),
        (env.body_height_cmd, (0.20, 0.42)),
    ):
        assert bool(((tensor >= lo - 1e-6) & (tensor <= hi + 1e-6)).all())
    assert bool(env._arm_random_initialized.all())
    assert torch.allclose(env._arm_random_current, env._arm_reset_q)
    assert bool(((env._arm_reset_q >= env._arm_soft_low) & (env._arm_reset_q <= env._arm_soft_high)).all())
    # Policy arm actions are ignored; the processed PD target is the sampled reachable pose.
    env._actions[:, env._arm_action_slice] = 100.0
    env._arm_pre_physics_step()
    assert torch.allclose(
        env._arm_action.processed,
        env._arm_random_current.clamp(min=env._arm_soft_low, max=env._arm_soft_high),
    )
    # Force a body-command resample and check the linear move over move_duration_s.
    env.reset()
    env._body_cmd_timer.zero_()
    env._body_cmd_wait.fill_(0.04)
    env._body_command_step(0.0)  # no-op
    env._body_command_step(0.02)  # timer 0.02
    env._body_command_step(0.02)  # due: new goal starts from current target
    start = env._body_cmd_start.clone()
    goal = env._body_cmd_goal.clone()
    env._body_command_step(0.02)  # elapsed 0.02
    env._body_command_step(0.02)  # elapsed 0.04 (alpha 0.4), then due again
    expected = start + 0.4 * (goal - start)
    assert torch.allclose(env._body_cmd_current, expected, atol=1e-5)
    inputs = env._reward_inputs()
    assert torch.allclose(inputs["command_roll"], env.body_roll_cmd)
    assert torch.allclose(inputs["command_pitch"], env.body_pitch_cmd)
    assert torch.allclose(inputs["command_height"], env.body_height_cmd)
    state = env.body_state()
    assert torch.allclose(state["body_roll_cmd"], env.body_roll_cmd)
    assert torch.allclose(state["body_pitch_cmd"], env.body_pitch_cmd)
    assert torch.allclose(state["body_height_cmd"], env.body_height_cmd)

    # Replay raises in WholeBodyEnv start unless a subclass declares it drives the arm.
    with pytest.raises(NotImplementedError, match="arm_driver=replay"):
        _make_env(env_ctx, n=4, arm_driver="replay")
    replay = _make_env(env_ctx, n=4, arm_driver="replay", supports_arm_replay=True)
    replay.reset()
    q = torch.full((4, 6), 0.1)
    replay.set_arm_joint_targets(q)
    replay._arm_pre_physics_step()
    assert torch.allclose(replay._arm_action.processed, q)
    # Buffers are only allocated when their driver/block is used.
    plain = _make_env(env_ctx, n=2)
    assert not hasattr(plain, "_arm_random_current")
    assert not hasattr(plain, "_body_cmd_current")


def test_body_commands_fill_first_three_hidden_goal_columns_only(env_ctx):
    bc = {
        "roll_rad": [-0.4, 0.4],
        "pitch_rad": [-0.4, 0.4],
        "height_m": [0.20, 0.42],
        "resample_interval_s": [3.0, 6.0],
        "move_duration_s": 1.0,
    }
    base = _make_env(env_ctx, n=2, hand_goal_seen=False)
    env = _make_env(env_ctx, n=2, hand_goal_seen=False, body_commands=bc)
    for e in (base, env):
        _init_episodes(e)
    _set_state(base, root_pos=[0.0, 0.0, 0.38], hand_pos=[0.5, 0.1, 0.1])
    _set_state(env, root_pos=[0.0, 0.0, 0.38], hand_pos=[0.5, 0.1, 0.1])
    cmd = torch.tensor([[0.12, -0.08, 0.28], [-0.15, 0.11, 0.36]])
    env._body_cmd_current.copy_(cmd)
    torch.manual_seed(7)
    obs_base = base._get_observations()["policy"]
    torch.manual_seed(7)
    obs_env = env._get_observations()["policy"]
    assert obs_base.shape == obs_env.shape == (2, 1236)
    nominal = env._nominal_height
    expected = torch.stack([cmd[:, 0], cmd[:, 1], cmd[:, 2] - nominal], dim=-1)
    # Newest observation frame newest-first at frame 0, frame hand block at 62:77.
    frame_env = obs_env[:, 0:770].reshape(2, 10, 77)
    frame_base = obs_base[:, 0:770].reshape(2, 10, 77)
    assert torch.allclose(frame_env[:, 0, 62:65], expected)
    assert torch.all(frame_env[:, 0, 65:77] == 0.0)
    # Privileged and critic hand blocks carry the same first three columns.
    assert torch.allclose(obs_env[:, 1070 + 69:1070 + 72], expected)
    assert torch.all(obs_env[:, 1070 + 72:1070 + 84] == 0.0)
    assert torch.allclose(obs_env[:, 1159 + 62:1159 + 65], expected)
    assert torch.all(obs_env[:, 1159 + 65:1236] == 0.0)
    # Every other column is unchanged; base with hidden goal has zero hand block.
    allowed = set()
    for frame in range(10):
        allowed.update({frame * 77 + 62, frame * 77 + 63, frame * 77 + 64})
    allowed.update({1070 + 69, 1070 + 70, 1070 + 71, 1159 + 62, 1159 + 63, 1159 + 64})
    for col in range(1236):
        if col not in allowed:
            assert torch.allclose(obs_env[:, col], obs_base[:, col], atol=1e-6), col
    assert torch.all(frame_base[:, 0, 62:77] == 0.0)
    # Configuration file load check: v3 must not carry body_commands, and its hand columns
    # are the ordinary visible-goal block.
    assert "body_commands" not in env_ctx.wb_config.load_config("joint_body_v3")
    v3 = _make_env(env_ctx, n=2, config_name="joint_body_v3")
    _init_episodes(v3)
    _set_state(v3, root_pos=[0.0, 0.0, 0.38], hand_pos=[0.5, 0.1, 0.1])
    assert not hasattr(v3, "_body_cmd_current")
    frames = v3._hand_and_target_frames()
    expected_v3 = env_ctx.wb_observation.hand_block(
        frames["hand_pos_b"],
        frames["hand_quat_b"],
        frames["target_pos_b"],
        frames["target_quat_b"],
        v3._actions[:, v3._arm_action_slice],
        goal_seen=bool(v3.cfg.hand_goal_seen),
        action_scale=0.1,
    )
    assert torch.allclose(v3._hand_block_obs(frames), expected_v3)
    assert float(expected_v3[:, :9].abs().sum()) > 0.0


def test_random_arm_driver_holds_hard_robots_at_stowed_jitter_reset_pose(env_ctx):
    tiles = ["parkour_flat", "parkour_flat", "parkour_box", "parkour_box"]
    env = _make_env(env_ctx, n=4, arm_driver="random", terrain_names=tiles)
    env.reset()
    hard = env.hard_ground_mask
    assert hard.tolist() == [False, False, True, True]
    assert env._arm_random_hold.tolist() == [False, False, True, True]
    hard_q = env._arm_random_current[hard].clone()
    assert torch.allclose(hard_q, env._arm_reset_q[hard])
    # Hard targets stay at the stowed+jitter reset pose; flat robots resample.
    flat_before = env._arm_random_current[~hard].clone()
    env._arm_random_wait[~hard] = 0.0
    env._arm_random_step(0.02)  # flat due: new goal; hard hold ignored
    new_flat_goal = env._arm_random_goal[~hard].clone()
    # Each new goal is a row of the filtered reachable pose set.
    for row in new_flat_goal:
        assert bool((env._poses_q == row).all(dim=-1).any())
    assert torch.allclose(env._arm_random_goal[hard], hard_q)
    # Smooth move for flat robots; hard robots are held.
    target = flat_before + 0.2
    env._arm_random_start[~hard] = flat_before
    env._arm_random_goal[~hard] = target
    env._arm_random_current[~hard] = flat_before
    env._arm_random_elapsed[~hard] = 0.0
    env._arm_random_wait[~hard] = 1e6
    env._arm_random_step(0.2 * env._arm_random_move_duration)
    assert torch.allclose(env._arm_random_current[~hard], flat_before + 0.2 * 0.2, atol=1e-5)
    assert torch.allclose(env._arm_random_current[hard], hard_q)
    # Hard reset pose is within stowed jitter of default arm q.
    offset = (hard_q - env._default_arm_q).abs()
    assert float(offset.max()) <= env._stowed_jitter_rad + 1e-6


# --------------------------------------------------------------------------- v4 arm lock
def test_v4_lock_holds_hard_arm_target_and_leaves_flat_reachable(env_ctx):
    tiles = ["parkour_box", "parkour_pyramid_stairs", "parkour_flat", "parkour_flat"]
    env = _make_env(env_ctx, n=4, config_name="joint_body_v4", terrain_names=tiles)
    env.reset()
    lock = env.arm_lock_mask()
    assert lock is not None and lock.tolist() == [True, True, False, False]
    assert env._arm_override_mask.tolist() == [True, True, False, False]
    held = env._arm_override_q[:2].clone()
    # Held target is stowed + per-robot jitter and equals the reset pose for locked robots.
    assert torch.allclose(held, env._arm_reset_q[:2], atol=1e-7, rtol=0.0)
    assert float((held - env._default_arm_q.unsqueeze(0)).abs().max()) <= env._stowed_jitter_rad + 1e-7

    seen = []
    for step in range(4):
        actions = torch.zeros(4, 18)
        actions[:, 12:] = float(step + 1) * 0.5
        actions[2:, 12:] = float(step + 1) * -0.25
        env._pre_physics_step(actions)
        processed = env._arm_action.processed.clone()
        seen.append(processed[:2].clone())
        # Hard robots ignore arm actions and keep the held target; flat robots track their actions.
        assert torch.equal(processed[:2], held)
        flat_expected = (
            env._arm_offset_nominal.unsqueeze(0)
            + env._arm_action_scale * actions[2:, 12:]
        ).clamp(min=env._arm_soft_low, max=env._arm_soft_high)
        assert torch.allclose(processed[2:], flat_expected, atol=1e-7, rtol=0.0)
        # The observed/previous arm action is the action that was really applied.
        applied_flat = (processed - env._arm_offset_nominal.unsqueeze(0)) / env._arm_action_scale
        assert torch.allclose(env._actions[:, 12:], applied_flat, atol=1e-6, rtol=0.0)
        if step == 0:
            assert torch.equal(env._previous_actions[:, 12:], torch.zeros(4, 6))
        else:
            prev_expected = (
                env._arm_offset_nominal.unsqueeze(0)
                + env._arm_action_scale * prev_actions[:, 12:]
            )
            assert torch.allclose(
                env._previous_actions[:, 12:],
                (prev_expected - env._arm_offset_nominal.unsqueeze(0)) / env._arm_action_scale,
                atol=1e-6,
                rtol=0.0,
            )
        prev_actions = env._actions.clone()
    for step_processed in seen[1:]:
        assert torch.equal(step_processed, seen[0])
    assert env._arm_override_mask.tolist() == [True, True, False, False]

    # A new episode resamples the held stowed+jitter pose; flat robots still keep reach.
    env._arm_reset(torch.arange(4))
    assert env._arm_override_mask.tolist() == [True, True, False, False]
    assert torch.allclose(env._arm_override_q[:2], env._arm_reset_q[:2], atol=1e-7, rtol=0.0)


def test_v4_lock_survives_release_command(env_ctx):
    """The test loops call release_command() before every run; the arm must stay held (S25 bug)."""
    env = _make_env(env_ctx, n=4, config_name="joint_body_v4",
                    terrain_names=["parkour_box", "parkour_pyramid_stairs", "parkour_flat", "parkour_flat"])
    env.reset()
    held = env._arm_reset_q[:2].clone()
    env.set_arm_joint_targets(env._default_arm_q.expand(4, -1) + 0.3)
    env.release_command()
    assert env._arm_override_mask.tolist() == [True, True, False, False]
    actions = torch.zeros(4, 18)
    actions[:, 12:] = 1.0
    env._pre_physics_step(actions)
    assert torch.allclose(env._arm_action.processed[:2], held, atol=1e-7, rtol=0.0)
    assert not torch.allclose(env._arm_action.processed[2:], env._arm_reset_q[2:], atol=1e-3)


def test_v4_reach_keeps_policy_arm_control(env_ctx):
    env = _make_env(
        env_ctx,
        n=4,
        config_name="joint_body_v4",
        terrain_names=["parkour_box", "parkour_pyramid_stairs", "parkour_flat", "parkour_flat"],
    )
    # Explicitly switching the env to reach leaves every robot's arm under policy control.
    env._arm_mode = "reach"
    env._arm_override_mask.zero_()
    env._arm_lock_owned.zero_()
    env.reset()
    assert env.arm_lock_mask() is None
    assert not bool(env._arm_override_mask.any())
    actions = torch.zeros(4, 18)
    actions[:, 12] = 1.25
    env._pre_physics_step(actions)
    expected = (
        env._arm_offset_nominal.unsqueeze(0) + env._arm_action_scale * actions[:, 12:]
    ).clamp(min=env._arm_soft_low, max=env._arm_soft_high)
    assert torch.allclose(env._arm_action.processed, expected, atol=1e-7, rtol=0.0)


def test_set_body_command_holds_ik_pose_against_resampling_and_reset(env_ctx):
    env = _make_env(env_ctx, n=3, config_name="separate_body_v2", terrain_names=["parkour_flat"] * 3)
    env.reset()
    cmd = torch.tensor([[0.12, -0.05, 0.31], [0.0, 0.0, 0.30], [0.0, 0.0, 0.30]])
    env.set_body_command(cmd[0:1], env_ids=[0])
    assert torch.allclose(env._body_cmd_current[0], cmd[0])
    assert env._body_cmd_held.tolist() == [True, False, False]
    # The leg policy's hidden goal columns carry the IK body pose for flat robots.
    block = env._hand_block_obs()
    assert torch.allclose(block[0, 0], cmd[0, 0])
    assert torch.allclose(block[0, 1], cmd[0, 1])
    assert torch.allclose(block[0, 2], cmd[0, 2] - env._nominal_height)
    # Resampling due timers must not overwrite a held pose.
    env._body_cmd_timer[0] = 1e6
    env._body_cmd_wait[0] = 0.0
    env._body_command_step(0.02)
    assert torch.allclose(env._body_cmd_current[0], cmd[0])
    # Reset keeps the held row and resamples only other reset rows.
    env._body_cmd_timer[1] = 1e6
    env._body_cmd_wait[1] = 0.0
    env._reset_body_commands(torch.tensor([0, 1]))
    assert torch.allclose(env._body_cmd_current[0], cmd[0])
    assert not torch.equal(env._body_cmd_current[1], cmd[1]) or env._body_cmd_initialized[1]
    env.clear_body_command([0])
    assert env._body_cmd_held.tolist() == [False, False, False]
    # External arm targets clear for the requested robots only; locked arms stay owned.
    q = torch.zeros(3, 6)
    q[:, 1] = 1.2
    env.set_arm_joint_targets(q[0:2], env_ids=[0, 1])
    assert env._arm_override_mask.tolist() == [True, True, False]
    env._arm_lock_owned[1] = True
    env._arm_override_mask[1] = True
    env.clear_arm_joint_targets([0, 1])
    assert env._arm_override_mask.tolist() == [False, True, False]


def test_v4_flat_play_tests_use_flat_ground_and_reach_arm_like_v1(env_ctx):
    tiles = ["parkour_flat"] * 3
    env1 = _make_env(env_ctx, n=3, config_name="joint_body_v1", terrain_names=tiles)
    env4 = _make_env(env_ctx, n=3, config_name="joint_body_v4", terrain_names=tiles)
    env1.reset()
    env4.reset()
    # Play uses the flat generator even though v4's ground block has hard_share 0.5.
    assert not bool(env1.hard_ground_mask.any()) and not bool(env4.hard_ground_mask.any())
    # v4 inherits ground.arm_mode: lock, but flat rows are not hard ground: arm stays in reach.
    assert env4._arm_mode == "lock"
    assert not bool(env4.arm_lock_mask().any())
    assert not bool(env4._arm_override_mask.any())
    actions = torch.zeros(3, 18)
    actions[:, 12] = 0.75
    env1._pre_physics_step(actions)
    env4._pre_physics_step(actions)
    assert torch.allclose(env4._arm_action.processed, env1._arm_action.processed, atol=1e-6, rtol=0.0)
    cfg1 = env_ctx.wb_config.load_config("joint_body_v1")
    cfg4 = env_ctx.wb_config.load_config("joint_body_v4")
    for key in ("switches", "observation", "robot", "commands", "disturbances"):
        assert cfg4[key] == cfg1[key], f"v4 changed {key}"


def test_matrix_to_quaternion_handles_a_mixed_batch_near_180_degrees(env_ctx):
    """Two or more near-180 degree rows in a larger batch crashed the separate body's tests (S26)."""
    torch = pytest.importorskip("torch")
    from policy.locomotion.eval import body_common
    from policy.locomotion.tasks.precise_body_v1 import whole_body_ik

    q = torch.randn(64, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    q[::3, 3] *= 1e-4
    q = q / q.norm(dim=-1, keepdim=True)
    rot = whole_body_ik._quat_matrix(q, torch)
    near = rot.diagonal(dim1=1, dim2=2).sum(-1) < -0.99
    assert 1 < int(near.sum()) < 64
    for convert in (
        env_ctx.mod._quat_from_matrix,
        body_common._torch_quat_xyzw_from_matrix,
        lambda m: whole_body_ik._quat_from_matrix(m, torch),
    ):
        assert float((1.0 - (convert(rot) * q).sum(-1).abs()).max()) < 1e-9
