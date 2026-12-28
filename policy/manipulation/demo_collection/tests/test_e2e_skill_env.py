"""End-to-end CPU test of the production RealSkillEnv + execute_loop path.

The fake here is a geometric fake of the RAW ENV and scene API that RealSkillEnv uses:
write_root_pose_to_sim_index etc. really move things in world coordinates; _heading_frame and
body_state use the same formulas as whole_body_env.py; step moves the hand towards the commanded
target with a 0.3 s lag and a 2.5 cm bias; fingers close on the object when the TCP is within 3 cm
of its centre (includes the deep-hold offset) and the gripper closes; the object follows the hand. Env origins are non-zero and different per
env, terrain height is 1 cm, and robots have the layout yaws.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from policy.manipulation.demo_collection import scenes, skill_env, skill_runner
from policy.manipulation.skills.object_lift import expert as expert_mod
from scripts.box_g import run_skill_demos as runner

REPO = Path(__file__).resolve().parents[4]
TERRAIN_Z = 0.01
NOMINAL = 0.38
STEP_DT = 0.02
JOINT_NAMES = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "joint8",
]


class FakeProxy:
    def __init__(self, tensor):
        self._t = torch.as_tensor(tensor)

    @property
    def torch(self):
        return self._t


def _rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _yaw_from_quat(q):
    x, y, z, w = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_from_yaw(yaw):
    return np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)])


class FakeRobotData:
    pass


class FakeRobot:
    def __init__(self, raw):
        self.raw = raw
        self.data = FakeRobotData()
        self.data.joint_names = list(JOINT_NAMES)
        self.data.root_lin_vel_b = FakeProxy(np.zeros((raw.num_envs, 3), dtype=np.float32))
        self.data.root_ang_vel_b = FakeProxy(np.zeros((raw.num_envs, 3), dtype=np.float32))
        self.data.default_root_pose = FakeProxy(np.tile([0.0, 0.0, NOMINAL, 0.0, 0.0, 0.0, 1.0], (raw.num_envs, 1)).astype(np.float32))
        self.data.default_joint_pos = FakeProxy(np.zeros((raw.num_envs, 20), dtype=np.float32))
        self._targets_full = None
        self.finger_target = np.full((raw.num_envs, 2), 0.044, dtype=np.float32)

    def find_joints(self, names, preserve_order=True):
        ids = [JOINT_NAMES.index(n) for n in names]
        return ids, list(names)

    def write_root_pose_to_sim_index(self, root_pose, env_ids=None):
        pose = root_pose.detach().cpu().numpy()
        ids = np.arange(self.raw.num_envs) if env_ids is None else env_ids.detach().cpu().numpy()
        for k, i in enumerate(ids):
            old_pos = self.raw.root_pos[i].copy()
            old_yaw = _yaw_from_quat(self.raw.root_quat[i])
            new_pos = pose[k, :3]
            new_quat = pose[k, 3:7] / np.linalg.norm(pose[k, 3:7])
            new_yaw = _yaw_from_quat(new_quat)
            d = self.raw.hand_w[i] - old_pos
            self.raw.hand_w[i] = new_pos + _rot_z(new_yaw - old_yaw) @ d
            self.raw.root_pos[i] = new_pos
            self.raw.root_quat[i] = new_quat

    def write_root_velocity_to_sim_index(self, root_velocity=None, env_ids=None):
        pass

    def write_joint_position_to_sim_index(self, position, env_ids=None):
        self.raw.joint_pos[:] = position.detach().cpu().numpy()

    def write_joint_velocity_to_sim_index(self, velocity, env_ids=None):
        self.raw.joint_vel[:] = velocity.detach().cpu().numpy()

    def set_joint_position_target_index(self, target, joint_ids=None, env_ids=None):
        arr = target.detach().cpu().numpy()
        if joint_ids is not None:
            ids = joint_ids.detach().cpu().numpy() if hasattr(joint_ids, "detach") else np.asarray(joint_ids)
            assert arr.shape[-1] == len(ids), f"target {arr.shape} for {len(ids)} joints (Isaac Lab 3 rejects this)"
            if list(ids) == [18, 19]:
                self.finger_target[:] = arr[:, :2]
                return
        self._targets_full = arr


class FakeObject:
    def __init__(self, raw):
        self.raw = raw
        self.data = FakeRobotData()
        self.writes = []

    def write_root_pose_to_sim_index(self, root_pose, env_ids=None):
        pose = root_pose.detach().cpu().numpy()
        for i in range(self.raw.num_envs):
            pos = pose[i, :3] + self.raw.setup_shift[i]
            self.raw.object_w[i] = pos
            self.raw.object_quat[i] = pose[i, 3:7] / max(np.linalg.norm(pose[i, 3:7]), 1e-12)
            self.writes.append((i, pos.copy()))

    def write_root_velocity_to_sim_index(self, root_velocity=None, env_ids=None):
        pass


class FakePlate:
    def __init__(self, raw):
        self.raw = raw
        self.data = FakeRobotData()

    def write_root_pose_to_sim_index(self, root_pose, env_ids=None):
        pose = root_pose.detach().cpu().numpy()
        self.raw.plate_w = pose[:, :3].astype(float).copy()

    def write_root_velocity_to_sim_index(self, root_velocity=None, env_ids=None):
        pass


class FakeCounter:
    def write_root_pose_to_sim_index(self, root_pose, env_ids=None):
        self.pose = root_pose.detach().cpu().numpy()


class FakeSensor:
    def __init__(self, raw):
        self.raw = raw
        self.data = FakeRobotData()

    def refresh(self):
        force = np.zeros((self.raw.num_envs, 1, 1, 3), dtype=np.float32)
        force[self.raw.attached, 0, 0, 0] = 10.0
        self.data.force_matrix_w = FakeProxy(force)


class FakeCamera:
    def __init__(self, raw, rgb):
        self.raw = raw
        self.rgb = rgb
        self.data = FakeRobotData()
        self.data.output = {}
        self.view = None

    def set_world_poses_from_view(self, eyes, targets, env_ids=None):
        self.view = (eyes.detach().cpu().numpy(), targets.detach().cpu().numpy())

    def refresh(self):
        self.data.output = {"rgb": FakeProxy(self.rgb)}
        self.data.pos_w = FakeProxy(self.raw.camera_pos_w)
        self.data.quat_w_world = FakeProxy(self.raw.camera_quat_w)


class FakeScene:
    def __init__(self, num_envs):
        self.num_envs = num_envs
        self._entities = {}
        self.write_data_to_sim_calls = 0
        ground = types.SimpleNamespace(apply_roughness=True)
        self.terrain = types.SimpleNamespace(
            terrain_generator=types.SimpleNamespace(sub_terrains={"parkour_flat": ground}))
        self.update_calls = 0
        origins = np.zeros((num_envs, 3), dtype=np.float32)
        for i in range(num_envs):
            origins[i] = [10.0 * i + 2.0, -3.0 + 0.5 * i, TERRAIN_Z]
        self.env_origins = FakeProxy(origins)

    def __getitem__(self, key):
        return self._entities[key]

    def write_data_to_sim(self):
        self.write_data_to_sim_calls += 1

    def update(self, dt):
        self.update_calls += 1


class FakeSim:
    def forward(self):
        pass

    def render(self):
        pass


class FakeCfg:
    def __init__(self):
        self.sim = SimpleNamespace(dt=0.01)
        self.episode_length_s = 25.0
        self.decimation = 2
        self.body_config = {"observation": {"nominal_base_height_m": NOMINAL}}
        self.scene = FakeScene(0)


class FakeRawEnv:
    def __init__(self, num_envs, cfg, *, slip_env=None, fall_env=None, setup_env=None):
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = "cpu"
        self.step_dt = torch  # overwritten below with property
        self.sim = FakeSim()
        self.scene = cfg.scene
        self.scene.num_envs = self.num_envs
        origins = np.zeros((self.num_envs, 3), dtype=np.float32)
        for i in range(self.num_envs):
            origins[i] = [10.0 * i + 2.0, -3.0 + 0.5 * i, TERRAIN_Z]
        self.scene.env_origins = FakeProxy(origins)
        self.origins = origins.astype(float)
        self.root_pos = self.origins + np.array([0.0, 0.0, NOMINAL])
        self.root_quat = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1)).astype(float)
        self.joint_pos = np.zeros((self.num_envs, 20), dtype=np.float32)
        self.joint_vel = np.zeros((self.num_envs, 20), dtype=np.float32)
        self.object_w = self.origins + np.array([0.4, 0.0, 0.2])
        self.object_quat = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1))
        self.plate_w = self.origins + np.array([0.36, -0.10, 0.305])
        self.camera_pos_w = self.origins + np.array([0.10, 0.0, 0.45])
        self.camera_quat_w = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1))
        self.ever_attached = np.zeros(self.num_envs, dtype=bool)
        self.released = np.zeros(self.num_envs, dtype=bool)
        self.hand_w = self.origins + np.array([0.0, 0.0, NOMINAL + 0.4])
        self.command_hp = np.zeros((self.num_envs, 3), dtype=np.float32)
        self.command_hq = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1)).astype(np.float32)
        self.attached = np.zeros(self.num_envs, dtype=bool)
        self.slipped = np.zeros(self.num_envs, dtype=bool)
        self.setup_shift = np.zeros((self.num_envs, 3), dtype=float)
        self.slip_env = slip_env
        self.fall_env = fall_env
        self.setup_env = setup_env
        if setup_env is not None:
            self.setup_shift[setup_env, 0] = 0.03
        self.fall_mask_t = torch.zeros(self.num_envs, dtype=torch.bool)
        self.step_count = 0
        rng = np.random.default_rng(7)
        bias = rng.normal(size=(self.num_envs, 3))
        bias = bias / np.linalg.norm(bias, axis=1, keepdims=True) * 0.025
        self.bias = bias
        self.robot = FakeRobot(self)
        self.object = FakeObject(self)
        self.plate = FakePlate(self)
        self.rgb = np.zeros((self.num_envs, 224, 224, 3), dtype=np.uint8)
        for i in range(self.num_envs):
            self.rgb[i, :8, :8, :] = (10 + i) % 255
        self.video_rgb = np.zeros((self.num_envs, 180, 320, 3), dtype=np.uint8)
        for i in range(self.num_envs):
            self.video_rgb[i, :8, :8, :] = (20 + i) % 255
        self.camera = FakeCamera(self, self.rgb)
        self.video_cam = FakeCamera(self, self.video_rgb)
        self.sensors = (FakeSensor(self), FakeSensor(self))
        self.scene._entities = {
            "robot": self.robot, "skill_object": self.object, "wrist_cam": self.camera,
            "video_cam": self.video_cam, "counter_box": FakeCounter(), "plate": self.plate,
            "finger_left_sensor": self.sensors[0], "finger_right_sensor": self.sensors[1],
        }
        self._robot = self.robot
        self._fall_mask = np.zeros(self.num_envs, dtype=bool)
        self._refresh()

    @property
    def step_dt(self):
        return STEP_DT

    @step_dt.setter
    def step_dt(self, value):
        pass

    def _heading(self):
        yaw = np.array([_yaw_from_quat(q) for q in self.root_quat])
        origin = np.stack([self.root_pos[:, 0], self.root_pos[:, 1], np.full(self.num_envs, TERRAIN_Z + NOMINAL)], axis=1)
        return yaw, origin

    def _refresh(self):
        self.camera_pos_w = self.hand_w + np.array([0.10, 0.0, -0.33])
        self.robot.data.root_pos_w = FakeProxy(self.root_pos.astype(np.float32))
        self.robot.data.root_quat_w = FakeProxy(self.root_quat.astype(np.float32))
        self.robot.data.joint_pos = FakeProxy(self.joint_pos)
        self.robot.data.joint_vel = FakeProxy(self.joint_vel)
        self.object.data.root_pos_w = FakeProxy(self.object_w.astype(np.float32))
        self.object.data.root_quat_w = FakeProxy(self.object_quat.astype(np.float32))
        self.plate.data.root_pos_w = FakeProxy(self.plate_w.astype(np.float32))
        self.plate.data.root_quat_w = FakeProxy(
            np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (self.num_envs, 1)).astype(np.float32)
        )
        self.camera.refresh()
        self.video_cam.refresh()
        for sensor in self.sensors:
            sensor.refresh()

    def reset(self):
        self.root_pos = self.origins + np.array([0.0, 0.0, NOMINAL])
        self.root_quat = np.tile([0.0, 0.0, 0.0, 1.0], (self.num_envs, 1)).astype(float)
        self.joint_pos[:] = 0.0
        self.attached[:] = False
        self.slipped[:] = False
        self.ever_attached[:] = False
        self.released[:] = False
        yaw, origin = self._heading()
        look, _ = expert_mod.look_pose_target("floor_pick" if self._skill == "floor_pick" else "pick")
        self.hand_w = origin + np.array([look[0], look[1], look[2]])
        self.hand_w[:, 1] += np.array(yaw) * 0.0
        self._fall_mask[:] = False
        self.fall_mask_t = torch.zeros(self.num_envs, dtype=torch.bool)
        self._refresh()
        return {"policy": torch.zeros((self.num_envs, 10))}, {}

    def _get_observations(self):
        return {"policy": torch.zeros((self.num_envs, 10))}

    def set_command(self, hand_pos, hand_quat, base_lin, base_yaw, env_ids=None):
        self.command_hp = np.asarray(hand_pos.detach().cpu().numpy(), dtype=np.float32)
        self.command_hq = np.asarray(hand_quat.detach().cpu().numpy(), dtype=np.float32)

    def release_command(self):
        pass

    def fall_mask(self):
        return self.fall_mask_t

    def _heading_frame(self):
        yaw, origin = self._heading()
        root_pos_t = torch.as_tensor(self.root_pos, dtype=torch.float32)
        root_quat_t = torch.as_tensor(self.root_quat, dtype=torch.float32)
        yaw_q = torch.zeros((self.num_envs, 4), dtype=torch.float32)
        yaw_q[:, 3] = torch.cos(torch.as_tensor(yaw / 2.0, dtype=torch.float32))
        yaw_q[:, 2] = torch.sin(torch.as_tensor(yaw / 2.0, dtype=torch.float32))
        rot_yaw = torch.as_tensor(np.stack([_rot_z(y) for y in yaw]), dtype=torch.float32)
        return root_pos_t, root_quat_t, yaw_q, rot_yaw, torch.as_tensor(origin, dtype=torch.float32)

    def body_state(self):
        yaw, origin = self._heading()
        hand_h = np.zeros((self.num_envs, 3))
        for i in range(self.num_envs):
            hand_h[i] = _rot_z(-yaw[i]) @ (self.hand_w[i] - origin[i])
        return {
            "root_pos_w": torch.as_tensor(self.root_pos, dtype=torch.float32),
            "root_quat_w": torch.as_tensor(self.root_quat, dtype=torch.float32),
            "hand_pos_heading": torch.as_tensor(hand_h, dtype=torch.float32),
            "hand_quat_heading": torch.as_tensor(self.command_hq, dtype=torch.float32),
        }

    def step(self, actions):
        self.step_count += 1
        yaw, origin = self._heading()
        fall_now = np.zeros(self.num_envs, dtype=bool)
        terminated = np.zeros(self.num_envs, dtype=bool)
        alpha = 1.0 - math.exp(-STEP_DT / 0.3)
        for i in range(self.num_envs):
            target_w = origin[i] + _rot_z(yaw[i]) @ self.command_hp[i]
            self.hand_w[i] += (target_w + self.bias[i] - self.hand_w[i]) * alpha
            gripper_closed = self.robot.finger_target[i, 0] < 0.02
            horizontal = float(np.linalg.norm((self.hand_w[i] - self.object_w[i])[:2]))
            vertical = abs(float(self.hand_w[i, 2] - self.object_w[i, 2]))
            # Fingers grip the object's side anywhere along its height and at the deeper grasp offset.
            grasped = horizontal <= 0.03 and vertical <= 0.06
            if self.attached[i]:
                if not gripper_closed:
                    self.attached[i] = False
                    self.released[i] = True
                    self.object_w[i] = self.plate_w[i] + np.array([0.0, 0.0, 0.025])
                elif self.slip_env == i and self.object_w[i, 2] > self.origins[i, 2] + 0.20:
                    self.attached[i] = False
                    self.slipped[i] = True
                else:
                    self.object_w[i] = self.hand_w[i]
            elif gripper_closed and not self.slipped[i] and grasped:
                self.attached[i] = True
                self.ever_attached[i] = True
                self.object_w[i] = self.hand_w[i]
            elif self.ever_attached[i] and not gripper_closed and not self.released[i]:
                # Released on the plate: settle at the rest pose (fake gravity).
                self.released[i] = True
                self.object_w[i] = self.plate_w[i] + np.array([0.0, 0.0, 0.025])
            if self.fall_env == i and self.step_count >= 60 and not self.slipped[i]:
                # Robot falls, then DirectRLEnv auto-resets it (robot teleports, object stays).
                self.slipped[i] = True
                self.root_quat[i] = np.array([math.sin(math.radians(60) / 2), 0.0, 0.0, math.cos(math.radians(60) / 2)])
                self.root_pos[i] = self.origins[i] + np.array([0.0, 0.0, NOMINAL])
                self.hand_w[i] = self.origins[i] + np.array([0.0, 0.0, NOMINAL + 0.45])
                self.attached[i] = False
                self._refresh_root_quat_only(i)
                fall_now[i] = True
                terminated[i] = True
                # auto-reset teleport overwrites the root pose in the same step (like DirectRLEnv)
                self.root_quat[i] = np.array([0.0, 0.0, 0.0, 1.0])
                self.root_pos[i] = self.origins[i] + np.array([0.0, 0.0, NOMINAL])
        self._fall_mask = fall_now
        self.fall_mask_t = torch.as_tensor(fall_now, dtype=torch.bool)
        self._refresh()
        return (
            {"policy": torch.zeros((self.num_envs, 10))},
            torch.zeros((self.num_envs,), dtype=torch.float32),
            torch.as_tensor(terminated, dtype=torch.bool),
            torch.zeros((self.num_envs,), dtype=torch.bool),
            {},
        )

    def _refresh_root_quat_only(self, i):
        pass

    def close(self):
        pass


class FakeWrapper:
    def __init__(self, raw):
        self.unwrapped = raw
        self.device = "cpu"

    def close(self):
        pass


class FakeCommon:
    def __init__(self, extra_envs=None):
        self.extra_envs = extra_envs or {}
        self.last_raw = None
        self.last_cfg = None

    def setup_whole_body_play(self, args, num_envs, capture=False, configure_cfg=None):
        cfg = FakeCfg()
        if configure_cfg is not None:
            configure_cfg(cfg)
        raw = FakeRawEnv(cfg.scene.num_envs, cfg, **self.extra_envs)
        raw._skill = str(args.skill)
        self.last_raw = raw
        self.last_cfg = cfg
        return FakeWrapper(raw), raw

    def load_body_backend(self, name, *, checkpoint=None, device=None, random_init=False):
        class FakeBody:
            def act(self, obs, command):
                policy_obs = obs["policy"] if isinstance(obs, dict) else obs
                batch = int(policy_obs.shape[0])
                return torch.zeros((batch, 18), dtype=torch.float32)

            def reset(self, env_ids=None):
                pass

        return FakeBody()

    def action_mapping(self, task_name="joint_body_v1"):
        return {
            "offset": np.zeros(18), "scale": np.ones(18),
            "arm_soft_low": np.full(6, -10.0), "arm_soft_high": np.full(6, 10.0),
        }

    def split_observation(self, obs, extras=None):
        if isinstance(obs, dict) and "policy" in obs:
            return obs["policy"], obs.get("depth")
        return obs, None


def _install_fake_isaaclab(monkeypatch):
    class Dummy:
        def __init__(self, *a, **k):
            self.args = a
            self.kwargs = k

    class RigidObjectCfg(Dummy):
        class InitialStateCfg(Dummy):
            pass

    class AssetBaseCfg(Dummy):
        class InitialStateCfg(Dummy):
            pass

    class CameraCfg(Dummy):
        class OffsetCfg(Dummy):
            pass

    modules = {}
    for name in ("isaaclab", "isaaclab.sim", "isaaclab.assets", "isaaclab.sensors", "isaaclab.utils", "isaaclab.utils.assets"):
        mod = types.ModuleType(name)
        modules[name] = mod
    sim_utils = modules["isaaclab.sim"]
    for cls in ("RigidBodyPropertiesCfg", "MassPropertiesCfg", "CollisionPropertiesCfg", "UsdFileCfg",
                "CuboidCfg", "RigidBodyMaterialCfg", "PinholeCameraCfg"):
        setattr(sim_utils, cls, Dummy)
    modules["isaaclab.assets"].RigidObjectCfg = RigidObjectCfg
    modules["isaaclab.assets"].AssetBaseCfg = AssetBaseCfg
    modules["isaaclab.sensors"].ContactSensorCfg = Dummy
    modules["isaaclab.sensors"].TiledCameraCfg = Dummy
    modules["isaaclab.sensors"].TiledCamera = Dummy
    modules["isaaclab.sensors"].CameraCfg = CameraCfg
    modules["isaaclab.utils.assets"].ISAAC_NUCLEUS_DIR = "/fake/nucleus"
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _args(skill, episodes, out, *, variant="default", seed_list="demos_smoke", body="fake_body",
          weight_estimator="off", command_guard="off", object_mass_kg=None):
    return SimpleNamespace(
        skill=skill, body=body, checkpoint="", episodes=episodes,
        seed_list=seed_list, variant=variant, out=str(out), device="cpu", seed=42,
        weight_estimator=weight_estimator, command_guard=command_guard,
        object_mass_kg=object_mass_kg,
    )


def _run_skill(monkeypatch, skill, episodes, out, extra_envs=None, *, variant="default", seed_list="demos_smoke", body="fake_body",
               weight_estimator="off", command_guard="off", object_mass_kg=None):
    _install_fake_isaaclab(monkeypatch)
    fake_common = FakeCommon(extra_envs=extra_envs)
    monkeypatch.setattr(skill_env, "_load_body_common", lambda: fake_common)
    args = _args(skill, episodes, out, variant=variant, seed_list=seed_list, body=body,
                 weight_estimator=weight_estimator, command_guard=command_guard,
                 object_mass_kg=object_mass_kg)
    seeds = list(scenes.seed_list(seed_list)[:episodes])
    layouts = [scenes.sample_layout(skill, s) for s in seeds]
    expert_cfg = expert_mod.load_expert_config()
    env = skill_env.RealSkillEnv(args, skill, layouts, expert_cfg)
    final = runner.execute_loop(args, env, seeds, layouts)
    return final, fake_common, layouts, seeds


def _scratch_path(name):
    base = Path(tempfile.gettempdir()) / "cerberus_e2e_skill_env"
    base.mkdir(parents=True, exist_ok=True)
    return base / name


def test_real_configure_step_extends_a_25s_env_episode_to_fit_the_skill(monkeypatch):
    assert FakeCfg().episode_length_s == 25.0
    out = _scratch_path("e2e_episode_length.hdf5")
    final, fake_common, _layouts, _seeds = _run_skill(monkeypatch, "floor_pick", 1, out)
    try:
        env_cfg = skill_env.load_env_config()
        step_dt = 0.02
        planned_s = float(env_cfg["settle_time_s"]) + int(env_cfg["max_episode_steps"]) * step_dt
        assert fake_common.last_cfg.episode_length_s > planned_s
        assert fake_common.last_cfg.episode_length_s >= float(env_cfg["episode_length_margin_s"]) + planned_s
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)


def test_e2e_floor_pick_50_smoke_seeds_and_placement(monkeypatch):
    out = _scratch_path("e2e_floor_pick_50.hdf5")
    final, fake_common, layouts, seeds = _run_skill(monkeypatch, "floor_pick", 50, out)
    try:
        assert final["successes"] == 50, final
        assert final["kept"] == 50
        assert final["setup_failures"] == 0
        raw = fake_common.last_raw
        # Scene cfg was populated with all skill entities.
        for field in ("skill_object", "wrist_cam", "finger_left_sensor", "finger_right_sensor"):
            assert hasattr(fake_common.last_cfg.scene, field)
        ground = fake_common.last_cfg.scene.terrain.terrain_generator.sub_terrains["parkour_flat"]
        assert ground.apply_roughness is False
        # Objects are placed at the asked distance and angle (env offset unrotated; heading = R(-yaw)).
        for i, lay in enumerate(layouts):
            local = raw.object.writes[i][1] - raw.origins[i]
            expected_local = np.asarray(skill_env.env_local_layout("floor_pick", lay)["object_pos_env"])
            assert np.allclose(local[:2], expected_local[:2], atol=1e-3)
            yaw = float(lay["robot_yaw"])
            heading_xy = _rot_z(-yaw)[:2, :2] @ local[:2]
            dist = float(np.linalg.norm(heading_xy))
            angle = math.degrees(math.atan2(heading_xy[1], heading_xy[0]))
            assert abs(dist - lay["grasp_distance_m"]) < 1e-3
            assert abs(angle - lay["grasp_angle_deg"]) < 0.05
        assert final["videos"], "first success video missing"
        assert Path(final["videos"][0]).is_file() and Path(final["videos"][0]).stat().st_size > 0
        assert Path(final["videos"][0]).name.startswith("fake_body__floor_pick__seed")
        assert final["video_errors"] == []
        with h5py.File(str(out), "r") as f:
            assert f.attrs["label"] == skill_runner.LABEL
            assert len(f["data"]) == 50
            ep = f["data/demo_0"]
            assert ep["camera_obs/wrist_cam_rgb"].shape[1:] == (224, 224, 3)
            assert ep["actions"].shape[1] == 7
            assert ep["actions_full"].shape[1] == 10
            assert ep.attrs["control_dt_s"] == pytest.approx(0.04)
            assert ep["actions"].shape[0] < 280  # recorded at 25 Hz, not 50 Hz
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)


def test_e2e_counter_pick_50_smoke_seeds(monkeypatch):
    out = _scratch_path("e2e_counter_pick_50.hdf5")
    final, fake_common, layouts, seeds = _run_skill(monkeypatch, "counter_pick", 50, out)
    try:
        assert final["successes"] == 50, final
        assert final["kept"] == 50
        assert final["videos"] and Path(final["videos"][0]).stat().st_size > 0
        with h5py.File(str(out), "r") as f:
            assert len(f["data"]) == 50
            assert f["data/demo_0/camera_obs/wrist_cam_rgb"].shape[1:] == (224, 224, 3)
            assert f["data/demo_0"].attrs["control_dt_s"] == pytest.approx(0.04)
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)


def test_e2e_failure_tags_drop_fall_setup(monkeypatch):
    out = _scratch_path("e2e_tags.hdf5")
    final, fake_common, layouts, seeds = _run_skill(
        monkeypatch, "floor_pick", 4, out,
        extra_envs={"slip_env": 0, "fall_env": 1, "setup_env": 2},
    )
    try:
        by_env = {e["env_index"]: e for e in
                  json.loads(Path(final["summary"]).read_text())["episodes"]}
        assert by_env[0]["failure_tag"] == "drop"
        assert by_env[1]["failure_tag"] == "fall"
        assert by_env[2]["failure_tag"] == "setup"
        assert by_env[3]["success"] is True
        videos = json.loads(Path(final["summary"]).read_text())["videos"]
        fail_videos = [Path(v) for v in videos if "__fall.mp4" in v or "__drop.mp4" in v]
        assert fail_videos and fail_videos[0].stat().st_size > 0
        label = fail_videos[0].stem.rsplit("__", 1)[-1]
        seed_of_video = int(fail_videos[0].stem.split("__seed", 1)[1].split("__", 1)[0])
        episode = next(e for e in json.loads(Path(final["summary"]).read_text())["episodes"]
                       if int(e["seed"]) == seed_of_video)
        assert label == episode["failure_tag"]
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)


def test_e2e_video_error_does_not_lose_results(monkeypatch):
    out = _scratch_path("e2e_video_error.hdf5")
    real_load = skill_env.load_env_config

    def bad_video_config():
        cfg = real_load()
        cfg = dict(cfg)
        video = dict(cfg.get("video") or {})
        video["ffmpeg_bin"] = "/nonexistent/ffmpeg"
        cfg["video"] = video
        return cfg

    _install_fake_isaaclab(monkeypatch)
    fake_common = FakeCommon()
    monkeypatch.setattr(skill_env, "_load_body_common", lambda: fake_common)
    args = _args("floor_pick", 1, out)
    seeds = list(scenes.seed_list("demos_smoke")[:1])
    layouts = [scenes.sample_layout("floor_pick", s) for s in seeds]
    monkeypatch.setattr(skill_env, "load_env_config", bad_video_config)
    env = skill_env.RealSkillEnv(args, "floor_pick", layouts, expert_mod.load_expert_config())
    final = runner.execute_loop(args, env, seeds, layouts)
    try:
        assert final["kept"] == 1
        assert Path(final["hdf5"]).is_file()
        summary = json.loads(Path(final["summary"]).read_text())
        assert summary["video_errors"], "video error must be reported"
        assert summary["kept"] == 1
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)


@pytest.mark.parametrize("skill", list(scenes.SKILLS))
def test_e2e_all_variants_complete_with_fake_env(monkeypatch, skill):
    for variant in expert_mod.load_variants(skill):
        out = _scratch_path(f"e2e_{skill}_{variant}.hdf5")
        final, _fake_common, _layouts, _seeds = _run_skill(
            monkeypatch, skill, 2, out, variant=variant
        )
        try:
            assert final["kept"] == 2, (skill, variant, final)
            assert final["successes"] == 2, (skill, variant, final)
        finally:
            out.unlink(missing_ok=True)
            out.with_suffix(".summary.json").unlink(missing_ok=True)


def test_skill_env_wrist_camera_requests_updated_poses(monkeypatch):
    _install_fake_isaaclab(monkeypatch)
    cfg = SimpleNamespace(scene=SimpleNamespace())
    layouts = [scenes.sample_layout("floor_pick", scenes.seed_list("demos_smoke")[0])]
    skill_env.configure_scene_cfg(cfg, "floor_pick", layouts, camera_resolution=224)
    assert cfg.scene.wrist_cam.kwargs["update_latest_camera_pose"] is True


def test_blank_first_pictures_keep_the_episode_timer_at_zero(monkeypatch):
    reads = {"n": 0}
    timers = []
    real_read = skill_env.RealSkillEnv._read_state

    def read_with_blank_start(self):
        state = real_read(self)
        reads["n"] += 1
        if reads["n"] <= 3:
            self.raw_env.episode_length_buf = torch.full((self.num_envs,), 1200)
            state["wrist_cam_rgb"] = np.zeros_like(state["wrist_cam_rgb"])
        elif reads["n"] == 4:
            timers.append(int(self.raw_env.episode_length_buf.max()))
        return state

    monkeypatch.setattr(skill_env.RealSkillEnv, "_read_state", read_with_blank_start)
    final, *_ = _run_skill(monkeypatch, "pick_place", 1, _scratch_path("e2e_blank_start.hdf5"))
    assert timers == [0]
    assert final["episodes"] == 1


def test_e2e_pick_place_saves_per_step_poses_and_matches_predicate(monkeypatch):
    out = _scratch_path("e2e_pick_place.hdf5")
    final, fake_common, _layouts, _seeds = _run_skill(monkeypatch, "pick_place", 2, out)
    try:
        assert final["kept"] == 2, final
        assert final["successes"] == 2, final
        with h5py.File(str(out), "r") as f:
            ep = f["data/demo_0"]
            for key in ("camera_obs/wrist_cam_rgb", "states/articulation/robot/hand_pos",
                        "states/articulation/robot/hand_quat", "states/camera/wrist_cam/pos_w",
                        "states/camera/wrist_cam/quat_w", "states/rigid_object/skill_object/root_pos_w",
                        "states/rigid_object/skill_object/root_quat_w"):
                assert key in ep, key
            t = ep["actions"].shape[0]
            assert ep["states/articulation/robot/hand_pos"].shape == (t, 3)
            assert ep["states/camera/wrist_cam/pos_w"].shape == (t, 3)
            assert ep["states/rigid_object/skill_object/root_pos_w"].shape == (t, 3)
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)


@pytest.mark.parametrize("body", ["fake_joint_body", "fake_separate_body"])
def test_e2e_runner_takes_any_body_name(monkeypatch, body):
    out = _scratch_path(f"e2e_body_{body}.hdf5")
    final, _fake_common, _layouts, _seeds = _run_skill(
        monkeypatch, "floor_pick", 1, out, body=body
    )
    try:
        assert final["kept"] == 1, final
        assert final["body"] == body
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)


def test_e2e_weight_estimator_guard_and_object_mass_flags(monkeypatch):
    out = _scratch_path("e2e_flags.hdf5")
    final, fake_common, _layouts, _seeds = _run_skill(
        monkeypatch, "floor_pick", 1, out,
        weight_estimator="on", command_guard="on", object_mass_kg=0.6,
    )
    try:
        assert final["kept"] == 1, final
        assert final["weight_estimator"] == "on"
        assert final["command_guard"] == "on"
        assert final["object_mass_kg"] == 0.6
        raw = fake_common.last_raw
        assert raw._weight_estimator is not None
        spawn = fake_common.last_cfg.scene.skill_object.kwargs["spawn"]
        assert spawn.kwargs["mass_props"].kwargs["mass"] == 0.6
        summary = json.loads(Path(final["summary"]).read_text())
        assert summary["weight_estimator"] == "on"
        assert summary["command_guard"] == "on"
        assert summary["object_mass_kg"] == 0.6
        # The object's mass never appears in the expert-facing state/summary seeds.
        assert "mass" not in summary["episodes"][0]
    finally:
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)


def test_pick_place_and_counter_complete_with_guard_estimator_and_mass(monkeypatch):
    for skill in ("counter_pick", "pick_place"):
        out = _scratch_path(f"e2e_flags_{skill}.hdf5")
        final, fake_common, _layouts, _seeds = _run_skill(
            monkeypatch, skill, 1, out,
            weight_estimator="on", command_guard="on", object_mass_kg=0.6,
        )
        try:
            assert final["kept"] == 1, (skill, final)
            assert fake_common.last_raw._weight_estimator is not None
        finally:
            out.unlink(missing_ok=True)
            out.with_suffix(".summary.json").unlink(missing_ok=True)


def test_command_guard_limits_a_large_hand_jump_and_can_be_off(monkeypatch):
    out = _scratch_path("e2e_guard_limit.hdf5")
    _install_fake_isaaclab(monkeypatch)
    fake_common = FakeCommon()
    monkeypatch.setattr(skill_env, "_load_body_common", lambda: fake_common)
    args = _args("floor_pick", 1, out, command_guard="on")
    seeds = list(scenes.seed_list("demos_smoke")[:1])
    layouts = [scenes.sample_layout("floor_pick", s) for s in seeds]
    env = skill_env.RealSkillEnv(args, "floor_pick", layouts, expert_mod.load_expert_config())
    try:
        states, _ok = env.reset_and_settle()
        assert env.guard is not None
        start = states[0]["ee_pos"].copy()
        jump = SimpleNamespace(
            hand_pos=start + np.array([0.8, 0.5, 0.4]),
            hand_quat=states[0]["ee_quat"].copy(), gripper=1.0,
        )
        env.step([jump])
        received = fake_common.last_raw.command_hp[0].astype(float)
        moved = float(np.linalg.norm(received - start))
        limit = env.guard.config.max_hand_speed_mps * env.step_dt
        assert 0.0 < moved <= limit + 1e-4
    finally:
        env.close()
        out.unlink(missing_ok=True)
        out.with_suffix(".summary.json").unlink(missing_ok=True)
    args_off = _args("floor_pick", 1, out, command_guard="off")
    env_off = skill_env.RealSkillEnv(args_off, "floor_pick", layouts, expert_mod.load_expert_config())
    try:
        assert env_off.guard is None
    finally:
        env_off.close()
