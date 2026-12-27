import json
import math
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from policy.manipulation.demo_collection import scenes, skill_env, skill_runner

REPO = Path(__file__).resolve().parents[4]


class FakeProxy:
    """Lab 3.0 ProxyArray stand-in: exposes the value only through .torch, like ProxyArray."""

    def __init__(self, tensor):
        self._t = torch.as_tensor(tensor)

    @property
    def torch(self):
        return self._t


class FakeBody:
    """Body backend fake with the real protocol: reset(env_ids), act(obs, command)->(N,18)."""

    card_name = "fake_body"
    rate_hz = 50.0

    def __init__(self):
        self.resets = 0

    def reset(self, env_ids=None):
        self.resets += 1

    def act(self, obs, command):
        policy_obs = obs["policy"] if isinstance(obs, dict) and "policy" in obs else obs
        batch = int(policy_obs.shape[0])
        cmd = torch.as_tensor(command, dtype=torch.float32)
        if cmd.ndim == 1:
            cmd = cmd.reshape(1, -1)
        if cmd.shape[-1] != 10:
            raise ValueError("command must be dim 10")
        return torch.zeros((batch, 18), dtype=torch.float32)


class FakeLabEnv:
    """Isaac Lab 3.0 style fake: reset -> (obs, extras); step -> 5-tuple of tensors."""

    def __init__(self, object_pos=(0.45, 0.0, -0.33), max_grasp_dist=0.09):
        self.num_envs = 1
        self.action_dim = 18
        self.object_pos = np.asarray(object_pos, dtype=np.float32)
        self.ee_pos = np.zeros(3, dtype=np.float32)
        self.attached = False
        self.max_grasp_dist = float(max_grasp_dist)
        self.obs = {"policy": torch.zeros((1, 64), dtype=torch.float32)}
        self.state = {
            "object_pos": self.object_pos,
            "ee_pos": self.ee_pos,
            "finger_contact": np.array([False, False]),
            "robot_fallen": False,
            "gripper_pos": np.zeros(2, dtype=np.float32),
            "joint_pos": np.zeros(20, dtype=np.float32),
            "joint_vel": np.zeros(20, dtype=np.float32),
            "wrist_cam_rgb": np.full((224, 224, 3), 127, dtype=np.uint8),
            "eef_pos": np.zeros(3, dtype=np.float32),
            "eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }

    def reset(self, layout, seed):
        self.object_pos = np.asarray(layout["object_pos"], dtype=np.float32).copy()
        self.ee_pos[:] = 0.0
        self.attached = False
        self.state.update({
            "object_pos": self.object_pos.copy(), "ee_pos": self.ee_pos.copy(),
            "eef_pos": self.ee_pos.copy(),
        })
        return dict(self.obs), {}

    def step(self, action):
        cmd = np.asarray(action, dtype=np.float32)
        delta = cmd[:3] - self.ee_pos
        norm = float(np.linalg.norm(delta))
        self.ee_pos += delta if norm <= 0.03 else delta * (0.03 / norm)
        dist = float(np.linalg.norm(self.object_pos - self.ee_pos))
        if float(cmd[7]) < 0.0 and dist <= self.max_grasp_dist:
            self.attached = True
        elif float(cmd[7]) > 0.0:
            self.attached = False
        if self.attached:
            self.object_pos = self.ee_pos.copy()
        self.state.update({
            "object_pos": self.object_pos.copy(), "ee_pos": self.ee_pos.copy(),
            "eef_pos": self.ee_pos.copy(), "finger_contact": np.array([self.attached, self.attached]),
        })
        obs = self.obs
        return (
            obs,
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.bool),
            torch.zeros((1,), dtype=torch.bool),
            {"observations": obs},
        )


def test_dry_run_prints_one_json_plan_and_no_fakes_in_production_script(tmp_path):
    out = tmp_path / "floor_pick_smoke.hdf5"
    cmd = [
        sys.executable, str(REPO / "scripts/box_g/run_skill_demos.py"),
        "--skill", "floor_pick", "--body", "go2_arx5_joint_body_v3",
        "--checkpoint", "fake.pt", "--episodes", "50", "--seed-list", "demos_smoke",
        "--out", str(out), "--dry-run",
    ]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["label"] == "smoke test only, not study data"
    assert plan["episodes"] == 50
    assert "--run-inside" in " ".join(plan["container_command"])
    source = (REPO / "scripts/box_g/run_skill_demos.py").read_text()
    assert "class Fake" not in source
    assert "FakeSkillEnv" not in source


def test_skill_runner_writes_labelled_hdf5_with_fake_lab_types(tmp_path):
    from policy.manipulation.skills.floor_pick import success as floor_success
    from policy.manipulation.skills.object_lift import expert as expert_mod

    layout = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    base = np.asarray(layout["robot_pos"], dtype=float)
    obj = np.asarray(layout["object_pos"], dtype=float)
    ee, _ = expert_mod.look_pose_target("floor_pick")
    # Heading-frame init; FakeLabEnv works in the heading frame.
    fake = FakeLabEnv(object_pos=0.0)
    fake.ee_pos[:] = np.asarray(ee, dtype=np.float32)

    class RealStyleAdapter:
        """Wraps the Lab-3.0-signature fake into the state interface the runner consumes."""
        def reset(self, layout, seed):
            out = fake.reset(layout, seed)
            obs, extras = out if isinstance(out, tuple) else (out, {})
            del obs, extras
            return dict(fake.state)

        def step(self, action):
            obs, rew, term, trunc, extras = fake.step(action)
            assert isinstance(rew, torch.Tensor) and isinstance(term, torch.Tensor)
            del obs, term, trunc, extras
            return dict(fake.state)

    env = RealStyleAdapter()
    params = floor_success.load_strict_success()
    cfg = expert_mod.load_expert_config()
    local = skill_env.env_local_layout("floor_pick", layout)
    layout_heading = {
        "robot_pos": [0.0, 0.0, 0.0],
        "robot_yaw": 0.0,
        "object_pos": list(local["object_pos_env"]) + [0.0],
        "object_yaw": layout["object_yaw"],
    }
    layout_heading["object_pos"] = [
        local["object_pos_env"][0], local["object_pos_env"][1], obj[2] - 0.38
    ]

    def factory(seed, state):
        return expert_mod.ObjectLiftExpert(
            cfg, params, seed=seed, object_yaw=layout["object_yaw"], yaw_mode="radial"
        )

    def adapter(cmd, state):
        if cmd is None:
            return np.zeros(skill_runner.ACTION_FULL_DIM, dtype=np.float32)
        return np.concatenate(
            [np.asarray(cmd.hand_pos, np.float32), np.asarray(cmd.hand_quat, np.float32),
             [float(cmd.gripper), 0.0, 0.0]]
        ).astype(np.float32)

    result = skill_runner.run_episode(
        factory, env, layout_heading, seed=123, predicate=floor_success.floor_pick_success,
        predicate_params=params, command_adapter=adapter, control_dt_s=0.02,
        max_steps=2000, settle_steps=0, predicate_version="floor_pick_v1", skill="floor_pick",
    )
    assert result.success is True
    assert result.payload is not None
    out = tmp_path / "one.hdf5"
    with h5py.File(str(out), "w") as f:
        skill_runner.write_episode_group(f, "demo_0", result.payload, seed=123, env_id="cerberus_floor_pick_v1")
    with h5py.File(str(out), "r") as f:
        ep = f["data/demo_0"]
        assert ep.attrs["label"] == skill_runner.LABEL
        assert not bool(ep.attrs["study_data"])
        assert ep["actions"].shape[1] == 7
        assert ep["camera_obs/wrist_cam_rgb"].shape[1:] == (224, 224, 3)


def _write_payload(hand_pos, camera_pos, T=4):
    image_shape = skill_runner.IMAGE_SHAPE
    return {
        "actions": np.zeros((T, skill_runner.ACTION_DIM), dtype=np.float32),
        "actions_full": np.zeros((T, skill_runner.ACTION_FULL_DIM), dtype=np.float32),
        "obs": {key: np.zeros((T, 3), dtype=np.float32) for key in skill_runner.OBS_KEYS},
        "camera_obs": {"wrist_cam_rgb": np.zeros((T, *image_shape), dtype=np.uint8)},
        "initial_state": {},
        "states": {
            "articulation": {"robot": {"hand_pos": np.asarray(hand_pos, dtype=np.float32)}},
            "camera": {"wrist_cam": {"pos_w": np.asarray(camera_pos, dtype=np.float32)}},
        },
        "predicate_version": "floor_pick_v1",
        "skill": "floor_pick",
    }


def test_skill_runner_rejects_frozen_camera_while_hand_moves(tmp_path):
    hand = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5], [0.25, 0.0, 0.5], [0.4, 0.0, 0.5]])
    camera = np.tile([0.1, 0.0, 0.6], (4, 1))
    out = tmp_path / "frozen.hdf5"
    with h5py.File(str(out), "w") as f, pytest.raises(ValueError, match="update_latest_camera_pose"):
        skill_runner.write_episode_group(
            f, "demo_0", _write_payload(hand, camera), seed=1, env_id="cerberus_floor_pick_v1"
        )
    with h5py.File(str(out), "r") as f:
        assert "data" not in f


def test_skill_runner_accepts_moving_camera_and_still_hand(tmp_path):
    T = 4
    hand = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5], [0.25, 0.0, 0.5], [0.4, 0.0, 0.5]])
    moving_camera = np.array([[0.1, 0.0, 0.6], [0.1, 0.0, 0.6], [0.3, 0.0, 0.6], [0.4, 0.0, 0.6]])
    still_hand = np.tile([0.0, 0.0, 0.5], (T, 1))
    still_camera = np.tile([0.1, 0.0, 0.6], (T, 1))
    out = tmp_path / "ok.hdf5"
    with h5py.File(str(out), "w") as f:
        skill_runner.write_episode_group(
            f, "demo_0", _write_payload(hand, moving_camera), seed=1,
            env_id="cerberus_floor_pick_v1",
        )
        skill_runner.write_episode_group(
            f, "demo_1", _write_payload(still_hand, still_camera), seed=2,
            env_id="cerberus_floor_pick_v1",
        )
    with h5py.File(str(out), "r") as f:
        assert f["data/demo_0/states/camera/wrist_cam/pos_w"].shape == (T, 3)
        assert f["data/demo_1/states/camera/wrist_cam/pos_w"].shape == (T, 3)


def test_skill_env_pure_helpers_and_look_pose():
    lay = scenes.sample_layout("floor_pick", scenes.TEST_SEEDS[0])
    local = skill_env.env_local_layout("floor_pick", lay)
    assert local["robot_xy"] == [0.0, 0.0]
    assert abs(math.hypot(*local["object_pos_env"][:2]) - lay["grasp_distance_m"]) < 1e-6
    assert skill_env.tilt_deg_from_quat(np.array([0.0, 0.0, 0.0, 1.0])) == pytest.approx(0.0)
    tilted = np.array([math.sin(math.radians(50.0) / 2), 0.0, 0.0, math.cos(math.radians(50.0) / 2)])
    assert skill_env.tilt_deg_from_quat(tilted) == pytest.approx(50.0, abs=1e-6)
    assert skill_env.load_tilt_threshold_deg() == 45.0
    assert len(skill_env.look_pose_joints("floor_pick")) == 6
    cfg = skill_env.load_env_config()
    assert cfg["settle_time_s"] == 1.0
    assert cfg["object_rest_tolerance_m"] == 0.01
    assert cfg["finger_contact_force_n"] > 0.0



def test_list_variants_prints_json_and_variant_names_are_valid():
    from policy.manipulation.skills.object_lift import expert as expert_mod

    for skill in scenes.SKILLS:
        cmd = [
            sys.executable, str(REPO / "scripts/box_g/run_skill_demos.py"),
            "--skill", skill, "--list-variants",
        ]
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        names = json.loads(proc.stdout)
        assert 1 <= len(names) <= 3
        assert names == list(expert_mod.load_variants(skill))
        for name in names:
            cfg = expert_mod.load_variant_config(skill, name)
            assert cfg["skill"] == skill
    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts/box_g/run_skill_demos.py"),
         "--skill", "floor_pick", "--list-variants"],
        cwd=REPO, capture_output=True, text=True,
    )
    assert json.loads(proc.stdout)[0] == "nominal"


def test_dry_run_plan_includes_estimator_guard_and_mass_flags(tmp_path):
    out = tmp_path / "flags.hdf5"
    cmd = [
        sys.executable, str(REPO / "scripts/box_g/run_skill_demos.py"),
        "--skill", "floor_pick", "--body", "go2_arx5_joint_body_v3",
        "--checkpoint", "fake.pt", "--episodes", "5", "--seed-list", "variant_pick",
        "--variant", "shallow", "--weight-estimator", "on", "--command-guard", "on",
        "--object-mass-kg", "0.6", "--out", str(out), "--dry-run",
    ]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["variant"] == "shallow"
    assert plan["weight_estimator"] == "on"
    assert plan["command_guard"] == "on"
    assert plan["object_mass_kg"] == 0.6
    joined = " ".join(plan["container_command"])
    assert "--weight-estimator on" in joined
    assert "--command-guard on" in joined
    assert "--object-mass-kg 0.6" in joined
    assert "--variant shallow" in joined
