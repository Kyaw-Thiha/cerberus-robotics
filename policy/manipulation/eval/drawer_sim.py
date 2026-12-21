"""Closed-loop drawer eval simulator adapter (articulated_open teacher env + camera rig).

All simulator glue here is UNTESTED IN SIMULATOR on the CPU laptop (Isaac Sim/Isaac Lab absent);
contract assertions, observation building, rollout queues and predicate scoring are CPU-tested.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

import numpy as np

from policy.manipulation.eval.contract import EvalContractError

_DEFAULT_EVAL = {
    "parallel_envs": 8,
    "max_episode_steps": 600,
    "dt": 0.05,
    "device": "cuda:0",
    "seed": 1000,
    "resolution": 224,
}
CAMERA_KEYS_SCENE = {"wrist_cam_rgb": "wrist_cam", "global_cam_rgb": "global_cam"}
TEACHER_ACTION_DIM = 10
ARM_GRIPPER_ACTION_DIM = 7


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _camera_rgb_array(raw: Any, num_envs: int, name: str) -> np.ndarray:
    """Convert a TiledCamera RGB output to uint8 (N, H, W, 3)."""
    arr = _to_numpy(raw)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
        arr = arr[None]
    if arr.ndim != 4:
        raise EvalContractError(f"camera {name} output shape {arr.shape} is not (N/H, H, W, C)")
    if arr.shape[0] == 1 and num_envs > 1:
        arr = np.repeat(arr, num_envs, axis=0)
    if arr.shape[0] != num_envs:
        raise EvalContractError(f"camera {name} batch {arr.shape[0]} != num_envs {num_envs}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.shape[-1] != 3:
        raise EvalContractError(f"camera {name} channels {arr.shape[-1]} != 3")
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        if float(finite.max(initial=0.0)) <= 1.0001 and float(finite.min(initial=0.0)) >= -1e-6:
            finite = finite * 255.0
        return np.clip(finite, 0.0, 255.0).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _grab_drawer_cameras(env: Any, *, resolution: int) -> dict[str, np.ndarray]:
    """Read wrist_cam/global_cam RGB frames for all envs (best-effort render, UNTESTED IN SIM)."""
    try:
        env.sim.render()
    except Exception:  # noqa: BLE001
        pass
    out: dict[str, np.ndarray] = {}
    for key, sensor_name in CAMERA_KEYS_SCENE.items():
        try:
            sensor = env.scene[sensor_name]
        except Exception as exc:
            raise EvalContractError(
                f"drawer env has no {sensor_name!r} camera sensor: {exc}"
            ) from exc
        data = getattr(sensor, "data", None)
        raw = None
        if data is not None:
            output = getattr(data, "output", None)
            if isinstance(output, Mapping) and "rgb" in output:
                raw = output["rgb"]
            elif hasattr(data, "rgb"):
                raw = data.rgb
        if raw is None:
            raise EvalContractError(f"camera sensor {sensor_name!r} exposes no rgb output")
        frames = _camera_rgb_array(raw, int(env.num_envs), sensor_name)
        if frames.shape[1:3] != (int(resolution), int(resolution)):
            raise EvalContractError(
                f"camera {sensor_name} resolution {frames.shape[1:3]} != {(resolution, resolution)}"
            )
        out[key] = frames
    return out


def _enable_drawer_cameras(env_cfg: Any, *, resolution: int, num_envs: int) -> None:
    """Enable cw-drawer's optional camera rig on a drawer env cfg (camera recipe key or attach helper)."""
    scene = getattr(env_cfg, "scene", None)
    if scene is not None and hasattr(scene, "wrist_cam") and hasattr(scene, "global_cam"):
        return
    # cw-drawer's ArticulatedOpenEnvCfg.enable_camera_rig() (TiledCameraCfg wrist_cam/global_cam).
    enable = getattr(env_cfg, "enable_camera_rig", None)
    if callable(enable):
        enable()
        return
    # cw-drawer camera rig helper, if the skill module exposes one.
    for mod_name, fn_name in (
        ("policy.manipulation.skills.articulated_open.camera_rig", "attach_drawer_cameras"),
        ("policy.manipulation.skills.articulated_open.camera_rig", "attach_cameras"),
        ("policy.manipulation.skills.articulated_open.env_cfg", "attach_drawer_cameras"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[fn_name])
            fn = getattr(mod, fn_name)
        except (ImportError, AttributeError):
            continue  # optional helper absent
        fn(env_cfg, resolution=int(resolution), num_envs=int(num_envs))
        return
    # Fallback: recorder's camera placeholder helper (single-env path; TiledCamera only if peer
    # env_cfg added a recipe switch). UNTESTED IN SIMULATOR.
    try:
        from scripts.record_drawer_expert_demos import _attach_cameras

        _attach_cameras(env_cfg, int(resolution), "fixed")
        return
    except Exception as exc:
        raise EvalContractError(
            f"could not enable drawer camera rig (recipe cameras switch missing?): {exc}"
        ) from exc


def build_drawer_eval_env(eval_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Build the drawer teacher env (pinned base, closed drawer) with camera rig enabled. UNTESTED IN SIM."""
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from policy.manipulation.skills.articulated_open import register
    from policy.manipulation.skills.articulated_open.teacher_env import (
        ArticulatedOpenTeacherEnv,
    )

    num_envs = int(eval_cfg.get("parallel_envs", _DEFAULT_EVAL["parallel_envs"]))
    max_steps = int(eval_cfg.get("max_episode_steps", _DEFAULT_EVAL["max_episode_steps"]))
    dt = float(eval_cfg.get("dt", _DEFAULT_EVAL["dt"]))
    seed = int(eval_cfg.get("seed", _DEFAULT_EVAL["seed"]))
    device = str(eval_cfg.get("device", _DEFAULT_EVAL["device"]))
    resolution = int(eval_cfg.get("resolution", _DEFAULT_EVAL["resolution"]))

    register.register_all()
    task_id = register.TASK_ID_DRAWER
    env_cfg = load_env_cfg(task_id)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    if hasattr(env_cfg, "sim") and hasattr(env_cfg.sim, "device"):
        env_cfg.sim.device = device
    # Camera rig must be requested before env construction (TiledCamera sensors attach to scene cfg).
    _enable_drawer_cameras(env_cfg, resolution=resolution, num_envs=num_envs)
    env = ArticulatedOpenTeacherEnv(
        env_cfg,
        leg_models=None,
        seed=seed,
        staged_reset=False,
        experiment_tag="drawer_il_eval",
    )
    control_dt = float(env.step_dt)
    return {
        "env": env,
        "num_envs": num_envs,
        "max_steps": max_steps,
        "dt": control_dt,
        "control_rate_hz": 1.0 / control_dt,
        "resolution": resolution,
        "image_resolution": [resolution, resolution],
        "camera_mode": "fixed",
        "camera_sensors": {"wrist": "wrist_cam", "global": "global_cam"},
        "env_id": task_id,
        "scene": str(eval_cfg.get("scene", "lab_cabinet_drawer")),
        "device": device,
        "task_id": task_id,
        "seed": seed,
        "contract_dt": dt,
    }


def build_teacher_eval_policy(state: Mapping[str, Any], checkpoint: str, device: str) -> Any:
    """Load the RL teacher checkpoint into the inference policy for the same eval harness (UNTESTED IN SIM)."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg
    from common.cerberus_compat.rsl_rl_compat import make_runner

    env = state["env"]
    agent_cfg = load_agent_cfg(str(state["task_id"]))
    agent_cfg.logger = "tensorboard"
    agent_cfg.device = str(device)
    agent_cfg.seed = int(state.get("seed", 0))
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    vec = RslRlVecEnvWrapper(env)
    vec.num_actions = int(env.action_dim)
    runner = make_runner(vec, agent_cfg, log_dir=None, device=str(device))
    runner.load(str(checkpoint))
    ppo_policy = runner.get_inference_policy(device=str(device))
    return TeacherEvalPolicy(ppo_policy, device=str(device))


class TeacherEvalPolicy:
    """Adapter: RL teacher PPO policy on the teacher env obs, returning the consumed 7-D arm+gripper action."""

    uses_raw_obs = True

    def __init__(self, ppo_policy: Any, *, device: str) -> None:
        self.ppo_policy = ppo_policy
        self.device = device

    def reset_slots(self, slot_indices: list[int], seeds: list[int] | None = None) -> None:
        return None

    def __call__(self, raw_obs: Mapping[str, Any]) -> np.ndarray:
        import torch
        from tensordict import TensorDict

        teacher_obs = raw_obs.get("teacher_obs")
        if teacher_obs is None:
            raise EvalContractError("raw observation lacks teacher_obs for --policy teacher")
        if isinstance(teacher_obs, TensorDict):
            batch = int(teacher_obs.batch_size[0]) if teacher_obs.batch_size else 1
            obs_td = teacher_obs.to(self.device)
        else:
            mapping = dict(teacher_obs) if isinstance(teacher_obs, Mapping) else {"policy": teacher_obs}
            tensors = {}
            for key, value in mapping.items():
                if hasattr(value, "detach") or isinstance(value, np.ndarray):
                    tensors[key] = torch.as_tensor(value, device=self.device)
            batch = int(next(iter(tensors.values())).shape[0])
            obs_td = TensorDict(tensors, batch_size=[batch])
        with torch.inference_mode():
            raw_action = self.ppo_policy(obs_td)
        action = _to_numpy(raw_action).astype(np.float32)
        if action.ndim != 2 or action.shape[1] < ARM_GRIPPER_ACTION_DIM:
            raise EvalContractError(f"teacher action shape {action.shape} is not (B, >=7)")
        return action[:, :ARM_GRIPPER_ACTION_DIM]


class IsaacDrawerEnvAdapter:
    """Expose reset_slots/step/raw obs protocol to drawer_rollout.run_drawer_rollout (UNTESTED IN SIM)."""

    def __init__(self, state: Mapping[str, Any]) -> None:
        self.state = dict(state)
        self.env = self.state["env"]
        self.num_envs = int(self.state["num_envs"])
        self._last_obs: Any = None
        self._warned = False
        self._gripper_ids = None

    def runtime_contract(self) -> dict[str, Any]:
        return {
            "env_id": self.state["env_id"],
            "scene": self.state["scene"],
            "camera_mode": self.state["camera_mode"],
            "camera_sensors": self.state["camera_sensors"],
            "image_resolution": self.state["image_resolution"],
            "control_rate_hz": self.state["control_rate_hz"],
            "control_dt_s": self.state["dt"],
        }

    def _seed_rngs(self, seed: int) -> None:
        random.seed(int(seed))
        np.random.seed(int(seed) % (2**32 - 1))
        try:
            import torch

            torch.manual_seed(int(seed))
        except Exception:  # noqa: BLE001
            pass

    def _compute_obs(self) -> Any:
        self.env.obs_buf = self.env.observation_manager.compute()
        return self.env.obs_buf

    def _policy_obs(self, obs: Any) -> Any:
        if isinstance(obs, Mapping):
            if "policy" in obs:
                return {"policy": obs["policy"]}
            return dict(obs)
        return {"policy": obs}

    def reset_slots(self, slot_indices: list[int], seeds: list[int]) -> Any:
        import torch

        for slot, seed in zip(slot_indices, seeds, strict=True):
            self._seed_rngs(seed)
            try:
                self.env._reset_idx(torch.tensor([int(slot)], device=self.env.device))
            except Exception as exc:
                raise EvalContractError(
                    f"per-slot drawer reset failed for slot {slot} seed {seed}: {exc}"
                ) from exc
        try:
            if hasattr(self.env, "scene"):
                self.env.scene.update(dt=float(getattr(self.env, "physics_dt", 0.0)) or 0.0)
        except (AttributeError, RuntimeError):
            pass
        self._last_obs = self._compute_obs()
        return self._extract_raw(self._last_obs)

    def step(self, actions: np.ndarray) -> dict[str, Any]:
        import torch

        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != ARM_GRIPPER_ACTION_DIM:
            raise EvalContractError(f"drawer adapter action must be (B,7), got {arr.shape}")
        # Pad the pinned-base 3-D base velocity slots with zeros (teacher env pins base velocity).
        full = np.zeros((arr.shape[0], TEACHER_ACTION_DIM), dtype=np.float32)
        full[:, :ARM_GRIPPER_ACTION_DIM] = arr
        action = torch.as_tensor(full, dtype=torch.float32, device=self.env.device)
        out = self.env.step(action)
        if isinstance(out, tuple) and len(out) >= 5:
            obs, _rew, terminated, truncated, _extras = out[:5]
            done = np.asarray(
                _to_numpy(terminated) | _to_numpy(truncated), dtype=bool
            ).reshape(-1)
        elif isinstance(out, tuple) and len(out) == 4:
            obs, _rew, done_t, _info = out
            done = np.asarray(_to_numpy(done_t), dtype=bool).reshape(-1)
        else:
            obs, done = out, np.zeros(self.num_envs, dtype=bool)
        self._last_obs = obs
        raw = self._extract_raw(obs, done=done)
        return raw

    def _extract_raw(self, obs: Any, *, done: np.ndarray | None = None) -> dict[str, Any]:
        from common.cerberus_compat.isaac_data import as_tensor

        env = self.env
        robot = env.robot
        cabinet = env.cabinet
        joint_pos = _to_numpy(as_tensor(robot.data.joint_pos)).astype(np.float32)
        if self._gripper_ids is None:
            from common.cerberus_description.go2_arx5_spec import GRIPPER_JOINT_NAMES

            try:
                ids, _names = robot.find_joints(list(GRIPPER_JOINT_NAMES), preserve_order=True)
                self._gripper_ids = [int(i) for i in ids]
            except Exception:  # noqa: BLE001
                self._gripper_ids = [len(joint_pos[0]) - 2, len(joint_pos[0]) - 1]
        gripper_pos = joint_pos[:, self._gripper_ids].astype(np.float32)
        ee_pos = _to_numpy(as_tensor(env.ee_frame.data.target_pos_w))[:, 0, :].astype(np.float32)
        ee_quat = _to_numpy(as_tensor(env.ee_frame.data.target_quat_w))[:, 0, :].astype(np.float32)
        drawer_q = _to_numpy(as_tensor(cabinet.data.joint_pos))[:, int(env.target_joint_id)].astype(
            np.float32
        )
        raw: dict[str, Any] = {
            "joint_pos": joint_pos,
            "gripper_pos": gripper_pos,
            "eef_pos": ee_pos,
            "eef_quat": ee_quat,
            "drawer_joint_pos": drawer_q,
            "joint_lower": float(env.joint_lower),
            "joint_upper": float(env.joint_upper),
            "teacher_obs": self._policy_obs(obs),
            "images": _grab_drawer_cameras(env, resolution=int(self.state["resolution"])),
        }
        if done is not None:
            raw["done"] = np.asarray(done, dtype=bool).reshape(self.num_envs)
        return raw
