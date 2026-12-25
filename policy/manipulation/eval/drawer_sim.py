"""Closed-loop drawer eval simulator adapter (articulated_open teacher env + camera rig).

All simulator glue here is UNTESTED IN SIMULATOR on the CPU laptop (Isaac Sim/Isaac Lab absent);
contract assertions, observation building, rollout queues and predicate scoring are CPU-tested.
"""

from __future__ import annotations

import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from common.cerberus_description.sensors.arm_camera_config import DEFAULT_CAMERA_MODE
from policy.manipulation.datasets.obs_spec import selected_camera_resolution
from policy.manipulation.eval.contract import EvalContractError

_DEFAULT_EVAL = {
    "parallel_envs": 8,
    "max_episode_steps": 600,
    "dt": 0.05,
    "device": "cuda:0",
    "seed": 1000,
    "resolution": selected_camera_resolution(),
}
CAMERA_KEYS_SCENE = {"wrist_cam_rgb": "wrist_cam"}
BASE_MODES = ("pinned", "free")
_REPO_ROOT = Path(__file__).resolve().parents[3]
FREE_BASE_EVAL_CONFIG = _REPO_ROOT / "policy" / "manipulation" / "skills" / "articulated_open" / "eval_free_base.yaml"
TEACHER_ACTION_DIM = 10
ARM_GRIPPER_ACTION_DIM = 7


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "torch") and not callable(value.torch):
        value = value.torch
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _camera_rgb_array(raw: Any, num_envs: int, name: str, *, resolution: int) -> np.ndarray:
    """Convert one TiledCamera RGB output to uint8 (N, H, W, 3), exactly like the recorder.

    Mirrors ``record_teacher_rollouts._grab_camera_frames``: output must be ``(N, H, W, C)`` for
    N > 1 or ``(H, W, C)`` only when N == 1 (never silently broadcast), channels are converted to
    RGB uint8 through ``rgb_to_uint8``, and output resolution must be ``(resolution, resolution)``.
    """
    from common.cerberus_description.sensors.camera_proof import rgb_to_uint8

    arr = _to_numpy(raw)
    if arr.ndim == 4:
        if arr.shape[0] != num_envs:
            raise EvalContractError(
                f"camera {name} batch {arr.shape[0]} != num_envs {num_envs}"
            )
        frames = [arr[i] for i in range(num_envs)]
    elif arr.ndim == 3 and num_envs == 1:
        frames = [arr]
    else:
        raise EvalContractError(
            f"camera {name} output must be (N,H,W,C) or (H,W,C) only for num_envs=1, got {arr.shape}"
        )
    out = []
    for frame in frames:
        try:
            rgb = rgb_to_uint8(frame)
        except ValueError as exc:
            raise EvalContractError(f"camera {name} RGB conversion failed: {exc}") from exc
        if rgb.shape != (int(resolution), int(resolution), 3):
            raise EvalContractError(
                f"camera {name} resolution {rgb.shape[:2]} != {(int(resolution), int(resolution))}"
            )
        if rgb.dtype != np.uint8:
            raise EvalContractError(f"camera {name} output dtype {rgb.dtype} != uint8")
        out.append(np.ascontiguousarray(rgb))
    return np.stack(out, axis=0)


def _grab_drawer_cameras(env: Any, *, resolution: int) -> dict[str, np.ndarray]:
    """Read the selected arm wrist_cam RGB frame exactly as the recorder does (same key/sensor/RGB)."""
    try:
        env.sim.render()
    except Exception:  # noqa: BLE001 - render is best-effort; sensors may already hold fresh frames
        pass
    num_envs = int(env.num_envs)
    out: dict[str, np.ndarray] = {}
    for key, sensor_name in CAMERA_KEYS_SCENE.items():
        try:
            sensor = env.scene[sensor_name]
        except Exception as exc:
            raise EvalContractError(
                f"drawer env has no {sensor_name!r} camera sensor: {exc}"
            ) from exc
        data = getattr(sensor, "data", None)
        output = getattr(data, "output", None)
        if not isinstance(output, Mapping) or "rgb" not in output:
            raise EvalContractError(f"camera sensor {sensor_name!r} exposes no data.output['rgb']")
        out[key] = _camera_rgb_array(
            output["rgb"], num_envs, sensor_name, resolution=int(resolution)
        )
    # Verify exact wrist-only recorder keys/sensors; old datasets with global_cam are rejected.
    from scripts.box_g import record_teacher_rollouts as rec

    if tuple(rec.CAMERA_KEYS) != ("wrist_cam_rgb",) or dict(rec.CAMERA_SCENE) != CAMERA_KEYS_SCENE:
        raise EvalContractError("recorder camera keys/sensors changed; drawer eval expects arm wrist_cam only")
    return out


def _recorder_args(eval_cfg: Mapping[str, Any], *, num_envs: int, max_steps: int, seed: int, device: str) -> Any:
    import argparse

    return argparse.Namespace(
        checkpoint=str(eval_cfg.get("teacher_checkpoint", "eval")),
        out=str(eval_cfg.get("effective_hdf5", "eval_dummy.hdf5")),
        task="drawer",
        num_rollouts=1,
        num_envs=int(num_envs),
        steps=int(max_steps),
        seed=int(seed),
        leg_models=eval_cfg.get("leg_models"),
        teacher_config=eval_cfg.get("teacher_config"),
        device=str(device),
    )


def build_drawer_eval_env(eval_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Build the drawer env via the recorder (cameras on, closed start); free mode adds the v2 leg bridge."""
    import tempfile

    from policy.manipulation.skills.articulated_open.env_cfg import recipe_config
    from scripts.box_g import record_teacher_rollouts as rec

    num_envs = int(eval_cfg.get("parallel_envs", _DEFAULT_EVAL["parallel_envs"]))
    max_steps = int(eval_cfg.get("max_episode_steps", _DEFAULT_EVAL["max_episode_steps"]))
    dt = float(eval_cfg.get("dt", _DEFAULT_EVAL["dt"]))
    seed = int(eval_cfg.get("seed", _DEFAULT_EVAL["seed"]))
    device = str(eval_cfg.get("device", _DEFAULT_EVAL["device"]))
    resolution = int(eval_cfg.get("resolution", _DEFAULT_EVAL["resolution"]))
    base_mode = str(eval_cfg.get("base_mode", "pinned"))
    if base_mode not in BASE_MODES:
        raise EvalContractError(f"base_mode must be one of {list(BASE_MODES)}, got {base_mode!r}")
    leg_models = None
    if base_mode == "free":
        raw_leg = str(eval_cfg.get("leg_models") or "").strip()
        leg_path = Path(raw_leg) if raw_leg else None
        leg_ok = leg_path is not None and (
            (leg_path / "policy.onnx").is_file() and (leg_path / "sensor_estimator.onnx").is_file()
            if leg_path.is_dir()
            else leg_path.is_file() and leg_path.name == "sensor_estimator.onnx"
            and leg_path.with_name("policy.onnx").is_file()
        )
        if not leg_ok:
            raise EvalContractError(
                "free base mode requires --leg_models pointing to the frozen arm-aware v2 ONNX pair "
                "(policy.onnx + sensor_estimator.onnx)"
            )
        if os.environ.get("CERBERUS_LEGACY_BRIDGE", "").strip().lower() in ("1", "true", "yes", "on"):
            raise EvalContractError(
                "free base mode requires all C2 bridge fixes ON; unset CERBERUS_LEGACY_BRIDGE"
            )
        leg_models = str(eval_cfg["leg_models"])
    teacher_config = eval_cfg.get("teacher_config")
    if base_mode == "free" and not teacher_config:
        teacher_config = str(FREE_BASE_EVAL_CONFIG)

    tmp_dir = Path(eval_cfg.get("effective_config_dir") or tempfile.mkdtemp(prefix="drawer_eval_cfg_"))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rec_args = _recorder_args(
        eval_cfg, num_envs=num_envs, max_steps=max_steps, seed=seed, device=device
    )
    rec_args.teacher_config = teacher_config
    rec_args.leg_models = leg_models
    effective_cfg_path, effective_cfg = rec.prepare_effective_teacher_config(
        teacher_config, tmp_dir / "teacher_effective.yaml"
    )
    recipe = recipe_config(effective_cfg)
    if not recipe["cameras"]:
        raise EvalContractError("effective drawer teacher config does not enable cameras")
    if recipe["switches"]["start_open_curriculum"]:
        raise EvalContractError("effective drawer teacher config must start closed")
    if recipe["switches"]["success_termination"]:
        raise EvalContractError(
            "effective drawer teacher config enables success_termination; eval needs fixed-horizon "
            "episodes (no auto-reset before max_episode_steps)"
        )
    if base_mode == "pinned":
        if not recipe["pin_base"]:
            raise EvalContractError("drawer teacher recipe must pin the Go2 base (recipe.pin_base=true)")
    elif recipe["pin_base"]:
        raise EvalContractError(
            "free base mode requires recipe.pin_base=false (use eval_free_base.yaml)"
        )

    env, env_cfg = rec._create_env(
        rec_args,
        num_envs=num_envs,
        effective_cfg_path=effective_cfg_path,
        effective_cfg=effective_cfg,
    )
    if not getattr(env_cfg, "cameras_enabled", False):
        raise EvalContractError("recorder env cfg reports cameras_enabled=false")
    if not hasattr(env_cfg.scene, "wrist_cam"):
        raise EvalContractError("drawer env cfg lacks the selected arm wrist_cam camera")
    if getattr(env_cfg.scene, "global_cam", None) is not None:
        raise EvalContractError("legacy global/front drawer camera present; policy cameras are ARM-mounted only")
    # The recorder uses the episode timeout for its own episode boundaries; eval stops each slot at
    # max_steps and resets explicitly in reset_slots. Extend the env horizon by one step so Kit does
    # not auto-reset on the final recorded step (which would overwrite that step's obs with closed q=0).
    control_dt = float(env.step_dt)
    if abs(control_dt - dt) > 1e-6:
        raise EvalContractError(f"drawer env control_dt {control_dt} != contract dt {dt}")
    horizon_s = float(max_steps + 1) * control_dt
    env_cfg.episode_length_s = horizon_s
    if getattr(env, "cfg", None) is not None:
        env.cfg.episode_length_s = horizon_s
    bridge_flags = None
    if base_mode == "free":
        from policy.manipulation.skills.articulated_open.leg_bridge import (
            resolve_bridge_flags,
        )

        actual_flags = getattr(env, "bridge_flags", None)
        expected_flags = resolve_bridge_flags(False)
        if actual_flags is not None:
            off = [name for name in vars(expected_flags) if not bool(getattr(actual_flags, name, False))]
            if off:
                raise EvalContractError(f"free base requires all C2 bridge fixes ON; off={off}")
            bridge_flags = {name: bool(getattr(actual_flags, name)) for name in vars(expected_flags)}
        else:
            bridge_flags = {name: bool(getattr(expected_flags, name)) for name in vars(expected_flags)}
    return {
        "base_mode": base_mode,
        "leg_models": leg_models,
        "bridge_flags": bridge_flags,
        "env": env,
        "env_cfg": env_cfg,
        "num_envs": num_envs,
        "max_steps": max_steps,
        "dt": control_dt,
        "control_rate_hz": 1.0 / control_dt,
        "resolution": resolution,
        "image_resolution": [resolution, resolution],
        "camera_mode": DEFAULT_CAMERA_MODE,
        "camera_sensors": {"wrist": "wrist_cam"},
        "env_id": str(rec.TASK_ID_DRAWER),
        "scene": str(eval_cfg.get("scene", "lab_cabinet_drawer")),
        "device": device,
        "task_id": str(rec.TASK_ID_DRAWER),
        "seed": seed,
        "contract_dt": dt,
        "effective_teacher_config": str(effective_cfg_path),
        "recipe": recipe,
    }


def build_teacher_eval_policy(state: Mapping[str, Any], checkpoint: str, device: str) -> Any:
    """Load the RL teacher checkpoint exactly as the recorder does and wrap the inference policy."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from common.cerberus_compat.cfg_registry import load_agent_cfg
    from common.cerberus_compat.rsl_rl_compat import (
        check_checkpoint_format,
        make_runner,
    )

    env = state["env"]
    task_id = str(state.get("task_id", "Cerberus-Go2Arx5-ArticulatedOpen-v0"))
    agent_cfg = load_agent_cfg(task_id)
    agent_cfg.logger = "tensorboard"
    agent_cfg.device = str(device)
    agent_cfg.seed = int(state.get("seed", 0))
    if not isinstance(getattr(agent_cfg, "obs_groups", None), dict):
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    vec = RslRlVecEnvWrapper(env)
    vec.num_actions = int(env.action_dim)
    check_checkpoint_format(str(checkpoint))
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
        self._initial_root_z: dict[int, float] = {}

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
        try:
            self.env.obs_buf = self.env.observation_manager.compute(update_history=True)
        except TypeError:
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
                obs, _extras = self.env.reset(
                    env_ids=torch.tensor([int(slot)], device=self.env.device)
                )
            except Exception as exc:
                raise EvalContractError(
                    f"per-slot drawer reset failed for slot {slot} seed {seed}: {exc}"
                ) from exc
            try:
                from common.cerberus_compat.isaac_data import as_tensor

                root_z = _to_numpy(as_tensor(self.env.robot.data.root_pos_w))
                self._initial_root_z[int(slot)] = float(root_z[int(slot), 2])
            except Exception:  # noqa: BLE001 - fall initial z falls back to the first step root z
                pass
            self._last_obs = obs
        if self._last_obs is None:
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
        root_pos = _to_numpy(as_tensor(robot.data.root_pos_w)).astype(np.float64)
        root_quat = _to_numpy(as_tensor(robot.data.root_quat_w)).astype(np.float64)
        root_z = root_pos[:, 2].astype(np.float32)
        from scripts.box_g import boxg_common

        base_tilt_deg = boxg_common.tilt_deg_from_quat_xyzw(root_quat).astype(np.float32)
        initial_root_z = np.asarray(
            [self._initial_root_z.get(i, float(root_z[i])) for i in range(self.num_envs)],
            dtype=np.float32,
        )
        raw: dict[str, Any] = {
            "joint_pos": joint_pos,
            "gripper_pos": gripper_pos,
            "eef_pos": ee_pos,
            "eef_quat": ee_quat,
            "drawer_joint_pos": drawer_q,
            "joint_lower": float(env.joint_lower),
            "joint_upper": float(env.joint_upper),
            "root_z": root_z,
            "base_tilt_deg": base_tilt_deg,
            "initial_root_z": initial_root_z,
            "teacher_obs": self._policy_obs(obs),
            "images": _grab_drawer_cameras(env, resolution=int(self.state["resolution"])),
        }
        if done is not None:
            raw["done"] = np.asarray(done, dtype=bool).reshape(self.num_envs)
        return raw
