"""Closed-loop vision eval sim adapter for the Lightwheel kitchen pick_place env.

All simulator glue here is UNTESTED IN SIMULATOR on the CPU laptop (Isaac Sim/Isaac Lab absent); its pure
pieces (contract assertions, observation building, rollout queues) are CPU-tested separately.
"""

from __future__ import annotations

import os
import random
import tempfile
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
    "seed": 1,
}
BASE_MODES = ("pinned", "free")
ZERO_BASE_VELOCITY_COMMAND = (0.0, 0.0, 0.0)
P4_FALL_TILT_DEG = 45.0
P4_FALL_DROP_M = 0.15
FREE_BASE_PICK_PLACE_GAP = (
    "pick_place free-base eval is NOT RUN-ready: the pick_place env "
    "(Arena go2_arx5_kitchen_pick_and_place / Cerberus-Go2-Arx5-Stack-Cube-IK-Rel-v0 family) "
    "has no free-base config: it fixes the Go2 root (make_go2_arx5_cfg(fix_base=True)), disables "
    "robot gravity, exposes only the 7-D arm+gripper action (no leg action term/bridge), and has "
    "no base_velocity command, mid360 raycaster, JEPA leg estimator or arm-aware v2 observation; "
    "the Arena reset also restores the fixed default leg pose. Needs a new pick_place env config "
    "with pin_base=false, base_velocity command held at zero, leg_support_plan/FrozenLegBridge "
    "with all C2 bridge fixes ON, mid360+JEPA legs, and P4 fall/termination reporting."
)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _initial_state_tensors(state: Any, device: Any) -> Any:
    """Convert recorded numpy initial_state leaves to tensors for IsaacLab scene.reset_to."""
    if isinstance(state, Mapping):
        return {key: _initial_state_tensors(value, device) for key, value in state.items()}
    import torch

    if torch.is_tensor(state):
        return state.to(device)
    return torch.as_tensor(np.asarray(state), dtype=torch.float32, device=device)


def _file_md5(path: str | Path) -> str | None:
    import hashlib

    try:
        digest = hashlib.md5()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def resolve_base_config(eval_cfg: Mapping[str, Any]) -> tuple[str, str | None]:
    """Resolve base_mode/leg_models: default pinned; free requires a frozen v2 leg model dir."""
    mode = eval_cfg.get("base_mode", "pinned")
    if not isinstance(mode, str) or mode not in BASE_MODES:
        raise EvalContractError(
            f"base_mode must be one of {list(BASE_MODES)}, got {mode!r}"
        )
    if mode == "pinned":
        return mode, None
    leg_models = eval_cfg.get("leg_models")
    if not isinstance(leg_models, str) or not leg_models.strip():
        raise EvalContractError("base_mode='free' requires leg_models (frozen arm-aware v2 ONNX dir)")
    return mode, leg_models.strip()


def effective_eval_spec(eval_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Pure resolution of the exact env spec the eval harness will build (asset + flags), for the audit log.

    Reads configs/pick_place_demos.yaml through the same build_place_spec/q4_physics.asset_for path the
    collection recorder uses (Box D: padboxes 5 mm, drive 1000/100/50, hold as_run, grasp yaw 0,
    strict_place_flow, selected policy cameras). No Isaac/sim imports.
    """
    import sys

    import yaml

    repo = Path(__file__).resolve().parents[3]
    q4 = repo / "docs" / "arena_spike" / "q4"
    q3 = repo / "docs" / "arena_spike" / "q3"
    for p in (str(repo), str(q4), str(q3)):
        if p not in sys.path:
            sys.path.insert(0, p)
    cfg = yaml.safe_load((repo / "configs" / "pick_place_demos.yaml").read_text())
    from scripts.collect_scripted_demos import build_place_spec

    spec = build_place_spec(cfg)
    import q4_physics

    asset = q4_physics.asset_for(spec)
    basename = Path(asset).name
    exists = Path(asset).is_file()
    md5 = _file_md5(asset) if exists else None
    expected_md5 = getattr(q4_physics, "ASSET_MD5", {}).get(basename)
    from policy.manipulation.eval.baselines import DEFAULT_PRE_SETTLE_STEPS
    from policy.manipulation.skills.pick_place.success import load_strict_success

    base_mode, leg_models = resolve_base_config(eval_cfg)
    strict = load_strict_success()
    rec = cfg.get("recorder", {}) or {}
    cam = cfg.get("camera", {}) or {}
    scoring = cfg.get("scoring", {}) or {}
    plate_half = strict.get("plate_half_extents_m") or [
        float(scoring.get("plate_size_m", [0.10, 0.10])[0]) / 2.0,
        float(scoring.get("plate_size_m", [0.10, 0.10])[1]) / 2.0,
    ]
    return {
        "asset": str(asset),
        "asset_basename": basename,
        "asset_exists": bool(exists),
        "asset_md5": md5,
        "asset_md5_expected": expected_md5,
        "asset_md5_match": (md5 == expected_md5) if (md5 and expected_md5) else None,
        "procedure": str(spec.get("procedure", "")),
        "pad_box_thickness_mm": float(spec.get("pad_box_thickness_mm", 0.0)),
        "drive_stiffness": float(spec.get("drive_stiffness", 0.0)),
        "drive_damping": float(spec.get("drive_damping", 0.0)),
        "drive_effort": float(spec.get("drive_effort", 0.0)),
        "hold": str(spec.get("hold", "")),
        "grasp_yaw_deg": float(spec.get("grasp_yaw_deg", 0.0)),
        "grasp_pitch_deg": float(spec.get("grasp_pitch_deg", 90.0)),
        "pick_center_dz": float(spec.get("pick_center_dz", 0.0) or 0.0),
        "grasp_forward_offset_m": float(spec.get("grasp_forward_offset_m", 0.0)),
        "place_forward_offset_m": float(spec.get("place_forward_offset_m", 0.0)),
        "descend_place_speed_scale": float(spec.get("descend_place_speed_scale", 1.0)),
        "place_hold_steps": int(spec.get("place_hold_steps", 0)),
        "strict_place_flow": True,
        "strict_place_rest_s": float(strict.get("rest_time_s", 1.0)),
        "strict_place_half_extents_m": [float(plate_half[0]), float(plate_half[1])],
        "strict_place_z_tol_m": float(strict.get("place_z_tol_m", 0.015)),
        "camera_mode": DEFAULT_CAMERA_MODE,
        "camera_resolution": selected_camera_resolution(),
        "enable_cameras": True,
        "pre_settle_steps": int(rec.get("pre_settle_steps", DEFAULT_PRE_SETTLE_STEPS)),
        "parallel_envs": int(eval_cfg.get("parallel_envs", _DEFAULT_EVAL["parallel_envs"])),
        "max_episode_steps": int(eval_cfg.get("max_episode_steps", _DEFAULT_EVAL["max_episode_steps"])),
        "dt": float(eval_cfg.get("dt", _DEFAULT_EVAL["dt"])),
        "seed": int(eval_cfg.get("seed", _DEFAULT_EVAL["seed"])),
        "device": str(eval_cfg.get("device", _DEFAULT_EVAL["device"])),
        "base_mode": base_mode,
        "leg_models": leg_models,
        "base_velocity_command": (
            [float(v) for v in ZERO_BASE_VELOCITY_COMMAND] if base_mode == "free" else None
        ),
        "fall_definition": {"tilt_deg": P4_FALL_TILT_DEG, "drop_m": P4_FALL_DROP_M},
    }


def format_effective_spec_line(eff: Mapping[str, Any]) -> str:
    """One-line audit record printed at harness start."""
    import json

    return "[eval] effective spec: " + json.dumps(dict(eff), sort_keys=True, default=str)


def build_vision_eval_env(eval_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Build the same kitchen pick_place env as demo collection, with cameras enabled (UNTESTED IN SIM)."""
    if resolve_base_config(eval_cfg)[0] == "free":
        raise EvalContractError(FREE_BASE_PICK_PLACE_GAP)
    import sys

    import yaml

    from policy.manipulation.eval import sim_runner as sr

    repo = Path(__file__).resolve().parents[3]
    q4 = repo / "docs" / "arena_spike" / "q4"
    q3 = repo / "docs" / "arena_spike" / "q3"
    for p in (str(repo), str(q4), str(q3)):
        if p not in sys.path:
            sys.path.insert(0, p)
    cfg = yaml.safe_load((repo / "configs" / "pick_place_demos.yaml").read_text())
    from scripts.collect_scripted_demos import build_place_spec

    spec = build_place_spec(cfg)
    effective_spec = effective_eval_spec(eval_cfg)
    print(format_effective_spec_line(effective_spec), flush=True)
    import q4_physics

    asset = q4_physics.asset_for(spec)
    if asset:
        os.environ["CERBERUS_GO2_ARX5_USD"] = str(asset)
        os.environ["CERBERUS_FUSED_USD"] = str(asset)
    sr._install_offline_floorplan_fallback()
    import scripts.arena_mimic_go2_arx5 as rec

    num_envs = int(eval_cfg.get("parallel_envs", _DEFAULT_EVAL["parallel_envs"]))
    max_steps = int(eval_cfg.get("max_episode_steps", _DEFAULT_EVAL["max_episode_steps"]))
    dt = float(eval_cfg.get("dt", _DEFAULT_EVAL["dt"]))
    seed = int(eval_cfg.get("seed", _DEFAULT_EVAL["seed"]))
    device = str(eval_cfg.get("device", _DEFAULT_EVAL["device"]))
    resolution = selected_camera_resolution()
    data_root = os.environ.get("DATA")
    if data_root:
        out_dir = Path(data_root) / "il_grid_red" / "eval_tmp"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(tempfile.mkdtemp(prefix="cerberus-eval-"))
    argv = [
        "record", "--headless", "--overwrite", "--pick_kind", "arena", "--pick_object", "dex_cube",
        "--num_envs", str(num_envs), "--num_demos", "1", "--max_attempts", "1",
        "--output", str(out_dir / "eval_dummy.hdf5"), "--seed", str(seed), "--device", device,
        "--enable_cameras", "--camera_mode", DEFAULT_CAMERA_MODE, "--camera_resolution", str(resolution),
        "--hold_mode", str(spec.get("hold", "as_run")),
        "--lift_speed_m_s", str(float(spec.get("lift_speed_m_s", 0.10))),
        "--lift_speed_scale", str(float(spec.get("lift_speed_scale", 1.0))),
        "--settle_delay_s", str(float(spec.get("settle_delay_s", 0.0))),
        "--pick_center_dz", str(float(spec.get("pick_center_dz", 0.0) or 0.0)),
        "--grasp_yaw_deg", str(float(spec.get("grasp_yaw_deg", 0.0))),
        "--grasp_pitch_deg", str(float(spec.get("grasp_pitch_deg", 90.0))),
        "--grasp_forward_offset_m", str(float(spec.get("grasp_forward_offset_m", 0.0))),
        "--place_forward_offset_m", str(float(spec.get("place_forward_offset_m", 0.0))),
        "--descend_place_speed_scale", str(float(spec.get("descend_place_speed_scale", 1.0))),
        "--place_hold_steps", str(int(spec.get("place_hold_steps", 0))),
        "--max_episode_steps", str(max_steps),
        "--strict_place_flow",
        "--pre_settle_steps", str(int(effective_spec["pre_settle_steps"])),
    ]
    rec_args = rec.build_parser().parse_args(argv)
    plan = rec.resolve_plan(rec_args)
    rec.registry.get_backend(rec.BACKEND).prepare_scene_env(plan["scene_id"])
    sr._EVAL_APP = rec._launch_app(rec_args)
    rec._purge_leaked_isaaclab_assets()
    rec.registry.get_backend(rec.BACKEND).register_embodiment(rec.GO2_ARX5_EMBODIMENT)
    name, env_cfg, _kwargs = rec._compose_env(rec_args, mimic=True)
    q4_physics.apply_physics_overrides(env_cfg, spec)
    env_cfg.terminations.success = env_cfg.terminations.success.replace(func=rec._never_terminate, params={})
    if getattr(env_cfg.terminations, "time_out", None) is not None:
        env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.episode_length_s = float(max_steps) * dt
    import gymnasium as gym

    env = gym.make(name, cfg=env_cfg).unwrapped
    opts = rec.emb.options_from_namespace(rec_args)
    pick_name = rec.emb.pick_entity_name(opts)
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:  # noqa: BLE001
        pass
    probe = sr._PadCubeContacts(env, pick_name, num_envs)
    scoring = cfg.get("scoring") or {}
    plate_size = scoring.get("plate_size_m", [0.10, 0.10])
    sim_dt = float(getattr(env.cfg.sim, "dt", 0.01))
    decimation = int(getattr(env.cfg, "decimation", 5))
    control_rate_hz = 1.0 / (sim_dt * decimation)
    return {
        "env": env,
        "probe": probe,
        "pick_name": pick_name,
        "plate_name": rec.emb.PLATE_NAME,
        "plate_half_extents": [float(plate_size[0]) / 2.0, float(plate_size[1]) / 2.0],
        "plate_thickness_m": float(scoring.get("plate_thickness_m", 0.01)),
        "object_height_m": float(scoring.get("object_height_m", 0.04)),
        "num_envs": num_envs,
        "max_steps": max_steps,
        "dt": dt,
        "control_rate_hz": control_rate_hz,
        "image_resolution": [resolution, resolution],
        "camera_mode": DEFAULT_CAMERA_MODE,
        "camera_sensors": {"wrist": "wrist_cam"},
        "env_id": name,
        "scene": plan["scene_id"],
        "device": env.device,
        "effective_spec": effective_spec,
        "base_mode": effective_spec["base_mode"],
        "leg_models": effective_spec["leg_models"],
        "base_velocity_command": effective_spec["base_velocity_command"],
    }


class IsaacPickPlaceEnvAdapter:
    """Adapter exposing reset_slots/step/number-of-envs raw observation protocol to rollout.run_rollout."""

    def __init__(self, state: Mapping[str, Any], *, initial_states_by_seed: Mapping[int, Any] | None = None) -> None:
        self.state = dict(state)
        self.env = self.state["env"]
        self.num_envs = int(self.state["num_envs"])
        self.initial_states_by_seed = dict(initial_states_by_seed or {})
        self._last_obs: Any = None
        self._warning_printed = False
        self.base_mode, self.leg_models = resolve_base_config(self.state)
        self.base_velocity_command: np.ndarray | None = None
        if self.base_mode == "free":
            command = np.asarray(
                self.state.get("base_velocity_command", ZERO_BASE_VELOCITY_COMMAND),
                dtype=np.float64,
            ).reshape(-1)
            if command.shape != (3,) or not np.allclose(command, 0.0):
                raise EvalContractError(
                    "free-base pick_place requires zero base velocity command, got "
                    f"{command.tolist()}"
                )
            self.base_velocity_command = command.copy()
        self._slot_stats: dict[int, dict[str, Any]] = {}
        self._fall_stats_by_seed: dict[int, dict[str, Any]] = {}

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

    def _read_base_pose(self) -> tuple[np.ndarray, np.ndarray] | None:
        robot = self.state.get("robot")
        if robot is None:
            scene = getattr(self.env, "scene", None)
            try:
                robot = scene["robot"]
            except Exception:  # noqa: BLE001
                return None
        data = getattr(robot, "data", None)
        if data is None or not hasattr(data, "root_pos_w") or not hasattr(data, "root_quat_w"):
            return None
        pos = _to_numpy(data.root_pos_w).astype(np.float64)
        quat = _to_numpy(data.root_quat_w).astype(np.float64)
        if pos.shape != (self.num_envs, 3) or quat.shape != (self.num_envs, 4):
            raise EvalContractError(
                "free-base robot root pose must be "
                f"({self.num_envs}, 3)/({self.num_envs}, 4), got {pos.shape}/{quat.shape}"
            )
        return pos, quat

    def _start_slot_tracking(self, slot_indices: list[int], seeds: list[int]) -> None:
        if self.base_mode != "free":
            return
        pose = self._read_base_pose()
        if pose is None:
            raise EvalContractError(
                "free-base fall tracking requires robot.data.root_pos_w/root_quat_w"
            )
        from scripts.box_g import boxg_common as bg

        pos, quat = pose
        tilt = bg.tilt_deg_from_quat_xyzw(quat)
        for slot, seed in zip(slot_indices, seeds, strict=True):
            stats = {
                "seed": int(seed),
                "initial_z": float(pos[int(slot), 2]),
                "initial_tilt_deg": float(tilt[int(slot)]),
                "z_history": [],
                "tilt_history": [],
            }
            self._fall_stats_by_seed[int(seed)] = stats
            self._slot_stats[int(slot)] = stats

    def _record_slot_tracking(self) -> None:
        if self.base_mode != "free":
            return
        pose = self._read_base_pose()
        if pose is None:
            raise EvalContractError(
                "free-base fall tracking requires robot.data.root_pos_w/root_quat_w"
            )
        from scripts.box_g import boxg_common as bg

        pos, quat = pose
        tilt = bg.tilt_deg_from_quat_xyzw(quat)
        for slot, stats in self._slot_stats.items():
            stats["z_history"].append(float(pos[slot, 2]))
            stats["tilt_history"].append(float(tilt[slot]))

    def episode_fall_stats(self, seed: int, *, steps: int | None = None) -> dict[str, Any] | None:
        """Fall info for one free-base episode (1-based fall step); pinned base returns None."""
        if self.base_mode != "free":
            return None
        stats = self._fall_stats_by_seed.get(int(seed))
        if stats is None:
            raise EvalContractError(f"no free-base fall stats recorded for seed {seed}")
        from scripts.box_g import boxg_common as bg

        def _fallen(z: float, tilt_deg: float) -> bool:
            return bool(
                bg.fall_flags(
                    z,
                    tilt_deg,
                    initial_z=stats["initial_z"],
                    max_tilt_deg=P4_FALL_TILT_DEG,
                    max_drop_m=P4_FALL_DROP_M,
                )
            )

        zs = stats["z_history"]
        tilts = stats["tilt_history"]
        n_steps = len(zs) if steps is None else min(max(int(steps), 0), len(zs))
        fallen = _fallen(stats["initial_z"], stats["initial_tilt_deg"])
        fall_step = 0 if fallen else None
        max_tilt = float(stats["initial_tilt_deg"])
        final_tilt = float(stats["initial_tilt_deg"])
        for index in range(n_steps):
            z, tilt = float(zs[index]), float(tilts[index])
            max_tilt = max(max_tilt, tilt)
            final_tilt = tilt
            if not fallen and _fallen(z, tilt):
                fallen = True
                fall_step = index + 1
        return {
            "fallen": fallen,
            "fall_step": fall_step,
            "initial_tilt_deg": float(stats["initial_tilt_deg"]),
            "max_tilt_deg": max_tilt,
            "final_tilt_deg": final_tilt,
            "steps_observed": n_steps,
        }
    def reset_slots(self, slot_indices: list[int], seeds: list[int]) -> Any:
        initial = self.initial_states_by_seed
        for slot, seed in zip(slot_indices, seeds, strict=True):
            self._seed_rngs(seed)
            try:
                import torch

                if seed in initial and hasattr(self.env, "reset_to"):
                    state = _initial_state_tensors(initial[seed], self.env.device)
                    self.env.reset_to(state, torch.tensor([int(slot)], device=self.env.device),
                                      is_relative=True)
                else:
                    self.env._reset_idx(torch.tensor([int(slot)], device=self.env.device))
            except Exception as exc:
                raise EvalContractError(f"per-slot reset failed for slot {slot} seed {seed}: {exc}") from exc
        # Match ManagerBasedEnv.reset(): push the reset writes into the sim and forward kinematics before
        # reading observations (asset data is invalidated by the *_index writes; sensors refresh on env.step).
        scene = getattr(self.env, "scene", None)
        sim = getattr(self.env, "sim", None)
        try:
            if scene is not None and hasattr(scene, "write_data_to_sim"):
                scene.write_data_to_sim()
            if sim is not None and hasattr(sim, "forward"):
                sim.forward()
        except Exception as exc:
            raise EvalContractError(f"post-reset sim forward failed: {exc}") from exc
        self._start_slot_tracking(slot_indices, seeds)
        self._last_obs = self._compute_obs()
        return self._extract_raw(self._last_obs)

    def step(self, actions: np.ndarray) -> dict[str, Any]:
        import torch

        action = torch.as_tensor(np.asarray(actions, dtype=np.float32), dtype=torch.float32, device=self.env.device)
        out = self.env.step(action)
        obs = out[0] if isinstance(out, tuple) else out
        self._record_slot_tracking()
        self._last_obs = obs
        return self._extract_raw(obs)

    def _extract_raw(self, obs: Any) -> dict[str, Any]:
        from common.cerberus_compat.isaac_data import as_tensor

        pol = obs["policy"] if isinstance(obs, Mapping) and "policy" in obs else obs
        joint_pos = _to_numpy(pol["joint_pos"]).astype(np.float32)
        gripper_pos = _to_numpy(pol["gripper_pos"]).astype(np.float32)
        eef_pos = _to_numpy(pol["eef_pos"]).astype(np.float32)
        eef_quat = _to_numpy(pol["eef_quat"]).astype(np.float32)
        env_origins = as_tensor(self.env.scene.env_origins)
        cube = self.env.scene[self.state["pick_name"]].data
        cube_pos = _to_numpy(as_tensor(cube.root_pos_w) - env_origins).astype(np.float32)
        cube_vel = _to_numpy(as_tensor(cube.root_lin_vel_w)).astype(np.float32)
        cube_quat = _to_numpy(as_tensor(cube.root_quat_w)).astype(np.float32)
        plate = self.env.scene[self.state["plate_name"]].data
        plate_pos = _to_numpy(as_tensor(plate.root_pos_w) - env_origins).astype(np.float32)
        plate_quat = _to_numpy(as_tensor(plate.root_quat_w)).astype(np.float32)
        plate_center = plate_pos.copy()
        plate_center[:, 2] += float(self.state["plate_thickness_m"]) / 2.0
        contact = np.zeros(self.num_envs, dtype=bool)
        for i in range(self.num_envs):
            try:
                contact[i] = bool(self.state["probe"].contact(i))
            except Exception:  # noqa: BLE001
                contact[i] = False
        raw: dict[str, Any] = {
            "joint_pos": joint_pos,
            "gripper_pos": gripper_pos,
            "eef_pos": eef_pos,
            "eef_quat": eef_quat,
            "cube_pos": cube_pos,
            "cube_vel": cube_vel,
            "cube_quat": cube_quat,
            "cube_pose": np.concatenate([cube_pos, cube_quat], axis=1),
            "plate_pose": np.concatenate([plate_pos, plate_quat], axis=1),
            "plate_center": plate_center,
            "plate_half_extents": np.broadcast_to(
                np.asarray(self.state["plate_half_extents"], dtype=np.float32), (self.num_envs, 2)
            ).copy(),
            "gripper_contact": contact,
        }
        cam = None
        if isinstance(obs, Mapping):
            cam = obs.get("camera_obs")
        if cam is None:
            cam = getattr(self.env, "obs_buf", {}).get("camera_obs") if hasattr(self.env, "obs_buf") else None
        if cam is not None:
            images: dict[str, np.ndarray] = {}
            for key in ("wrist_cam_rgb",):
                if key not in cam:
                    continue
                arr = _to_numpy(cam[key])
                if arr.ndim == 5 and arr.shape[2] == 1:
                    arr = arr[:, 0]
                if arr.dtype != np.uint8:
                    arr = arr.astype(np.float32)
                    if arr.size and float(arr.max()) <= 1.0:
                        arr = arr * 255.0
                    arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
                while arr.ndim == 4 and arr.shape[0] == 1 and self.num_envs > 1:
                    arr = np.repeat(arr, self.num_envs, axis=0)
                images[key] = arr
            raw["images"] = images
        return raw
