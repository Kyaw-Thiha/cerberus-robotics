"""Frozen arm-aware v2 leg-policy bridge: drives the 12 Go2 leg joints from the base velocity command.

Also hosts the pure (CPU-testable) bridge-fix helpers: flags, DCPC goal/order handling, 50 Hz leg
scheduling, arm-target rate limiter, arm LiDAR occlusion masking, depth delay/stack buffer and the
arm-aware observation builder. The Isaac Lab wiring lives in ``teacher_env.py`` (**UNTESTED IN
SIMULATOR**).
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
_PLUGIN_ROOT = REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3"
_ARM_AWARE_DIR = REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2"
_ANALYSIS_DIR = REPO_ROOT / "policy/locomotion/analysis/arm_lidar_blocking"

# Per-joint arm target step limit (rad per 50 Hz step) = 99th percentile of the absolute joint-space
# step produced by the training-side arm sampler + relative-IK/DLS chain (INFERRED, CPU simulation;
# see outputs/s19_status/bridge/rate_limit_stats.md). Order: joint1..joint6.
DEFAULT_ARM_STEP_LIMIT_RAD: tuple[float, ...] = (0.1921, 0.1692, 0.2928, 0.2248, 0.1824, 0.2073)
LEG_POLICY_DT_S = 0.02
DEPTH_UPDATE_FREQ = 5
DEPTH_NUM_STACK = 2
DEPTH_DELAY = 1
NO_HIT_DEPTH_VALUE = 1.0
ARM_AWARE_OBS_DIM = 1051
OBS_CLIP = 100.0

_FLAG_NAMES = (
    "fix_dcpc_order",
    "dcpc_goal_commanded",
    "leg_rate_50hz",
    "arm_lidar_mask",
    "arm_target_rate_limit",
    "depth_delay",
)


def _import_deploy():
    plugin = str(_PLUGIN_ROOT)
    if plugin not in sys.path:
        sys.path.insert(0, plugin)
    from deploy import jepa_encoder_infer as je
    from deploy import lidar_to_depth_image as l2d

    return je, l2d


_LOADED: dict[str, Any] = {}


def _load_path_module(key: str, path: Path, import_name: str | None = None):
    """Load a training-side pure module by file path (CPU: policy.locomotion.__init__ needs isaaclab)."""
    name = import_name or key
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _LOADED[key] = module
    return module


def _arm_kinematics():
    return _load_path_module(
        "arm_kinematics", _ARM_AWARE_DIR / "arm_kinematics.py", "_bridge_arm_kinematics"
    )


def _dcpc_module():
    return _load_path_module("dcpc", _ARM_AWARE_DIR / "dcpc.py", "_bridge_dcpc")


def _dynamic_mask():
    return _load_path_module(
        "dynamic_mask", _ANALYSIS_DIR / "dynamic_mask.py", "_bridge_dynamic_mask"
    )


def _lidar_math():
    return _load_path_module(
        "lidar_math", _PLUGIN_ROOT / "env/sensor/lidar_math.py", "_bridge_lidar_math"
    )


@dataclass(frozen=True)
class BridgeFlags:
    """Bridge parity fixes; all True is the corrected default, ``legacy_bridge`` restores old behaviour."""

    fix_dcpc_order: bool = True
    dcpc_goal_commanded: bool = True
    leg_rate_50hz: bool = True
    arm_lidar_mask: bool = True
    arm_target_rate_limit: bool = True
    depth_delay: bool = True

    @classmethod
    def all_off(cls) -> BridgeFlags:
        return cls(**{name: False for name in _FLAG_NAMES})


def resolve_bridge_flags(
    legacy_bridge: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> BridgeFlags:
    """Resolve flags: corrected default, ``legacy_bridge=True`` flips all off, explicit keys win."""
    values = {name: (not legacy_bridge) for name in _FLAG_NAMES}
    if overrides is not None:
        unknown = [k for k in overrides if k not in _FLAG_NAMES]
        if unknown:
            raise ValueError(f"unknown bridge flag(s) {unknown}; expected subset of {list(_FLAG_NAMES)}")
        for key, value in overrides.items():
            values[key] = bool(value)
    return BridgeFlags(**values)


def bridge_dcpc(
    ee_goal_pos: Any,
    ee_pos: Any,
    jacobian: Any,
    *,
    fix_order: bool = True,
) -> np.ndarray:
    """5-D DCPC message; training signature order ``(goal, cur, jac)`` (legacy swapped the first two)."""
    dcpc = _dcpc_module()
    if fix_order:
        out = dcpc.dcpc_message(ee_goal_pos, ee_pos, jacobian)
    else:
        out = dcpc.dcpc_message(ee_pos, ee_goal_pos, jacobian)
    return np.asarray(out, dtype=float)


def arm_dcpc(
    arm_goal_q: Any,
    arm_measured_q: Any,
    *,
    flags: BridgeFlags | None = None,
    raw_arm_goal_q: Any | None = None,
) -> np.ndarray:
    """DCPC for the ARX5 arm: goal = FK of commanded joints (INFERRED joint-target design).

    Legacy (``dcpc_goal_commanded=False``) falls back to ``raw_arm_goal_q`` (the un-rate-limited action).
    """
    flags = BridgeFlags() if flags is None else flags
    kin = _arm_kinematics()
    goal_q = np.asarray(arm_goal_q, dtype=float)
    if not flags.dcpc_goal_commanded and raw_arm_goal_q is not None:
        goal_q = np.asarray(raw_arm_goal_q, dtype=float)
    measured = np.asarray(arm_measured_q, dtype=float)
    pos_goal, _ = kin.forward_kinematics(goal_q)
    pos_cur, _ = kin.forward_kinematics(measured)
    jac = kin.geometric_jacobian(measured)
    return bridge_dcpc(pos_goal, pos_cur, jac, fix_order=flags.fix_dcpc_order)


class LegRateScheduler:
    """Fractional phase accumulator for 50 Hz leg-policy updates inside slower outer steps."""

    def __init__(self, outer_dt: float, leg_dt: float = LEG_POLICY_DT_S) -> None:
        if not np.isfinite(outer_dt) or float(outer_dt) <= 0.0:
            raise ValueError(f"outer_dt must be > 0, got {outer_dt!r}")
        if not np.isfinite(leg_dt) or float(leg_dt) <= 0.0:
            raise ValueError(f"leg_dt must be > 0, got {leg_dt!r}")
        self.outer_dt = float(outer_dt)
        self.leg_dt = float(leg_dt)
        self._phase = 0.0

    def reset(self) -> None:
        self._phase = 0.0

    @property
    def phase_s(self) -> float:
        return self._phase

    def updates_for_step(self) -> int:
        """Number of leg updates to run this outer step (e.g. 2,3,2,3,... for 0.05 s at 50 Hz)."""
        self._phase += self.outer_dt
        count = int((self._phase + 1e-12) // self.leg_dt)
        self._phase = max(0.0, self._phase - count * self.leg_dt)
        return count


class ArmTargetRateLimiter:
    """Per-joint step limiter for absolute arm joint targets (joint-target interface only)."""

    def __init__(
        self,
        max_step_rad: Sequence[float] = DEFAULT_ARM_STEP_LIMIT_RAD,
        *,
        num_envs: int = 1,
        initial: Any | None = None,
    ) -> None:
        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        self.num_envs = int(num_envs)
        limits = np.asarray(max_step_rad, dtype=float).reshape(-1)
        if limits.shape != (6,):
            raise ValueError(f"max_step_rad must have 6 values, got shape {limits.shape}")
        if not np.isfinite(limits).all() or (limits <= 0.0).any():
            raise ValueError("max_step_rad must be finite and > 0")
        self.max_step_rad = limits
        self._current = np.zeros((self.num_envs, 6), dtype=np.float64)
        if initial is not None:
            init = np.asarray(initial, dtype=float)
            if init.shape == (6,) or init.shape == (self.num_envs, 6):
                self._current[:] = init
            else:
                raise ValueError(
                    f"initial must have shape (6,) or ({self.num_envs}, 6), got {init.shape}"
                )

    def reset(self, env_ids: Sequence[int] | np.ndarray | None = None, initial: Any | None = None) -> None:
        ids = np.arange(self.num_envs) if env_ids is None else [int(i) for i in env_ids]
        if initial is None:
            self._current[ids] = 0.0
        else:
            init = np.asarray(initial, dtype=float).reshape(-1)
            if init.shape != (6,):
                raise ValueError(f"initial must have 6 values, got shape {init.shape}")
            self._current[ids] = init

    def step(self, targets: Any) -> np.ndarray:
        arr = np.asarray(targets, dtype=float)
        single = arr.ndim == 1
        batch = arr.reshape(-1, 6) if single else arr
        if batch.ndim != 2 or batch.shape[1] != 6:
            raise ValueError(f"targets must have shape (6,) or (num_envs, 6), got {arr.shape}")
        if batch.shape[0] != self.num_envs:
            raise ValueError(
                f"targets batch {batch.shape[0]} != num_envs {self.num_envs}"
            )
        delta = np.clip(batch - self._current, -self.max_step_rad, self.max_step_rad)
        self._current = self._current + delta
        return self._current[0].copy() if single and self.num_envs == 1 else self._current.copy()


class TrainingDepthBuffer:
    """Training-side depth stack: ``num_stack`` oldest of a ``stack + delay`` buffer, on publish."""

    def __init__(
        self,
        num_envs: int,
        *,
        num_stack: int = DEPTH_NUM_STACK,
        delay: int = DEPTH_DELAY,
        height: int = 25,
        width: int = 60,
    ) -> None:
        self.num_envs = int(num_envs)
        self.num_stack = int(num_stack)
        self.delay = int(delay)
        self.buffer = np.zeros(
            (self.num_envs, self.num_stack + self.delay, int(height), int(width)),
            dtype=np.float32,
        )

    def reset(self, env_ids: Sequence[int] | np.ndarray | None = None) -> None:
        ids = np.arange(self.num_envs) if env_ids is None else np.asarray(list(env_ids), dtype=np.int64)
        if ids.size:
            self.buffer[ids] = 0.0

    def push(self, depth_batch: Any) -> None:
        arr = np.asarray(depth_batch, dtype=np.float32)
        if arr.shape != (self.num_envs, *self.buffer.shape[2:]):
            raise ValueError(
                f"depth_batch must have shape {(self.num_envs, *self.buffer.shape[2:])}, got {arr.shape}"
            )
        self.buffer[:, :-1] = self.buffer[:, 1:]
        self.buffer[:, -1] = arr

    def stack(self) -> np.ndarray:
        return self.buffer[:, : self.num_stack].astype(np.float32, copy=True)


def arm_occlusion_mask(
    arm_joint_pos: Mapping[str, Any],
    *,
    gripper_joint_pos_by_name: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> np.ndarray:
    """Boolean (..., 25, 60) arm-occluded pixel mask, same geometry as the training env masker."""
    dm = _dynamic_mask()
    lm = _lidar_math()
    cfg = dm.load_config(config_path)
    pattern = cfg["pattern"]
    vn, hn = int(pattern["vertical_rays"]), int(pattern["horizontal_rays"])
    dirs = lm.spherical_slice_ray_directions(
        tuple(pattern["horizontal_fov_deg"]),
        hn,
        tuple(pattern["vertical_fov_deg"]),
        vn,
    )
    ray_dirs = np.asarray(dirs, dtype=float).reshape(vn, hn, 3)
    mask = dm.arm_occlusion_pixel_mask(
        arm_joint_pos,
        ray_dirs,
        cfg["capsules"],
        cfg["sensor"],
        max_range_m=float(pattern["max_range_m"]),
        gripper_joint_pos_by_name=gripper_joint_pos_by_name,
        config_path=config_path,
    )
    mask = np.asarray(mask, dtype=bool)
    if mask.shape[-2:] != (vn, hn):
        raise ValueError(f"arm occlusion mask shape {mask.shape} does not end in {(vn, hn)}")
    return mask


def apply_arm_occlusion_mask(
    depth: np.ndarray,
    arm_joint_pos: Mapping[str, Any],
    *,
    gripper_joint_pos_by_name: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Overwrite arm-occluded depth pixels with the JEPLO no-hit value (1.0)."""
    arr = np.asarray(depth, dtype=np.float32)
    mask = arm_occlusion_mask(
        arm_joint_pos, gripper_joint_pos_by_name=gripper_joint_pos_by_name
    )
    try:
        np.broadcast_shapes(mask.shape, arr.shape)
    except ValueError as exc:
        raise ValueError(f"mask shape {mask.shape} incompatible with depth {arr.shape}") from exc
    out = np.where(mask, np.float32(NO_HIT_DEPTH_VALUE), arr).astype(np.float32)
    return out


def _named_or_array(values: Any, names: Sequence[str]) -> np.ndarray:
    if isinstance(values, Mapping):
        missing = [n for n in names if n not in values]
        if missing:
            raise ValueError(f"missing joint(s) {missing}")
        return np.array([float(values[n]) for n in names], dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != len(names):
        raise ValueError(f"expected {len(names)} values, got {arr.size}")
    return arr


def proprio_frame(
    *,
    base_ang_vel: Sequence[float],
    projected_gravity: Sequence[float],
    command_xyz: Sequence[float],
    leg_pos: Any,
    leg_vel: Any,
    last_action: Sequence[float],
    arm_pos: Any,
    arm_vel: Any,
    dcpc: Sequence[float],
    default_leg_pos: Mapping[str, float] | Sequence[float] | None = None,
    default_arm_pos: Mapping[str, float] | Sequence[float] | None = None,
    arm_pos_scale: float = 1.0,
    arm_vel_scale: float = 1.0,
    dcpc_scale: float = 1.0,
    clip: float = OBS_CLIP,
) -> np.ndarray:
    """62-D arm-aware v2 proprio frame (45-D JEPLO base + 17-D arm block), matching training order."""
    je, _ = _import_deploy()
    leg_names = je.JOINT_ORDER
    arm_names = je.ARM_JOINT_NAMES
    defaults_leg = je.DEFAULT_JOINT_POS if default_leg_pos is None else default_leg_pos
    leg_names_list = list(leg_names)
    arm_names_list = list(arm_names)
    default_leg = _named_or_array(defaults_leg, leg_names_list)
    default_arm = (
        np.zeros(len(arm_names), dtype=np.float64)
        if default_arm_pos is None
        else _named_or_array(default_arm_pos, arm_names_list)
    )
    leg_q = _named_or_array(leg_pos, leg_names_list)
    leg_qd = _named_or_array(leg_vel, leg_names_list)
    arm_q = _named_or_array(arm_pos, arm_names_list)
    arm_qd = _named_or_array(arm_vel, arm_names_list)
    ang = np.asarray(base_ang_vel, dtype=np.float64).reshape(3) * 0.25
    grav = np.asarray(projected_gravity, dtype=np.float64).reshape(3)
    cmd = np.asarray(command_xyz, dtype=np.float64).reshape(3)
    cmd_scaled = np.array([cmd[0] * 2.0, cmd[1] * 2.0, cmd[2] * 0.25], dtype=np.float64)
    act = np.asarray(last_action, dtype=np.float64).reshape(-1)
    if act.size != len(leg_names_list):
        raise ValueError(f"last_action must have {len(leg_names_list)} values, got {act.size}")
    dcpc_vec = np.asarray(dcpc, dtype=np.float64).reshape(-1)
    if dcpc_vec.size != 5:
        raise ValueError(f"dcpc must have 5 values, got {dcpc_vec.size}")
    frame = np.concatenate(
        [
            ang,
            grav,
            cmd_scaled,
            (leg_q - default_leg),
            leg_qd * 0.05,
            act * 0.1,
            (arm_q - default_arm) * float(arm_pos_scale),
            arm_qd * float(arm_vel_scale),
            dcpc_vec * float(dcpc_scale),
        ]
    )
    if frame.size != 62 or not np.isfinite(frame).all():
        raise FloatingPointError("arm-aware proprio frame is non-finite or wrong width")
    return np.clip(frame, -float(clip), float(clip)).astype(np.float32)


def arm_aware_observation(
    *,
    frame: Sequence[float],
    history: Sequence[Sequence[float]] | None = None,
    history_length: int = 10,
    height_scan_hits_z: Sequence[float],
    root_z: float,
    root_com_lin_vel_b: Sequence[float],
    foot_clearance: Sequence[float],
    feet_contact: Sequence[float],
    terrain_flat_one_hot: Sequence[float],
    contact_forces_19: Sequence[float],
    applied_torque: Sequence[float],
    stiffness: float,
    damping: float,
    physics_parameters: Sequence[float],
    delta_mass: float,
    arm_contact_forces: Sequence[float],
    clip: float = OBS_CLIP,
) -> np.ndarray:
    """1051-D arm-aware observation (proprio history + height scan + privileged + critic proprio)."""
    cur = np.asarray(frame, dtype=np.float32).reshape(-1)
    if cur.size != 62:
        raise ValueError(f"frame must have 62 values, got {cur.size}")
    hist_len = int(history_length)
    if hist_len <= 0:
        raise ValueError(f"history_length must be > 0, got {history_length}")
    frames = [np.clip(cur, -clip, clip)]
    if history is not None:
        for item in history:
            if len(frames) >= hist_len:
                break
            prev = np.asarray(item, dtype=np.float32).reshape(-1)
            if prev.size != 62:
                raise ValueError(f"history frame must have 62 values, got {prev.size}")
            frames.append(np.clip(prev, -clip, clip))
    while len(frames) < hist_len:
        frames.append(np.zeros(62, dtype=np.float32))  # training _obs_buffer is zero-initialised
    proprio_hist = np.concatenate(frames).astype(np.float32)

    hits_z = np.asarray(height_scan_hits_z, dtype=np.float64).reshape(-1)
    if hits_z.size != 300:
        raise ValueError(f"height_scan_hits_z must have 300 values, got {hits_z.size}")
    rel = hits_z - float(root_z)
    rel = np.nan_to_num(rel, nan=2.0, posinf=2.0, neginf=-2.0)
    height = (np.clip(rel, -2.0, 2.0) * 0.5).astype(np.float32)

    def _vec(values: Any, size: int, name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if arr.size != size:
            raise ValueError(f"{name} must have {size} values, got {arr.size}")
        return arr

    priv = np.concatenate(
        [
            _vec(root_com_lin_vel_b, 3, "root_com_lin_vel_b"),
            _vec(foot_clearance, 4, "foot_clearance"),
            _vec(feet_contact, 4, "feet_contact"),
            _vec(terrain_flat_one_hot, 2, "terrain_flat_one_hot"),
            _vec(contact_forces_19, 19, "contact_forces_19") * 0.01,
            _vec(applied_torque, 12, "applied_torque") * 0.01,
            _vec([stiffness], 1, "stiffness") * 0.01,
            _vec([damping], 1, "damping") * 0.25,
            _vec(physics_parameters, 3, "physics_parameters"),
            _vec([delta_mass], 1, "delta_mass") * 0.2,
            cur[45:62],
            _vec(arm_contact_forces, 2, "arm_contact_forces") * 0.01,
        ]
    ).astype(np.float32)

    obs = np.concatenate([proprio_hist, height, priv, cur]).astype(np.float32)
    if obs.size != ARM_AWARE_OBS_DIM or not np.isfinite(obs).all():
        raise FloatingPointError(f"arm-aware observation invalid (size {obs.size})")
    return obs


def leg_observation(
    *,
    base_ang_vel: Sequence[float],
    projected_gravity: Sequence[float],
    command_xyz: Sequence[float],
    leg_pos: Mapping[str, float],
    leg_vel: Mapping[str, float],
    arm_pos: Mapping[str, float],
    arm_vel: Mapping[str, float],
    dcpc: Sequence[float],
    depth: np.ndarray,
) -> dict[str, Any]:
    """Observation dict expected by ``LegPolicyRunner.act``."""
    cmd = np.asarray(command_xyz, dtype=np.float32).reshape(3)
    return {
        "base_ang_vel": np.asarray(base_ang_vel, dtype=np.float32).reshape(3),
        "projected_gravity": np.asarray(projected_gravity, dtype=np.float32).reshape(3),
        "command": {"vx": float(cmd[0]), "vy": float(cmd[1]), "wz": float(cmd[2])},
        "joint_pos": {str(k): float(v) for k, v in leg_pos.items()},
        "joint_vel": {str(k): float(v) for k, v in leg_vel.items()},
        "arm_joint_pos": {str(k): float(v) for k, v in arm_pos.items()},
        "arm_joint_vel": {str(k): float(v) for k, v in arm_vel.items()},
        "dcpc": np.asarray(dcpc, dtype=np.float32).reshape(5),
        "depth": np.asarray(depth, dtype=np.float32),
    }


class FrozenLegBridge:
    """Per-env frozen leg-policy runners over one shared ONNX session pair."""

    def __init__(
        self,
        models_dir: str | Path | None,
        num_envs: int,
        *,
        default_joint_pos: Mapping[str, float] | None = None,
        arm_default_joint_pos: Mapping[str, float] | None = None,
        seed: int = 0,
        sessions_factory: Any = None,
        legacy_bridge: bool = False,
        flags: BridgeFlags | Mapping[str, Any] | None = None,
    ) -> None:
        if int(num_envs) <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        self.num_envs = int(num_envs)
        if isinstance(flags, BridgeFlags):
            self.flags = flags
        else:
            self.flags = resolve_bridge_flags(bool(legacy_bridge), flags)
        je, l2d = _import_deploy()
        if sessions_factory is None:
            if not models_dir:
                raise ValueError(
                    "frozen leg policy models_dir is required (JEPLO v2 exported ONNX pair: "
                    "policy.onnx + sensor_estimator.onnx)"
                )
            sessions_factory = lambda: je.open_onnx_sessions(models_dir, arm_aware=True)
        encoder, actor = sessions_factory()
        self.joint_order = tuple(je.JOINT_ORDER)
        self.arm_joint_names = tuple(je.ARM_JOINT_NAMES)
        self._runners = [
            je.LegPolicyRunner(
                encoder,
                actor,
                arm_aware=True,
                default_joint_pos=default_joint_pos,
                arm_default_joint_pos=arm_default_joint_pos,
                arm_pos_scale=1.0,
                arm_vel_scale=1.0,
                dcpc_scale=1.0,
                arm_occlusion=bool(self.flags.arm_lidar_mask),
                depth_delay_frames=DEPTH_DELAY if self.flags.depth_delay else 0,
            )
            for _ in range(self.num_envs)
        ]
        self._depth_accumulators = [
            l2d.SphericalDepthAccumulator(seed=int(seed) + i) for i in range(self.num_envs)
        ]
        self._depth_latest = [
            acc.depth_image.astype("float32") for acc in self._depth_accumulators
        ]

    def reset(self, env_ids: Sequence[int] | np.ndarray | None = None) -> None:
        ids = range(self.num_envs) if env_ids is None else [int(i) for i in env_ids]
        for i in ids:
            self._runners[i].reset()
            self._depth_accumulators[i].reset()
            self._depth_latest[i] = self._depth_accumulators[i].depth_image.astype("float32")

    def update_depth(
        self,
        env_idx: int,
        hits_world: Any,
        sensor_pos_w: Sequence[float],
        sensor_quat_xyzw: Sequence[float],
        step_counter: int,
    ) -> np.ndarray:
        published = self._depth_accumulators[int(env_idx)].update_hits(
            np.asarray(hits_world, dtype=np.float64),
            np.asarray(sensor_pos_w, dtype=np.float64),
            np.asarray(sensor_quat_xyzw, dtype=np.float64),
            int(step_counter),
        )
        if published is not None:
            self._depth_latest[int(env_idx)] = np.asarray(published, dtype="float32")
        return self.depth_image(env_idx)

    def depth_image(self, env_idx: int) -> np.ndarray:
        return self._depth_latest[int(env_idx)].astype("float32", copy=True)

    def act(self, env_idx: int, observation: Mapping[str, Any]) -> dict[str, Any]:
        return self._runners[int(env_idx)].act(observation)

    def act_many(self, observations: Sequence[Mapping[str, Any]]) -> np.ndarray:
        """Run every env's runner and stack ``joint_targets_array`` into ``(num_envs, 12)``."""
        if len(observations) != self.num_envs:
            raise ValueError(
                f"expected {self.num_envs} observations, got {len(observations)}"
            )
        targets = [
            self.act(i, obs)["joint_targets_array"] for i, obs in enumerate(observations)
        ]
        return np.stack(targets, axis=0).astype(np.float32)

    @property
    def estimator_calls(self) -> int:
        return int(sum(r.estimator_calls for r in self._runners))

    @property
    def actor_calls(self) -> int:
        return int(sum(r.actor_calls for r in self._runners))


__all__ = [
    "ARM_AWARE_OBS_DIM",
    "DEFAULT_ARM_STEP_LIMIT_RAD",
    "DEPTH_DELAY",
    "DEPTH_NUM_STACK",
    "DEPTH_UPDATE_FREQ",
    "LEG_POLICY_DT_S",
    "ArmTargetRateLimiter",
    "BridgeFlags",
    "FrozenLegBridge",
    "LegRateScheduler",
    "TrainingDepthBuffer",
    "apply_arm_occlusion_mask",
    "arm_aware_observation",
    "arm_dcpc",
    "arm_occlusion_mask",
    "bridge_dcpc",
    "leg_observation",
    "proprio_frame",
    "resolve_bridge_flags",
]
