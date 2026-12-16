"""Thin CPU inference wrapper for the adapted JEPLO v1 ONNX pair (JEPA encoder + actor).

Model contract (MEASURED on the adapted pair, see ``docs/jeplo_deploy_half.md``; exported by
``on_policy_runner_teacher_cts.py:932-1036`` in the GPL-3.0 JEPLO local checkout):

* ``sensor_estimator.onnx`` (10 Hz): inputs ``prop_hist[1,450]``, ``depth_stack[1,2,25,60]``, ``hidden_in[1,512]``;
  outputs (used here) ``feature[1,512]``, ``hidden_out[1,512]`` (the model also exposes ``depth_latent`` and
  ``prop_hist_latent``).
* ``policy.onnx`` (50 Hz): inputs ``proprio_hist[1,450]``, ``high_feat[1,512]``; output ``actions[1,12]``.

``onnxruntime`` is imported lazily inside :func:`open_onnx_sessions`; the runner itself only calls
``session.run(output_names, feeds)``, so a numpy reference session (:class:`NumpySession`) is a drop-in for CPU
tests. Anything that needs Isaac Lab/Isaac Sim is **UNTESTED IN SIMULATOR** here.
"""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

JOINT_ORDER = (
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
)
DEFAULT_JOINT_POS = {
    "FL_hip_joint": 0.1, "FR_hip_joint": -0.1, "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
    "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
    "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
}
PROPRIO_DIM = 45
ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
ARM_EXTRA_DIM = 17  # 6 arm joint pos + 6 arm joint vel + 5 DCPC
FRAME_DIM_V2 = PROPRIO_DIM + ARM_EXTRA_DIM  # 62
HISTORY = 10
HISTORY_DIM = PROPRIO_DIM * HISTORY  # 450 (v1 / reproduction)
HISTORY_DIM_V2 = FRAME_DIM_V2 * HISTORY  # 620 (arm-aware v2)
DEPTH_H, DEPTH_W = 25, 60
DEPTH_STACK = 2
FEATURE_DIM = 512
HIDDEN_DIM = 512
ACTION_SCALE = 0.25
OBS_CLIP = 100.0
ESTIMATOR_EVERY = 5  # deploy.cpp:690 wm_update_interval = 5 -> 10 Hz at the 50 Hz policy

# Fixed per-term observation scales (go2_loco_env.py:614-620; deploy.cpp:659-664).
OBS_SCALES = {
    "ang_vel": 0.25,
    "gravity": 1.0,
    "lin_cmd": 2.0,
    "ang_cmd": 0.25,
    "joint_pos": 1.0,
    "joint_vel": 0.05,
    "action": 0.1,
}

ESTIMATOR_INPUT_NAMES = ("prop_hist", "depth_stack", "hidden_in")
ESTIMATOR_OUTPUT_NAMES = ("feature", "hidden_out")
ACTOR_INPUT_NAMES = ("proprio_hist", "high_feat")
ACTOR_OUTPUT_NAMES = ("actions",)
NO_HIT_DEPTH_VALUE = 1.0

_PLUGIN_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PLUGIN_DIR.parents[3]
_ANALYSIS_DIR = _REPO_ROOT / "policy/locomotion/analysis/arm_lidar_blocking"
_LIDAR_MATH_PATH = _PLUGIN_DIR / "env/sensor/lidar_math.py"


def _load_file_module(path: Path, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_dynamic_mask():
    return _load_file_module(_ANALYSIS_DIR / "dynamic_mask.py", "_jeplo_deploy_dynamic_mask")


def _load_lidar_math():
    return _load_file_module(_LIDAR_MATH_PATH, "_jeplo_deploy_lidar_math")


def arm_joint_positions_by_name(
    observation: Mapping[str, Any],
    arm_joint_names: Sequence[str] = ARM_JOINT_NAMES,
) -> dict[str, float]:
    """Extract the measured arm joint positions BY NAME from an observation dict.

    Accepts a mapping keyed by joint name (``joint1..joint6``) or a 6-array in ``arm_joint_names``
    order; never guesses order from a positional slice of a mixed articulation.
    """
    names = list(arm_joint_names)
    if len(names) != 6:
        raise ValueError(f"arm_joint_names must have 6 names, got {len(names)}")
    if "arm_joint_pos" not in observation:
        raise JepaObservationError(
            "arm-aware v2 arm occlusion mask needs observation['arm_joint_pos'] keyed by joint name "
            "(pass arm_occlusion=False to disable the mask)"
        )
    raw = observation["arm_joint_pos"]
    if isinstance(raw, Mapping):
        missing = [name for name in names if name not in raw]
        if missing:
            raise JepaObservationError(f"arm_joint_pos is missing joints {missing}")
        return {name: float(raw[name]) for name in names}
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size != 6:
        raise JepaObservationError(f"arm_joint_pos as an array must have 6 values, got {arr.size}")
    return {name: float(arr[i]) for i, name in enumerate(names)}


def make_arm_occlusion_mask_fn(
    *,
    config_path: str | Path | None = None,
    ray_dirs_sensor: Any | None = None,
    capsules_cfg: Any | None = None,
    sensor_pose_in_base: Any | None = None,
    max_range_m: float | None = None,
    gripper_joint_pos_by_name: Mapping[str, Any] | None = None,
    arm_joint_names: Sequence[str] = ARM_JOINT_NAMES,
):
    """Build a mask function ``observation -> (25,60) bool`` using the shared numpy geometry.

    Uses ``policy/locomotion/analysis/arm_lidar_blocking/dynamic_mask.py`` (the same non-GPL
    ray-capsule geometry the training env applies) with the bin-centre spherical-slice ray
    directions and the sensor mount/capsules from that analysis config by default.  True marks
    pixels the arm blocks; the runner replaces them with the JEPLO no-hit value ``1.0``.
    **INFERRED geometry (CPU); UNTESTED IN SIMULATOR.**
    """
    dm = _load_dynamic_mask()
    config = dm.load_config(config_path)
    if ray_dirs_sensor is None:
        lidar_math = _load_lidar_math()
        pattern = config["pattern"]
        dirs = lidar_math.spherical_slice_ray_directions(
            tuple(pattern["horizontal_fov_deg"]),
            int(pattern["horizontal_rays"]),
            tuple(pattern["vertical_fov_deg"]),
            int(pattern["vertical_rays"]),
        )
        ray_dirs_sensor = dirs.reshape(int(pattern["vertical_rays"]), int(pattern["horizontal_rays"]), 3)
    capsules = config["capsules"] if capsules_cfg is None else capsules_cfg
    pose = config["sensor"] if sensor_pose_in_base is None else sensor_pose_in_base
    range_m = float(config["pattern"]["max_range_m"]) if max_range_m is None else float(max_range_m)
    names = tuple(arm_joint_names)

    def mask_fn(observation: Mapping[str, Any]) -> np.ndarray:
        arm_pos = arm_joint_positions_by_name(observation, names)
        gripper = gripper_joint_pos_by_name
        if gripper is None:
            for key in ("gripper_joint_pos", "arm_gripper_joint_pos"):
                value = observation.get(key)
                if isinstance(value, Mapping):
                    gripper = value
                    break
        mask = dm.arm_occlusion_pixel_mask(
            arm_pos,
            ray_dirs_sensor,
            capsules,
            pose,
            max_range_m=range_m,
            gripper_joint_pos_by_name=gripper,
            config_path=config_path,
        )
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (DEPTH_H, DEPTH_W):
            raise JepaObservationError(
                f"arm occlusion mask shape {mask.shape} != expected {(DEPTH_H, DEPTH_W)}"
            )
        return mask

    return mask_fn


class JepaObservationError(ValueError):
    pass


def obs_scales(profile: str = "jeplo") -> dict[str, float]:
    """Scale dict for :func:`build_proprio_frame` (``jeplo`` = training scales, ``none`` = all ones)."""
    if profile == "jeplo":
        return dict(OBS_SCALES)
    if profile == "none":
        return {key: 1.0 for key in OBS_SCALES}
    raise ValueError(f"unknown observation scale profile {profile!r}; expected 'jeplo' or 'none'")


def arm_extra_labels(
    *,
    arm_joint_names: Sequence[str] = ARM_JOINT_NAMES,
    arm_pos_scale: float = 1.0,
    arm_vel_scale: float = 1.0,
    dcpc_scale: float = 1.0,
) -> list[str]:
    """17 labels for the arm-aware v2 extension appended to each 45-D frame."""
    names = list(arm_joint_names)
    if len(names) != 6:
        raise ValueError(f"arm_joint_names must have 6 names, got {len(names)}")
    labels = [f"{name}-default*{arm_pos_scale}" for name in names]
    labels += [f"{name}.vel*{arm_vel_scale}" for name in names]
    labels += [
        f"dcpc.delta[{i}]*{dcpc_scale}" for i in range(3)
    ] + [f"dcpc.norm*{dcpc_scale}", f"dcpc.manipulability*{dcpc_scale}"]
    return labels


def proprio_frame_labels(scales: Mapping[str, float] | None = None) -> list[str]:
    """45 labels matching the frame layout, useful in JSON observation dumps."""
    sc = OBS_SCALES if scales is None else scales
    labels: list[str] = []
    labels += [f"base_ang_vel_b[{i}]*{sc['ang_vel']}" for i in range(3)]
    labels += [f"projected_gravity_b[{i}]*{sc['gravity']}" for i in range(3)]
    labels += [f"command[vx]*{sc['lin_cmd']}", f"command[vy]*{sc['lin_cmd']}"]
    labels += [f"command[wz]*{sc['ang_cmd']}"]
    labels += [f"{name}-default*{sc['joint_pos']}" for name in JOINT_ORDER]
    labels += [f"{name}.vel*{sc['joint_vel']}" for name in JOINT_ORDER]
    labels += [f"prev_action[{i}]*{sc['action']}" for i in range(len(JOINT_ORDER))]
    return labels


def _vector(values, size: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != size:
        raise JepaObservationError(f"{name} must have {size} values, got {arr.size}")
    return arr


def _command_vec(command) -> np.ndarray:
    if command is None:
        return np.zeros(3, dtype=np.float64)
    if isinstance(command, Mapping):
        return np.array(
            [float(command.get("vx", 0.0)), float(command.get("vy", 0.0)), float(command.get("wz", 0.0))],
            dtype=np.float64,
        )
    return _vector(command, 3, "command")


def _joint_vec(values, joint_order: Sequence[str], name: str) -> np.ndarray:
    if isinstance(values, Mapping):
        missing = [joint for joint in joint_order if joint not in values]
        if missing:
            raise JepaObservationError(f"{name} is missing joints {missing}")
        return np.array([float(values[joint]) for joint in joint_order], dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != len(joint_order):
        raise JepaObservationError(
            f"{name} as an array must have {len(joint_order)} values in joint_order, got {arr.size}"
        )
    return arr


def build_proprio_frame(
    observation: Mapping[str, Any],
    *,
    joint_order: Sequence[str] = JOINT_ORDER,
    default_joint_pos: Mapping[str, float] | None = None,
    scales: Mapping[str, float] | None = None,
    clip: float = OBS_CLIP,
    last_action=None,
) -> np.ndarray:
    """Build the 45-D proprioceptive frame in JEPLO's order/scales, clipped to ``±clip`` (float32)."""
    defaults = DEFAULT_JOINT_POS if default_joint_pos is None else default_joint_pos
    sc = OBS_SCALES if scales is None else scales
    ang = _vector(observation["base_ang_vel"], 3, "base_ang_vel") * float(sc["ang_vel"])
    grav = _vector(observation["projected_gravity"], 3, "projected_gravity") * float(sc["gravity"])
    cmd = _command_vec(observation.get("command"))
    cmd_scaled = np.array(
        [cmd[0] * float(sc["lin_cmd"]), cmd[1] * float(sc["lin_cmd"]), cmd[2] * float(sc["ang_cmd"])],
        dtype=np.float64,
    )
    joint_pos = _joint_vec(observation["joint_pos"], joint_order, "joint_pos")
    joint_vel = _joint_vec(observation["joint_vel"], joint_order, "joint_vel")
    pos_rel = np.array(
        [joint_pos[i] - float(defaults[name]) for i, name in enumerate(joint_order)], dtype=np.float64
    ) * float(sc["joint_pos"])
    vel_scaled = joint_vel * float(sc["joint_vel"])
    if last_action is None:
        last_action = np.zeros(len(joint_order), dtype=np.float64)
    act_scaled = _vector(last_action, len(joint_order), "last_action") * float(sc["action"])
    frame = np.concatenate([ang, grav, cmd_scaled, pos_rel, vel_scaled, act_scaled])
    if frame.size != PROPRIO_DIM:
        raise JepaObservationError(f"proprio frame must be {PROPRIO_DIM}-D, got {frame.size}")
    if not np.isfinite(frame).all():
        raise FloatingPointError("JEPLO proprioceptive frame has a non-finite value")
    return np.clip(frame, -float(clip), float(clip)).astype(np.float32)


def build_arm_extra(
    observation: Mapping[str, Any],
    *,
    arm_joint_names: Sequence[str] = ARM_JOINT_NAMES,
    arm_default_joint_pos: Mapping[str, float] | None = None,
    arm_pos_scale: float = 1.0,
    arm_vel_scale: float = 1.0,
    dcpc_scale: float = 1.0,
    clip: float = OBS_CLIP,
) -> np.ndarray:
    """Build the 17-D arm-aware v2 block appended to each 45-D proprio frame.

    Layout matches ``policy/locomotion/plugins/jeplo_lab3/env/layout.py``: arm joint pos relative
    to default (6, by joint name), arm joint vel (6), DCPC 5-D message. Missing arm fields default to
    zeros so a caller can exercise the v2 contract before the arm observation is wired.
    """
    names = list(arm_joint_names)
    if len(names) != 6:
        raise ValueError(f"arm_joint_names must have 6 names, got {len(names)}")
    if "arm_joint_pos_rel" in observation:
        pos_rel = _vector(observation["arm_joint_pos_rel"], 6, "arm_joint_pos_rel")
    elif "arm_joint_pos" in observation:
        raw = _joint_vec(observation["arm_joint_pos"], names, "arm_joint_pos")
        defaults = {} if arm_default_joint_pos is None else arm_default_joint_pos
        pos_rel = raw - np.array([float(defaults.get(name, 0.0)) for name in names], dtype=np.float64)
    else:
        pos_rel = np.zeros(6, dtype=np.float64)
    if "arm_joint_vel" in observation:
        vel = _joint_vec(observation["arm_joint_vel"], names, "arm_joint_vel")
    else:
        vel = np.zeros(6, dtype=np.float64)
    if "dcpc" in observation:
        dcpc = _vector(observation["dcpc"], 5, "dcpc")
    else:
        dcpc = np.zeros(5, dtype=np.float64)
    block = np.concatenate(
        [
            pos_rel * float(arm_pos_scale),
            vel * float(arm_vel_scale),
            dcpc * float(dcpc_scale),
        ]
    )
    if block.size != ARM_EXTRA_DIM:
        raise JepaObservationError(f"arm block must be {ARM_EXTRA_DIM}-D, got {block.size}")
    if not np.isfinite(block).all():
        raise FloatingPointError("arm-aware proprio block has a non-finite value")
    return np.clip(block, -float(clip), float(clip)).astype(np.float32)


def joint_targets_to_array(joint_targets: Mapping[str, float], joint_order: Sequence[str] = JOINT_ORDER):
    """Values in ``joint_order`` order from a name-keyed target mapping."""
    missing = [name for name in joint_order if name not in joint_targets]
    if missing:
        raise ValueError(f"joint_targets is missing {missing}")
    return np.array([float(joint_targets[name]) for name in joint_order], dtype=np.float32)


def runtime_leg_indices(runtime_joint_names: Sequence[str], joint_order: Sequence[str] = JOINT_ORDER):
    """Indices in the articulation's runtime joint list where the policy's 12 leg joints sit, in policy order.

    The fused Go2+ARX5 runtime order interleaves arm ``joint1`` between the thighs and calves
    (``docs/jeplo_deploy_half.md``), so callers must address joints by name through this mapping.
    """
    index = {name: i for i, name in enumerate(runtime_joint_names)}
    missing = [name for name in joint_order if name not in index]
    if missing:
        raise ValueError(f"runtime joint list is missing {missing}")
    return np.array([index[name] for name in joint_order], dtype=np.int64)


class NumpySession:
    """Minimal onnxruntime-like session for CPU tests/reference path (no onnxruntime needed)."""

    def __init__(self, fn: Callable[[dict[str, np.ndarray]], Mapping[str, np.ndarray]]):
        self._fn = fn
        self.calls = 0

    def run(self, output_names: Sequence[str], feeds: Mapping[str, Any]):
        self.calls += 1
        outputs = self._fn({key: np.asarray(value, dtype=np.float32) for key, value in feeds.items()})
        return [np.asarray(outputs[name], dtype=np.float32) for name in output_names]


def _session_run(session, output_names: Sequence[str], feeds: Mapping[str, np.ndarray]):
    names = list(output_names)
    clean = {}
    for key, value in feeds.items():
        arr = np.ascontiguousarray(np.asarray(value, dtype=np.float32))
        clean[key] = arr
    outs = session.run(names, clean)
    if not isinstance(outs, (list, tuple)) or len(outs) < len(names):
        raise RuntimeError(f"session.run returned {type(outs).__name__} with insufficient outputs for {names}")
    return [np.asarray(outs[i], dtype=np.float32) for i in range(len(names))]


class LegPolicyRunner:
    """Stateful 50 Hz v1 leg-policy runner: 10-frame proprio history, 10 Hz JEPA estimator, 50 Hz actor.

    ``encoder_session`` / ``actor_session`` are any objects with onnxruntime's
    ``run(output_names, feeds) -> list[array]`` signature (an onnxruntime session, :class:`NumpySession`, or a
    fake). Input observation keys mirror ``plugins/jeplo/backend.py``:
    ``base_ang_vel``, ``projected_gravity``, ``command``, ``joint_pos``, ``joint_vel`` (mappings keyed by joint
    name or 12-arrays in ``joint_order``) and ``depth`` (25x60 normalised image). Returns raw actions plus
    ``joint_targets`` keyed by joint name (``action * action_scale + default_joint_pos``).
    """

    def __init__(
        self,
        encoder_session,
        actor_session,
        *,
        joint_order: Sequence[str] = JOINT_ORDER,
        default_joint_pos: Mapping[str, float] | None = None,
        action_scale: float = ACTION_SCALE,
        action_offset: str = "default",
        estimator_every: int = ESTIMATOR_EVERY,
        history: int = HISTORY,
        depth_stack_size: int = DEPTH_STACK,
        depth_delay_frames: int = 0,
        scales: Mapping[str, float] | None = None,
        obs_clip: float = OBS_CLIP,
        feature_dim: int = FEATURE_DIM,
        hidden_dim: int = HIDDEN_DIM,
        clip_actions: float = OBS_CLIP,
        arm_aware: bool = False,
        arm_joint_names: Sequence[str] = ARM_JOINT_NAMES,
        arm_default_joint_pos: Mapping[str, float] | None = None,
        arm_pos_scale: float = 1.0,
        arm_vel_scale: float = 1.0,
        dcpc_scale: float = 1.0,
        arm_occlusion_mask_fn: Any | None = None,
        arm_occlusion: bool | None = None,
    ) -> None:
        self.joint_order = tuple(joint_order)
        if len(self.joint_order) != 12:
            raise ValueError(f"joint_order must have 12 names, got {len(self.joint_order)}")
        defaults = DEFAULT_JOINT_POS if default_joint_pos is None else default_joint_pos
        missing = [name for name in self.joint_order if name not in defaults]
        if missing:
            raise ValueError(f"default_joint_pos is missing {missing}")
        self.default_joint_pos = {name: float(defaults[name]) for name in self.joint_order}
        if action_offset not in ("default", "zero"):
            raise ValueError(f"action_offset must be 'default' or 'zero', got {action_offset!r}")
        if int(estimator_every) < 1:
            raise ValueError("estimator_every must be >= 1")
        self.encoder = encoder_session
        self.actor = actor_session
        self.action_scale = float(action_scale)
        self.action_offset = action_offset
        self.estimator_every = int(estimator_every)
        self.history_size = int(history)
        self.depth_stack_size = int(depth_stack_size)
        if int(depth_delay_frames) < 0:
            raise ValueError(f"depth_delay_frames must be >= 0, got {depth_delay_frames!r}")
        # Default 0 matches the authors' deployment (deploy.cpp: previous estimator frame + current).
        # Training feeds the oldest num_depth_stack of a num_depth_stack+depth_delay buffer (delay 1).
        self.depth_delay_frames = int(depth_delay_frames)
        self.scales = OBS_SCALES if scales is None else dict(scales)
        self.obs_clip = float(obs_clip)
        self.clip_actions = float(clip_actions)
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.arm_aware = bool(arm_aware)
        self.arm_joint_names = tuple(arm_joint_names)
        if len(self.arm_joint_names) != 6:
            raise ValueError(f"arm_joint_names must have 6 names, got {len(self.arm_joint_names)}")
        self.arm_default_joint_pos = (
            {} if arm_default_joint_pos is None else {k: float(v) for k, v in arm_default_joint_pos.items()}
        )
        self.arm_pos_scale = float(arm_pos_scale)
        self.arm_vel_scale = float(arm_vel_scale)
        self.dcpc_scale = float(dcpc_scale)
        # Deploy-side arm occlusion parity: training blanks arm-occluded depth pixels to the
        # no-hit value; default OFF for v1 (arm stowed) and ON for arm-aware v2.  Pass an explicit
        # callable to override, or arm_occlusion=False to disable.
        use_mask = bool(self.arm_aware) if arm_occlusion is None else bool(arm_occlusion)
        if arm_occlusion is False:
            self.arm_occlusion_mask_fn = None
        elif arm_occlusion_mask_fn is not None:
            self.arm_occlusion_mask_fn = arm_occlusion_mask_fn
        elif use_mask:
            self.arm_occlusion_mask_fn = make_arm_occlusion_mask_fn(
                arm_joint_names=self.arm_joint_names
            )
        else:
            self.arm_occlusion_mask_fn = None
        self.frame_dim = FRAME_DIM_V2 if self.arm_aware else PROPRIO_DIM
        self.history_dim = self.frame_dim * self.history_size
        self.estimator_calls = 0
        self.actor_calls = 0
        self._history: deque[np.ndarray] = deque(maxlen=self.history_size)
        self._depth_stack: deque[np.ndarray] = deque(
            maxlen=self.depth_stack_size + self.depth_delay_frames
        )
        self._feature = np.zeros((1, self.feature_dim), dtype=np.float32)
        self._hidden = np.zeros((1, self.hidden_dim), dtype=np.float32)
        self._last_action = np.zeros(12, dtype=np.float32)
        self._last_depth_stack = np.zeros(
            (1, self.depth_stack_size, DEPTH_H, DEPTH_W), dtype=np.float32
        )
        self._step = 0

    def reset(self) -> None:
        self._history.clear()
        self._depth_stack.clear()
        self._feature[:] = 0.0
        self._hidden[:] = 0.0
        self._last_action[:] = 0.0
        self._last_depth_stack[:] = 0.0
        self._step = 0

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def proprio_history(self) -> np.ndarray:
        """Current flattened ``proprio_hist[1,450]`` (newest frame first, zero-padded at the oldest end)."""
        return self._proprio_hist().reshape(1, -1)

    def _proprio_hist(self) -> np.ndarray:
        expected = self.history_size * self.frame_dim
        if not self._history:
            return np.zeros(expected, dtype=np.float32)
        frames = list(self._history)  # newest first
        flat = np.concatenate(frames).astype(np.float32)
        if flat.size < expected:
            flat = np.concatenate([flat, np.zeros(expected - flat.size, dtype=np.float32)])
        return flat[:expected]

    def _run_encoder(self, hist: np.ndarray, depth: np.ndarray) -> None:
        self._depth_stack.append(depth.copy())
        need = self.depth_stack_size + self.depth_delay_frames
        while len(self._depth_stack) < need:
            self._depth_stack.appendleft(depth.copy())
        # Training feeds buffer[:, :num_depth_stack] = the OLDEST frames of a stack+delay buffer;
        # deployment (default delay=0) feeds previous/current with no delay.
        frames = list(self._depth_stack)[: self.depth_stack_size]
        depth_stack = np.stack(frames, axis=0)[None].astype(np.float32)
        feature, hidden = _session_run(
            self.encoder,
            ESTIMATOR_OUTPUT_NAMES,
            {
                "prop_hist": hist.reshape(1, -1),
                "depth_stack": depth_stack,
                "hidden_in": self._hidden,
            },
        )
        feature = feature.reshape(1, self.feature_dim)
        hidden = hidden.reshape(1, self.hidden_dim)
        if not (np.isfinite(feature).all() and np.isfinite(hidden).all()):
            raise FloatingPointError("JEPLO sensor estimator returned a non-finite feature/hidden")
        self._feature = feature
        self._hidden = hidden
        self._last_depth_stack = depth_stack
        self.estimator_calls += 1

    def act(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        if "height_scan" in observation:
            raise JepaObservationError("a height scan reached the JEPLO observation; that is privileged data")
        depth = observation.get("depth")
        if depth is None:
            depth = np.ones((DEPTH_H, DEPTH_W), dtype=np.float32)
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape != (DEPTH_H, DEPTH_W):
            raise JepaObservationError(f"depth must be ({DEPTH_H}, {DEPTH_W}), got {depth.shape}")
        if self.arm_occlusion_mask_fn is not None:
            mask = self.arm_occlusion_mask_fn(observation)
            if mask is not None:
                mask = np.asarray(mask, dtype=bool)
                if mask.shape != (DEPTH_H, DEPTH_W):
                    raise JepaObservationError(
                        f"arm occlusion mask shape {mask.shape} != expected {(DEPTH_H, DEPTH_W)}"
                    )
                if bool(mask.any()):
                    depth = depth.copy()
                    depth[mask] = np.float32(NO_HIT_DEPTH_VALUE)

        frame = build_proprio_frame(
            observation,
            joint_order=self.joint_order,
            default_joint_pos=self.default_joint_pos,
            scales=self.scales,
            clip=self.obs_clip,
            last_action=self._last_action,
        )
        if self.arm_aware:
            frame = np.concatenate(
                [
                    frame,
                    build_arm_extra(
                        observation,
                        arm_joint_names=self.arm_joint_names,
                        arm_default_joint_pos=self.arm_default_joint_pos,
                        arm_pos_scale=self.arm_pos_scale,
                        arm_vel_scale=self.arm_vel_scale,
                        dcpc_scale=self.dcpc_scale,
                        clip=self.obs_clip,
                    ),
                ]
            ).astype(np.float32)
        self._history.appendleft(frame)
        hist = self._proprio_hist()

        estimator_ran = False
        if self._step % self.estimator_every == 0:
            self._run_encoder(hist, depth)
            estimator_ran = True

        (raw_actions,) = _session_run(
            self.actor,
            ACTOR_OUTPUT_NAMES,
            {"proprio_hist": hist.reshape(1, -1), "high_feat": self._feature},
        )
        actions = np.asarray(raw_actions, dtype=np.float32).reshape(-1)
        if actions.size != len(self.joint_order):
            raise RuntimeError(f"actor returned {actions.size} actions, expected {len(self.joint_order)}")
        if not np.isfinite(actions).all():
            raise FloatingPointError("JEPLO actor returned non-finite actions")
        actions = np.clip(actions, -self.clip_actions, self.clip_actions)
        self._last_action = actions
        self.actor_calls += 1

        offset_default = self.default_joint_pos if self.action_offset == "default" else None
        joint_targets = {
            name: (offset_default[name] if offset_default is not None else 0.0)
            + self.action_scale * float(actions[i])
            for i, name in enumerate(self.joint_order)
        }
        self._step += 1
        return {
            "actions": actions.copy(),
            "joint_targets": joint_targets,
            "joint_targets_array": joint_targets_to_array(joint_targets, self.joint_order),
            "proprio_frame": frame.copy(),
            "proprio_hist": hist.reshape(1, -1).copy(),
            "feature": self._feature.copy(),
            "hidden": self._hidden.copy(),
            "depth_stack": self._last_depth_stack.copy(),
            "estimator_ran": estimator_ran,
        }


def validate_onnx_contract(encoder_session, actor_session, *, arm_aware: bool = False) -> dict[str, Any]:
    """Check the JEPLO input/output names and shapes on live ONNX Runtime sessions.

    ``arm_aware=False`` validates the v1 pair (450-D history); ``arm_aware=True`` validates the v2 pair
    (620-D history, one 62-D frame per history entry).
    """
    enc_in = {item.name: list(item.shape) for item in encoder_session.get_inputs()}
    enc_out = {item.name: list(item.shape) for item in encoder_session.get_outputs()}
    pol_in = {item.name: list(item.shape) for item in actor_session.get_inputs()}
    pol_out = {item.name: list(item.shape) for item in actor_session.get_outputs()}
    history_dim = HISTORY_DIM_V2 if arm_aware else HISTORY_DIM
    expected_enc_in = {
        "prop_hist": [1, history_dim],
        "depth_stack": [1, DEPTH_STACK, DEPTH_H, DEPTH_W],
        "hidden_in": [1, HIDDEN_DIM],
    }
    expected_pol_in = {"proprio_hist": [1, history_dim], "high_feat": [1, FEATURE_DIM]}
    if enc_in != expected_enc_in:
        raise ValueError(f"unexpected sensor_estimator inputs: {enc_in}")
    if pol_in != expected_pol_in:
        raise ValueError(f"unexpected policy inputs: {pol_in}")
    for name in ESTIMATOR_OUTPUT_NAMES:
        if name not in enc_out:
            raise ValueError(f"sensor_estimator is missing output {name!r}: {enc_out}")
    if ACTOR_OUTPUT_NAMES[0] not in pol_out:
        raise ValueError(f"policy is missing output {ACTOR_OUTPUT_NAMES[0]!r}: {pol_out}")
    for name, shape in (("feature", [1, FEATURE_DIM]), ("hidden_out", [1, HIDDEN_DIM])):
        if enc_out[name] != shape:
            raise ValueError(f"sensor_estimator output {name} has shape {enc_out[name]}, expected {shape}")
    if pol_out[ACTOR_OUTPUT_NAMES[0]] != [1, 12]:
        raise ValueError(f"policy actions shape {pol_out[ACTOR_OUTPUT_NAMES[0]]}, expected [1, 12]")
    return {
        "estimator_inputs": enc_in,
        "estimator_outputs": enc_out,
        "policy_inputs": pol_in,
        "policy_outputs": pol_out,
    }


def open_onnx_sessions(
    models_dir: str | Path | None = None,
    *,
    encoder_path: str | Path | None = None,
    actor_path: str | Path | None = None,
    arm_aware: bool = False,
) -> tuple[Any, Any]:
    """Open (sensor_estimator, policy) ONNX Runtime CPU sessions; onnxruntime imported lazily.

    ``models_dir`` may be the directory holding ``sensor_estimator.onnx``/``policy.onnx`` or a path to
    ``sensor_estimator.onnx`` (its sibling ``policy.onnx`` is used), matching the existing v1 adapter.
    **UNTESTED IN SIMULATOR** (CPU ONNX loading itself is verified on the laptop when a model is present).
    """
    import onnxruntime as ort

    if encoder_path is None or actor_path is None:
        if models_dir is None:
            raise ValueError("provide models_dir or both encoder_path and actor_path")
        path = Path(models_dir)
        if path.is_dir():
            encoder_path = encoder_path or path / "sensor_estimator.onnx"
            actor_path = actor_path or path / "policy.onnx"
        else:
            encoder_path = encoder_path or path
            actor_path = actor_path or path.with_name("policy.onnx")
    encoder_path = Path(encoder_path)
    actor_path = Path(actor_path)
    for required in (encoder_path, actor_path):
        if not required.is_file():
            raise FileNotFoundError(f"JEPLO ONNX file missing: {required}")
    encoder = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
    actor = ort.InferenceSession(str(actor_path), providers=["CPUExecutionProvider"])
    validate_onnx_contract(encoder, actor, arm_aware=arm_aware)
    return encoder, actor


__all__ = [
    "ACTION_SCALE",
    "ACTOR_INPUT_NAMES",
    "ACTOR_OUTPUT_NAMES",
    "ARM_EXTRA_DIM",
    "ARM_JOINT_NAMES",
    "DEFAULT_JOINT_POS",
    "DEPTH_H",
    "DEPTH_STACK",
    "DEPTH_W",
    "ESTIMATOR_EVERY",
    "ESTIMATOR_INPUT_NAMES",
    "ESTIMATOR_OUTPUT_NAMES",
    "FEATURE_DIM",
    "FRAME_DIM_V2",
    "HIDDEN_DIM",
    "HISTORY",
    "HISTORY_DIM",
    "HISTORY_DIM_V2",
    "JOINT_ORDER",
    "NO_HIT_DEPTH_VALUE",
    "OBS_CLIP",
    "OBS_SCALES",
    "PROPRIO_DIM",
    "JepaObservationError",
    "LegPolicyRunner",
    "NumpySession",
    "arm_extra_labels",
    "arm_joint_positions_by_name",
    "build_arm_extra",
    "build_proprio_frame",
    "joint_targets_to_array",
    "make_arm_occlusion_mask_fn",
    "obs_scales",
    "open_onnx_sessions",
    "proprio_frame_labels",
    "runtime_leg_indices",
    "validate_onnx_contract",
]
