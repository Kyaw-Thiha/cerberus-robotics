"""Teacher env for the articulated_open RL teacher: 10-D interface action, frozen leg policy bridge,
staged-reset buffer hook and per-stage/success metrics (Isaac Lab class import-guarded).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from common.cerberus_description.go2_arx5_spec import GO2_LEG_JOINTS
from policy.manipulation.skills.articulated_open.env_cfg import (
    canonical_task,
    load_base_velocity_commands,
    recipe_config,
    success_parameters,
)
from policy.manipulation.skills.articulated_open.leg_bridge import (
    DEPTH_DELAY,
    DEPTH_NUM_STACK,
    ArmTargetRateLimiter,
    BridgeFlags,
    LegRateScheduler,
    TrainingDepthBuffer,
    apply_arm_occlusion_mask,
    bridge_dcpc,
    resolve_bridge_flags,
)
from policy.manipulation.skills.articulated_open.staged_reset_buffer import (
    StagedResetBuffer,
    load_teacher_config,
)
from policy.manipulation.skills.articulated_open.stages import (
    StageMachine,
    load_stage_machine,
)
from policy.manipulation.skills.articulated_open.teacher_metrics import (
    TeacherMetricsTracker,
    build_metrics_payload,
)

TEACHER_ACTION_DIM = 10
ARM_GRIPPER_ACTION_DIM = 7
BASE_VELOCITY_ACTION_DIM = 3
DEFAULT_HANDLE_DISTANCE_M = 0.10  # standard default; teacher.yaml recipe.handle_distance_m overrides it
SENSOR_OFFSET_POS = (0.275, 0.0, 0.148)
SENSOR_OFFSET_QUAT_XYZW_X180 = (1.0, 0.0, 0.0, 0.0)


# --- pure helpers (CPU-tested) ---------------------------------------------------------------------
def leg_support_plan(
    pin_base: bool, leg_models: str | None, *, has_mid360: bool = False
) -> dict[str, Any]:
    """What the teacher construction builds for the leg policy: pinned base builds none of it."""
    if bool(pin_base):
        return {
            "leg_bridge": False,
            "mid360": False,
            "jepa_encoder": False,
            "leg_models": None,
        }
    models = None if leg_models is None else str(leg_models)
    enabled = models is not None
    return {
        "leg_bridge": enabled,
        "mid360": enabled and not bool(has_mid360),
        "jepa_encoder": enabled,
        "leg_models": models,
    }


def grasp_acquired_flags(
    at_handle: Any,
    gripper_closed: Any,
    *,
    task: str,
    push_or_hook: bool,
) -> np.ndarray:
    """Drawer grasp flag: push_or_hook drops the closed-gripper gate; other tasks keep it."""
    at = np.asarray(at_handle, dtype=bool)
    closed = np.asarray(gripper_closed, dtype=bool)
    if str(task) == "drawer" and bool(push_or_hook):
        return at.copy()
    return at & closed


def split_teacher_action(action: Any) -> tuple[np.ndarray, np.ndarray]:
    """Split a 10-D interface action into (arm+gripper 7, base velocity 3)."""
    arr = np.asarray(action, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] != TEACHER_ACTION_DIM:
        raise ValueError(
            f"teacher action must have last dim {TEACHER_ACTION_DIM} "
            f"(6 arm + 1 gripper + 3 base velocity), got shape {arr.shape}"
        )
    return arr[..., :ARM_GRIPPER_ACTION_DIM], arr[..., ARM_GRIPPER_ACTION_DIM:]


def sanitize_base_velocity(
    base_velocity: Any, commands: Mapping[str, Any] | None = None
) -> np.ndarray:
    """Clamp base velocity to the arm-aware v2 ranges and apply the JEPLO stop rule."""
    cfg = load_base_velocity_commands() if commands is None else dict(commands)
    vel = np.asarray(base_velocity, dtype=np.float64)
    if vel.ndim == 0 or vel.shape[-1] != BASE_VELOCITY_ACTION_DIM:
        raise ValueError(f"base velocity must have last dim 3, got shape {vel.shape}")
    if not np.isfinite(vel).all():
        raise ValueError("base velocity contains non-finite values")
    out = vel.copy()
    for col, key in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
        low, high = (float(v) for v in cfg[key])
        out[..., col] = np.clip(out[..., col], low, high)
    if bool(cfg.get("stop_is_hard_zero", False)):
        min_speed = float(cfg.get("min_nonzero_per_axis_speed_mps", 0.0) or 0.0)
        if min_speed > 0.0:
            for col in (0, 1):
                small = np.abs(out[..., col]) < min_speed
                out[..., col] = np.where(small, 0.0, out[..., col])
    return out


def effective_base_velocity_command(
    base_velocity: Any,
    *,
    pin_base: bool = False,
    hold_base_velocity_zero: bool = False,
    commands: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Sanitized base command, held at zero for pinned or zero-command free-base envs."""
    vel = sanitize_base_velocity(base_velocity, commands)
    if bool(pin_base) or bool(hold_base_velocity_zero):
        return np.zeros_like(vel)
    return vel


def pinned_distribution_policy_obs(
    obs: Any,
    leg_joint_ids: Sequence[int],
    *,
    num_joints: int = 20,
) -> Any:
    """Project a free-base teacher policy obs onto the pinned-training invariants.

    Opt-in eval-only projection: pinned training always had zero base velocity/acceleration, upright
    projected gravity and unactuated (default-pose) legs, while arm/ee/cabinet terms stay real.
    """
    out = obs.clone() if hasattr(obs, "clone") else np.array(obs, copy=True)
    n = int(num_joints)
    expected = 2 * n + 43
    if not hasattr(out, "shape") or len(out.shape) != 2 or int(out.shape[1]) != expected:
        raise ValueError(
            f"policy observation must be (batch, {expected}) for {n} joints, "
            f"got {getattr(out, 'shape', None)}"
        )
    ids = [int(i) for i in leg_joint_ids]
    if len(ids) != len(GO2_LEG_JOINTS) or any(i < 0 or i >= n for i in ids):
        raise ValueError(
            f"leg_joint_ids must be the 12 Go2 leg indices in [0, {n}), got {ids}"
        )
    out[:, 0:3] = 0.0
    out[:, 3:6] = 0.0
    gravity = [0.0, 0.0, -1.0]
    if hasattr(out, "new_tensor"):
        out[:, 6:9] = out.new_tensor(gravity, dtype=out.dtype)
    else:
        out[:, 6:9] = gravity
    vel_start = 12 + n
    for joint_id in ids:
        out[:, 12 + joint_id] = 0.0
        out[:, vel_start + joint_id] = 0.0
    return out


def leg_encoder_feed(
    prop_hist: np.ndarray,
    depth_stack: np.ndarray,
    hidden: np.ndarray,
    env_id: int,
) -> dict[str, np.ndarray]:
    """Batch-1 estimator feed for one env id sliced from full-batch arrays."""
    i = int(env_id)
    return {
        "prop_hist": prop_hist[i : i + 1],
        "depth_stack": depth_stack[i : i + 1],
        "hidden_in": hidden[i : i + 1],
    }


def snapshot_from_arrays(
    *,
    robot_root_state: Sequence[float],
    robot_joint_pos: Sequence[float],
    robot_joint_vel: Sequence[float],
    cabinet_joint_pos: Sequence[float],
    cabinet_joint_vel: Sequence[float],
) -> dict[str, Any]:
    """Snapshot dict stored in the staged-reset buffer (plain arrays, copied)."""
    return {
        "robot_root_state": np.asarray(robot_root_state, dtype=np.float64).reshape(-1).copy(),
        "robot_joint_pos": np.asarray(robot_joint_pos, dtype=np.float64).reshape(-1).copy(),
        "robot_joint_vel": np.asarray(robot_joint_vel, dtype=np.float64).reshape(-1).copy(),
        "cabinet_joint_pos": np.asarray(cabinet_joint_pos, dtype=np.float64).reshape(-1).copy(),
        "cabinet_joint_vel": np.asarray(cabinet_joint_vel, dtype=np.float64).reshape(-1).copy(),
    }


class StagedResetHook:
    """DoorMan-style staged reset decisions over the pure ``StagedResetBuffer``."""

    def __init__(
        self,
        machine: StageMachine,
        buffer: StagedResetBuffer,
        *,
        seed: int = 0,
        snapshot_every: int = 5,
        uniform_stage_probs: bool = True,
    ) -> None:
        if int(snapshot_every) <= 0:
            raise ValueError(f"snapshot_every must be > 0, got {snapshot_every}")
        self.machine = machine
        self.buffer = buffer
        self.rng = np.random.default_rng(int(seed))
        self.snapshot_every = int(snapshot_every)
        self.resets_total = 0
        self.default_reset_count = 0
        if uniform_stage_probs and not buffer.stage_probs:
            buffer.reset_distribution({name: 1.0 for name in machine.stage_names})

    def on_step(
        self,
        prev_stage_idx: np.ndarray,
        stage_idx: np.ndarray,
        snapshots: Callable[[int], Mapping[str, Any]] | Mapping[int, Mapping[str, Any]] | None,
        *,
        step_counter: int,
    ) -> int:
        """Store snapshots for envs entering a new stage (and periodically for stage-0 envs)."""
        if snapshots is None:
            return 0
        prev = np.asarray(prev_stage_idx, dtype=np.int64).reshape(-1)
        cur = np.asarray(stage_idx, dtype=np.int64).reshape(-1)
        if prev.shape != cur.shape:
            raise ValueError("prev_stage_idx and stage_idx must have the same shape")
        names = self.machine.stage_names
        periodic = (int(step_counter) % self.snapshot_every) == 0
        added = 0
        for i in range(cur.shape[0]):
            advanced = cur[i] != prev[i]
            stage0_periodic = periodic and int(cur[i]) == 0
            if not (advanced or stage0_periodic):
                continue
            snap = snapshots(i) if callable(snapshots) else snapshots.get(i)
            if snap is None:
                continue
            self.buffer.add(names[int(cur[i])], snap)
            added += 1
        return added

    def decide_reset(
        self, env_ids: Sequence[int] | np.ndarray
    ) -> list[tuple[int, str | None, dict[str, Any] | None]]:
        """Sample a stage and snapshot for each reset env (default reset when the stage is empty)."""
        decisions: list[tuple[int, str | None, dict[str, Any] | None]] = []
        for env_id in [int(i) for i in env_ids]:
            stage = self.buffer.sample_stage(self.rng)
            if stage is None:
                stage = self.machine.stages[0].name
            snapshot = self.buffer.sample(stage, self.rng)
            self.resets_total += 1
            if snapshot is None:
                self.default_reset_count += 1
            decisions.append((env_id, stage, snapshot))
        return decisions

    @property
    def default_reset_fraction(self) -> float | None:
        if self.resets_total == 0:
            return None
        return float(self.default_reset_count) / float(self.resets_total)

    def stage_counts(self) -> dict[str, int]:
        return self.buffer.stage_counts()


def reward_weights_placeholders(teacher_cfg: Mapping[str, Any] | None = None) -> list[str]:
    """Return ``task.stage.term`` names still set to TODO_TUNE placeholders in teacher.yaml."""
    cfg = dict(teacher_cfg) if teacher_cfg is not None else load_teacher_config()
    out: list[str] = []
    tasks = cfg.get("tasks")
    if not isinstance(tasks, Mapping):
        return out
    for task, entry in tasks.items():
        if not isinstance(entry, Mapping):
            continue
        for stage in entry.get("stages") or []:
            if not isinstance(stage, Mapping):
                continue
            for term, value in (stage.get("reward_weights") or {}).items():
                if isinstance(value, str) and value.strip().startswith("TODO_TUNE"):
                    out.append(f"{task}.{stage.get('name')}.{term}")
    return out


def success_parameters_for_tracker() -> dict[str, float]:
    params = success_parameters()
    return {
        "open_threshold": float(params["open_threshold"]),
        "hold_time_s": float(params["hold_time_s"]),
        "secondary_threshold": float(params["secondary_open_threshold"]),
    }


def reward_weight_sum(reward_manager: Any) -> float:
    """Sum of absolute active reward-term weights (0.0 => zero-reward env, diagnostic only)."""
    term_cfgs = getattr(reward_manager, "_term_cfgs", None)
    if term_cfgs is None:
        return 0.0
    total = 0.0
    for cfg in term_cfgs:
        weight = getattr(cfg, "weight", 0.0)
        try:
            total += abs(float(weight))
        except (TypeError, ValueError):
            continue
    return total


# --- Isaac Lab teacher env (GPU / simulator path; import-guarded) ----------------------------------
try:
    import isaaclab  # noqa: F401

    _HAS_ISAACLAB = True
except ModuleNotFoundError:
    _HAS_ISAACLAB = False

if _HAS_ISAACLAB:
    import gymnasium as gym
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_description.go2_arx5_spec import GO2_ARX5_BASE_PRIM_REL_PATH
    from policy.manipulation.skills.articulated_open.leg_bridge import (
        FrozenLegBridge,
        leg_observation,
    )

    def _make_mid360_cfg(update_period: float):
        """mid360 ray caster attached to the robot base."""
        import sys
        from pathlib import Path

        plugin_root = Path(__file__).resolve().parents[4] / "policy/locomotion/plugins/jeplo_lab3"
        if str(plugin_root) not in sys.path:
            sys.path.insert(0, str(plugin_root))
        from isaaclab.sensors import RayCasterCfg

        from policy.locomotion.plugins.jeplo_lab3.env.sensor.lidar_pattern import (
            RaySphericalSlicePatternCfg,
        )
        from policy.locomotion.plugins.jeplo_lab3.env.sensor.mid360_raycaster import (
            Mid360RayCaster,
        )

        return RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + GO2_ARX5_BASE_PRIM_REL_PATH,
            offset=RayCasterCfg.OffsetCfg(
                pos=SENSOR_OFFSET_POS, rot=SENSOR_OFFSET_QUAT_XYZW_X180
            ),
            ray_alignment="base",
            pattern_cfg=RaySphericalSlicePatternCfg(),
            max_distance=2.0,
            mesh_prim_paths=["/World/GroundPlane"],
            update_period=float(update_period),
            debug_vis=False,
            class_type=Mid360RayCaster,
        )

    class ArticulatedOpenTeacherEnv(ManagerBasedRLEnv):
        """10-D interface teacher env around the skill ``env_cfg``."""

        def __init__(
            self,
            cfg,
            *,
            leg_models: str | None = None,
            seed: int = 0,
            staged_reset: bool | None = None,
            handle_distance_m: float | None = None,
            experiment_tag: str = "",
            legacy_bridge: bool = False,
            bridge_flags: Mapping[str, Any] | None = None,
            hold_base_velocity_zero: bool = False,
        ):
            self._experiment_tag = str(experiment_tag)
            self._hold_base_velocity_zero = bool(hold_base_velocity_zero)
            env_legacy = os.environ.get("CERBERUS_LEGACY_BRIDGE", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            self.bridge_flags: BridgeFlags = resolve_bridge_flags(
                bool(legacy_bridge) or env_legacy, bridge_flags
            )
            self._recipe = recipe_config()
            self._free_base_obs_mode = str(self._recipe.get("free_base_obs_mode", "raw"))
            self._switches = self._recipe["switches"]
            self._handle_distance_m = float(
                self._recipe["handle_distance_m"]
                if handle_distance_m is None
                else handle_distance_m
            )
            self._arm_only_fixed_base = bool(self._recipe["pin_base"])
            self._push_or_hook_allowed = bool(self._switches["push_or_hook"])
            if staged_reset is None:
                staged_reset = bool(self._switches["staged_reset_buffer"])
            plan = leg_support_plan(
                self._recipe["pin_base"],
                leg_models,
                has_mid360=getattr(cfg.scene, "mid360", None) is not None,
            )
            self._leg_support = plan
            if plan["mid360"]:
                dt = float(getattr(cfg.sim, "dt", 0.01))
                decimation = int(getattr(cfg, "decimation", 1) or 1)
                cfg.scene.mid360 = _make_mid360_cfg(dt * decimation)
            leg_models = plan["leg_models"]
            self.leg_models = leg_models
            super().__init__(cfg=cfg)

            self.robot = self.scene["robot"]
            self._obs_leg_joint_ids: tuple[int, ...] = ()
            if self._free_base_obs_mode == "pinned_distribution" and not self._arm_only_fixed_base:
                ids, names = self.robot.find_joints(list(GO2_LEG_JOINTS), preserve_order=True)
                if tuple(str(name) for name in names) != tuple(GO2_LEG_JOINTS):
                    raise RuntimeError(f"leg joint order mismatch for obs projection: {names}")
                self._obs_leg_joint_ids = tuple(int(i) for i in ids)
            self.cabinet = self.scene["cabinet"]
            self.ee_frame = self.scene["ee_frame"]
            self.cabinet_frame = self.scene["cabinet_frame"]
            task_key = canonical_task(str(cfg.task))
            self.task_key = task_key
            self.machine = load_stage_machine(task_key)
            self.buffer = StagedResetBuffer.from_teacher_yaml(task=task_key)
            self.staged_hook = (
                StagedResetHook(self.machine, self.buffer, seed=seed) if staged_reset else None
            )

            target_joint_name = (
                "drawer_top_joint" if task_key == "drawer" else "door_left_joint"
            )
            self.target_joint_ids, found = self.cabinet.find_joints(
                [target_joint_name], preserve_order=True
            )
            if list(found) != [target_joint_name]:
                raise RuntimeError(
                    f"cabinet joint {target_joint_name!r} not found (got {list(found)})"
                )
            self.target_joint_id = int(self.target_joint_ids[0])
            limits = np.asarray(
                as_tensor(self.cabinet.data.joint_pos_limits).detach().cpu().numpy()
            )
            self.joint_lower = float(limits[0, self.target_joint_id, 0])
            self.joint_upper = float(limits[0, self.target_joint_id, 1])

            params = success_parameters_for_tracker()
            control_dt = float(self.step_dt)
            self._leg_scheduler = LegRateScheduler(control_dt)
            self._leg_tick = 0
            self._arm_rate_limiter = None
            self._bleg_depth_train = None
            self._last_leg_targets = None
            self.metrics = TeacherMetricsTracker(
                self.machine,
                self.num_envs,
                open_threshold=params["open_threshold"],
                hold_time_s=params["hold_time_s"],
                control_dt=control_dt,
                secondary_threshold=params["secondary_threshold"],
            )
            self._prev_stage_idx = np.zeros(self.num_envs, dtype=np.int64)
            self._commands = load_base_velocity_commands()
            self._last_base_velocity = np.zeros((self.num_envs, 3), dtype=np.float64)
            self._resets_total = 0
            self._default_reset_count = 0
            self._last_gripper_closed = np.zeros(self.num_envs, dtype=bool)

            # Frozen leg policy bridge (frozen arm-aware v2 ONNX pair; requires --leg_models).
            self.leg_bridge = None
            self._leg_ids_t = None
            self._arm_ids_t = None
            if leg_models is not None:
                import sys
                from pathlib import Path

                plugin_root = Path(__file__).resolve().parents[4] / "policy/locomotion/plugins/jeplo_lab3"
                if str(plugin_root) not in sys.path:
                    sys.path.insert(0, str(plugin_root))
                from deploy import jepa_encoder_infer as je
                from deploy import lidar_to_depth_image as l2d

                from policy.locomotion.tasks.arm_aware_v2 import arm_kinematics as _kin

                self._arm_chain = []
                for _joint in _kin.CHAIN:
                    _T = np.eye(4)
                    _T[:3, :3] = _kin.rpy_to_matrix(*_joint.origin_rpy)
                    _T[:3, 3] = _joint.origin_xyz
                    if _joint.kind == "revolute":
                        _ax = np.asarray(_joint.axis, dtype=np.float64)
                        _ax = _ax / np.linalg.norm(_ax)
                        _qi = _kin.JOINT_NAMES.index(_joint.name)
                    else:
                        _ax = None
                        _qi = -1
                    self._arm_chain.append((_T, _ax, _qi))

                self._depth_rng = np.random.default_rng(int(seed) + 12345)
                self._depth_hist = np.ones(
                    (self.num_envs, l2d.NUM_STACKED, l2d.V, l2d.H), dtype=np.float64
                )
                self._depth_latest = np.ones(
                    (self.num_envs, l2d.V, l2d.H), dtype=np.float32
                )

                self._leg_ids, leg_names = self.robot.find_joints(
                    list(je.JOINT_ORDER), preserve_order=True
                )
                if list(leg_names) != list(je.JOINT_ORDER):
                    raise RuntimeError(f"leg joint order mismatch: {list(leg_names)}")
                self._arm_ids, arm_names = self.robot.find_joints(
                    list(je.ARM_JOINT_NAMES), preserve_order=True
                )
                if list(arm_names) != list(je.ARM_JOINT_NAMES):
                    raise RuntimeError(f"arm joint order mismatch: {list(arm_names)}")
                self._arm_names_list = tuple(arm_names)
                default_q = (
                    as_tensor(self.robot.data.default_joint_pos).detach().cpu().numpy()
                    .reshape(self.num_envs, -1)[0]
                )
                self._default_joint_pos = {
                    name: float(default_q[idx])
                    for name, idx in zip(je.JOINT_ORDER, self._leg_ids)
                }
                self._default_arm_pos = {
                    name: float(default_q[idx])
                    for name, idx in zip(je.ARM_JOINT_NAMES, self._arm_ids)
                }
                if self.bridge_flags.arm_target_rate_limit:
                    self._arm_rate_limiter = ArmTargetRateLimiter(
                        num_envs=self.num_envs,
                        initial=np.array(
                            [self._default_arm_pos[n] for n in je.ARM_JOINT_NAMES],
                            dtype=np.float64,
                        ),
                    )
                self.leg_bridge = FrozenLegBridge(
                    leg_models,
                    self.num_envs,
                    default_joint_pos=self._default_joint_pos,
                    arm_default_joint_pos=self._default_arm_pos,
                    seed=seed,
                    flags=self.bridge_flags,
                )
                self._bleg_ready = False
                try:
                    from concurrent.futures import ThreadPoolExecutor

                    import onnx
                    import onnxruntime as ort

                    model = onnx.load(str(Path(leg_models) / "policy.onnx"))
                    for _inp in model.graph.input:
                        _d = _inp.type.tensor_type.shape.dim[0]
                        _d.dim_param = "N"
                        _d.ClearField("dim_value")
                    model = onnx.shape_inference.infer_shapes(model)
                    for _out in model.graph.output:
                        _d = _out.type.tensor_type.shape.dim[0]
                        _d.dim_param = "N"
                        _d.ClearField("dim_value")
                    aso = ort.SessionOptions()
                    aso.log_severity_level = 3
                    self._bleg_actor = ort.InferenceSession(
                        model.SerializeToString(), aso, providers=["CPUExecutionProvider"]
                    )
                    eso = ort.SessionOptions()
                    eso.intra_op_num_threads = 1
                    eso.inter_op_num_threads = 1
                    eso.log_severity_level = 3
                    self._bleg_encoder = ort.InferenceSession(
                        str(Path(leg_models) / "sensor_estimator.onnx"),
                        eso,
                        providers=["CPUExecutionProvider"],
                    )
                    self._bleg_pool = ThreadPoolExecutor(
                        max_workers=max(1, min(16, os.cpu_count() or 1))
                    )
                    self._bleg_default_leg = np.array(
                        [self._default_joint_pos[n] for n in je.JOINT_ORDER], dtype=np.float32
                    )
                    self._bleg_default_arm = np.array(
                        [self._default_arm_pos[n] for n in je.ARM_JOINT_NAMES], dtype=np.float32
                    )
                    self._bleg_scales = dict(je.OBS_SCALES)
                    self._bleg_clip = float(je.OBS_CLIP)
                    self._bleg_history = int(je.HISTORY)
                    self._bleg_estimator_every = int(je.ESTIMATOR_EVERY)
                    self._bleg_action_scale = float(je.ACTION_SCALE)
                    self._bleg_hist = np.zeros(
                        (self.num_envs, self._bleg_history, 62), dtype=np.float32
                    )
                    self._bleg_depth_stack = np.zeros(
                        (self.num_envs, int(je.DEPTH_STACK), int(je.DEPTH_H), int(je.DEPTH_W)),
                        dtype=np.float32,
                    )
                    self._bleg_enc_seen = np.zeros(self.num_envs, dtype=bool)
                    self._bleg_depth_train = TrainingDepthBuffer(
                        self.num_envs,
                        num_stack=DEPTH_NUM_STACK,
                        delay=DEPTH_DELAY if self.bridge_flags.depth_delay else 0,
                        height=int(je.DEPTH_H),
                        width=int(je.DEPTH_W),
                    )
                    self._bleg_feature = np.zeros(
                        (self.num_envs, int(je.FEATURE_DIM)), dtype=np.float32
                    )
                    self._bleg_hidden = np.zeros(
                        (self.num_envs, int(je.HIDDEN_DIM)), dtype=np.float32
                    )
                    self._bleg_last_action = np.zeros((self.num_envs, 12), dtype=np.float32)
                    self._bleg_step = np.zeros(self.num_envs, dtype=np.int64)
                    self._bleg_ready = True
                except Exception as _exc:  # noqa: BLE001 - fall back to per-env runner
                    print(f"[teacher] batched leg policy unavailable, falling back: {_exc!r}", flush=True)
                self._leg_ids_t = torch.tensor(
                    [int(i) for i in self._leg_ids], device=self.device, dtype=torch.long
                )
                self._arm_ids_t = torch.tensor(
                    [int(i) for i in self._arm_ids], device=self.device, dtype=torch.long
                )
                self._leg_ids_np = np.asarray(self._leg_ids, dtype=np.int64)
                self._arm_ids_np = np.asarray(self._arm_ids, dtype=np.int64)
            self._action_dim = TEACHER_ACTION_DIM

        # -- gym spaces: 10-D teacher action, not the 7-D Lab action manager total -------------------
        def _configure_gym_env_spaces(self) -> None:
            super()._configure_gym_env_spaces()
            self.single_action_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(TEACHER_ACTION_DIM,)
            )
            self.action_space = gym.vector.utils.batch_space(
                self.single_action_space, self.num_envs
            )

        @property
        def action_dim(self) -> int:
            return TEACHER_ACTION_DIM

        def commanded_base_velocity(self) -> np.ndarray:
            """Base velocity command (m/s, m/s, rad/s) last fed to the leg bridge."""
            return self._last_base_velocity.copy()

        def _joint_fraction_numpy(self, env_ids: np.ndarray | None = None) -> np.ndarray:
            q = as_tensor(self.cabinet.data.joint_pos)[:, self.target_joint_id]
            span = max(self.joint_upper - self.joint_lower, 1e-6)
            frac = (q - self.joint_lower) / span
            frac = frac.detach().cpu().numpy().astype(np.float64)
            return frac if env_ids is None else frac[env_ids]

        def _state_flags(self, env_ids: np.ndarray | None = None) -> dict[str, np.ndarray]:
            ee_pos = as_tensor(self.ee_frame.data.target_pos_w)[:, 0, :]
            handle_pos = as_tensor(self.cabinet_frame.data.target_pos_w)[:, 0, :]
            dist = torch.linalg.norm(handle_pos - ee_pos, dim=-1)
            at_handle = (dist <= self._handle_distance_m).detach().cpu().numpy()
            closed = self._last_gripper_closed.copy()
            if env_ids is not None:
                at_handle = at_handle[env_ids]
                closed = closed[env_ids]
            # teacher.yaml recipe.switches.push_or_hook (mirrors reward_terms).
            grasp = grasp_acquired_flags(
                at_handle,
                closed,
                task=self.task_key,
                push_or_hook=self._push_or_hook_allowed,
            )
            # INFERRED: door unlatch is approximated by grasp acquired until the door model is tuned.
            unlatch = grasp if self.task_key == "door" else np.zeros_like(grasp)
            return {
                "ee_at_handle": at_handle,
                "grasp_acquired": grasp,
                "unlatched": unlatch,
            }

        def _snapshot(self, env_idx: int) -> dict[str, Any]:
            data = self.robot.data
            cab = self.cabinet.data
            root = np.concatenate(
                [
                    as_tensor(data.root_pos_w)[env_idx].detach().cpu().numpy(),
                    as_tensor(data.root_quat_w)[env_idx].detach().cpu().numpy(),
                    as_tensor(data.root_lin_vel_w)[env_idx].detach().cpu().numpy(),
                    as_tensor(data.root_ang_vel_w)[env_idx].detach().cpu().numpy(),
                ]
            )
            return snapshot_from_arrays(
                robot_root_state=root,
                robot_joint_pos=as_tensor(data.joint_pos)[env_idx].detach().cpu().numpy(),
                robot_joint_vel=as_tensor(data.joint_vel)[env_idx].detach().cpu().numpy(),
                cabinet_joint_pos=as_tensor(cab.joint_pos)[env_idx].detach().cpu().numpy(),
                cabinet_joint_vel=as_tensor(cab.joint_vel)[env_idx].detach().cpu().numpy(),
            )

        def _arm_fk_jac_batch(self, q):
            """Vectorized ARX5 FK + geometric Jacobian (matches arm_kinematics; batched over envs)."""
            n = q.shape[0]
            T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
            joint_pos = []
            joint_axes = []
            for origin, axis, qidx in self._arm_chain:
                T = T @ origin
                if axis is None:
                    continue
                ang = q[:, qidx]
                c = np.cos(ang)
                s = np.sin(ang)
                c1 = 1.0 - c
                x, y, z = axis
                R = np.empty((n, 3, 3), dtype=np.float64)
                R[:, 0, 0] = x * x * c1 + c
                R[:, 0, 1] = x * y * c1 - z * s
                R[:, 0, 2] = x * z * c1 + y * s
                R[:, 1, 0] = y * x * c1 + z * s
                R[:, 1, 1] = y * y * c1 + c
                R[:, 1, 2] = y * z * c1 - x * s
                R[:, 2, 0] = z * x * c1 - y * s
                R[:, 2, 1] = z * y * c1 + x * s
                R[:, 2, 2] = z * z * c1 + c
                joint_axes.append(T[:, :3, :3] @ axis)
                joint_pos.append(T[:, :3, 3].copy())
                R4 = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
                R4[:, :3, :3] = R
                T = T @ R4
            pos = T[:, :3, 3]
            jac = np.empty((n, 6, len(joint_pos)), dtype=np.float64)
            for col, (jpos, jaxis) in enumerate(zip(joint_pos, joint_axes)):
                jac[:, 0:3, col] = np.cross(jaxis, pos - jpos)
                jac[:, 3:6, col] = jaxis
            return pos, jac

        def _project_depth(self, hits, root_pos, root_quat):
            """Project mid360 ray hits into the normalised (N, 25, 60) spherical depth scan."""
            from deploy import lidar_to_depth_image as l2d
            from deploy.quat import quat_rotate_inverse_xyzw

            n = self.num_envs
            off = np.asarray(SENSOR_OFFSET_POS, dtype=np.float64)
            off_q = np.asarray(SENSOR_OFFSET_QUAT_XYZW_X180, dtype=np.float64).reshape(4)
            q = np.asarray(root_quat, dtype=np.float64).reshape(n, 4)
            xyz = q[:, :3]
            w = q[:, 3:4]
            t = 2.0 * np.cross(xyz, np.broadcast_to(off, (n, 3)))
            pos_s = np.asarray(root_pos, dtype=np.float64).reshape(n, 3) + off[None, :] + w * t + np.cross(xyz, t)
            ax, ay, az, aw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            bx, by, bz, bw = (float(v) for v in off_q)
            quat_s = np.stack(
                [
                    aw * bx + ax * bw + ay * bz - az * by,
                    aw * by - ax * bz + ay * bw + az * bx,
                    aw * bz + ax * by - ay * bx + az * bw,
                    aw * bw - ax * bx - ay * by - az * bz,
                ],
                axis=1,
            )
            rel = np.asarray(hits, dtype=np.float64) - pos_s[:, None, :]
            local = quat_rotate_inverse_xyzw(quat_s[:, None, :], rel)
            vn, hn = l2d.V, l2d.H
            maxd = float(l2d.MAX_DISTANCE_M)
            pts = local.reshape(n, -1, 3)
            r = np.linalg.norm(pts, axis=-1) + l2d.RANGE_EPS_M
            theta_low, theta_res, phi_low, phi_res = l2d._angle_grid(
                l2d.VERTICAL_FOV_DEG, l2d.HORIZONTAL_FOV_DEG, vn, hn
            )
            grids = np.full((n, vn, hn), maxd, dtype=np.float64)
            valid = np.isfinite(r) & (r > float(l2d.MIN_RANGE_M))
            if valid.any():
                ev = np.broadcast_to(np.arange(n)[:, None], r.shape)[valid]
                rr = r[valid]
                pp = pts[valid]
                theta = np.arcsin(np.clip(pp[:, 2] / rr, -1.0, 1.0))
                phi = np.arctan2(pp[:, 1], pp[:, 0])
                ti = np.rint((theta - theta_low) / theta_res).astype(np.int64)
                pi = np.rint((phi - phi_low) / phi_res).astype(np.int64)
                ok = (ti >= 0) & (ti < vn) & (pi >= 0) & (pi < hn)
                flat = (ev[ok] * vn + ti[ok]) * hn + pi[ok]
                if flat.size:
                    order = np.argsort(flat, kind="stable")
                    f_sorted = flat[order]
                    r_sorted = rr[ok][order]
                    first = np.flatnonzero(
                        np.concatenate(([True], f_sorted[1:] != f_sorted[:-1]))
                    )
                    seg_min = np.minimum.reduceat(r_sorted, first)
                    gf = grids.reshape(-1)
                    uniq = f_sorted[first]
                    gf[uniq] = np.minimum(gf[uniq], seg_min)
            scan = grids + self._depth_rng.normal(0.0, float(l2d.NOISE_STD_M), size=grids.shape)
            scan = np.clip(scan, 0.0, maxd) / maxd
            drop_start = int(vn * (1.0 - float(l2d.BOTTOM_DROPOUT_FRACTION)))
            nd = vn - drop_start
            if nd > 0:
                tt = np.arange(nd, dtype=np.float64) / max(nd - 1, 1)
                prob = np.zeros(vn, dtype=np.float64)
                prob[drop_start:] = 0.5 * np.exp(np.log(2.0) * tt)
                mask = self._depth_rng.random(scan.shape) < prob.reshape(1, vn, 1)
                scan = np.where(mask, 1.0, scan)
            scan = scan.astype(np.float32)
            return scan

        def _push_depth_scan(self, scan, leg_tick: int, *, force_publish: bool | None = None):
            """Update the 10-frame depth ring and publish every 5 ticks (training cadence)."""
            from deploy import lidar_to_depth_image as l2d

            self._depth_hist[:, :-1] = self._depth_hist[:, 1:]
            self._depth_hist[:, -1] = scan
            publish = (
                (int(leg_tick) % int(l2d.UPDATE_FREQ) == 0)
                if force_publish is None
                else bool(force_publish)
            )
            if publish:
                self._depth_latest = np.min(self._depth_hist, axis=1).astype(np.float32)
                if self._bleg_depth_train is not None and self.bridge_flags.depth_delay:
                    self._bleg_depth_train.push(self._depth_latest)
            return self._depth_latest

        def _mask_depth_batch(self, scan: np.ndarray, q_all: np.ndarray) -> np.ndarray:
            """Apply the training arm-occlusion mask (arm joints mapped by name) to a depth batch."""
            if not self.bridge_flags.arm_lidar_mask:
                return scan
            from deploy import jepa_encoder_infer as je

            arm_by_name = {
                str(name): q_all[:, int(j)]
                for name, j in zip(je.ARM_JOINT_NAMES, self._arm_ids_np)
            }
            return apply_arm_occlusion_mask(scan, arm_by_name)

        def _leg_targets(
            self,
            arm_goal: torch.Tensor,
            base_velocity: np.ndarray,
            *,
            raw_arm_goal: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Frozen leg policy inference for every env (batched numpy front-end)."""
            from deploy import jepa_encoder_infer as je
            from deploy import lidar_to_depth_image as l2d
            from deploy.quat import projected_gravity_xyzw

            data = self.robot.data
            q_all = as_tensor(data.joint_pos).detach().cpu().numpy().astype(np.float64)
            qd_all = as_tensor(data.joint_vel).detach().cpu().numpy().astype(np.float64)
            root_quat = as_tensor(data.root_quat_w).detach().cpu().numpy().astype(np.float64)
            root_pos = as_tensor(data.root_pos_w).detach().cpu().numpy().astype(np.float64)
            ang_src = getattr(data, "root_com_ang_vel_b", None)
            if ang_src is None:
                ang_src = data.root_ang_vel_b
            base_ang_vel = as_tensor(ang_src).detach().cpu().numpy().astype(np.float32)
            n = self.num_envs
            goal_src = arm_goal
            if not self.bridge_flags.dcpc_goal_commanded and raw_arm_goal is not None:
                goal_src = raw_arm_goal
            goal_q = goal_src.detach().cpu().numpy().astype(np.float64)
            q_arm = q_all[:, self._arm_ids_np]
            pos_cat, jac_cat = self._arm_fk_jac_batch(np.concatenate([goal_q, q_arm], axis=0))
            pos_goal, pos_cur = pos_cat[:n], pos_cat[n:]
            jac = jac_cat[n:]
            dcpc_all = np.atleast_2d(
                bridge_dcpc(pos_goal, pos_cur, jac, fix_order=self.bridge_flags.fix_dcpc_order)
            )
            pg_all = np.atleast_2d(projected_gravity_xyzw(root_quat))
            try:
                sensor = self.scene["mid360"]
            except KeyError:
                sensor = None
            hits = None
            if sensor is not None:
                try:
                    h = as_tensor(sensor.data.ray_hits_w).detach().cpu().numpy()
                    if h.ndim == 3 and h.shape[1] == l2d.V * l2d.H:
                        hits = h
                except Exception:  # noqa: BLE001
                    hits = None
            scan = None
            if hits is not None:
                scan = self._project_depth(hits, root_pos, root_quat)
                scan = self._mask_depth_batch(scan, q_all)

            updates = (
                self._leg_scheduler.updates_for_step()
                if self.bridge_flags.leg_rate_50hz
                else 1
            )
            if updates <= 0:
                if self._last_leg_targets is not None:
                    return self._last_leg_targets
                return torch.as_tensor(
                    np.tile(self._bleg_default_leg, (n, 1))
                    if getattr(self, "_bleg_ready", False)
                    else np.tile(
                        np.array([self._default_joint_pos[k] for k in je.JOINT_ORDER]),
                        (n, 1),
                    ),
                    device=self.device,
                    dtype=torch.float32,
                )
            cmd = np.asarray(base_velocity)
            targets = None
            for _ in range(updates):
                self._leg_tick += 1
                if self.bridge_flags.leg_rate_50hz:
                    tick = self._leg_tick - 1
                else:
                    tick = int(self.common_step_counter)
                if scan is not None:
                    if self.bridge_flags.leg_rate_50hz:
                        depth_all = self._push_depth_scan(scan, tick)
                    else:
                        depth_all = self._push_depth_scan(
                            scan,
                            tick,
                            force_publish=(int(self.common_step_counter) % int(l2d.UPDATE_FREQ) == 0),
                        )
                else:
                    depth_all = self._depth_latest
                if getattr(self, "_bleg_ready", False):
                    depth_stack = (
                        self._bleg_depth_train.stack()
                        if self.bridge_flags.depth_delay
                        else None
                    )
                    targets = self._batched_leg_targets(
                        q_all,
                        qd_all,
                        base_ang_vel,
                        pg_all,
                        cmd,
                        dcpc_all,
                        depth_all,
                        depth_stack=depth_stack,
                    )
                else:
                    out = np.zeros((n, 12), dtype=np.float32)
                    for i in range(n):
                        leg_pos = {
                            name: float(q_all[i, j])
                            for name, j in zip(je.JOINT_ORDER, self._leg_ids_np)
                        }
                        leg_vel = {
                            name: float(qd_all[i, j])
                            for name, j in zip(je.JOINT_ORDER, self._leg_ids_np)
                        }
                        arm_pos = {
                            name: float(q_all[i, j])
                            for name, j in zip(je.ARM_JOINT_NAMES, self._arm_ids_np)
                        }
                        arm_vel = {
                            name: float(qd_all[i, j])
                            for name, j in zip(je.ARM_JOINT_NAMES, self._arm_ids_np)
                        }
                        obs = leg_observation(
                            base_ang_vel=base_ang_vel[i],
                            projected_gravity=pg_all[i],
                            command_xyz=cmd[i],
                            leg_pos=leg_pos,
                            leg_vel=leg_vel,
                            arm_pos=arm_pos,
                            arm_vel=arm_vel,
                            dcpc=dcpc_all[i],
                            depth=depth_all[i],
                        )
                        out[i] = self.leg_bridge.act(i, obs)["joint_targets_array"]
                    targets = torch.as_tensor(out, device=self.device, dtype=torch.float32)
            self._last_leg_targets = targets
            return targets

        def _batched_leg_targets(
            self,
            q_all,
            qd_all,
            base_ang_vel,
            pg_all,
            command,
            dcpc_all,
            depth_all,
            *,
            depth_stack=None,
        ):
            """Vectorized JEPLO v2 deploy policy (dynamic-batch actor ONNX + threaded encoder)."""
            n = self.num_envs
            sc = self._bleg_scales
            clip = self._bleg_clip
            leg_q = q_all[:, self._leg_ids_np]
            leg_vel = qd_all[:, self._leg_ids_np]
            arm_q = q_all[:, self._arm_ids_np]
            arm_vel = qd_all[:, self._arm_ids_np]
            frame = np.concatenate(
                [
                    np.asarray(base_ang_vel, dtype=np.float32) * float(sc["ang_vel"]),
                    np.asarray(pg_all, dtype=np.float32) * float(sc["gravity"]),
                    np.stack(
                        [
                            command[:, 0] * float(sc["lin_cmd"]),
                            command[:, 1] * float(sc["lin_cmd"]),
                            command[:, 2] * float(sc["ang_cmd"]),
                        ],
                        axis=1,
                    ).astype(np.float32),
                    (leg_q - self._bleg_default_leg[None, :]) * float(sc["joint_pos"]),
                    leg_vel * float(sc["joint_vel"]),
                    self._bleg_last_action * float(sc["action"]),
                    arm_q - self._bleg_default_arm[None, :],
                    arm_vel,
                    np.asarray(dcpc_all, dtype=np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            np.clip(frame, -clip, clip, out=frame)
            if not np.isfinite(frame).all():
                raise FloatingPointError("JEPLO proprioceptive frame has a non-finite value")
            self._bleg_hist[:, 1:, :] = self._bleg_hist[:, :-1, :]
            self._bleg_hist[:, 0, :] = frame
            hist = self._bleg_hist.reshape(n, -1)
            est_ids = np.flatnonzero(self._bleg_step % self._bleg_estimator_every == 0)
            if est_ids.size:
                if depth_stack is not None:
                    ds = np.asarray(depth_stack, dtype=np.float32)
                else:
                    d = np.asarray(depth_all, dtype=np.float32)
                    ds = self._bleg_depth_stack
                    unseen = ~self._bleg_enc_seen[est_ids]
                    ds[est_ids, 0] = ds[est_ids, 1]
                    ds[est_ids, 1] = d[est_ids]
                    first = est_ids[unseen]
                    if first.size:
                        ds[first, 0] = d[first]
                        self._bleg_enc_seen[first] = True
                if ds.shape[0] != n:
                    raise ValueError(f"leg depth stack batch {ds.shape[0]} != num_envs {n}")
                est_pairs = [
                    (i, leg_encoder_feed(hist, ds, self._bleg_hidden, i))
                    for i in est_ids.tolist()
                ]

                def _enc_one(pair):
                    i, feed = pair
                    return i, self._bleg_encoder.run(None, feed)

                for i, out in self._bleg_pool.map(_enc_one, est_pairs):
                    feat = np.asarray(out[0], dtype=np.float32).reshape(1, -1)
                    hid = np.asarray(out[1], dtype=np.float32).reshape(1, -1)
                    if not (np.isfinite(feat).all() and np.isfinite(hid).all()):
                        raise FloatingPointError("JEPLO sensor estimator returned non-finite output")
                    self._bleg_feature[i] = feat[0]
                    self._bleg_hidden[i] = hid[0]
            (raw_actions,) = self._bleg_actor.run(
                None,
                {
                    "proprio_hist": np.ascontiguousarray(hist, dtype=np.float32),
                    "high_feat": np.ascontiguousarray(self._bleg_feature, dtype=np.float32),
                },
            )
            actions = np.asarray(raw_actions, dtype=np.float32).reshape(n, 12)
            if not np.isfinite(actions).all():
                raise FloatingPointError("JEPLO actor returned non-finite actions")
            actions = np.clip(actions, -clip, clip).astype(np.float32)
            self._bleg_last_action = actions
            self._bleg_step += 1
            targets = self._bleg_default_leg[None, :] + self._bleg_action_scale * actions
            return torch.as_tensor(targets, device=self.device, dtype=torch.float32)

        def _apply_snapshot(self, env_id: int, snapshot: Mapping[str, Any]) -> None:
            """Apply a staged-reset snapshot to one env (Lab 3.0 ``*_index`` write API)."""
            ids = torch.tensor([int(env_id)], device=self.device, dtype=torch.long)
            root = torch.as_tensor(
                snapshot["robot_root_state"], device=self.device, dtype=torch.float32
            ).reshape(1, -1)
            self.robot.write_root_pose_to_sim_index(root_pose=root[:, :7], env_ids=ids)
            self.robot.write_root_velocity_to_sim_index(root_velocity=root[:, 7:13], env_ids=ids)
            self.robot.write_joint_position_to_sim_index(
                position=torch.as_tensor(
                    snapshot["robot_joint_pos"], device=self.device, dtype=torch.float32
                ).reshape(1, -1),
                env_ids=ids,
            )
            self.robot.write_joint_velocity_to_sim_index(
                velocity=torch.as_tensor(
                    snapshot["robot_joint_vel"], device=self.device, dtype=torch.float32
                ).reshape(1, -1),
                env_ids=ids,
            )
            self.cabinet.write_joint_position_to_sim_index(
                position=torch.as_tensor(
                    snapshot["cabinet_joint_pos"], device=self.device, dtype=torch.float32
                ).reshape(1, -1),
                env_ids=ids,
            )
            self.cabinet.write_joint_velocity_to_sim_index(
                velocity=torch.as_tensor(
                    snapshot["cabinet_joint_vel"], device=self.device, dtype=torch.float32
                ).reshape(1, -1),
                env_ids=ids,
            )
            self.scene.write_data_to_sim()
            self.sim.forward()
            self.scene.update(dt=self.physics_dt)

        def _reset_idx(self, env_ids):
            if isinstance(env_ids, slice):
                ids = np.arange(self.num_envs, dtype=np.int64)
            else:
                ids = np.asarray(torch.as_tensor(env_ids).detach().cpu().numpy(), dtype=np.int64)
            decisions: list[tuple[int, str | None, dict[str, Any] | None]] = []
            if ids.size:
                frac = self._joint_fraction_numpy(ids)
                flags = self._state_flags(ids)
                self.metrics.update(
                    frac,
                    ee_at_handle=flags["ee_at_handle"],
                    grasp_acquired=flags["grasp_acquired"],
                    unlatched=flags["unlatched"],
                    env_ids=ids,
                )
                self.metrics.end_episodes(ids)
                self._resets_total += int(ids.size)
                if self.staged_hook is not None:
                    decisions = self.staged_hook.decide_reset(ids)
            super()._reset_idx(env_ids)
            if self.leg_bridge is not None:
                self.leg_bridge.reset(ids)
                if len(ids):
                    self._depth_hist[ids] = 1.0
                    self._depth_latest[ids] = 1.0
                    if getattr(self, "_bleg_ready", False):
                        self._bleg_hist[ids] = 0.0
                        self._bleg_depth_stack[ids] = 0.0
                        self._bleg_enc_seen[ids] = False
                        self._bleg_feature[ids] = 0.0
                        self._bleg_hidden[ids] = 0.0
                        self._bleg_last_action[ids] = 0.0
                        self._bleg_step[ids] = 0
                    if self._bleg_depth_train is not None:
                        self._bleg_depth_train.reset(ids)
                    if self._last_leg_targets is not None and getattr(self, "_bleg_ready", False):
                        self._last_leg_targets[ids] = torch.as_tensor(
                            self._bleg_default_leg, device=self.device, dtype=torch.float32
                        )
                    if self._arm_rate_limiter is not None and self._arm_ids is not None:
                        self._arm_rate_limiter.reset(
                            ids,
                            initial=np.array(
                                [self._default_arm_pos[n] for n in self._arm_names_list],
                                dtype=np.float64,
                            ),
                        )
            self._last_gripper_closed[ids] = False
            for env_id, _stage, snap in decisions:
                if snap is None:
                    continue
                self._apply_snapshot(int(env_id), snap)

        def step(self, action):
            _prof_on = bool(os.environ.get("TEACHER_PROFILE"))
            _t0 = None
            if _prof_on:
                import time as _time

                _t0 = _time.perf_counter()
            actions = torch.as_tensor(action, device=self.device, dtype=torch.float32)
            if actions.ndim != 2 or actions.shape[-1] != TEACHER_ACTION_DIM:
                raise ValueError(
                    f"teacher action must be (num_envs, {TEACHER_ACTION_DIM}), "
                    f"got {tuple(actions.shape)}"
                )
            arm_gripper = actions[:, :ARM_GRIPPER_ACTION_DIM]
            # Pinned base holds zero; zero-command free-base eval also holds zero because the
            # pinned-trained teacher policy's 3 base action dims are ungrounded (no nav command).
            base_vel = effective_base_velocity_command(
                actions[:, ARM_GRIPPER_ACTION_DIM:].detach().cpu().numpy(),
                pin_base=self._arm_only_fixed_base,
                hold_base_velocity_zero=self._hold_base_velocity_zero,
                commands=self._commands,
            )
            self._last_base_velocity = np.asarray(base_vel, dtype=np.float64).copy()
            cmd = self.command_manager.get_term("base_velocity")
            cmd.vel_command_b.copy_(
                torch.as_tensor(base_vel, device=self.device, dtype=cmd.vel_command_b.dtype)
            )
            if hasattr(cmd, "time_left_b"):
                cmd.time_left_b.fill_(1e9)  # policy drives base velocity; keep resampler quiet
            self._last_gripper_closed = (arm_gripper[:, 6] < 0.0).detach().cpu().numpy()
            arm_apply = arm_gripper
            if self._arm_rate_limiter is not None:
                limited = self._arm_rate_limiter.step(
                    arm_gripper[:, :6].detach().cpu().numpy().astype(np.float64)
                )
                arm_apply = torch.cat(
                    [
                        torch.as_tensor(
                            limited, device=arm_gripper.device, dtype=arm_gripper.dtype
                        ).reshape(self.num_envs, 6),
                        arm_gripper[:, 6:7],
                    ],
                    dim=-1,
                )
            if self.leg_bridge is not None:
                targets = self._leg_targets(
                    arm_apply[:, :6], base_vel, raw_arm_goal=arm_gripper[:, :6]
                )
                if hasattr(self.robot, "set_joint_position_target_index"):
                    self.robot.set_joint_position_target_index(
                        target=targets, joint_ids=self._leg_ids_t
                    )
                else:
                    self.robot.set_joint_position_target(
                        targets, joint_ids=[int(i) for i in self._leg_ids]
                    )
            _t1 = None
            if _prof_on:
                _t1 = _time.perf_counter()
            obs, rew, terminated, truncated, extras = super().step(arm_apply)
            if self._free_base_obs_mode == "pinned_distribution" and not self._arm_only_fixed_base:
                projected = pinned_distribution_policy_obs(
                    obs["policy"] if hasattr(obs, "keys") and "policy" in obs else obs,
                    self._obs_leg_joint_ids,
                    num_joints=int(self.robot.num_joints),
                )
                if hasattr(obs, "keys") and "policy" in obs:
                    if hasattr(obs, "clone"):
                        obs = obs.clone()
                    elif hasattr(obs, "copy"):
                        obs = obs.copy()
                    else:
                        obs = dict(obs)
                    obs["policy"] = projected
                else:
                    obs = projected
            _t2 = _time.perf_counter() if _prof_on else None
            frac = self._joint_fraction_numpy()
            flags = self._state_flags()
            self.metrics.update(
                frac,
                ee_at_handle=flags["ee_at_handle"],
                grasp_acquired=flags["grasp_acquired"],
                unlatched=flags["unlatched"],
            )
            if self.staged_hook is not None:
                self.staged_hook.on_step(
                    self._prev_stage_idx,
                    self.metrics.stage_idx,
                    lambda i: self._snapshot(int(i)),
                    step_counter=int(self.common_step_counter),
                )
            self._prev_stage_idx = self.metrics.stage_idx.copy()
            if _prof_on:
                _t3 = _time.perf_counter()
                pr = getattr(self, "_prof_acc", None)
                if pr is None:
                    pr = self._prof_acc = {"leg": 0.0, "super": 0.0, "post": 0.0, "steps": 0, "leg_parts": {}}
                pr["leg"] += _t1 - _t0
                pr["super"] += _t2 - _t1
                pr["post"] += _t3 - _t2
                pr["steps"] += 1
                if pr["steps"] % 96 == 0:
                    print(
                        f"[PROFILE] steps={pr['steps']} leg={pr['leg']:.2f} super={pr['super']:.2f} "
                        f"post={pr['post']:.2f} leg_parts={ {k: round(v,2) for k,v in pr['leg_parts'].items()} }",
                        flush=True,
                    )
                    pr["leg"] = pr["super"] = pr["post"] = 0.0
                    pr["leg_parts"] = {}
            return obs, rew, terminated, truncated, extras

        def metrics_payload(
            self,
            *,
            iteration: int,
            total_iterations: int,
            wall_clock_s: float,
            iterations_per_sec: float | None,
            status: str = "MEASURED",
            leg_models: str | None = None,
            checkpoint_dir: str | None = None,
            extra: Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            placeholders = reward_weights_placeholders()
            defaults = (
                self.staged_hook.default_reset_count
                if self.staged_hook is not None
                else self._default_reset_count
            )
            stages = (
                self.staged_hook.stage_counts()
                if self.staged_hook is not None
                else self.buffer.stage_counts()
            )
            return build_metrics_payload(
                status=status,
                task=self.task_key,
                iteration=iteration,
                total_iterations=total_iterations,
                wall_clock_s=wall_clock_s,
                iterations_per_sec=iterations_per_sec,
                tracker_snapshot=self.metrics.snapshot(),
                buffer_stage_counts=stages,
                default_reset_count=defaults,
                resets_total=self._resets_total,
                reward_weights_ready=not placeholders,
                leg_models=leg_models if leg_models is not None else self.leg_models,
                checkpoint_dir=checkpoint_dir,
                extra={
                    "reward_weights_placeholders": placeholders,
                    "action_dim": TEACHER_ACTION_DIM,
                    "interface": "structured_arm_rollpitch",
                    "staged_reset_hook": self.staged_hook is not None,
                    "frozen_leg_bridge": self.leg_bridge is not None,
                    "leg_support": dict(self._leg_support),
                    "recipe": dict(self._recipe),
                    "recipe_label": self._recipe["label"],
                    "switches": dict(self._switches),
                    **(dict(extra) if extra else {}),
                },
            )

else:

    class ArticulatedOpenTeacherEnv:  # type: ignore[no-redef]
        """Isaac Lab unavailable: the real class is defined when isaaclab is importable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "ArticulatedOpenTeacherEnv requires Isaac Lab (run Box E on the GPU box; "
                "use --dry_run for the CPU path)"
            )


__all__ = [
    "ARM_GRIPPER_ACTION_DIM",
    "BASE_VELOCITY_ACTION_DIM",
    "DEFAULT_HANDLE_DISTANCE_M",
    "TEACHER_ACTION_DIM",
    "ArticulatedOpenTeacherEnv",
    "StagedResetHook",
    "effective_base_velocity_command",
    "grasp_acquired_flags",
    "leg_encoder_feed",
    "leg_support_plan",
    "pinned_distribution_policy_obs",
    "reward_weight_sum",
    "reward_weights_placeholders",
    "sanitize_base_velocity",
    "snapshot_from_arrays",
    "split_teacher_action",
    "success_parameters_for_tracker",
]
