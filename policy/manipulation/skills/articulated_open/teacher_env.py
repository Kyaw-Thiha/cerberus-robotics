"""Teacher env for the articulated_open RL teacher (Box E): 10-D interface action, frozen leg
policy bridge, staged-reset buffer hook and per-stage/success metrics.

Interface action (``policy/interfaces/structured_arm_rollpitch.py``): 6 arm joint targets (absolute,
by joint name) + 1 binary gripper (negative closes, see Lab ``BinaryJointAction``) + 3 base velocity
commands. The arm/gripper dims go to the Lab action manager (7-D); base velocity is written into the
``base_velocity`` command term and consumed by the frozen arm-aware v2 leg policy, which sets the
12 Go2 leg joint targets. The stock ``env_cfg.py`` stays thin; this subclass is the teacher box
wrapper required by the runbook.

Status: **UNTESTED IN SIMULATOR** for the Isaac Lab class (CPU tests cover the pure helpers,
metrics tracker, staged-reset hook decisions and the leg bridge runner with fake ONNX sessions).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from policy.manipulation.skills.articulated_open.env_cfg import (
    canonical_task,
    load_base_velocity_commands,
    success_parameters,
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
DEFAULT_HANDLE_DISTANCE_M = 0.10  # INFERRED proximity threshold for ee_at_handle (not tuned)
SENSOR_OFFSET_POS = (0.275, 0.0, 0.148)
SENSOR_OFFSET_QUAT_XYZW_X180 = (1.0, 0.0, 0.0, 0.0)


# --- pure helpers (CPU-tested) ---------------------------------------------------------------------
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
        """mid360 ray caster attached to the robot base (same cfg as the Box A script)."""
        import sys
        from pathlib import Path

        plugin_root = Path(__file__).resolve().parents[5] / "policy/locomotion/plugins/jeplo_lab3"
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
        """10-D interface teacher env around the skill ``env_cfg`` (UNTESTED IN SIMULATOR)."""

        def __init__(
            self,
            cfg,
            *,
            leg_models: str | None = None,
            seed: int = 0,
            staged_reset: bool = True,
            handle_distance_m: float = DEFAULT_HANDLE_DISTANCE_M,
            experiment_tag: str = "",
        ):
            self._experiment_tag = str(experiment_tag)
            self._handle_distance_m = float(handle_distance_m)
            if leg_models is not None and getattr(cfg.scene, "mid360", None) is None:
                dt = float(getattr(cfg.sim, "dt", 0.01))
                decimation = int(getattr(cfg, "decimation", 1) or 1)
                cfg.scene.mid360 = _make_mid360_cfg(dt * decimation)
            self.leg_models = leg_models
            super().__init__(cfg=cfg)

            self.robot = self.scene["robot"]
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

                plugin_root = Path(__file__).resolve().parents[5] / "policy/locomotion/plugins/jeplo_lab3"
                if str(plugin_root) not in sys.path:
                    sys.path.insert(0, str(plugin_root))
                from deploy import jepa_encoder_infer as je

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
                default_q = (
                    np.asarray(as_tensor(self.robot.data.default_joint_pos))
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
                self.leg_bridge = FrozenLegBridge(
                    leg_models,
                    self.num_envs,
                    default_joint_pos=self._default_joint_pos,
                    arm_default_joint_pos=self._default_arm_pos,
                    seed=seed,
                )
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
            grasp = at_handle & closed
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
                    np.asarray(as_tensor(data.root_pos_w))[env_idx],
                    np.asarray(as_tensor(data.root_quat_w))[env_idx],
                    np.asarray(as_tensor(data.root_lin_vel_w))[env_idx],
                    np.asarray(as_tensor(data.root_ang_vel_w))[env_idx],
                ]
            )
            return snapshot_from_arrays(
                robot_root_state=root,
                robot_joint_pos=np.asarray(as_tensor(data.joint_pos))[env_idx],
                robot_joint_vel=np.asarray(as_tensor(data.joint_vel))[env_idx],
                cabinet_joint_pos=np.asarray(as_tensor(cab.joint_pos))[env_idx],
                cabinet_joint_vel=np.asarray(as_tensor(cab.joint_vel))[env_idx],
            )

        def _leg_targets(
            self, arm_goal: torch.Tensor, base_velocity: np.ndarray
        ) -> torch.Tensor:
            """Frozen leg policy inference for every env (per-env ONNX call; UNTESTED IN SIMULATOR)."""
            from deploy import jepa_encoder_infer as je
            from deploy.quat import projected_gravity_xyzw

            from policy.locomotion.tasks.arm_aware_v2 import arm_kinematics as kin
            from policy.locomotion.tasks.arm_aware_v2.dcpc import dcpc_message

            def _np(x):
                return np.asarray(as_tensor(x).detach().cpu().numpy(), dtype=np.float64)

            data = self.robot.data
            q_all = _np(data.joint_pos)
            qd_all = _np(data.joint_vel)
            root_quat = _np(data.root_quat_w)
            root_pos = _np(data.root_pos_w)
            ang_src = getattr(data, "root_com_ang_vel_b", None)
            if ang_src is None:
                ang_src = data.root_ang_vel_b
            base_ang_vel = _np(ang_src).astype(np.float32)
            goal_q = arm_goal.detach().cpu().numpy().astype(np.float64)
            try:
                sensor = self.scene["mid360"]
            except KeyError:
                sensor = None
            hits = _np(sensor.data.ray_hits_w) if sensor is not None else None
            targets = np.zeros((self.num_envs, 12), dtype=np.float32)
            for i in range(self.num_envs):
                depth = None
                if sensor is not None and hits is not None and hits.ndim == 3:
                    q = root_quat[i]
                    pos_s = root_pos[i] + _quat_rotate_xyzw(q, SENSOR_OFFSET_POS)
                    quat_s = _quat_mul_xyzw(q, SENSOR_OFFSET_QUAT_XYZW_X180)
                    depth = self.leg_bridge.update_depth(
                        i, hits[i], pos_s, quat_s, int(self.common_step_counter)
                    )
                else:
                    depth = self.leg_bridge.depth_image(i)
                leg_pos = {n: float(q_all[i, j]) for n, j in zip(je.JOINT_ORDER, self._leg_ids_np)}
                leg_vel = {n: float(qd_all[i, j]) for n, j in zip(je.JOINT_ORDER, self._leg_ids_np)}
                arm_pos = {n: float(q_all[i, j]) for n, j in zip(je.ARM_JOINT_NAMES, self._arm_ids_np)}
                arm_vel = {n: float(qd_all[i, j]) for n, j in zip(je.ARM_JOINT_NAMES, self._arm_ids_np)}
                q_arm = [arm_pos[n] for n in je.ARM_JOINT_NAMES]
                q_goal = [float(v) for v in goal_q[i]]
                pos_cur, _ = kin.forward_kinematics(q_arm)
                pos_goal, _ = kin.forward_kinematics(q_goal)
                jac = kin.geometric_jacobian(q_arm)
                dcpc = dcpc_message(pos_cur, pos_goal, jac)
                obs = leg_observation(
                    base_ang_vel=base_ang_vel[i],
                    projected_gravity=projected_gravity_xyzw(root_quat[i]),
                    command_xyz=base_velocity[i],
                    leg_pos=leg_pos,
                    leg_vel=leg_vel,
                    arm_pos=arm_pos,
                    arm_vel=arm_vel,
                    dcpc=dcpc,
                    depth=depth,
                )
                targets[i] = self.leg_bridge.act(i, obs)["joint_targets_array"]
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
            self._last_gripper_closed[ids] = False
            for env_id, _stage, snap in decisions:
                if snap is None:
                    continue
                self._apply_snapshot(int(env_id), snap)

        def step(self, action):
            actions = torch.as_tensor(action, device=self.device, dtype=torch.float32)
            if actions.ndim != 2 or actions.shape[-1] != TEACHER_ACTION_DIM:
                raise ValueError(
                    f"teacher action must be (num_envs, {TEACHER_ACTION_DIM}), "
                    f"got {tuple(actions.shape)}"
                )
            arm_gripper = actions[:, :ARM_GRIPPER_ACTION_DIM]
            base_vel = sanitize_base_velocity(
                actions[:, ARM_GRIPPER_ACTION_DIM:].detach().cpu().numpy(), self._commands
            )
            cmd = self.command_manager.get_term("base_velocity")
            cmd.vel_command_b.copy_(
                torch.as_tensor(base_vel, device=self.device, dtype=cmd.vel_command_b.dtype)
            )
            if hasattr(cmd, "time_left_b"):
                cmd.time_left_b.fill_(1e9)  # policy drives base velocity; keep resampler quiet
            self._last_gripper_closed = (arm_gripper[:, 6] < 0.0).detach().cpu().numpy()
            if self.leg_bridge is not None:
                targets = self._leg_targets(arm_gripper[:, :6], base_vel)
                if hasattr(self.robot, "set_joint_position_target_index"):
                    self.robot.set_joint_position_target_index(
                        target=targets, joint_ids=self._leg_ids_t
                    )
                else:
                    self.robot.set_joint_position_target(
                        targets, joint_ids=[int(i) for i in self._leg_ids]
                    )
            obs, rew, terminated, truncated, extras = super().step(arm_gripper)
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
                    **(dict(extra) if extra else {}),
                },
            )

    def _quat_rotate_xyzw(q, v):
        q = np.asarray(q, dtype=np.float64).reshape(4)
        v = np.asarray(v, dtype=np.float64).reshape(3)
        xyz = q[:3]
        w = q[3]
        t = 2.0 * np.cross(xyz, v)
        return v + w * t + np.cross(xyz, t)

    def _quat_mul_xyzw(a, b):
        ax, ay, az, aw = (float(v) for v in np.asarray(a, dtype=np.float64).reshape(4))
        bx, by, bz, bw = (float(v) for v in np.asarray(b, dtype=np.float64).reshape(4))
        return np.array(
            [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ],
            dtype=np.float64,
        )

else:

    class ArticulatedOpenTeacherEnv:  # type: ignore[no-redef]
        """Isaac Lab unavailable (CPU laptop): the real class is defined when isaaclab is importable."""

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
    "reward_weight_sum",
    "reward_weights_placeholders",
    "sanitize_base_velocity",
    "snapshot_from_arrays",
    "split_teacher_action",
    "success_parameters_for_tracker",
]
