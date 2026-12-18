"""Isaac Lab 3.0 reward terms for articulated_open stage-conditioned teacher rewards.

A single ``StageGatedRewardTerm`` tree per ``teacher.yaml`` stage weight: the reward manager builds
one ``RewTerm`` per (stage, term) with ``func=StageGatedRewardTerm`` and params naming the term and
its stage index. Each call updates a shared per-env torch ``StageRewardState`` once per env step
(same monotonic stage machine and 33%-held-1s predicate start condition as the success term) and
returns the pure reward value (``rewards.py``) multiplied by ``stage_idx == stage_index``.

Status: **UNTESTED IN SIMULATOR**; the pure math is CPU-tested in ``rewards.py`` tests. Import-guarded
so the CPU laptop can import the module without isaaclab/torch.
"""

from __future__ import annotations

from typing import Any

from policy.manipulation.skills.articulated_open.env_cfg import required_hold_steps
from policy.manipulation.skills.articulated_open.rewards import (
    APPROACH_THRESHOLD_M,
    GRASP_THRESHOLD_M,
    torch_term_value,
)
from policy.manipulation.skills.articulated_open.stages import load_stage_machine

STATE_KEY = "_cerberus_articulated_open_reward_state"

try:
    import isaaclab  # noqa: F401

    _HAS_ISAACLAB = True
except ModuleNotFoundError:
    _HAS_ISAACLAB = False

if _HAS_ISAACLAB:
    import torch
    from isaaclab.managers import ManagerTermBase

    from common.cerberus_compat.isaac_data import as_tensor
    from common.cerberus_description.go2_arx5_spec import (
        GRIPPER_CLOSED_M,
        GRIPPER_JOINT_NAMES,
        GRIPPER_OPEN_M,
    )
    from policy.manipulation.skills.articulated_open.env_cfg import canonical_task

    class StageRewardState:
        """Torch per-env stage/predicate state shared by all stage reward terms of one env."""

        def __init__(
            self,
            env,
            *,
            task: str,
            open_threshold: float,
            hold_time_s: float,
            secondary_threshold: float,
            control_dt: float,
            handle_distance_m: float,
            push_or_hook_allowed: bool = False,
        ):
            self.task = canonical_task(str(task))
            self.machine = load_stage_machine(self.task)
            self.open_threshold = float(open_threshold)
            self.secondary_threshold = float(secondary_threshold)
            self.handle_distance_m = float(handle_distance_m)
            self.push_or_hook_allowed = bool(push_or_hook_allowed)
            self.hold_need = required_hold_steps(float(hold_time_s), float(control_dt))
            self.num_envs = int(env.num_envs)
            self.device = env.device
            target_joint = "drawer_top_joint" if self.task == "drawer" else "door_left_joint"
            cabinet = env.scene["cabinet"]
            ids, names = cabinet.find_joints([target_joint], preserve_order=True)
            if list(names) != [target_joint]:
                raise RuntimeError(
                    f"cabinet joint {target_joint!r} not found (got {list(names)})"
                )
            self._joint_id = int(ids[0])
            robot = env.scene["robot"]
            g_ids, g_names = robot.find_joints(
                list(GRIPPER_JOINT_NAMES), preserve_order=True
            )
            if list(g_names) != list(GRIPPER_JOINT_NAMES):
                raise RuntimeError(f"gripper joint order mismatch: {list(g_names)}")
            self._gripper_ids = torch.tensor(
                [int(i) for i in g_ids], dtype=torch.long, device=self.device
            )
            self.stage_idx = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            self.hold_steps = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
            self.seen_start = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self.start_ok = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self.predicate_satisfied = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self.fraction = torch.zeros(self.num_envs, device=self.device)
            self.distance = torch.zeros(self.num_envs, device=self.device)
            self.ee_at_handle = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self.grasp_acquired = torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            )
            self._last_counter: int | None = None
            self._ee_quat = None
            self._handle_quat = None
            self._handle_z = None
            self._left_z = None
            self._right_z = None
            self._gripper_q = None
            self._joint_vel = None

        def config(self) -> tuple:
            return (
                self.task,
                self.open_threshold,
                self.secondary_threshold,
                self.handle_distance_m,
                self.hold_need,
                bool(self.push_or_hook_allowed),
            )

        def reset(self, env_ids=None) -> None:
            if env_ids is None or isinstance(env_ids, slice):
                idx = slice(None)
            else:
                idx = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            self.stage_idx[idx] = 0
            self.hold_steps[idx] = 0
            self.seen_start[idx] = False
            self.start_ok[idx] = False
            self.predicate_satisfied[idx] = False

        def _condition(self, name: str, unlatch: torch.Tensor) -> torch.Tensor:
            if name == "always":
                return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            if name == "ee_at_handle":
                return self.ee_at_handle
            if name == "grasp_acquired":
                return self.grasp_acquired
            if name == "unlatched":
                return unlatch
            if name == "reached_open_fraction":
                return self.fraction >= self.open_threshold - 1e-12
            raise ValueError(f"unknown stage entry condition {name!r}")

        def update(self, env) -> None:
            counter = int(env.common_step_counter)
            if self._last_counter == counter:
                return
            self._last_counter = counter
            # Function reward terms are not called by RewardManager.reset(); reset rows whose
            # new episode is on its first step (episode_length_buf increments before reward compute).
            fresh = env.episode_length_buf <= 1
            if bool(fresh.any()):
                self.stage_idx = torch.where(
                    fresh, torch.zeros_like(self.stage_idx), self.stage_idx
                )
                self.hold_steps = torch.where(
                    fresh, torch.zeros_like(self.hold_steps), self.hold_steps
                )
                self.seen_start = torch.where(
                    fresh, torch.zeros_like(self.seen_start), self.seen_start
                )
                self.start_ok = torch.where(
                    fresh, torch.zeros_like(self.start_ok), self.start_ok
                )
                self.predicate_satisfied = torch.where(
                    fresh,
                    torch.zeros_like(self.predicate_satisfied),
                    self.predicate_satisfied,
                )
            cabinet = env.scene["cabinet"]
            robot = env.scene["robot"]
            ee_frame = env.scene["ee_frame"]
            cab_frame = env.scene["cabinet_frame"]

            q = as_tensor(cabinet.data.joint_pos)[:, self._joint_id]
            limits = as_tensor(cabinet.data.joint_pos_limits)[:, self._joint_id, :]
            lower, upper = limits[:, 0], limits[:, 1]
            span = torch.clamp(upper - lower, min=1e-6)
            self.fraction = (q - lower) / span
            ee_pos = as_tensor(ee_frame.data.target_pos_w)[:, 0, :]
            handle_pos = as_tensor(cab_frame.data.target_pos_w)[:, 0, :]
            self.distance = torch.linalg.norm(handle_pos - ee_pos, dim=-1)
            self._handle_z = handle_pos[:, 2]
            self._gripper_q = as_tensor(robot.data.joint_pos)[:, self._gripper_ids]
            midpoint = 0.5 * (GRIPPER_OPEN_M + GRIPPER_CLOSED_M)
            gripper_closed = torch.mean(self._gripper_q, dim=-1) <= midpoint
            self.ee_at_handle = self.distance <= self.handle_distance_m
            # teacher.yaml curriculum.push_or_hook_allowed (easier labelled drawer curriculum):
            # treat ee_at_handle as grasp/contact acquired, allowing a push/hook without a closed gripper.
            if self.task == "drawer" and self.push_or_hook_allowed:
                self.grasp_acquired = self.ee_at_handle
            else:
                self.grasp_acquired = self.ee_at_handle & gripper_closed
            # INFERRED door proxy: no separate latch joint is wired; grasp stands in for unlatch.
            unlatch = self.grasp_acquired
            for next_idx in range(1, len(self.machine.stages)):
                cond_name = self.machine.stages[next_idx].entry_condition_name
                mask = (self.stage_idx == next_idx - 1) & self._condition(
                    cond_name, unlatch
                )
                self.stage_idx = torch.where(
                    mask,
                    torch.full_like(self.stage_idx, next_idx),
                    self.stage_idx,
                )
            newly = ~self.seen_start
            if bool(newly.any()):
                self.start_ok = torch.where(
                    newly, self.fraction < self.open_threshold - 1e-12, self.start_ok
                )
                self.seen_start = self.seen_start | newly
            above = (self.fraction >= self.open_threshold - 1e-12) & self.start_ok
            self.hold_steps = torch.where(
                above, self.hold_steps + 1, torch.zeros_like(self.hold_steps)
            )
            self.predicate_satisfied = self.hold_steps >= self.hold_need

            self._ee_quat = as_tensor(ee_frame.data.target_quat_w)[:, 0, :]
            self._handle_quat = as_tensor(cab_frame.data.target_quat_w)[:, 0, :]
            fingertips = as_tensor(ee_frame.data.target_pos_w)[:, 1:, :]
            if fingertips.shape[1] >= 2:
                self._left_z = fingertips[:, 0, 2]
                self._right_z = fingertips[:, 1, 2]
            else:
                zeros = torch.zeros_like(self.fraction)
                self._left_z = zeros
                self._right_z = zeros
            self._joint_vel = as_tensor(robot.data.joint_vel)

        def raw_value(self, term_name: str) -> torch.Tensor:
            if term_name == "approach_ee_handle":
                return torch_term_value(
                    term_name, {"distance": self.distance, "threshold": APPROACH_THRESHOLD_M}
                )
            if term_name == "align_ee_handle":
                from isaaclab.utils.math import matrix_from_quat

                ee_mat = matrix_from_quat(self._ee_quat)
                handle_mat = matrix_from_quat(self._handle_quat)
                return torch_term_value(
                    term_name,
                    {
                        "ee_x": ee_mat[..., 0],
                        "ee_z": ee_mat[..., 2],
                        "handle_x": handle_mat[..., 0],
                        "handle_y": handle_mat[..., 1],
                    },
                )
            if term_name == "align_grasp_around_handle":
                return torch_term_value(
                    term_name,
                    {
                        "handle_z": self._handle_z,
                        "left_z": self._left_z,
                        "right_z": self._right_z,
                    },
                )
            if term_name == "grasp_handle":
                return torch_term_value(
                    term_name,
                    {
                        "distance": self.distance,
                        "threshold": GRASP_THRESHOLD_M,
                        "gripper_joint_pos": self._gripper_q,
                        "open_joint_pos": GRIPPER_OPEN_M,
                    },
                )
            if term_name == "stage_progress":
                return torch_term_value(
                    term_name,
                    {"joint_fraction": self.fraction, "open_threshold": self.open_threshold},
                )
            if term_name == "joint_vel_l2":
                return torch_term_value(term_name, {"joint_vel": self._joint_vel})
            if term_name == "hold_bonus":
                return torch_term_value(
                    term_name,
                    {"joint_fraction": self.fraction, "open_threshold": self.open_threshold},
                )
            if term_name == "success_hold":
                return torch_term_value(
                    term_name, {"predicate_satisfied": self.predicate_satisfied}
                )
            if term_name == "unlatch_turn":
                return torch.where(
                    self.grasp_acquired,
                    torch.ones_like(self.fraction),
                    torch.zeros_like(self.fraction),
                )
            if term_name == "handle_contact_bonus":
                return torch_term_value(
                    term_name, {"grasp_acquired": self.grasp_acquired}
                )
            raise ValueError(f"unknown stage reward term {term_name!r}")

    def get_reward_state(env, params: dict[str, Any]) -> StageRewardState:
        key = (
            str(params["task"]),
            float(params["open_threshold"]),
            float(params["secondary_threshold"]),
            float(params["handle_distance_m"]),
            required_hold_steps(float(params["hold_time_s"]), float(params["control_dt"])),
            bool(params.get("push_or_hook_allowed", False)),
        )
        state = getattr(env, STATE_KEY, None)
        if state is None:
            state = StageRewardState(
                env,
                task=params["task"],
                open_threshold=params["open_threshold"],
                hold_time_s=params["hold_time_s"],
                secondary_threshold=params["secondary_threshold"],
                control_dt=params["control_dt"],
                handle_distance_m=params["handle_distance_m"],
                push_or_hook_allowed=bool(params.get("push_or_hook_allowed", False)),
            )
            setattr(env, STATE_KEY, state)
        elif state.config() != key:
            raise RuntimeError(f"stage reward state config mismatch: {state.config()} vs {key}")
        return state

    class StageGatedRewardTerm(ManagerTermBase):
        """Reward manager term: pure stage reward value multiplied by the stage gate."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)

        def reset(self, env_ids=None):
            state = getattr(self._env, STATE_KEY, None)
            if state is not None:
                state.reset(env_ids)

        def __call__(
            self,
            env,
            term_name: str,
            stage_index: int,
            task: str,
            open_threshold: float,
            hold_time_s: float,
            secondary_threshold: float,
            control_dt: float,
            handle_distance_m: float,
            push_or_hook_allowed: bool = False,
        ):
            state = get_reward_state(
                env,
                {
                    "task": task,
                    "open_threshold": open_threshold,
                    "hold_time_s": hold_time_s,
                    "secondary_threshold": secondary_threshold,
                    "control_dt": control_dt,
                    "handle_distance_m": handle_distance_m,
                    "push_or_hook_allowed": push_or_hook_allowed,
                },
            )
            state.update(env)
            raw = state.raw_value(str(term_name))
            gate = (state.stage_idx == int(stage_index)).to(raw.dtype)
            return raw * gate

else:

    def get_reward_state(env, params):  # type: ignore[no-redef]
        raise RuntimeError("stage reward terms require Isaac Lab (run on Box E)")

    class StageGatedRewardTerm:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("StageGatedRewardTerm requires Isaac Lab (run on Box E)")


__all__ = ["STATE_KEY", "StageGatedRewardTerm", "get_reward_state"]
