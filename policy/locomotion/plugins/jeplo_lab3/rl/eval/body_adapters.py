# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""JEPLO v2.1 leg policy + arm IK behind the whole-body body protocol (18 joint targets).

Legs: v2.1 policy + frozen JEPA estimator, reading the first 62 columns of each 77-column history
frame of the whole-body observation. Arm: one Lab-DLS IK step toward the hand target recovered
from the current frame's hand block (target = FK(q_arm) + hand_pos_err, rotation = FK @ R_rel).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_BASE_PATH = None
for _candidate in (
    Path(__file__).resolve().parents[4] / "bodies" / "base.py",
    Path(__file__).resolve().parents[6] / "policy/locomotion/bodies/base.py",
):
    if _candidate.is_file():
        _BASE_PATH = _candidate
        break
if _BASE_PATH is None:
    raise ImportError("cannot locate policy/locomotion/bodies/base.py from body_adapters.py")


def _load_base(path: Path):
    name = "_whole_body_bodies_base"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


_body_base = _load_base(_BASE_PATH)
DEFAULT_LAMBDA = 0.01


class JeploV21Body(_body_base.BodyBackend):
    card_name = "go2_arx5_locomotion_v2_1"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._policy = None
        self._estimator = None
        self._interval = 5
        self._layout = None
        self._base_layout = None
        self._wb_layout = None
        self._depth_shape = (2, 25, 60)
        self._num_envs = 0
        self._hidden = None
        self._sensor_latent = None
        self._step = 0
        self._leg_offset = None
        self._leg_scale = None
        self._arm_low = None
        self._arm_high = None
        self._pending_reset: set[int] | None = None

    def _ensure_loaded(self) -> None:
        import torch

        if self._loaded:
            return
        common = _body_base.body_common()
        card = self.card
        device = self.device
        mapping = common.action_mapping()
        self._leg_offset = torch.as_tensor(mapping["offset"][:12], dtype=torch.float32, device=device)
        self._leg_scale = torch.as_tensor(mapping["scale"][:12], dtype=torch.float32, device=device)
        self._arm_low = torch.as_tensor(mapping["arm_soft_low"], dtype=torch.float32, device=device)
        self._arm_high = torch.as_tensor(mapping["arm_soft_high"], dtype=torch.float32, device=device)

        from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout
        from policy.locomotion.plugins.jeplo_lab3.rl.actor_critic_teacher_cts import (
            ActorCriticTeacherCTS,
        )
        from policy.locomotion.plugins.jeplo_lab3.rl.eval import (
            eval_jeplo_lab3 as jeplo_eval,
        )
        from policy.locomotion.plugins.jeplo_lab3.rl.jepa_estimator_sensor_ss import (
            JepaEstimatorSensorSS,
        )

        base_layout = arm_aware_layout()
        wb_layout = common.whole_body_layout()[1]
        if int(base_layout.history_length) != int(wb_layout.history_length):
            raise ValueError(
                f"v2.1 history {base_layout.history_length} != whole-body history {wb_layout.history_length}"
            )
        cfg = jeplo_eval._CONFIG.load_config()
        cfg["observation"]["arm_aware"] = True
        self._interval = int(cfg["estimator"]["update_interval"])
        est_cfg = cfg["estimator"]
        if self.random_init:
            policy_cfg = cfg["policy"]
            policy = ActorCriticTeacherCTS(
                num_actions=12,
                layout=base_layout,
                jepa_feature_dim=int(policy_cfg["jepa_feature_dim"]),
                actor_hidden_dims=tuple(int(v) for v in policy_cfg["actor_hidden_dims"]),
                critic_hidden_dims=tuple(int(v) for v in policy_cfg["critic_hidden_dims"]),
                init_noise_std=float(policy_cfg["init_noise_std"]),
            )
            estimator = JepaEstimatorSensorSS(
                temporal_steps=base_layout.history_length,
                num_one_step_obs=base_layout.frame_dim,
                prop_hist_dim=base_layout.proprio_hist_dim,
                num_depth_channels=int(est_cfg["num_depth_channels"]),
                action_hist_dim=12 * self._interval,
                sigreg_num_slices=int(est_cfg["sigreg_num_slices"]),
                sigreg_coef=float(est_cfg["sigreg_coef"]),
            )
            policy.to(device).eval()
            estimator.to(device).eval()
        else:
            checkpoint = self._checkpoint or card["checkpoint_path"]
            ckpt_path = Path(checkpoint)
            if not ckpt_path.is_absolute():
                ckpt_path = common.REPO_ROOT / ckpt_path
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"v2.1 checkpoint not found: {ckpt_path}. Pass --checkpoint or --random-init."
                )
            policy, estimator, self._interval = jeplo_eval._load_jepo_policy(
                str(ckpt_path), base_layout, cfg, device
            )
        for module in (policy, estimator):
            for param in module.parameters():
                param.requires_grad_(False)
        if estimator is not None and getattr(estimator, "optimizer", None) is not None:
            del estimator.optimizer
            estimator.optimizer = None
        self._policy = policy
        self._estimator = estimator
        self._layout = base_layout
        self._base_layout = base_layout
        self._wb_layout = wb_layout
        self._depth_shape = tuple(int(v) for v in estimator.get_depth_shape())
        self._loaded = True

    def _ensure_state(self, num_envs: int) -> None:
        import torch

        if self._hidden is not None and num_envs == self._num_envs:
            return
        self._num_envs = int(num_envs)
        device = self.device
        self._hidden = torch.zeros(self._num_envs, self._estimator.get_hidden_dim(), device=device)
        self._sensor_latent = torch.zeros(
            self._num_envs, self._estimator.get_feature_dim(), device=device
        )
        if self._pending_reset:
            ids = [i for i in self._pending_reset if 0 <= i < self._num_envs]
            if ids:
                idx = torch.tensor(ids, device=device, dtype=torch.long)
                self._hidden[idx] = 0.0
                self._sensor_latent[idx] = 0.0
            self._pending_reset = None

    def _prepare_depth(self, depth: Any, num_envs: int, torch):
        device = self.device
        shape = tuple(self._depth_shape)
        if depth is None:
            return torch.zeros((num_envs,) + shape, device=device, dtype=torch.float32)
        arr = torch.as_tensor(depth, dtype=torch.float32, device=device)
        if arr.shape[0] == 1 and num_envs > 1:
            arr = arr.expand(num_envs, *arr.shape[1:])
        if tuple(arr.shape[1:]) == shape:
            return arr
        if len(shape) == 3 and shape[0] == 2 and tuple(arr.shape[1:]) == shape[1:]:
            return arr.unsqueeze(1).repeat(1, 2, 1, 1)
        raise ValueError(f"depth shape {tuple(arr.shape)[1:]} != estimator depth shape {shape}")

    def _v21_policy_obs(self, whole_obs, torch):
        base = self._layout
        wb = self._wb_layout
        hist = int(wb.history_length)
        frame = int(wb.frame_dim)
        est_frame = int(base.frame_dim)
        frames = whole_obs[:, : hist * frame].reshape(whole_obs.shape[0], hist, frame)
        hist_part = frames[:, :, :est_frame].reshape(whole_obs.shape[0], hist * est_frame)
        h0, h1 = wb.obs_height_scan_range
        p0 = wb.obs_priv_range[0]
        c0 = wb.obs_critic_proprio_range[0]
        out = torch.cat(
            [
                hist_part,
                whole_obs[:, h0:h1],
                whole_obs[:, p0 : p0 + int(base.priv_dim)],
                whole_obs[:, c0 : c0 + int(base.critic_proprio_dim)],
            ],
            dim=-1,
        )
        if out.shape[-1] != int(base.observation_space):
            raise ValueError(f"v2.1 observation dim {out.shape[-1]} != {base.observation_space}")
        return out

    def _arm_ik_targets(self, whole_obs, torch):
        """One Lab-DLS step from the current frame's arm joints toward the hand-block target."""
        from policy.locomotion.tasks.arm_aware_v2 import torch_ops
        from policy.locomotion.tasks.arm_aware_v2.arm_kinematics import (
            JOINT_LOWER,
            JOINT_UPPER,
        )

        frame = whole_obs[:, : int(self._wb_layout.frame_dim)]
        q_cur = frame[:, 45:51]
        hand_pos_err = frame[:, 62:65]
        rot_err = frame[:, 65:71]
        pos_cur, rot_cur = torch_ops.forward_kinematics(q_cur)
        target_pos = pos_cur + hand_pos_err
        # Rebuild the relative rotation from its first two columns (the 6D hand_rot_err).
        e0 = rot_err[:, 0:3]
        e1 = rot_err[:, 3:6]
        e2 = torch.cross(e0, e1, dim=-1)
        e2 = e2 / torch.linalg.norm(e2, dim=-1, keepdim=True).clamp_min(1e-8)
        rel = torch.stack([e0, e1, e2], dim=-1)
        target_rot = rot_cur @ rel
        jac = torch_ops.geometric_jacobian(q_cur)
        delta_rot = torch_ops.rotation_matrix_to_axis_angle(target_rot @ rot_cur.transpose(-1, -2))
        err = torch.cat([target_pos - pos_cur, delta_rot], dim=-1)
        jt = jac.transpose(-1, -2)
        gram = jac @ jt + (DEFAULT_LAMBDA**2) * torch.eye(6, device=jac.device, dtype=jac.dtype)
        dq = torch.matmul(jt, torch.linalg.solve(gram, err.unsqueeze(-1))).squeeze(-1)
        lower = torch.as_tensor(JOINT_LOWER, device=q_cur.device, dtype=q_cur.dtype)
        upper = torch.as_tensor(JOINT_UPPER, device=q_cur.device, dtype=q_cur.dtype)
        q_target = torch.minimum(torch.maximum(q_cur + dq, lower), upper)
        return torch.minimum(torch.maximum(q_target, self._arm_low), self._arm_high)

    def reset(self, env_ids: Any = None) -> None:
        if not self._loaded:
            if env_ids is None:
                self._pending_reset = None
            else:
                ids = [int(v) for v in (env_ids.tolist() if hasattr(env_ids, "tolist") else env_ids)]
                self._pending_reset = set(ids) if self._pending_reset is None else self._pending_reset | set(ids)
            return
        if self._hidden is None:
            return
        import torch

        device = self.device
        if env_ids is None:
            self._hidden.zero_()
            self._sensor_latent.zero_()
            return
        ids = env_ids.tolist() if hasattr(env_ids, "tolist") else list(env_ids)
        if ids:
            idx = torch.tensor([int(i) for i in ids], device=device, dtype=torch.long)
            self._hidden[idx] = 0.0
            self._sensor_latent[idx] = 0.0

    def act(self, obs: Any, command: Any) -> Any:
        import torch

        if not self._loaded:
            self._ensure_loaded()
        policy_obs, depth = _body_base.split_observation(obs)
        policy_obs = torch.as_tensor(policy_obs, dtype=torch.float32, device=self.device)
        if policy_obs.ndim != 2 or policy_obs.shape[1] != int(self._wb_layout.total_obs_dim):
            raise ValueError(
                f"observation dim {tuple(policy_obs.shape)} != whole-body layout {self._wb_layout.total_obs_dim}"
            )
        num_envs = policy_obs.shape[0]
        self._ensure_state(num_envs)
        with torch.no_grad():
            v21_obs = self._v21_policy_obs(policy_obs, torch)
            prop_hist = self._policy.extract_student_proprio_hist(v21_obs)
            if self._step % self._interval == 0:
                depth_t = self._prepare_depth(depth, num_envs, torch)
                feature, hidden = self._estimator(
                    prop_hist=prop_hist, depth_stack=depth_t, hidden=self._hidden
                )
                self._sensor_latent = feature
                self._hidden = hidden
            student_latent = self._policy.student_encoder(prop_hist, self._sensor_latent)
            current_proprio = prop_hist[..., : self._policy.student_proprio_dim]
            leg_actions = self._policy.actor(torch.cat([current_proprio, student_latent], dim=-1))
            self._step += 1
            leg_targets = self._leg_offset + self._leg_scale * leg_actions
            arm_targets = self._arm_ik_targets(policy_obs, torch)
        return torch.cat([leg_targets, arm_targets], dim=-1)


__all__ = ["JeploV21Body"]
