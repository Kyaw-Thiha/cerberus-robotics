"""Joint-body v1 backbone: whole-body policy (18 actions) mapped to 18 joint position targets.

Loads the checkpoint (policy + frozen JEPA estimator) lazily; targets use the card action mapping, arm clipped to soft limits.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_BASE_PATH = Path(__file__).with_name("base.py")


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


class JointBodyV1(_body_base.BodyBackend):
    card_name = "go2_arx5_joint_body_v1"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if self._card_path is not None:
            self.card_name = Path(self._card_path).stem
        self._policy = None
        self._estimator = None
        self._network = None
        self._layout = None
        self._interval = 5
        self._depth_shape = (1, 25, 60)
        self._num_envs = 0
        self._hidden = None
        self._sensor_latent = None
        self._step = 0
        self._offset = None
        self._scale = None
        self._soft_low = None
        self._soft_high = None
        self._pending_reset: set[int] | None = None
        self.arm_gravity_compensation = False

    def _ensure_loaded(self) -> None:
        import torch
        import yaml

        if self._loaded:
            return
        common = _body_base.body_common()
        card = self.card
        mapping = common.action_mapping()
        device = self.device
        self._offset = torch.as_tensor(mapping["offset"], dtype=torch.float32, device=device)
        self._scale = torch.as_tensor(mapping["scale"], dtype=torch.float32, device=device)
        self._soft_low = torch.as_tensor(mapping["arm_soft_low"], dtype=torch.float32, device=device)
        self._soft_high = torch.as_tensor(mapping["arm_soft_high"], dtype=torch.float32, device=device)

        task_name = str(card.get("task_config", "joint_body_v1"))
        task_cfg = common.task_config(task_name)
        from common.cerberus_description.go2_arx5_spec import policy_arm_gravity_compensation

        self.arm_gravity_compensation = policy_arm_gravity_compensation(task_cfg)
        rl_path = common.REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3/configs" / f"whole_body_{task_name}.yaml"
        with open(rl_path, encoding="utf-8") as fh:
            rl_cfg = yaml.safe_load(fh)
        policy_cfg = rl_cfg.get("policy") or {}
        estimator_cfg = rl_cfg.get("estimator") or {}
        network = str((task_cfg.get("switches") or {}).get("network", policy_cfg.get("network", "jeplo_cts")))
        history_length = int((task_cfg.get("observation") or {}).get("history_length", 10))
        self._interval = int(estimator_cfg.get("update_interval", 5))

        from policy.locomotion.jeplo_layout.whole_body_layout import (
            ESTIMATOR_FRAME_DIM,
            joint_body_layout,
        )
        from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io
        from policy.locomotion.plugins.jeplo_lab3.rl.jepa_estimator_sensor_ss import (
            JepaEstimatorSensorSS,
        )
        from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_policy import (
            LEG_ACTIONS,
            build_whole_body_policy,
        )

        layout = joint_body_layout(history_length=history_length)
        policy = build_whole_body_policy(network, layout, policy_cfg)
        estimator = None
        if network == "jeplo_cts" and self._policy_path == "student":
            estimator = JepaEstimatorSensorSS(
                temporal_steps=history_length,
                num_one_step_obs=ESTIMATOR_FRAME_DIM,
                prop_hist_dim=ESTIMATOR_FRAME_DIM * history_length,
                num_depth_channels=int(estimator_cfg.get("num_depth_channels", 2)),
                action_hist_dim=LEG_ACTIONS * self._interval,
                activation=str(estimator_cfg.get("activation", "elu")),
                sigreg_num_slices=int(estimator_cfg.get("sigreg_num_slices", 512)),
                sigreg_coef=float(estimator_cfg.get("sigreg_coef", 0.1)),
            )
            self._depth_shape = tuple(int(v) for v in estimator.get_depth_shape())
        if not self.random_init:
            checkpoint = self._checkpoint or card["checkpoint_path"]
            ckpt_path = Path(checkpoint)
            if not ckpt_path.is_absolute():
                ckpt_path = common.REPO_ROOT / ckpt_path
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"joint-body checkpoint not found: {ckpt_path}. Train it first or pass --checkpoint / --random-init."
                )
            loaded = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            ckpt_network = loaded.get("network")
            if ckpt_network is not None and str(ckpt_network) != network:
                raise ValueError(f"checkpoint network {ckpt_network!r} != task config network {network!r}")
            policy.load_state_dict(checkpoint_io.extract_policy_state_dict(loaded), strict=True)
            if estimator is not None:
                est_sd = checkpoint_io.extract_estimator_state_dict(loaded)
                if est_sd is None:
                    raise ValueError("checkpoint has no estimator_state_dict")
                estimator.load_state_dict(est_sd, strict=True)
        policy.to(device).eval()
        for param in policy.parameters():
            param.requires_grad_(False)
        if estimator is not None:
            estimator.to(device).eval()
            for param in estimator.parameters():
                param.requires_grad_(False)
            if estimator.optimizer is not None:
                del estimator.optimizer
                estimator.optimizer = None
        self._policy = policy
        self._estimator = estimator
        self._network = network
        self._layout = layout
        self._loaded = True

    def _ensure_state(self, num_envs: int) -> None:
        import torch

        if self._network != "jeplo_cts" or self._policy_path != "student":
            self._num_envs = int(num_envs)
            return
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
        if arr.ndim < 2:
            raise ValueError(f"depth tensor has bad shape {tuple(arr.shape)}")
        if arr.shape[0] == 1 and num_envs > 1:
            arr = arr.expand(num_envs, *arr.shape[1:])
        if tuple(arr.shape[1:]) == shape:
            return arr
        if shape[0] == 2 and tuple(arr.shape[1:]) == shape[1:]:
            return arr.unsqueeze(1).repeat(1, 2, 1, 1)
        raise ValueError(f"depth shape {tuple(arr.shape)[1:]} != estimator depth shape {shape}")

    def _estimator_prop_hist(self, policy_obs, torch):
        layout = self._layout
        hist = int(layout.history_length)
        frame_dim = int(layout.frame_dim)
        est_frame = int(layout.estimator_prop_hist_dim) // hist
        flat = policy_obs[..., : hist * frame_dim]
        frames = flat.reshape(*flat.shape[:-1], hist, frame_dim)
        return frames[..., :est_frame].reshape(*flat.shape[:-1], hist * est_frame)

    def reset(self, env_ids: Any = None) -> None:
        if not self._loaded:
            if env_ids is None:
                self._pending_reset = None
            else:
                ids = [int(v) for v in (env_ids.tolist() if hasattr(env_ids, "tolist") else env_ids)]
                self._pending_reset = set(ids) if self._pending_reset is None else self._pending_reset | set(ids)
            return
        if self._network != "jeplo_cts" or self._policy_path != "student" or self._hidden is None:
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
        if policy_obs.ndim != 2 or policy_obs.shape[1] != int(self._layout.total_obs_dim):
            raise ValueError(
                f"observation dim {tuple(policy_obs.shape)} != whole-body layout {self._layout.total_obs_dim}"
            )
        num_envs = policy_obs.shape[0]
        self._ensure_state(num_envs)
        with torch.no_grad():
            if self._network == "jeplo_cts" and self._policy_path == "student":
                if self._step % self._interval == 0:
                    depth_t = self._prepare_depth(depth, num_envs, torch)
                    feature, hidden = self._estimator(
                        prop_hist=self._estimator_prop_hist(policy_obs, torch),
                        depth_stack=depth_t,
                        hidden=self._hidden,
                    )
                    self._sensor_latent = feature
                    self._hidden = hidden
                actions = self._policy.act_inference_student(policy_obs, self._sensor_latent)
            else:
                actions = self._policy.act_inference(policy_obs)
            self._step += 1
            targets = self._offset + self._scale * actions
            targets = targets.clone()
            targets[:, 12:] = torch.minimum(
                torch.maximum(targets[:, 12:], self._soft_low), self._soft_high
            )
        return targets


__all__ = ["JointBodyV1"]
