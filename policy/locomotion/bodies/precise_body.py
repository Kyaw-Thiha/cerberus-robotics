"""Precise-controller body backend: the precise leg policy (18 actions) loaded from its card.

The arm joints and body roll/pitch/height come from the precise 13-D command interface (the
hand target -> whole-body IK conversion is applied by the env/test harness); this backend
only drives the leg policy from the same 77-D observation frame. ``reset``/``act`` follow the
shared body protocol.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_BASE_PATH = Path(__file__).with_name("base.py")
_JOINT_PATH = Path(__file__).with_name("joint_body.py")


def _load_module(name: str, path: Path):
    module = sys.modules.get(name)
    if module is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


_body_base = _load_module("_whole_body_bodies_base", _BASE_PATH)
_joint = _load_module("_whole_body_bodies_joint", _JOINT_PATH)


class PrecisePracticeBody(_joint.JointBodyV1):
    card_name = "go2_arx5_precise_practice_v1"

    def _ensure_loaded(self) -> None:
        import torch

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

        task_name = str(card.get("task_config", "precise_practice_v1"))
        task_cfg = common.task_config(task_name)
        rl_path = common.REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3/configs" / f"whole_body_{task_name}.yaml"
        import yaml

        with open(rl_path, encoding="utf-8") as fh:
            rl_cfg = yaml.safe_load(fh)
        if "extends" in rl_cfg:
            base_rl = rl_cfg.pop("extends")
            with open(
                common.REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3/configs" / f"whole_body_{base_rl}.yaml"
                if (common.REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3/configs" / f"whole_body_{base_rl}.yaml").is_file()
                else common.REPO_ROOT / "policy/locomotion/tasks/precise_body_v1/configs" / f"{base_rl}.yaml",
                encoding="utf-8",
            ) as fh:
                rl_cfg = common.whole_body_config_module().deep_merge(yaml.safe_load(fh), rl_cfg)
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
                    f"precise-body checkpoint not found: {ckpt_path}. Train it first or pass --checkpoint / --random-init."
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


__all__ = ["PrecisePracticeBody"]
