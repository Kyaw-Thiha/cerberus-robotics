# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Warm start of the whole-body policy from an existing JEPLO leg checkpoint (v1/v2/v2.1).

First-layer weight columns are placed by semantic column tags (``weight_expansion``); the new
hand input columns are exactly zero. The actor output rows for the 12 legs are copied, the 6
arm rows keep their fresh init times 0.01, arm bias rows are zero; std legs are copied, arm
std is 0.5. The critic starts fresh (shared trunk + two branches). The frozen JEPA estimator
is copied unchanged (v1 estimator input expanded to the 62-column v2.1 input). Every tensor is
listed in the report as copied, expanded or fresh. Runs without a simulator.

UNTESTED IN SIMULATOR.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from policy.locomotion.jeplo_layout.layout_spec import (
    ObservationLayout,
    arm_aware_layout,
    jeplo_v1_layout,
)
from policy.locomotion.jeplo_layout.weight_expansion import expand_first_layer
from policy.locomotion.jeplo_layout.whole_body_layout import (
    WholeBodyLayout,
    joint_body_layout,
)

from . import checkpoint_io
from .whole_body_policy import ARM_ACTIONS, LEG_ACTIONS, build_whole_body_policy

INIT_FILENAME = "go2_arx5_joint_body_v1_init.pt"
REPORT_FILENAME = "go2_arx5_joint_body_v1_init_report.json"
ARM_ACTOR_ROW_SCALE = 0.01
ARM_STD_INIT = 0.5


def detect_old_layout(policy_state_dict) -> ObservationLayout:
    """Pick the old layout from the actor first-layer input width (v2.1 = 254, v1 = 237)."""
    actor_weight = policy_state_dict.get("actor.0.weight")
    if actor_weight is None:
        raise KeyError("checkpoint policy state dict has no actor.0.weight")
    in_dim = int(actor_weight.shape[1])
    if in_dim == arm_aware_layout().teacher_actor_input_dim:
        return arm_aware_layout()
    if in_dim == jeplo_v1_layout().teacher_actor_input_dim:
        return jeplo_v1_layout()
    raise ValueError(f"cannot detect old layout from actor.0.weight input width {in_dim}")


def _to_numpy(state_dict):
    return {key: (value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value))
            for key, value in state_dict.items()}


def _to_tensor(arrays, device="cpu"):
    import torch

    return {key: torch.from_numpy(np.array(value)).to(device) for key, value in arrays.items()}


def expand_first_layers(policy_sd, old_layout: ObservationLayout, new_layout: WholeBodyLayout):
    """Return (expanded numpy dict, keys expanded, full column layouts used)."""
    specs = {
        "actor.0.weight": (old_layout.actor_input_columns(), new_layout.actor_input_columns()),
        "proprio_hist_encoder.0.weight": (
            old_layout.proprio_encoder_input_columns(),
            new_layout.proprio_encoder_input_columns(),
        ),
        "priv_encoder.0.weight": (
            old_layout.priv_encoder_input_columns(),
            new_layout.priv_encoder_input_columns(),
        ),
        "student_encoder.proprio_encoder.0.weight": (
            old_layout.proprio_encoder_input_columns(),
            new_layout.proprio_encoder_input_columns(),
        ),
    }
    arrays = _to_numpy(policy_sd)
    expanded_keys = []
    for key, (old_cols, new_cols) in specs.items():
        if key not in arrays:
            continue
        arrays[key] = expand_first_layer(arrays[key], old_cols, new_cols)
        expanded_keys.append(key)
    return arrays, expanded_keys


def warm_start_policy_state_dict(
    policy_sd,
    old_layout: ObservationLayout,
    new_layout: WholeBodyLayout,
    policy_cfg: dict | None = None,
):
    """Build the whole-body policy state dict (tensors) and the per-tensor report."""
    import torch

    fresh_policy = build_whole_body_policy("jeplo_cts", new_layout, policy_cfg)
    fresh = fresh_policy.state_dict()
    arrays, expanded_keys = expand_first_layers(policy_sd, old_layout, new_layout)

    new_state = {}
    report = {}
    for key, fresh_tensor in fresh.items():
        fresh_array = fresh_tensor.detach().cpu().numpy()
        if key in expanded_keys:
            new_state[key] = torch.from_numpy(arrays[key])
            report[key] = {
                "status": "expanded",
                "old_shape": list(arrays[key].shape),
                "new_shape": list(fresh_array.shape),
                "detail": "old columns copied by tag; new input columns exactly zero",
            }
            continue
        if key == "actor.6.weight":
            old = arrays[key]
            if old.shape[1] != fresh_array.shape[1] or old.shape[0] != LEG_ACTIONS:
                raise ValueError(f"unexpected old actor.6.weight shape {old.shape}")
            merged = fresh_array.copy()
            merged[:LEG_ACTIONS] = old
            merged[LEG_ACTIONS:] = fresh_array[LEG_ACTIONS:] * ARM_ACTOR_ROW_SCALE
            new_state[key] = torch.from_numpy(merged)
            report[key] = {
                "status": "expanded",
                "old_shape": list(old.shape),
                "new_shape": list(merged.shape),
                "detail": "leg rows copied; arm rows fresh init * 0.01",
            }
            continue
        if key == "actor.6.bias":
            old = arrays[key]
            if old.shape[0] != LEG_ACTIONS:
                raise ValueError(f"unexpected old actor.6.bias shape {old.shape}")
            merged = fresh_array.copy()
            merged[:LEG_ACTIONS] = old
            merged[LEG_ACTIONS:] = 0.0
            new_state[key] = torch.from_numpy(merged)
            report[key] = {
                "status": "expanded",
                "old_shape": list(old.shape),
                "new_shape": list(merged.shape),
                "detail": "leg bias copied; arm bias 0",
            }
            continue
        if key == "std":
            old = arrays[key]
            if old.shape[0] != LEG_ACTIONS:
                raise ValueError(f"unexpected old std shape {old.shape}")
            merged = np.full((LEG_ACTIONS + ARM_ACTIONS,), ARM_STD_INIT, dtype=old.dtype)
            merged[:LEG_ACTIONS] = old
            new_state[key] = torch.from_numpy(merged)
            report[key] = {
                "status": "expanded",
                "old_shape": list(old.shape),
                "new_shape": list(merged.shape),
                "detail": "leg std copied; arm std 0.5",
            }
            continue
        if key in arrays and arrays[key].shape == fresh_array.shape:
            new_state[key] = torch.from_numpy(np.array(arrays[key]))
            report[key] = {
                "status": "copied",
                "old_shape": list(arrays[key].shape),
                "new_shape": list(fresh_array.shape),
                "detail": "same shape, copied unchanged",
            }
            continue
        new_state[key] = torch.from_numpy(fresh_array.copy())
        old_shape = list(arrays[key].shape) if key in arrays else None
        report[key] = {
            "status": "fresh",
            "old_shape": old_shape,
            "new_shape": list(fresh_array.shape),
            "detail": "fresh init",
        }
    return new_state, report


def warm_start_estimator_state_dict(estimator_sd, old_layout: ObservationLayout, new_layout: WholeBodyLayout):
    """Copy the frozen estimator unchanged; expand its prop history input if it was v1 (450)."""
    if estimator_sd is None:
        raise ValueError("checkpoint has no estimator_state_dict; the frozen estimator must be warm-started")
    arrays = _to_numpy(estimator_sd)
    report = {}
    expected_dim = new_layout.estimator_prop_hist_dim
    key = "prop_hist_encoder.0.weight"
    if key in arrays and arrays[key].shape[1] != expected_dim:
        target_layout = arm_aware_layout()
        old_cols = old_layout.estimator_prop_hist_columns()
        new_cols = target_layout.estimator_prop_hist_columns()
        arrays[key] = expand_first_layer(arrays[key], old_cols, new_cols)
        report[key] = {
            "status": "expanded",
            "old_shape": None,
            "new_shape": list(arrays[key].shape),
            "detail": "v1 estimator input expanded to the 62-column v2.1 input; hand columns not part of estimator",
        }
    else:
        report[key] = {
            "status": "copied",
            "old_shape": list(arrays[key].shape) if key in arrays else None,
            "new_shape": list(arrays[key].shape) if key in arrays else None,
            "detail": "copied unchanged",
        }
    for key in arrays:
        if key == "prop_hist_encoder.0.weight":
            continue
        report[key] = {
            "status": "copied",
            "old_shape": list(arrays[key].shape),
            "new_shape": list(arrays[key].shape),
            "detail": "copied unchanged",
        }
    return arrays, report


def warm_start_from_checkpoint(checkpoint_path, policy_cfg: dict | None = None, device="cpu"):
    """Load a JEPLO checkpoint file and return the whole-body init state dicts + report."""
    import torch

    loaded = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy_sd = checkpoint_io.extract_policy_state_dict(loaded)
    estimator_sd = checkpoint_io.extract_estimator_state_dict(loaded)
    old_layout = detect_old_layout(policy_sd)
    new_layout = joint_body_layout()
    policy_state, policy_report = warm_start_policy_state_dict(policy_sd, old_layout, new_layout, policy_cfg)
    estimator_state, estimator_report = warm_start_estimator_state_dict(estimator_sd, old_layout, new_layout)
    report = {
        "source_checkpoint": str(checkpoint_path),
        "old_layout": old_layout.to_dict(),
        "new_layout": new_layout.to_dict(),
        "policy": policy_report,
        "estimator": estimator_report,
    }
    return {
        "policy_state_dict": policy_state,
        "estimator_state_dict": estimator_state,
        "report": report,
        "old_layout": old_layout,
        "new_layout": new_layout,
    }


def save_init(out_dir, checkpoint_path, policy_cfg: dict | None = None, device="cpu") -> dict:
    """Write go2_arx5_joint_body_v1_init.pt and its report json into ``out_dir``."""
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = warm_start_from_checkpoint(checkpoint_path, policy_cfg=policy_cfg, device=device)
    init_path = out_dir / INIT_FILENAME
    report_path = out_dir / REPORT_FILENAME
    torch.save(
        {
            "model_state_dict": result["policy_state_dict"],
            "estimator_state_dict": _to_tensor(result["estimator_state_dict"], "cpu"),
            "report": result["report"],
            "warm_start_from": str(checkpoint_path),
        },
        init_path,
    )
    report_path.write_text(json.dumps(result["report"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"init_path": str(init_path), "report_path": str(report_path), "report": result["report"]}


def is_whole_body_state_dict(policy_sd) -> bool:
    """True when a state dict already is a whole-body policy (CTS critic or shared MLP trunk)."""
    if "critic_loco.0.weight" not in policy_sd or "critic_hand.0.weight" not in policy_sd:
        return False
    layout = joint_body_layout()
    if "critic.0.weight" in policy_sd:
        actor = policy_sd.get("actor.0.weight")
        if actor is None:
            return False
        return (
            int(actor.shape[1]) == layout.teacher_actor_input_dim
            and int(policy_sd["critic.0.weight"].shape[1]) == layout.critic_input_dim
        )
    return "trunk.0.weight" in policy_sd


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Warm-start the whole-body v1 policy from a JEPLO leg checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="v2.1 / v2 / v1 JEPLO checkpoint path")
    parser.add_argument("--out-dir", required=True, help="directory for the init checkpoint and report json")
    parser.add_argument("--policy-config", default=None, help="optional yaml with the policy section")
    args = parser.parse_args(argv)
    policy_cfg = None
    if args.policy_config:
        import yaml

        with open(args.policy_config, encoding="utf-8") as handle:
            policy_cfg = (yaml.safe_load(handle) or {}).get("policy", {})
    result = save_init(args.out_dir, args.checkpoint, policy_cfg=policy_cfg)
    print(f"[whole-body warm start] init -> {result['init_path']}")
    print(f"[whole-body warm start] report -> {result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
