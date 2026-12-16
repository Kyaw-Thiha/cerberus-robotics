#!/usr/bin/env python3
"""Box A step 7 helper: check whether a JEPLO v1 checkpoint loads through rl/checkpoint_io.

Loads a checkpoint on CPU torch, validates it against the v1 and arm-aware v2 shape plans, runs
``plan_layout_warm_start`` and verifies that every expanded first-layer weight can be remapped by
``expand_first_layer``. Writes a small JSON report consumed by ``box_b_projection.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

DEFAULT_CONFIG = "policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml"
DEFAULT_OUT = "outputs/s18_status/box_a/step7_warm_start_check.json"


def _load_file_module(relative_path: str, name: str):
    """Import a pure module by file path (avoids ``policy.locomotion.__init__`` before AppLauncher)."""
    import importlib.util

    path = _REPO / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def check_checkpoint(checkpoint: str | Path, config_path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Torch-facing CPU check (UNTESTED ON GPU/CUDA; uses CPU map_location)."""
    import numpy as np
    import torch

    layout_spec = _load_file_module(
        "policy/locomotion/jeplo_layout/layout_spec.py", "_jeplo_warm_layout_spec"
    )
    weight_expansion = _load_file_module(
        "policy/locomotion/jeplo_layout/weight_expansion.py", "_jeplo_warm_weight_expansion"
    )
    checkpoint_io = _load_file_module(
        "policy/locomotion/plugins/jeplo_lab3/rl/checkpoint_io.py", "_jeplo_warm_checkpoint_io"
    )
    arm_aware_layout = layout_spec.arm_aware_layout
    jeplo_v1_layout = layout_spec.jeplo_v1_layout
    arm_aware_expansion_specs = weight_expansion.arm_aware_expansion_specs
    expand_first_layer = weight_expansion.expand_first_layer

    cfg_file = Path(config_path)
    if not cfg_file.is_absolute():
        cfg_file = _REPO / cfg_file
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    policy_cfg = cfg["policy"]
    estimator_cfg = cfg["estimator"]
    num_actions = 12

    def shapes(layout):
        policy_shapes = checkpoint_io.expected_jeplo_policy_shapes(
            actor_input_dim=layout.teacher_actor_input_dim,
            critic_input_dim=layout.critic_input_dim,
            proprio_hist_dim=layout.proprio_hist_dim,
            height_scan_dim=layout.height_scan_dim,
            priv_dim=layout.priv_dim,
            jepa_feature_dim=layout.jepa_feature_dim,
            num_actions=num_actions,
            actor_hidden_dims=tuple(int(v) for v in policy_cfg["actor_hidden_dims"]),
            critic_hidden_dims=tuple(int(v) for v in policy_cfg["critic_hidden_dims"]),
            noise_std_key=str(policy_cfg.get("noise_std_key", "std")),
        )
        est_shapes = checkpoint_io.expected_jeplo_estimator_shapes(
            prop_hist_dim=layout.proprio_hist_dim,
            num_depth_channels=int(estimator_cfg["num_depth_channels"]),
            action_hist_dim=num_actions * int(estimator_cfg["update_interval"]),
            sigreg_knots=int(estimator_cfg["sigreg_knots"]),
        )
        return policy_shapes, est_shapes

    old_layout = jeplo_v1_layout()
    new_layout = arm_aware_layout()
    old_policy_shapes, old_est_shapes = shapes(old_layout)
    new_policy_shapes, new_est_shapes = shapes(new_layout)
    loaded = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    policy_sd = checkpoint_io.extract_policy_state_dict(loaded)
    estimator_sd = checkpoint_io.extract_estimator_state_dict(loaded)
    plan = checkpoint_io.plan_layout_warm_start(
        policy_sd,
        estimator_sd,
        old_policy_shapes=old_policy_shapes,
        new_policy_shapes=new_policy_shapes,
        old_estimator_shapes=old_est_shapes,
        new_estimator_shapes=new_est_shapes,
    )
    specs = arm_aware_expansion_specs(old_layout, new_layout)
    expanded_policy = []
    expanded_estimator = []
    for group, state_dict in (("policy", policy_sd), ("estimator", estimator_sd or {})):
        for key, (old_cols, new_cols) in specs.items():
            if key not in state_dict:
                continue
            value = state_dict[key]
            arr = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
            expanded = expand_first_layer(arr, old_cols, new_cols)
            if expanded.shape[1] != new_cols.dim:
                raise ValueError(f"{key}: expanded width {expanded.shape[1]} != {new_cols.dim}")
            (expanded_policy if group == "policy" else expanded_estimator).append(key)
    loads = bool(plan["mode"] in ("same_layout", "expand"))
    report = {
        "schema": "cerberus.box_a.warm_start_check/1",
        "label": "MEASURED (CPU torch load + checkpoint_io/expand_first_layer check)",
        "path": str(checkpoint),
        "config": str(cfg_file),
        "loads": loads,
        "mode": plan["mode"],
        "policy_mode": plan["policy_mode"],
        "estimator_mode": plan["estimator_mode"],
        "expanded_policy_keys": expanded_policy,
        "expanded_estimator_keys": expanded_estimator,
        "warm_start": bool(loads and (expanded_policy or expanded_estimator or plan["mode"] == "same_layout")),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = check_checkpoint(args.checkpoint, args.config)
    except Exception as exc:  # noqa: BLE001 - always write a report
        report = {
            "schema": "cerberus.box_a.warm_start_check/1",
            "label": "MEASURED (CPU torch load + checkpoint_io/expand_first_layer check)",
            "path": str(args.checkpoint),
            "loads": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[warm-start-check] FAILED {args.checkpoint}: {report['error']}", flush=True)
        return 1
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[warm-start-check] loads={report['loads']} mode={report['mode']} wrote {out}", flush=True)
    return 0 if report["loads"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
