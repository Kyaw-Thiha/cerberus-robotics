#!/usr/bin/env python3
# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Build the arm-aware v2 JEPLO architecture UNTRAINED and export the deploy pair + checkpoint.

This is a smoke/fixture exporter, NOT a training step: weights are random-seeded. It builds the
v2 layout (62-D frames = 45-D JEPLO base + 6 arm joint pos + 6 arm joint vel + 5 DCPC, history 10
-> proprio_hist 620; privileged 69 = 50 base + 17 arm + 2 arm-contact; critic obs 1051) from
``policy/locomotion/jeplo_layout/layout_spec.py``, exports the JEPLO-named ONNX pair
(``policy.onnx`` + ``sensor_estimator.onnx``) and writes a JEPLO-format checkpoint.

Run on CPU (venv_cpu has torch 2.11.0+cpu / rsl-rl-lib / lejepa / onnx / onnxruntime)::

    data/ref/venv_cpu/bin/python policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py \\
        --output-dir outputs/jeplo_lab3/untrained_v2 --seed 0

Deploy note: ``plugins/jeplo_lab3/deploy/jepa_encoder_infer.py`` currently hardcodes the v1
45-D frame / 450-D history; loading this v2 pair through its unmodified ``open_onnx_sessions`` /
``LegPolicyRunner`` raises a shape error. The precise deploy-side REQUESTS are listed in
``deploy_requests()`` and in ``export_manifest.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _ensure_cpu_policy_packages() -> None:
    """Let CPU-only venv imports work without executing policy/locomotion/__init__.py (needs Isaac Lab).

    Always install the stub package modules, even when ``isaaclab_tasks`` is importable (GPU box /
    container): this exporter is CPU-only and never needs Isaac, while the real
    ``policy/locomotion/__init__.py`` imports ``isaaclab_tasks.utils`` and registers Lab tasks
    (needs an AppLauncher / Kit app, and must not run before it).
    """
    if "policy" not in sys.modules:
        mod = types.ModuleType("policy")
        mod.__path__ = [str(_REPO_ROOT / "policy")]
        sys.modules["policy"] = mod
    if "policy.locomotion" not in sys.modules:
        mod = types.ModuleType("policy.locomotion")
        mod.__path__ = [str(_REPO_ROOT / "policy" / "locomotion")]
        sys.modules["policy.locomotion"] = mod
    if "policy.locomotion.plugins" not in sys.modules:
        mod = types.ModuleType("policy.locomotion.plugins")
        mod.__path__ = [str(_REPO_ROOT / "policy" / "locomotion" / "plugins")]
        sys.modules["policy.locomotion.plugins"] = mod


def _load_file_module(relative_path: str, name: str):
    path = _REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_CONFIG = _load_file_module(
    "policy/locomotion/plugins/jeplo_lab3/rl/config.py", "_jeplo_export_config"
)
_CHECKPOINT_IO = _load_file_module(
    "policy/locomotion/plugins/jeplo_lab3/rl/checkpoint_io.py", "_jeplo_export_checkpoint_io"
)
_LAYOUT_SPEC = _load_file_module(
    "policy/locomotion/jeplo_layout/layout_spec.py", "_jeplo_export_layout_spec"
)

NUM_ACTIONS = 12
CHECKPOINT_FILENAME = "untrained_v2.pt"
POLICY_ONNX = "policy.onnx"
ESTIMATOR_ONNX = "sensor_estimator.onnx"
MANIFEST_FILENAME = "export_manifest.json"


def deploy_requests() -> list[dict[str, Any]]:
    """Concrete changes needed on the deploy side (different track; listed, not edited here)."""
    return [
        {
            "file": "policy/locomotion/plugins/jeplo_lab3/deploy/jepa_encoder_infer.py",
            "request": (
                "Parameterize the v1 constants for arm-aware v2: PROPRIO_DIM=45 -> 62 and "
                "HISTORY_DIM=450 -> 620 (or pass proprio_dim/history_dim into build_proprio_frame, "
                "LegPolicyRunner and validate_onnx_contract)."
            ),
            "detail": (
                "build_proprio_frame currently builds exactly the 45-D JEPLO base frame and checks "
                "frame.size == PROPRIO_DIM; v2 needs the base 45 + arm joint pos (6) + arm joint "
                "vel (6) + DCPC (5) = 62-D per frame. LegPolicyRunner._proprio_hist uses "
                "self.history_size * PROPRIO_DIM (must become 10 * 62 = 620)."
            ),
        },
        {
            "file": "policy/locomotion/plugins/jeplo_lab3/deploy/jepa_encoder_infer.py",
            "request": (
                "validate_onnx_contract must accept v2 ONNX shapes: prop_hist/proprio_hist "
                "[1,620] (was [1,450]); depth_stack [1,2,25,60], hidden_in/high_feat [1,512], "
                "actions [1,12], feature/hidden_out [1,512], depth_latent [1,64], "
                "prop_hist_latent [1,32] are unchanged."
            ),
            "detail": (
                "The exported v2 pair already uses the JEPLO names: policy inputs "
                "'proprio_hist','high_feat' -> output 'actions'; sensor_estimator inputs "
                "'prop_hist','depth_stack','hidden_in' -> outputs 'feature','hidden_out',"
                "'depth_latent','prop_hist_latent'. No rename is needed on our side; only the "
                "hardcoded 450 check and 45-D frame builder block loading v2."
            ),
        },
        {
            "file": "policy/locomotion/plugins/jeplo_lab3/deploy/jepa_encoder_infer.py",
            "request": (
                "The v2 observation builder needs arm inputs in the deploy observation dict "
                "(6 arm joint positions relative to default * scale, 6 arm joint velocities * "
                "scale, 5 DCPC values [ee_goal_pos - ee_pos, norm, manipulability] * dcpc_scale) "
                "matching plugins/jeplo_lab3/env/layout.py ARM_AWARE_V2_LAYOUT / "
                "policy/locomotion/jeplo_layout/layout_spec.py."
            ),
            "detail": (
                "The action output (12 leg joint targets, scale 0.25, default offset), depth "
                "(25x60, stack 2), feature dim 512 and hidden dim 512 are unchanged."
            ),
        },
    ]


def expected_onnx_contract(layout=None) -> dict[str, Any]:
    layout = _LAYOUT_SPEC.arm_aware_layout() if layout is None else layout
    return {
        "policy.onnx": {
            "inputs": {
                "proprio_hist": [1, layout.proprio_hist_dim],
                "high_feat": [1, layout.jepa_feature_dim],
            },
            "outputs": {"actions": [1, NUM_ACTIONS]},
        },
        "sensor_estimator.onnx": {
            "inputs": {
                "prop_hist": [1, layout.proprio_hist_dim],
                "depth_stack": [1, 2, 25, 60],
                "hidden_in": [1, 512],
            },
            "outputs": {
                "feature": [1, 512],
                "hidden_out": [1, 512],
                "depth_latent": [1, 64],
                "prop_hist_latent": [1, 32],
            },
        },
    }


def _expected_shapes(layout, cfg: dict[str, Any]):
    policy_cfg = cfg["policy"]
    est_cfg = cfg["estimator"]
    policy_shapes = _CHECKPOINT_IO.expected_jeplo_policy_shapes(
        actor_input_dim=layout.teacher_actor_input_dim,
        critic_input_dim=layout.critic_input_dim,
        proprio_hist_dim=layout.proprio_hist_dim,
        height_scan_dim=layout.height_scan_dim,
        priv_dim=layout.priv_dim,
        jepa_feature_dim=layout.jepa_feature_dim,
        num_actions=NUM_ACTIONS,
        actor_hidden_dims=tuple(int(v) for v in policy_cfg["actor_hidden_dims"]),
        critic_hidden_dims=tuple(int(v) for v in policy_cfg["critic_hidden_dims"]),
        noise_std_key=str(policy_cfg.get("noise_std_key", "std")),
    )
    estimator_shapes = _CHECKPOINT_IO.expected_jeplo_estimator_shapes(
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=int(est_cfg["num_depth_channels"]),
        action_hist_dim=NUM_ACTIONS * int(est_cfg["update_interval"]),
        sigreg_knots=int(est_cfg["sigreg_knots"]),
    )
    return policy_shapes, estimator_shapes


def build_untrained_components(*, seed: int = 0, config: dict[str, Any] | None = None):
    """Construct the v2 CTS policy + estimator with seeded random weights (CPU)."""
    _ensure_cpu_policy_packages()
    import torch

    from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout
    from policy.locomotion.plugins.jeplo_lab3.rl.actor_critic_teacher_cts import (
        ActorCriticTeacherCTS,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl.jepa_estimator_sensor_ss import (
        JepaEstimatorSensorSS,
    )

    cfg = _CONFIG.load_config() if config is None else config
    layout = arm_aware_layout()
    if (
        layout.frame_dim != 62
        or layout.proprio_hist_dim != 620
        or layout.priv_dim != 69
        or layout.total_obs_dim != 1051
    ):
        raise ValueError(
            "arm-aware v2 layout must be 62-D frame / 620-D history / 69 priv / 1051 total, got "
            f"{layout.frame_dim}/{layout.proprio_hist_dim}/{layout.priv_dim}/{layout.total_obs_dim}"
        )
    torch.manual_seed(int(seed))
    policy_cfg = cfg["policy"]
    est_cfg = cfg["estimator"]
    policy = ActorCriticTeacherCTS(
        num_actions=NUM_ACTIONS,
        layout=layout,
        jepa_feature_dim=int(policy_cfg["jepa_feature_dim"]),
        actor_hidden_dims=tuple(int(v) for v in policy_cfg["actor_hidden_dims"]),
        critic_hidden_dims=tuple(int(v) for v in policy_cfg["critic_hidden_dims"]),
        init_noise_std=float(policy_cfg["init_noise_std"]),
    )
    estimator = JepaEstimatorSensorSS(
        temporal_steps=layout.history_length,
        num_one_step_obs=layout.frame_dim,
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=int(est_cfg["num_depth_channels"]),
        action_hist_dim=NUM_ACTIONS * int(est_cfg["update_interval"]),
        sigreg_num_slices=int(est_cfg["sigreg_num_slices"]),
        sigreg_coef=float(est_cfg["sigreg_coef"]),
    )
    policy_shapes, estimator_shapes = _expected_shapes(layout, cfg)
    policy_report = _CHECKPOINT_IO.validate_state_dict(policy.state_dict(), policy_shapes)
    est_report = _CHECKPOINT_IO.validate_state_dict(estimator.state_dict(), estimator_shapes)
    if not policy_report["ok"]:
        raise ValueError(f"untrained v2 policy state dict shape mismatch: {policy_report}")
    if not est_report["ok"]:
        raise ValueError(f"untrained v2 estimator state dict shape mismatch: {est_report}")
    return policy, estimator, layout, cfg


def save_untrained_checkpoint(path: str | Path, policy, estimator, *, seed: int = 0) -> Path:
    """Write a JEPLO-format CTS checkpoint (no optimizer state; load with load_optimizer=False)."""
    import torch

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": {},
            "student_encoder_optimizer_state_dict": {},
            "estimator_state_dict": estimator.state_dict(),
            "estimator_optimizer_state_dict": {},
            "iter": -1,
            "completed_iterations": 0,
            "curriculum_state": {"common_step_counter": 0},
            "tot_timesteps": 0,
            "infos": {"label": "UNTRAINED_V2_FIXTURE", "seed": int(seed)},
        },
        out,
    )
    return out


def export_onnx_pair(policy, estimator, export_dir: str | Path, *, opset: int = 20) -> dict[str, Path]:
    """Export policy.onnx + sensor_estimator.onnx by reusing the runner's exact exporter."""
    _ensure_cpu_policy_packages()
    from types import SimpleNamespace

    from policy.locomotion.plugins.jeplo_lab3.rl.runner import OnPolicyRunnerTeacherCTS

    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.eval()
    estimator.eval()
    stub = SimpleNamespace(
        cfg={"onnx_opset": int(opset)},
        alg=SimpleNamespace(policy=policy),
        _estimator=estimator,
        env=SimpleNamespace(num_actions=NUM_ACTIONS),
        eval_mode=lambda: (policy.eval(), estimator.eval()),
    )
    OnPolicyRunnerTeacherCTS.export_policy_onnx(stub, str(out_dir))
    return {
        "policy": out_dir / POLICY_ONNX,
        "sensor_estimator": out_dir / ESTIMATOR_ONNX,
    }


def export_untrained_v2(
    output_dir: str | Path,
    *,
    seed: int = 0,
    opset: int = 20,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build untrained v2, write checkpoint + ONNX pair + manifest; return the manifest."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy, estimator, layout, cfg = build_untrained_components(seed=seed, config=config)
    ckpt_path = save_untrained_checkpoint(out_dir / CHECKPOINT_FILENAME, policy, estimator, seed=seed)
    onnx_paths = export_onnx_pair(policy, estimator, out_dir, opset=opset)
    manifest = {
        "schema": "cerberus.jeplo_lab3.untrained_v2_export/1",
        "label": "UNTRAINED_FIXTURE (random-seeded weights, not a trained policy)",
        "seed": int(seed),
        "num_actions": NUM_ACTIONS,
        "layout": layout.to_dict(),
        "run_layout_state_dict": {"arm_aware": True, "history_length": layout.history_length},
        "checkpoint": str(ckpt_path),
        "checkpoint_format": _CHECKPOINT_IO.JEPLO_FORMAT_CTS,
        "onnx": {"policy": str(onnx_paths["policy"]), "sensor_estimator": str(onnx_paths["sensor_estimator"])},
        "onnx_opset": int(opset),
        "onnx_contract": expected_onnx_contract(layout),
        "deploy_requests": deploy_requests(),
    }
    manifest_path = out_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export an UNTRAINED arm-aware v2 JEPLO model pair + checkpoint.")
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=str,
        default=str(_REPO_ROOT / "outputs/jeplo_lab3/untrained_v2"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--opset", type=int, default=20)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = export_untrained_v2(args.output_dir, seed=args.seed, opset=args.opset)
    print(f"[export_untrained_v2] wrote {manifest['checkpoint']} and ONNX pair in {args.output_dir}")
    print(f"[export_untrained_v2] v2 layout: frame_dim={manifest['layout']['frame_dim']} history={manifest['layout']['history_length']}")
    print("[export_untrained_v2] deploy requests:")
    for item in manifest["deploy_requests"]:
        print(f"  - {item['file']}: {item['request']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
