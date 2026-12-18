#!/usr/bin/env python3
# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""Acceptance evaluation for the JEPLO Lab 3.0 leg policy (v1 arm-stowed or arm-aware v2).

CPU-import-safe at module level: torch / gymnasium / isaaclab / policy.locomotion are imported
lazily inside :func:`_run` (and only after ``AppLauncher``). The simulator half is
**UNTESTED IN SIMULATOR**; pure helpers (argument refusal, task/layout selection, episode
accounting, JSON assembly, verdict wiring, push-recovery hook command) are CPU-tested.

Reuses (does not rewrite) the existing gate infrastructure:
- ``policy/locomotion/eval/arm_eval_core.py`` (capability sampling/loading, baseline refusal,
  push-recovery CSV loader, measured payload assembly, push-recovery hook command);
- ``policy/locomotion/eval/arm_motion_stability_spec.py`` + ``.yaml`` (``verdict()`` and the
  fixed thresholds: no-fall >= 0.95 over >= 4096 env-episodes, tracking error <= 1.25x the
  Phase 0 baseline);
- ``policy/locomotion/eval/push_recovery_eval.py`` (the push-recovery curve is produced there;
  this runner only emits the exact command and loads a supplied CSV);
- ``policy/locomotion/plugins/jeplo_lab3/env/register.py`` task ids.

Commands are sampled inside the capability YAML envelope (default
``configs/capabilities/jeplo_adapted.yaml``) with the JEPLO rules: nonzero per-axis speed
>= 0.5 m/s, hard zero stop. For v2 the arm is driven by the env's reachable-pose-set goal
events (random arm motion); ``--arm-stowed`` runs the flat arm-stowed v1 navigation task/layout.
``--arm-interface joint_targets`` evaluates the ``<task>-JointTargets`` variant (registers by the
env track) with >= 256 env-episodes.

Typical box usage (inside the Isaac Lab 3.0 container)::

    P="/workspace/isaaclab/isaaclab.sh -p"
    $P policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py \\
        --checkpoint <V2.pt> --baseline-json <BASELINE.json> \\
        --num-episodes 4096 --seed 42 \\
        --output outputs/jeplo_lab3/eval/v2_acceptance.json --headless

    $P policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py \\
        --checkpoint <V1.pt> --arm-stowed --baseline-json <BASELINE.json> \\
        --num-episodes 4096 --output outputs/jeplo_lab3/eval/v1_arm_stowed.json --headless

    $P policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py \\
        --checkpoint <V2.pt> --arm-interface joint_targets --num-episodes 256 \\
        --baseline-json <BASELINE.json> --output outputs/jeplo_lab3/eval/v2_joint_targets.json --headless
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[6]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---- pure modules loaded by file path (no policy.locomotion import before AppLauncher) ----
def _load_file_module(relative_path: str, name: str):
    path = _REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_CORE = _load_file_module("policy/locomotion/eval/arm_eval_core.py", "_jeplo_accept_arm_eval_core")
# Share the gate module/exception class loaded by arm_eval_core (same ``_gate()`` singleton).
_GATE = _CORE._gate()
_CONFIG = _load_file_module(
    "policy/locomotion/plugins/jeplo_lab3/rl/config.py", "_jeplo_accept_rl_config"
)
_CHECKPOINT_IO = _load_file_module(
    "policy/locomotion/plugins/jeplo_lab3/rl/checkpoint_io.py", "_jeplo_accept_checkpoint_io"
)


def _env_register_constants() -> dict[str, str]:
    """Read string task-id constants from env/register.py (single source; no package import).

    This avoids duplicating the literal task ids (the env test asserts task-id literals live only
    in env/register.py), while keeping this eval module CPU-importable without gymnasium/Isaac.
    """
    path = _REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3/env/register.py"
    if not path.is_file():
        return {}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if isinstance(value, str):
                out[node.targets[0].id] = value
    return out


_ENV_REGISTER_CONSTANTS = _env_register_constants()
#: Play task ids owned by plugins/jeplo_lab3/env/register.py (single source, read by AST above).
PLAY_TASK_ID_V1 = _ENV_REGISTER_CONSTANTS.get("PLAY_TASK_ID_V1", "")
PLAY_TASK_ID_ARM_AWARE_V2 = _ENV_REGISTER_CONSTANTS.get("PLAY_TASK_ID_ARM_AWARE_V2", "")
PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS = _ENV_REGISTER_CONSTANTS.get(
    "PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS", ""
)
JOINT_TARGETS_TASK_SUFFIX = "-JointTargets"

DEFAULT_EVAL_PROTOCOL = "jeplo_lab3_acceptance_v1"
DEFAULT_CAPABILITY_REL = "configs/capabilities/jeplo_adapted.yaml"
MIN_ENV_EPISODES_STANDARD = 4096
MIN_ENV_EPISODES_JOINT_TARGETS = 256
OUTPUT_SCHEMA = "cerberus.jeplo_lab3_acceptance_eval/1"
VELOCITY_METRIC = (
    "mean over env-episodes of mean per-step ||command_xy - base_lin_vel_b_xy|| (m/s)"
)
ARM_INTERFACES = ("ee_ik", "joint_targets")


class RefusalError(ValueError):
    """Pre-flight refusal (missing/invalid baseline, too few env-episodes, bad arguments)."""


# ---------------------------------------------------------------------------
# Pure helpers (CPU-tested)
# ---------------------------------------------------------------------------
def default_task_id(
    arm_stowed: bool,
    arm_interface: str,
    explicit: str | None = None,
    *,
    arm_stowed_v2: bool = False,
) -> str:
    """Resolve the gym task id: Play-v1 for the arm-stowed v1 case, Play-v2 otherwise.

    The v2 arm-stowed navigation case uses the arm-aware Play-v2 task/layout (1051-D) with the
    arm held stowed by the runner (events disabled + goal pinned to the stowed pose).
    ``joint_targets`` selects the ``-JointTargets`` variant. An explicit ``--task`` wins.
    """
    if arm_interface not in ARM_INTERFACES:
        raise ValueError(f"unknown arm_interface {arm_interface!r}; expected one of {ARM_INTERFACES}")
    if arm_stowed and arm_stowed_v2:
        raise ValueError("--arm-stowed (v1) and --arm-stowed-v2 are mutually exclusive")
    if explicit:
        return str(explicit)
    base = PLAY_TASK_ID_V1 if (arm_stowed and not arm_stowed_v2) else PLAY_TASK_ID_ARM_AWARE_V2
    if arm_interface == "joint_targets":
        if not arm_stowed and PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS:
            return PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS
        if arm_stowed_v2 and PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS:
            return PLAY_TASK_ID_ARM_AWARE_V2_JOINT_TARGETS
        return base + JOINT_TARGETS_TASK_SUFFIX
    return base


def layout_mode(arm_stowed: bool, arm_stowed_v2: bool = False) -> str:
    """Observation layout selected by the run mode ('v1' 845-D or 'v2' 1051-D)."""
    return "v1" if (arm_stowed and not arm_stowed_v2) else "v2"


def min_env_episodes(arm_interface: str) -> int:
    if arm_interface not in ARM_INTERFACES:
        raise ValueError(f"unknown arm_interface {arm_interface!r}")
    return MIN_ENV_EPISODES_JOINT_TARGETS if arm_interface == "joint_targets" else MIN_ENV_EPISODES_STANDARD


def resolve_num_episodes(num_episodes: int | None, arm_interface: str) -> tuple[int, int]:
    """Return ``(resolved_count, required_minimum)``; refuse if the requested count is too small."""
    minimum = min_env_episodes(arm_interface)
    count = minimum if num_episodes is None else int(num_episodes)
    if count < minimum:
        raise RefusalError(
            f"--num-episodes {count} < required {minimum} for arm_interface {arm_interface!r} "
            "(spec: >= 4096 env-episodes for the main / arm-stowed acceptance eval, >= 256 for joint_targets)"
        )
    return count, minimum


def _to_numpy(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


class EpisodeTracker:
    """Pure numpy one-episode-per-env accounting (copies the existing stability-eval metric)."""

    def __init__(self, num_envs: int):
        if int(num_envs) < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        self.num_envs = int(num_envs)
        self.finished = np.zeros(self.num_envs, dtype=bool)
        self.fell = np.zeros(self.num_envs, dtype=bool)
        self.error_sum = np.zeros(self.num_envs, dtype=np.float64)
        self.error_count = np.zeros(self.num_envs, dtype=np.float64)

    def update(self, dones: Any, time_outs: Any, error_xy: Any) -> None:
        dones_np = _to_numpy(dones).astype(bool).reshape(self.num_envs)
        if time_outs is None:
            timeouts_np = np.zeros(self.num_envs, dtype=bool)
        else:
            timeouts_np = _to_numpy(time_outs).astype(bool).reshape(self.num_envs)
        err_np = _to_numpy(error_xy).astype(np.float64).reshape(self.num_envs)
        if not np.all(np.isfinite(err_np)):
            raise FloatingPointError("non-finite velocity tracking error during eval")
        active = ~self.finished
        self.error_sum[active] += err_np[active]
        self.error_count[active] += 1.0
        newly_fell = dones_np & ~timeouts_np & active
        self.fell |= newly_fell
        self.finished |= dones_np

    @property
    def all_finished(self) -> bool:
        return bool(self.finished.all())

    def finalize(self) -> dict[str, Any]:
        no_fall_rate = float((~self.fell).astype(np.float64).mean())
        per_env_error = self.error_sum / np.maximum(self.error_count, 1.0)
        tracking_error = float(per_env_error.mean())
        return {
            "no_fall_rate": no_fall_rate,
            "velocity_tracking_error": tracking_error,
            "env_episodes": self.num_envs,
            "fell_episodes": int(self.fell.sum()),
            "unfinished_episodes": int((~self.finished).sum()),
        }


def evaluate_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Validate everything that can fail before Kit boot: baseline, capability, episodes, task.

    Raises RefusalError / BaselineRequiredError (main catches and exits 2, like the existing
    arm-motion stability runner).
    """
    if not getattr(args, "baseline_json", None):
        raise RefusalError(
            "--baseline-json is REQUIRED for this gate (Phase 0 arm-stowed policy measured on the SAME "
            "eval protocol); refusing to run without it"
        )
    if not getattr(args, "checkpoint", None):
        raise RefusalError("--checkpoint is required")
    if not getattr(args, "output", None):
        raise RefusalError("--output is required")
    arm_interface = str(getattr(args, "arm_interface", "ee_ik"))
    arm_stowed = bool(getattr(args, "arm_stowed", False))
    arm_stowed_v2 = bool(getattr(args, "arm_stowed_v2", False))
    if arm_stowed and arm_stowed_v2:
        raise RefusalError("--arm-stowed (v1 layout) and --arm-stowed-v2 (v2 policy, arm held) are mutually exclusive")
    num_episodes, minimum = resolve_num_episodes(getattr(args, "num_episodes", None), arm_interface)
    task_id = default_task_id(
        arm_stowed, arm_interface, getattr(args, "task", None), arm_stowed_v2=arm_stowed_v2
    )
    capability = _CORE.load_capability(args.capability_config)
    baseline = _CORE.load_baseline_json(args.baseline_json, args.eval_protocol)
    same_eval = _CORE.load_json_if_present(getattr(args, "same_eval_v1_json", None))
    if same_eval is not None:
        # Validate provenance/protocol early (refuse before Kit boot).
        _GATE.extract_same_eval_v1_velocity_error(same_eval, eval_protocol=args.eval_protocol)
    return {
        "num_episodes": num_episodes,
        "min_env_episodes": minimum,
        "task_id": task_id,
        "layout_mode": layout_mode(arm_stowed, arm_stowed_v2),
        "arm_interface": arm_interface,
        "arm_stowed_v2": arm_stowed_v2,
        "capability": capability,
        "baseline": baseline,
        "same_eval_v1_baseline": same_eval,
    }


def _extract_arm_stowed_metrics(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(payload, Mapping):
        return None
    if "arm_stowed_v1" in payload and isinstance(payload["arm_stowed_v1"], Mapping):
        return dict(payload["arm_stowed_v1"])
    if isinstance(payload.get("no_fall"), Mapping):
        return {
            "no_fall_rate": payload["no_fall"].get("rate"),
            "velocity_tracking_error": payload.get("velocity_tracking_error"),
            "env_episodes": payload["no_fall"].get("env_episodes"),
        }
    return dict(payload)


def _extract_joint_target_metrics(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(payload, Mapping):
        return None
    if "joint_target_interface" in payload and isinstance(payload["joint_target_interface"], Mapping):
        return dict(payload["joint_target_interface"])
    return dict(payload)


def resolve_arm_stowed_v1(
    *,
    arm_stowed_run: bool,
    own_metrics: Mapping[str, Any] | None,
    arm_stowed_json: str | Path | None,
) -> dict[str, Any] | None:
    if arm_stowed_run and own_metrics is not None:
        return {
            "no_fall_rate": float(own_metrics["no_fall_rate"]),
            "velocity_tracking_error": float(own_metrics["velocity_tracking_error"]),
            "env_episodes": int(own_metrics["env_episodes"]),
            "note": "this run is the arm-stowed navigation case (arm held stowed, no random arm motion)",
        }
    other = _CORE.load_json_if_present(arm_stowed_json)
    return _extract_arm_stowed_metrics(other)


def resolve_joint_target_interface(
    *,
    arm_interface: str,
    own_metrics: Mapping[str, Any] | None,
    joint_target_json: str | Path | None,
) -> dict[str, Any] | None:
    if arm_interface == "joint_targets" and own_metrics is not None:
        return {
            "env_episodes": int(own_metrics["env_episodes"]),
            "arm_joint_targets_commanded_directly": True,
            "no_fall_rate": float(own_metrics["no_fall_rate"]),
            "velocity_tracking_error": float(own_metrics["velocity_tracking_error"]),
        }
    other = _CORE.load_json_if_present(joint_target_json)
    return _extract_joint_target_metrics(other)


def push_recovery_hook(checkpoint: str, *, task_id: str, output_path: str | Path) -> dict[str, Any]:
    """Reuse the existing push_recovery_eval.py command builder (never rewritten)."""
    csv_path = str(Path(output_path).with_suffix("")) + "_push_recovery.csv"
    # 6 magnitudes x 3 terrain levels matches the recorded Phase 0 baseline curve schema.
    command = _CORE.push_recovery_hook_command(
        checkpoint, task=task_id, output_csv=csv_path, terrain_levels="0,4,8"
    )
    return {
        "reuses": "policy/locomotion/eval/push_recovery_eval.py",
        "command": command,
        "csv_path": csv_path,
        "csv_provided": False,
    }


def assemble_eval_output(
    *,
    eval_protocol: str,
    policy_mode: str,
    arm_interface: str,
    checkpoint: str,
    task_id: str,
    seed: int,
    capability_config: str,
    metrics: Mapping[str, Any],
    baseline: Mapping[str, Any],
    steps_run: int,
    arm_stowed_run: bool,
    arm_interface_joint_targets: bool,
    arm_stowed_metrics: Mapping[str, Any] | None,
    joint_target_metrics: Mapping[str, Any] | None,
    push_recovery_curve: Mapping[str, Any] | None,
    output_path: str | Path,
    same_eval_v1_baseline: Mapping[str, Any] | None = None,
    arm_stowed_v2: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the eval JSON and feed the EXISTING verdict() (reused, thresholds unchanged)."""
    env_episodes = int(metrics["env_episodes"])
    no_fall_rate = float(metrics["no_fall_rate"])
    tracking_error = float(metrics["velocity_tracking_error"])
    no_fall = {
        "rate": no_fall_rate,
        "env_episodes": env_episodes,
        "random_arm_motion": not bool(arm_stowed_run),
        "commands_in_capability_range": True,
    }
    own_joint = None
    if arm_interface_joint_targets:
        own_joint = {
            "env_episodes": env_episodes,
            "arm_joint_targets_commanded_directly": True,
            "no_fall_rate": no_fall_rate,
            "velocity_tracking_error": tracking_error,
        }
    joint_target_interface = (
        own_joint if arm_interface_joint_targets else joint_target_metrics
    )
    measured = _CORE.assemble_measured_payload(
        eval_protocol=eval_protocol,
        no_fall=no_fall,
        velocity_tracking_error=tracking_error,
        push_recovery_curve=push_recovery_curve,
        arm_stowed_v1=arm_stowed_metrics,
        joint_target_interface=joint_target_interface,
    )
    gate_verdict = _GATE.verdict(
        measured,
        baseline,
        spec=_GATE.load_spec(),
        same_eval_v1_baseline=same_eval_v1_baseline,
    )
    hook = push_recovery_hook(checkpoint, task_id=task_id, output_path=output_path)
    hook["csv_provided"] = push_recovery_curve is not None
    output = {
        "schema": OUTPUT_SCHEMA,
        "label": "MEASURED",
        "eval_protocol": eval_protocol,
        "policy_mode": policy_mode,
        "arm_interface": arm_interface,
        "arm_stowed_navigation_case": bool(arm_stowed_run),
        "arm_stowed_v2_navigation_case": bool(arm_stowed_v2),
        "checkpoint": checkpoint,
        "task": task_id,
        "seed": int(seed),
        "env_episodes": env_episodes,
        "steps_run": int(steps_run),
        "capability_config": capability_config,
        "no_fall": no_fall,
        "velocity_tracking_error": tracking_error,
        "velocity_tracking_metric": VELOCITY_METRIC,
        "joint_target_interface": joint_target_interface,
        "push_recovery_curve": dict(push_recovery_curve) if push_recovery_curve is not None else None,
        "push_recovery_hook": hook,
        "measured": measured,
        "verdict": gate_verdict,
    }
    if arm_stowed_v2:
        output["arm_stowed_v2"] = {
            "no_fall_rate": no_fall_rate,
            "velocity_tracking_error": tracking_error,
            "env_episodes": env_episodes,
            "note": "v2 policy arm-stowed navigation case (arm held at stowed pose, no random arm motion)",
        }
    if extra:
        output.update(dict(extra))
    return output


def write_output_json(output: Mapping[str, Any], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser(add_sim_args: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(conflict_handler="resolve",
        description=(
            "JEPLO Lab 3.0 acceptance eval (v1 arm-stowed navigation or arm-aware v2 / joint_targets). "
            "Refuses to run without --baseline-json. Simulator part UNTESTED IN SIMULATOR."
        )
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="JEPLO CTS checkpoint (v1 or v2 layout).")
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Gym task id override (default: Play-v1 with --arm-stowed, Play-v2 otherwise, + -JointTargets for joint_targets).",
    )
    parser.add_argument(
        "--arm-stowed",
        action="store_true",
        default=False,
        help="Navigation case: flat arm-stowed v1 task/layout (845-D obs); arm held stowed (no random arm motion).",
    )
    parser.add_argument(
        "--arm-stowed-v2",
        action="store_true",
        default=False,
        help="Arm-stowed v2 navigation case: arm-aware Play-v2 task/layout (1051-D) and v2 policy, "
        "with the arm held at its stowed pose (no random arm motion).",
    )
    parser.add_argument(
        "--same-eval-v1-json",
        type=str,
        default=None,
        help="Optional same-eval v1 eval JSON (eval_v1_arm_stowed.json) for criterion b; the recorded "
        "Phase 0 comparison is always reported beside it.",
    )
    parser.add_argument(
        "--arm-interface",
        choices=ARM_INTERFACES,
        default="ee_ik",
        help="Arm controller interface; 'joint_targets' selects the <task>-JointTargets variant (>= 256 env-episodes).",
    )
    parser.add_argument(
        "--baseline-json",
        type=str,
        default=None,
        help="REQUIRED Phase 0 arm-stowed baseline JSON for the same eval protocol (refuses without it).",
    )
    parser.add_argument("--eval-protocol", type=str, default=DEFAULT_EVAL_PROTOCOL)
    parser.add_argument(
        "--capability-config",
        type=str,
        default=str(_CONFIG.resolve_repo_path(DEFAULT_CAPABILITY_REL)),
        help="Capability YAML (configs/capabilities/*.yaml) defining the command envelope.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=None,
        help="Env-episodes (>= 4096 standard / >= 256 joint_targets; default is the minimum).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-recovery-csv", type=str, default=None, help="CSV from push_recovery_eval.py.")
    parser.add_argument("--arm-stowed-json", type=str, default=None, help="Prior arm-stowed eval JSON (criterion d).")
    parser.add_argument(
        "--joint-target-json", type=str, default=None, help="Prior joint-target eval JSON (criterion e)."
    )
    parser.add_argument("--output", type=str, required=True, help="Output JSON path.")
    parser.add_argument("--device", type=str, default=None)
    if add_sim_args:
        from common.cerberus_compat.launcher import add_launcher_args

        add_launcher_args(parser)
        parser.set_defaults(enable_cameras=False)
    return parser


# ---------------------------------------------------------------------------
# Simulator path (lazy imports; UNTESTED IN SIMULATOR)
# ---------------------------------------------------------------------------
def _expected_shapes(layout, cfg: dict[str, Any], num_actions: int) -> tuple[dict, dict]:
    policy = cfg["policy"]
    est = cfg["estimator"]
    policy_shapes = _CHECKPOINT_IO.expected_jeplo_policy_shapes(
        actor_input_dim=layout.teacher_actor_input_dim,
        critic_input_dim=layout.critic_input_dim,
        proprio_hist_dim=layout.proprio_hist_dim,
        height_scan_dim=layout.height_scan_dim,
        priv_dim=layout.priv_dim,
        jepa_feature_dim=layout.jepa_feature_dim,
        num_actions=num_actions,
        actor_hidden_dims=tuple(int(v) for v in policy["actor_hidden_dims"]),
        critic_hidden_dims=tuple(int(v) for v in policy["critic_hidden_dims"]),
        noise_std_key=str(policy.get("noise_std_key", "std")),
    )
    estimator_shapes = _CHECKPOINT_IO.expected_jeplo_estimator_shapes(
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=int(est["num_depth_channels"]),
        action_hist_dim=int(num_actions) * int(est["update_interval"]),
        sigreg_knots=int(est["sigreg_knots"]),
    )
    return policy_shapes, estimator_shapes


def _load_jepo_policy(checkpoint: str, layout, cfg: dict[str, Any], device):
    """Build CTS policy + estimator for the selected layout and load the checkpoint weights."""
    import torch

    from policy.locomotion.plugins.jeplo_lab3.rl.actor_critic_teacher_cts import (
        ActorCriticTeacherCTS,
    )
    from policy.locomotion.plugins.jeplo_lab3.rl.jepa_estimator_sensor_ss import (
        JepaEstimatorSensorSS,
    )

    loaded = torch.load(checkpoint, map_location=device, weights_only=False)
    policy_sd = _CHECKPOINT_IO.extract_policy_state_dict(loaded)
    estimator_sd = _CHECKPOINT_IO.extract_estimator_state_dict(loaded)
    policy_cfg = cfg["policy"]
    est_cfg = cfg["estimator"]
    num_actions = 12
    policy_shapes, estimator_shapes = _expected_shapes(layout, cfg, num_actions)

    report = _CHECKPOINT_IO.validate_state_dict(policy_sd, policy_shapes)
    if not report["ok"]:
        raise ValueError(
            f"Checkpoint policy shapes do not match the selected layout ({layout.name}): {report}. "
            "Use --arm-stowed for a v1 (845-D) checkpoint, or expand it to the arm-aware layout first."
        )
    policy = ActorCriticTeacherCTS(
        num_actions=num_actions,
        layout=layout,
        jepa_feature_dim=int(policy_cfg["jepa_feature_dim"]),
        actor_hidden_dims=tuple(int(v) for v in policy_cfg["actor_hidden_dims"]),
        critic_hidden_dims=tuple(int(v) for v in policy_cfg["critic_hidden_dims"]),
        init_noise_std=float(policy_cfg["init_noise_std"]),
    )
    policy.load_state_dict(policy_sd, strict=True)

    estimator = JepaEstimatorSensorSS(
        temporal_steps=layout.history_length,
        num_one_step_obs=layout.frame_dim,
        prop_hist_dim=layout.proprio_hist_dim,
        num_depth_channels=int(est_cfg["num_depth_channels"]),
        action_hist_dim=num_actions * int(est_cfg["update_interval"]),
        sigreg_num_slices=int(est_cfg["sigreg_num_slices"]),
        sigreg_coef=float(est_cfg["sigreg_coef"]),
    )
    if estimator_sd is None:
        raise ValueError("Checkpoint has no estimator_state_dict; the CTS policy requires the JEPA estimator.")
    est_report = _CHECKPOINT_IO.validate_state_dict(estimator_sd, estimator_shapes)
    if not est_report["ok"]:
        raise ValueError(f"Checkpoint estimator shapes do not match the selected layout: {est_report}")
    estimator.load_state_dict(estimator_sd, strict=True)
    policy.to(device)
    estimator.to(device)
    policy.eval()
    estimator.eval()
    return policy, estimator, int(est_cfg["update_interval"])


class _JepoInferencePolicy:
    """50 Hz actor + 10 Hz JEPA sensor estimator (mirrors OnPolicyRunnerTeacherCTS inference)."""

    def __init__(self, policy, estimator, update_interval: int, device: str):
        self.policy = policy
        self.estimator = estimator
        self.update_interval = int(update_interval)
        self.device = device
        self.step_counter = 0
        self.hidden = None
        self.sensor_latent = None

    def _obs_and_depth(self, obs, extras):

        policy_obs = None
        depth = None
        if isinstance(obs, Mapping):
            policy_obs = obs.get("policy", obs)
            depth = obs.get("depth")
        elif hasattr(obs, "get") and hasattr(obs, "batch_size"):
            keys = set(obs.keys())
            policy_obs = obs["policy"] if "policy" in keys else obs
            depth = obs["depth"] if "depth" in keys else None
        else:
            policy_obs = obs
        if depth is None and isinstance(extras, Mapping):
            observations = extras.get("observations")
            if isinstance(observations, Mapping) and "depth" in observations:
                depth = observations["depth"]
            elif isinstance(observations, Mapping) and "policy" in observations:
                policy_obs = observations["policy"]
            if depth is None:
                depth = extras.get("depth")
        if depth is None:
            raise RuntimeError("environment returned no depth observation for the JEPLO estimator")
        device = getattr(self, "device", None)
        if device is None:
            return policy_obs, depth
        return policy_obs.to(device), depth.to(device)

    @property
    def last_obs_policy(self):
        return None

    def reset_dones(self, dones) -> None:
        if self.hidden is None:
            return
        mask = dones.bool()
        if bool(mask.any()):
            self.hidden[mask] = 0.0
            self.sensor_latent[mask] = 0.0

    def __call__(self, obs, extras=None):
        import torch

        with torch.inference_mode():
            policy_obs, depth = self._obs_and_depth(obs, extras)
            batch = policy_obs.shape[0]
            if self.hidden is None:
                self.hidden = torch.zeros(
                    batch, self.estimator.get_hidden_dim(), device=self.device, dtype=policy_obs.dtype
                )
                self.sensor_latent = torch.zeros(
                    batch, self.estimator.get_feature_dim(), device=self.device, dtype=policy_obs.dtype
                )
            prop_hist = self.policy.extract_student_proprio_hist(policy_obs)
            if self.step_counter % self.update_interval == 0:
                feature, hidden = self.estimator(prop_hist=prop_hist, depth_stack=depth, hidden=self.hidden)
                self.sensor_latent = feature
                self.hidden = hidden
            student_latent = self.policy.student_encoder(prop_hist, self.sensor_latent)
            current_proprio = prop_hist[..., : self.policy.student_proprio_dim]
            actions = self.policy.actor(torch.cat([current_proprio, student_latent], dim=-1))
            self.step_counter += 1
            return actions


def _apply_fixed_commands(raw_env, commands) -> None:
    """Pin the plugin env's internal JEPLO commands (it has no command_manager term)."""
    if hasattr(raw_env, "_cmd_lin_vel"):
        raw_env._cmd_lin_vel[:, :] = commands[:, :2]
    if hasattr(raw_env, "_cmd_ang_vel"):
        raw_env._cmd_ang_vel[:, 0] = commands[:, 2]
    if hasattr(raw_env, "_cmd_in_place_rotation"):
        raw_env._cmd_in_place_rotation[:] = False
    if hasattr(raw_env, "_cmd_in_place_ang_vel"):
        raw_env._cmd_in_place_ang_vel[:] = 0.0
    if hasattr(raw_env, "_cmd_heading_offset"):
        raw_env._cmd_heading_offset[:] = 0.0


def _patch_obs_commands(obs, commands, layout, device) -> Any:
    """Overwrite the command columns of every history frame in the initial observation."""
    import torch

    policy_obs = obs["policy"] if hasattr(obs, "keys") and "policy" in obs else obs
    from policy.locomotion.jeplo_layout.layout_spec import BASE_PROPRIO_TERMS

    _cursor = 0
    _lo = _hi = None
    for _name, _dim in BASE_PROPRIO_TERMS:
        if _name == "cmd_lin_vel":
            _lo = _cursor
        if _name == "cmd_ang_vel":
            _hi = _cursor + int(_dim)
        _cursor += int(_dim)
    if _lo is None or _hi is None:
        raise RuntimeError("velocity command terms not found in BASE_PROPRIO_TERMS")
    cmd_slice = slice(_lo, _hi)
    scaled = torch.stack(
        [commands[:, 0] * 2.0, commands[:, 1] * 2.0, commands[:, 2] * 0.25], dim=-1
    ).to(device=device, dtype=policy_obs.dtype)
    frame_dim = layout.frame_dim
    new_policy_obs = policy_obs.clone()
    for frame in range(layout.history_length):
        start = frame * frame_dim + cmd_slice.start
        stop = frame * frame_dim + cmd_slice.stop
        new_policy_obs[:, start:stop] = scaled
    if new_policy_obs is not policy_obs:
        if hasattr(obs, "set"):
            obs = obs.clone()
            obs["policy"] = new_policy_obs
            return obs
        return new_policy_obs
    return obs


def _hold_arm_stowed(raw_env) -> None:
    """Pin the arm-aware env's goal buffers to the stowed (default) arm pose (v2-stowed case)."""
    import torch

    from common.cerberus_compat.isaac_data import as_tensor
    from policy.locomotion.tasks.arm_aware_v2 import env_terms, torch_ops

    env_terms.ensure_arm_goal_buffers(raw_env)
    arm_ids = getattr(raw_env, "_arm_joint_ids_t", None)
    if arm_ids is None:
        raise RuntimeError("arm-aware env has no _arm_joint_ids_t; cannot hold arm stowed")
    default_q = as_tensor(raw_env._robot.data.default_joint_pos)[:, arm_ids].to(torch.float32)
    pos, rot = torch_ops.forward_kinematics(default_q)
    raw_env.arm_goal_q[:] = default_q
    raw_env.arm_goal_pos_b[:] = pos.to(dtype=raw_env.arm_goal_pos_b.dtype)
    raw_env.arm_goal_rot_b[:] = rot.to(dtype=raw_env.arm_goal_rot_b.dtype)


def _run(args, preflight: dict[str, Any]) -> int:
    import gymnasium as gym
    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from common.cerberus_compat.isaac_data import as_tensor
    from policy.locomotion.jeplo_layout.layout_spec import (
        arm_aware_layout,
        jeplo_v1_layout,
    )
    from policy.locomotion.plugins.jeplo_lab3.env import register as jeplo_env_register

    if hasattr(jeplo_env_register, "register_all"):
        jeplo_env_register.register_all()

    task_id = preflight["task_id"]
    try:
        gym.spec(task_id)
    except Exception as exc:
        registered = getattr(jeplo_env_register, "TASK_IDS", ())
        raise RuntimeError(
            f"Gym task id {task_id!r} is not registered. Registered JEPLO task ids: {registered}. "
            "The -JointTargets variant is being added by the env track; pass --task explicitly if it differs."
        ) from exc

    env_cfg = load_env_cfg(task_id)
    num_envs = int(preflight["num_episodes"])
    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = num_envs
    elif hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = num_envs
    else:
        raise ValueError("env cfg exposes neither scene.num_envs nor num_envs")
    env_cfg.seed = int(args.seed)
    if args.device is not None:
        env_cfg.sim.device = args.device
    arm_stowed_v2 = bool(getattr(args, "arm_stowed_v2", False))
    if arm_stowed_v2:
        # Hold the arm: disable the random goal resampling events; goals are pinned below.
        for _event_name in ("arm_pose_goal_reset", "arm_pose_goal_interval"):
            if hasattr(env_cfg, "events") and hasattr(env_cfg.events, _event_name):
                setattr(env_cfg.events, _event_name, None)

    layout = jeplo_v1_layout() if args.arm_stowed else arm_aware_layout()
    cfg = _CONFIG.load_config()
    cfg["observation"]["arm_aware"] = bool(not args.arm_stowed)
    device = str(args.device or getattr(env_cfg.sim, "device", "cuda:0"))
    if "cuda" in device and not torch.cuda.is_available():
        print(f"[WARNING] requested device {device} but CUDA is unavailable; using cpu")
        device = "cpu"

    env = gym.make(task_id, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    obs = env.get_observations()
    if arm_stowed_v2:
        _hold_arm_stowed(raw_env)
        obs = env.get_observations()
    policy_obs, _ = _JepoInferencePolicy._obs_and_depth(None, obs, None)
    if int(policy_obs.shape[1]) != int(layout.observation_space):
        raise ValueError(
            f"Task {task_id!r} observation dim {policy_obs.shape[1]} != layout {layout.name} "
            f"expected {layout.observation_space}"
        )

    policy, estimator, update_interval = _load_jepo_policy(args.checkpoint, layout, cfg, device)
    inference = _JepoInferencePolicy(policy, estimator, update_interval, device)

    command_np = _CORE.sample_capability_commands(
        num_envs, preflight["capability"], seed=int(args.seed)
    )
    commands = torch.as_tensor(command_np, device=getattr(raw_env, "device", device), dtype=torch.float32)
    _apply_fixed_commands(raw_env, commands)
    obs = _patch_obs_commands(obs, commands, layout, getattr(raw_env, "device", device))

    tracker = EpisodeTracker(num_envs)
    robot = raw_env.scene["robot"] if hasattr(raw_env, "scene") else raw_env._robot
    max_steps = int(getattr(raw_env, "max_episode_length", 0) or 0)
    if max_steps <= 0:
        episode_length_s = float(getattr(env_cfg, "episode_length_s", 25.0))
        dt = float(getattr(env_cfg.sim, "dt", 0.005)) * int(getattr(env_cfg, "decimation", 4))
        max_steps = max(1, round(episode_length_s / dt))
    steps_run = 0
    with torch.inference_mode():
        for _step in range(max_steps):
            _apply_fixed_commands(raw_env, commands)
            actions = inference(obs)
            next_obs, _rew, dones, extras = env.step(actions)
            steps_run += 1
            actual_xy = as_tensor(robot.data.root_lin_vel_b)[:, :2].to(torch.float32)
            active_err = torch.linalg.norm(commands[:, :2] - actual_xy, dim=1)
            timeouts = extras.get("time_outs") if isinstance(extras, Mapping) else None
            tracker.update(dones, timeouts, active_err.cpu().numpy())
            obs = next_obs
            inference.reset_dones(dones)
            if tracker.all_finished:
                break

    metrics = tracker.finalize()
    push_curve = None
    if args.push_recovery_csv:
        push_curve = _CORE.load_push_recovery_curve_csv(args.push_recovery_csv)
    arm_stowed_metrics = resolve_arm_stowed_v1(
        arm_stowed_run=bool(args.arm_stowed),
        own_metrics=metrics if args.arm_stowed else None,
        arm_stowed_json=args.arm_stowed_json,
    )
    own_joint = (
        metrics if args.arm_interface == "joint_targets" else None
    )
    joint_metrics = resolve_joint_target_interface(
        arm_interface=args.arm_interface,
        own_metrics=own_joint,
        joint_target_json=args.joint_target_json,
    )
    output = assemble_eval_output(
        eval_protocol=args.eval_protocol,
        policy_mode=preflight["layout_mode"],
        arm_interface=args.arm_interface,
        checkpoint=args.checkpoint,
        task_id=task_id,
        seed=args.seed,
        capability_config=args.capability_config,
        metrics=metrics,
        baseline=preflight["baseline"],
        steps_run=steps_run,
        arm_stowed_run=bool(args.arm_stowed or arm_stowed_v2),
        arm_interface_joint_targets=args.arm_interface == "joint_targets",
        arm_stowed_metrics=arm_stowed_metrics,
        joint_target_metrics=joint_metrics,
        push_recovery_curve=push_curve,
        output_path=args.output,
        same_eval_v1_baseline=preflight.get("same_eval_v1_baseline"),
        arm_stowed_v2=arm_stowed_v2,
    )
    out_path = write_output_json(output, args.output)
    print(
        f"[eval_jeplo_lab3] wrote {out_path}: no_fall={metrics['no_fall_rate']:.3f} "
        f"tracking_error={metrics['velocity_tracking_error']:.4f} "
        f"gate_pass={output['verdict']['pass']} adversarial_gate={output['verdict']['adversarial_gate']}"
    )
    env.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(add_sim_args=True)
    args = parser.parse_args(argv)
    args.enable_cameras = False
    try:
        preflight = evaluate_preflight(args)
    except (_GATE.BaselineRequiredError, RefusalError, ValueError) as exc:
        print(f"[eval_jeplo_lab3] refusing: {exc}", file=sys.stderr)
        return 2

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        return _run(args, preflight)
    except Exception:  # noqa: BLE001 - Kit exits 0 on close; traceback is the only failure evidence
        import traceback

        traceback.print_exc()
        return 1
    finally:
        sys.stdout.flush()
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
