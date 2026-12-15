"""Pure-python helpers for the arm-aware v2 configuration YAML.

Import-safe on CPU (no torch / isaaclab / gymnasium): env_cfg, agent_cfg, train_v2 and the eval
runner all read their numbers from ``configs/arm_aware_v2.yaml`` through this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from common.cerberus_description.go2_arx5_spec import ARX5_ARM_JOINTS
from common.cerberus_eval.scene_assertions import contract_joint_order

CONFIG_PATH: Path = Path(__file__).with_name("configs") / "arm_aware_v2.yaml"
REPO_ROOT: Path = Path(__file__).resolve().parents[4]

#: Task ids (the exact strings requested by TASK_leg2; registered in register.py).
TRAIN_TASK_ID = "Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-v2"
PLAY_TASK_ID = "Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else CONFIG_PATH
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config {p} did not parse to a mapping")
    return data


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve a config path relative to the repo root (never a hardcoded absolute path in code)."""
    p = Path(value)
    return p if p.is_absolute() else (REPO_ROOT / p)


def layout_dimensions(config: dict[str, Any] | None = None) -> dict[str, int]:
    """Derive the frame/history dimensions from the YAML blocks and validate their arithmetic."""
    cfg = config or load_config()
    obs = cfg["observation"]
    base = int(obs["base_v1_dim"])
    arm = int(obs["arm_joint_pos_dim"]) + int(obs["arm_joint_vel_dim"]) + int(obs["dcpc_dim"])
    frame = base + arm
    history = int(obs["history_length"])
    return {
        "base_v1_dim": base,
        "arm_extra_dim": arm,
        "frame_dim": frame,
        "history_length": history,
        "total_dim": frame * history,
    }


def validate_config(config: dict[str, Any] | None = None) -> None:
    """Raise ValueError if the YAML violates the task contract or the ARX5/Go2 joint names."""
    cfg = config or load_config()
    dims = layout_dimensions(cfg)
    obs = cfg["observation"]
    if dims["arm_extra_dim"] != int(obs["arm_extra_dim"]):
        raise ValueError(f"arm extra dim mismatch: derived {dims['arm_extra_dim']} vs config {obs['arm_extra_dim']}")
    if dims["frame_dim"] != int(obs["frame_dim"]):
        raise ValueError(f"frame dim mismatch: derived {dims['frame_dim']} vs config {obs['frame_dim']}")
    if dims["total_dim"] != int(obs["total_dim"]):
        raise ValueError(f"total obs dim mismatch: derived {dims['total_dim']} vs config {obs['total_dim']}")
    if dims["total_dim"] != 1260:
        raise ValueError(f"expected 1260 total obs dims (252 x 5), got {dims['total_dim']}")
    if obs["history_order"] not in ("time", "term"):
        raise ValueError(f"observation.history_order must be a Lab 3.0 value ('time' or 'term'), got {obs['history_order']!r}")
    if tuple(obs["arm_joint_names"]) != tuple(ARX5_ARM_JOINTS):
        raise ValueError(f"arm_joint_names {obs['arm_joint_names']} != ARX5_ARM_JOINTS {list(ARX5_ARM_JOINTS)}")
    unknown = [j for j in obs["arm_joint_names"] if j not in ARX5_ARM_JOINTS]
    if unknown:
        raise ValueError(f"unknown arm joint names: {unknown}")
    action = cfg["action"]
    expected_leg_order = contract_joint_order()
    if list(action["joints"]) != expected_leg_order:
        raise ValueError("action.joints must be the 12 Go2 leg joints in contract order")
    if int(action["dim"]) != len(expected_leg_order):
        raise ValueError(f"action.dim must be 12, got {action['dim']}")
    if bool(action["arm_is_not_in_action"]) is not True:
        raise ValueError("action.arm_is_not_in_action must be true")
    if float(action["arm_ik_scale"]) <= 0.0:
        raise ValueError("action.arm_ik_scale must be > 0")
    training = cfg["training"]
    if int(training["num_envs"]) != 4096 or int(training["num_steps_per_env"]) != 24 or int(training["max_updates"]) != 3000:
        raise ValueError("training schedule does not match the pre-registered 4096/24/3000 recipe")
    if int(cfg["schedule_arithmetic"]["env_steps_total"]) != int(training["max_updates"]) * int(training["num_steps_per_env"]) * int(training["num_envs"]):
        raise ValueError("schedule_arithmetic.env_steps_total is inconsistent with the training block")
    hit = cfg["hit"]
    if not (0.0 <= float(hit["rho_critical"]) < float(hit["rho_soft"])):
        raise ValueError("HIT thresholds must satisfy 0 <= rho_critical < rho_soft")
    if cfg["reachable_pose_set"]["contact_check"] is not None and not callable(cfg["reachable_pose_set"]["contact_check"]):
        # YAML cannot hold a callable; only null is expected here (the hook is supplied on the GPU box).
        raise ValueError("reachable_pose_set.contact_check in YAML must be null; pass a callable to the sampler")


def apply_training_to_agent_cfg(agent_cfg: Any, config: dict[str, Any] | None = None) -> str:
    """Apply every PPO/model value from the YAML to an RSL-RL runner cfg object.

    Returns a short note on the learning-rate schedule. RSL-RL 5.5.1 PPO supports only ``fixed`` and
    ``adaptive`` schedules (checked upstream docs/source, 2026-12-15); the requested linear
    3e-4 -> 1e-6 decay is therefore NOT applied: the run uses ``fixed`` at ``lr_initial`` and
    records ``lr_final`` as unsupported. Callers log this note in the run params.
    """
    cfg = config or load_config()
    t = cfg["training"]
    agent_cfg.seed = int(t["seed"])
    agent_cfg.num_steps_per_env = int(t["num_steps_per_env"])
    agent_cfg.max_iterations = int(t["max_updates"])
    agent_cfg.experiment_name = str(cfg["meta"]["name"])
    agent_cfg.actor.hidden_dims = [int(v) for v in t["actor_hidden_dims"]]
    agent_cfg.critic.hidden_dims = [int(v) for v in t["critic_hidden_dims"]]
    agent_cfg.actor.activation = str(t["activation"])
    agent_cfg.critic.activation = str(t["activation"])
    agent_cfg.actor.obs_normalization = bool(t["empirical_normalization"])
    agent_cfg.critic.obs_normalization = bool(t["empirical_normalization"])
    alg = agent_cfg.algorithm
    alg.learning_rate = float(t["lr_initial"])
    alg.schedule = "fixed"
    alg.gamma = float(t["gamma"])
    alg.lam = float(t["lam"])
    alg.clip_param = float(t["clip_param"])
    alg.entropy_coef = float(t["entropy_coef"])
    alg.num_learning_epochs = int(t["num_learning_epochs"])
    alg.num_mini_batches = int(t["num_mini_batches"])
    alg.max_grad_norm = float(t["max_grad_norm"])
    note = (
        f"lr schedule {t['lr_schedule']} lr_initial={t['lr_initial']} -> lr_final={t['lr_final']}: NOT APPLIED "
        "(rsl-rl PPO supports only fixed/adaptive; using fixed at lr_initial)"
    )
    try:
        agent_cfg.algorithm_note = note
    except Exception:  # noqa: BLE001 - configclass may be frozen; the caller logs the note anyway
        pass
    return note
