"""Pure-Python YAML config loader/validator for the JEPLO CTS Lab 3.0 training entry.

No torch/isaaclab imports: importable and testable on the CPU-only laptop. The YAML lives at
``policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml``; every hyperparameter the
train entry/runner uses comes from there (nothing is duplicated as a numeric default here except
structural checks).
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import yaml

CONFIG_PATH: Path = Path(__file__).resolve().parents[1] / "configs" / "jeplo_lab3_cts.yaml"
_LAYOUT_SPEC_PATH: Path = Path(__file__).resolve().parents[3] / "jeplo_layout" / "layout_spec.py"
REPO_ROOT: Path = Path(__file__).resolve().parents[5]
_LAYOUT_SPEC_CACHE = None


def _load_layout_spec():
    global _LAYOUT_SPEC_CACHE
    if _LAYOUT_SPEC_CACHE is not None:
        return _LAYOUT_SPEC_CACHE
    name = "_jeplo_layout_spec_for_config"
    if name in sys.modules:
        _LAYOUT_SPEC_CACHE = sys.modules[name]
        return _LAYOUT_SPEC_CACHE
    spec = importlib.util.spec_from_file_location(name, _LAYOUT_SPEC_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    _LAYOUT_SPEC_CACHE = module
    return module


def resolve_repo_path(value: str | Path) -> Path:
    """Resolve a config path relative to the repository root (no absolute paths in config/code)."""
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path)


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    with open(cfg_path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"config {cfg_path} did not parse to a mapping")
    validate_config(data)
    return data


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _nonnegative_int(name: str, value) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _positive_number(name: str, value) -> float:
    number = float(value)
    if not number > 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return number


def observation_layout_from_config(cfg: dict):
    """Build the pure layout-spec ``ObservationLayout`` described by ``cfg['observation']``."""
    obs = cfg["observation"]
    layout_spec = _load_layout_spec()
    layout = layout_spec.ObservationLayout(
        arm_aware=bool(obs["arm_aware"]),
        history_length=int(obs["history_length"]),
        height_scan_dim=int(obs["height_scan_dim"]),
    )
    layout.check_consistency()
    return layout


def validate_config(cfg: dict) -> None:
    """Raise ValueError on malformed/contradictory JEPLO CTS training configurations."""
    if not isinstance(cfg, dict):
        raise ValueError("config root must be a mapping")
    for section in ("meta", "tasks", "training", "algorithm", "policy", "estimator", "observation", "env", "run"):
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ValueError(f"config missing mapping section {section!r}")

    if int(cfg["meta"].get("schema", 0)) != 1:
        raise ValueError("meta.schema must be 1")
    for key in ("arm_aware", "reproduction"):
        task_id = cfg["tasks"].get(key)
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"tasks.{key} must be a non-empty task id string")

    training = cfg["training"]
    _positive_int("training.num_envs", training["num_envs"])
    _positive_int("training.num_steps_per_env", training["num_steps_per_env"])
    _nonnegative_int("training.max_total_iterations", training["max_total_iterations"])
    if training.get("iterations") is not None:
        _nonnegative_int("training.iterations", training["iterations"])
    _positive_int("training.save_interval", training["save_interval"])
    _nonnegative_int("training.seed", training["seed"])
    if not isinstance(training.get("logger"), str) or training["logger"] not in (
        "tensorboard",
        "wandb",
        "neptune",
    ):
        raise ValueError("training.logger must be one of tensorboard/wandb/neptune")
    if not isinstance(training.get("empirical_normalization"), bool):
        raise ValueError("training.empirical_normalization must be a bool")
    if training["empirical_normalization"]:
        raise ValueError(
            "training.empirical_normalization=True is not supported: JEPLO forces empirical_normalization=False "
            "(no observation-normalizer state exists in v1 checkpoints and the expanded layout cannot remap it)"
        )
    if not isinstance(training.get("export_onnx_on_save", True), bool):
        raise ValueError("training.export_onnx_on_save must be a bool")
    _positive_int("training.onnx_opset", training.get("onnx_opset", 20))

    alg = cfg["algorithm"]
    _positive_int("algorithm.num_learning_epochs", alg["num_learning_epochs"])
    _positive_int("algorithm.num_mini_batches", alg["num_mini_batches"])
    _positive_number("algorithm.clip_param", alg["clip_param"])
    _positive_number("algorithm.gamma", alg["gamma"])
    _positive_number("algorithm.lam", alg["lam"])
    _positive_number("algorithm.learning_rate", alg["learning_rate"])
    _positive_number("algorithm.student_encoder_learning_rate", alg["student_encoder_learning_rate"])
    if float(alg["student_encoder_loss_coef"]) < 0.0:
        raise ValueError("algorithm.student_encoder_loss_coef must be >= 0")
    _positive_number("algorithm.max_grad_norm", alg["max_grad_norm"])
    if alg["schedule"] not in ("fixed", "adaptive"):
        raise ValueError(f"algorithm.schedule must be fixed/adaptive, got {alg['schedule']!r}")
    if alg["schedule"] == "adaptive":
        _positive_number("algorithm.desired_kl", alg["desired_kl"])
    ratio = float(alg["student_env_ratio"])
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"algorithm.student_env_ratio must be in [0, 1], got {ratio}")
    warmup = alg["warmup_iters"]
    if not isinstance(warmup, (list, tuple)) or len(warmup) != 2:
        raise ValueError("algorithm.warmup_iters must be [teacher_only_end, full_cts_start]")
    warmup_end, full_cts = int(warmup[0]), int(warmup[1])
    if not 0 <= warmup_end <= full_cts:
        raise ValueError("algorithm.warmup_iters must satisfy 0 <= teacher_only_end <= full_cts_start")
    if not isinstance(alg.get("normalize_advantage_per_mini_batch"), bool):
        raise ValueError("algorithm.normalize_advantage_per_mini_batch must be a bool")

    policy = cfg["policy"]
    for key in ("actor_hidden_dims", "critic_hidden_dims"):
        dims = policy.get(key)
        if not isinstance(dims, list) or not dims or not all(_positive_int(f"policy.{key}", d) for d in dims):
            raise ValueError(f"policy.{key} must be a non-empty list of positive ints")
    if policy.get("noise_std_type") not in ("scalar", "log"):
        raise ValueError("policy.noise_std_type must be scalar/log")
    if policy.get("noise_std_key") not in ("std", "log_std"):
        raise ValueError("policy.noise_std_key must be std/log_std")
    _positive_number("policy.init_noise_std", policy["init_noise_std"])
    _positive_int("policy.jepa_feature_dim", policy["jepa_feature_dim"])

    layout = observation_layout_from_config(cfg)
    if int(policy["jepa_feature_dim"]) != int(layout.jepa_feature_dim):
        raise ValueError(
            f"policy.jepa_feature_dim={policy['jepa_feature_dim']} != layout jepa feature dim "
            f"{layout.jepa_feature_dim}"
        )

    est = cfg["estimator"]
    update_interval = _positive_int("estimator.update_interval", est["update_interval"])
    _positive_int("estimator.num_depth_channels", est["num_depth_channels"])
    _positive_number("estimator.learning_rate", est["learning_rate"])
    _positive_int("estimator.num_mini_batches", est["num_mini_batches"])
    _positive_int("estimator.num_learning_epochs", est["num_learning_epochs"])
    _positive_number("estimator.max_grad_norm", est["max_grad_norm"])
    _positive_int("estimator.sigreg_num_slices", est["sigreg_num_slices"])
    _positive_number("estimator.sigreg_coef", est["sigreg_coef"])
    _positive_int("estimator.sigreg_knots", est["sigreg_knots"])
    if int(training["num_steps_per_env"]) // update_interval + 1 < 2:
        raise ValueError(
            "training.num_steps_per_env // estimator.update_interval + 1 must be >= 2 so the "
            "estimator rollout has at least one prediction transition"
        )

    env = cfg["env"]
    payload = env.get("arm_payload")
    if not isinstance(payload, dict):
        raise ValueError("env.arm_payload must be a mapping")
    if not isinstance(payload.get("enabled"), bool):
        raise ValueError("env.arm_payload.enabled must be a bool")
    range_kg = payload.get("range_kg")
    if not isinstance(range_kg, (list, tuple)) or len(range_kg) != 2:
        raise ValueError("env.arm_payload.range_kg must be [low, high]")
    low, high = float(range_kg[0]), float(range_kg[1])
    if low < 0.0 or high < low:
        raise ValueError(f"env.arm_payload.range_kg must satisfy 0 <= low <= high, got {range_kg}")
    _positive_number("env.arm_payload.base_mass_kg", payload["base_mass_kg"])
    mount = payload.get("mount_xyz_m")
    if not isinstance(mount, (list, tuple)) or len(mount) != 3:
        raise ValueError("env.arm_payload.mount_xyz_m must be [x, y, z]")
    if float(payload.get("com_jitter_m", 0.0)) < 0.0:
        raise ValueError("env.arm_payload.com_jitter_m must be >= 0")

    run = cfg["run"]
    _positive_number("run.measure_throughput_minutes", run["measure_throughput_minutes"])
    if not isinstance(run.get("throughput_json"), str) or not run["throughput_json"]:
        raise ValueError("run.throughput_json must be a non-empty path string")
    if not isinstance(run.get("output_root"), str) or not run["output_root"]:
        raise ValueError("run.output_root must be a non-empty path string")
    max_minutes = run.get("max_minutes")
    if max_minutes is not None and float(max_minutes) <= 0.0:
        raise ValueError("run.max_minutes must be null or > 0")
    if run.get("resume_checkpoint") is not None and not isinstance(run["resume_checkpoint"], str):
        raise ValueError("run.resume_checkpoint must be null or a path string")
    if not isinstance(run.get("reset_iteration_counters_on_warm_start", True), bool):
        raise ValueError("run.reset_iteration_counters_on_warm_start must be a bool")


def runner_config(cfg: dict) -> dict:
    """Flatten the YAML into the dict shape ``OnPolicyRunnerTeacherCTS``/rsl-rl Logger expect."""
    validate_config(cfg)
    training = cfg["training"]
    run = cfg["run"]
    return {
        "num_steps_per_env": int(training["num_steps_per_env"]),
        "save_interval": int(training["save_interval"]),
        "seed": int(training["seed"]),
        "empirical_normalization": bool(training["empirical_normalization"]),
        "logger": str(training["logger"]),
        "run_name": str(training.get("run_name", "")),
        "experiment_name": str(training.get("experiment_name", "jeplo_lab3")),
        "check_for_nan": bool(training.get("check_for_nan", True)),
        "export_onnx_on_save": bool(training.get("export_onnx_on_save", True)),
        "onnx_opset": int(training.get("onnx_opset", 20)),
        "max_minutes": None if run.get("max_minutes") is None else float(run["max_minutes"]),
        "algorithm": copy.deepcopy(cfg["algorithm"]),
        "policy": copy.deepcopy(cfg["policy"]),
        "estimator": copy.deepcopy(cfg["estimator"]),
        "observation": copy.deepcopy(cfg["observation"]),
        "env": copy.deepcopy(cfg["env"]),
        "run": copy.deepcopy(run),
        "meta": copy.deepcopy(cfg["meta"]),
    }


def apply_cli_overrides(
    cfg: dict,
    *,
    num_envs: int | None = None,
    max_iterations: int | None = None,
    iterations: int | None = None,
    seed: int | None = None,
    run_name: str | None = None,
    logger: str | None = None,
    max_minutes: float | None = None,
    throughput_json: str | Path | None = None,
    reproduction_mode: bool = False,
    resume_checkpoint: str | None = None,
    reset_iteration_counters_on_warm_start: bool | None = None,
    save_interval: int | None = None,
) -> dict:
    """Return a deep-copied config with runtime flags applied (does not mutate input)."""
    out = copy.deepcopy(cfg)
    if num_envs is not None:
        out["training"]["num_envs"] = int(num_envs)
    if iterations is not None and max_iterations is not None:
        raise ValueError(
            "--iterations (NEW iterations this run) and --max-iterations/--max-total-iterations "
            "(ABSOLUTE total target) are mutually exclusive; pass only one"
        )
    if iterations is not None:
        out["training"]["iterations"] = int(iterations)
    if max_iterations is not None:
        out["training"]["max_total_iterations"] = int(max_iterations)
        out["training"]["iterations"] = None
    if seed is not None:
        out["training"]["seed"] = int(seed)
    if run_name is not None:
        out["training"]["run_name"] = str(run_name)
    if logger is not None:
        out["training"]["logger"] = str(logger)
    if max_minutes is not None:
        out["run"]["max_minutes"] = float(max_minutes)
    if throughput_json is not None:
        out["run"]["throughput_json"] = str(throughput_json)
    if resume_checkpoint is not None:
        out["run"]["resume_checkpoint"] = str(resume_checkpoint)
    if reset_iteration_counters_on_warm_start is not None:
        out["run"]["reset_iteration_counters_on_warm_start"] = bool(reset_iteration_counters_on_warm_start)
    if save_interval is not None:
        out["training"]["save_interval"] = _positive_int("training.save_interval", save_interval)
    if reproduction_mode:
        # Reproduction run mode: flat arm-stowed task, JEPLO v1 layout (45-D frames, 845 obs),
        # no arm payload events. Same script/config; this flag is the only switch.
        out["run"]["reproduction_mode"] = True
        out["observation"]["arm_aware"] = False
        out["env"]["arm_payload"]["enabled"] = False
    validate_config(out)
    return out


__all__ = [
    "CONFIG_PATH",
    "REPO_ROOT",
    "apply_cli_overrides",
    "load_config",
    "observation_layout_from_config",
    "resolve_repo_path",
    "runner_config",
    "validate_config",
]
