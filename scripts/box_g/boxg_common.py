"""Pure helpers for the Box G orchestration scripts (CPU-testable; no simulator imports).

Covers GPU/CPU protocol decisions, IL step projection, Wilson summaries, probe condition tables,
base-tilt percentiles, force windows and drawer recipe variants.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DEFAULT = "/workspace/cerberus-data"
HDF5_REMOTE = "s18/box_d/demos/pick_place_scripted/pick_place_scripted.hdf5"
MANIFEST_REMOTE = "s18/box_d/demos/pick_place_scripted/manifest.yaml"
R2_UPLOAD_PREFIX = "s19/box_g"
PROBE_R2_PREFIX = "s19/box_g/probes"
IL_R2_PREFIX = "s19/box_g/il"

HEAVY_PROCESS_MAX = 3
GPU_USED_FRACTION_MAX = 0.60
PROJECTION_LIMIT_HOURS = 4.5
FIT_HOURS = 3.5
DEFAULT_TRAIN_STEPS = 100000
MIN_TRAIN_STEPS = 40000
ONLINE_EVAL_STEPS = (30000, 60000)
ONLINE_EVAL_EPISODES = 16
FINAL_EVAL_EPISODES = 50
SMOKE_TRAIN_STEPS = 200

PHASES = ("G1", "G2", "G5")


def parse_gpu_memory_csv(text: str) -> tuple[float, float]:
    """Parse `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`."""
    for line in str(text).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            continue
    raise ValueError(f"cannot parse nvidia-smi memory output: {text!r}")


def gpu_guard_decision(
    used_mib: float,
    total_mib: float,
    heavy_processes: int,
    *,
    max_used_fraction: float = GPU_USED_FRACTION_MAX,
    max_heavy: int = HEAVY_PROCESS_MAX,
) -> dict[str, Any]:
    """Decide whether another heavy (sim/training) process may start on the shared GPU."""
    if float(total_mib) <= 0.0:
        raise ValueError(f"total GPU memory must be > 0, got {total_mib!r}")
    frac = float(used_mib) / float(total_mib)
    rule = f"memory_used_fraction < {max_used_fraction} and heavy_processes < {max_heavy}"
    if frac >= float(max_used_fraction):
        return {"ok": False, "reason": "gpu_memory_busy", "used_fraction": frac,
                "heavy_processes": int(heavy_processes), "rule": rule}
    if int(heavy_processes) >= int(max_heavy):
        return {"ok": False, "reason": "max_heavy_processes", "used_fraction": frac,
                "heavy_processes": int(heavy_processes), "rule": rule}
    return {"ok": True, "reason": "ok", "used_fraction": frac,
            "heavy_processes": int(heavy_processes), "rule": rule}


def projected_hours(steps: int, steps_per_second: float) -> float:
    """Wall-clock hours to train ``steps`` at a measured throughput."""
    if int(steps) <= 0:
        raise ValueError(f"steps must be > 0, got {steps!r}")
    if not math.isfinite(float(steps_per_second)) or float(steps_per_second) <= 0.0:
        raise ValueError(f"steps_per_second must be > 0, got {steps_per_second!r}")
    return float(steps) / float(steps_per_second) / 3600.0


def choose_train_steps(
    steps_per_second: float,
    *,
    default_steps: int = DEFAULT_TRAIN_STEPS,
    projection_limit_hours: float = PROJECTION_LIMIT_HOURS,
    fit_hours: float = FIT_HOURS,
    min_steps: int = MIN_TRAIN_STEPS,
) -> dict[str, Any]:
    """Use 100k steps unless the projection exceeds 4.5 h; then fit 3.5 h with a 40k floor."""
    projected = projected_hours(default_steps, steps_per_second)
    if projected <= float(projection_limit_hours):
        return {"steps": default_steps, "projected_hours": projected, "deviation": False,
                "reason": f"100000 steps project to {projected:.2f} h <= {projection_limit_hours} h"}
    fit_steps = math.floor(float(steps_per_second) * float(fit_hours) * 3600.0)
    chosen = max(min_steps, min(default_steps, fit_steps))
    actual = projected_hours(chosen, steps_per_second)
    return {
        "steps": int(chosen),
        "projected_hours": actual,
        "deviation": True,
        "reason": (
            f"100000 steps project to {projected:.2f} h > {projection_limit_hours} h; "
            f"fit {fit_hours} h -> floor {fit_steps} clamped to [{min_steps}, {default_steps}] = {chosen} "
            f"(projects to {actual:.2f} h)"
        ),
    }


def wilson_summary(successes: int, n: int) -> dict[str, Any]:
    """Success rate + Wilson 95% CI (reuses the repo's pure harness helper)."""
    from policy.manipulation.eval.harness import wilson_interval

    lo, hi = wilson_interval(int(successes), int(n))
    rate = (float(successes) / float(n)) if int(n) > 0 else 0.0
    return {"successes": int(successes), "n": int(n), "rate": rate,
            "wilson_lo": float(lo), "wilson_hi": float(hi)}


# --- P3 bridge-isolation conditions (flags from docs/leg_bridge_flags.md) ------------------------
# A legacy as S18 (arm moving Gaussian); B A with arm action zeroed; C B + leg_rate_50hz;
# D arm moving + leg_rate_50hz + fix_dcpc_order; E D + arm_lidar_mask;
# F E + arm_target_rate_limit with the remaining two fixes on so F is all fixes.
P3_CONDITIONS: dict[str, dict[str, Any]] = {
    "A_legacy": {"legacy_bridge": True, "bridge_flags": {}, "arm_action": "random"},
    "B_arm_fixed": {"legacy_bridge": True, "bridge_flags": {}, "arm_action": "zero"},
    "C_arm_fixed_leg_rate": {
        "legacy_bridge": True, "bridge_flags": {"leg_rate_50hz": True}, "arm_action": "zero",
    },
    "D_arm_leg_rate_dcpc": {
        "legacy_bridge": True,
        "bridge_flags": {"leg_rate_50hz": True, "fix_dcpc_order": True},
        "arm_action": "random",
    },
    "E_arm_lidar_mask": {
        "legacy_bridge": True,
        "bridge_flags": {"leg_rate_50hz": True, "fix_dcpc_order": True, "arm_lidar_mask": True},
        "arm_action": "random",
    },
    "F_all_fixes": {
        "legacy_bridge": True,
        "bridge_flags": {
            "leg_rate_50hz": True, "fix_dcpc_order": True, "arm_lidar_mask": True,
            "arm_target_rate_limit": True, "dcpc_goal_commanded": True, "depth_delay": True,
        },
        "arm_action": "random",
    },
}
P3_DEFAULTS = {
    "num_episodes": 128,
    "steps": 600,
    "arm_action_std": 1.0,
    "seed": 42,
    "base_free": True,
    "fall_tilt_deg": 45.0,
    "fall_drop_m": 0.15,
}
P3_CONDITION_ORDER = tuple(P3_CONDITIONS)


def apply_p3_arm_action(actions: Any, condition: Mapping[str, Any]) -> np.ndarray:
    """Return (steps, envs, 10) P3 actions; arm joints zeroed for conditions with arm_action zero."""
    import numpy as np

    arr = np.array(actions, dtype=np.float32, copy=True)
    if arr.ndim < 1 or arr.shape[-1] != 10:
        raise ValueError(f"P3 actions must have last dim 10, got {arr.shape}")
    if str(condition.get("arm_action", "random")) == "zero":
        arr[..., :6] = 0.0  # gripper sign and zero base stay as in A
    return arr


def resolve_p3_flags(condition: Mapping[str, Any]) -> dict[str, bool]:
    """Resolve legacy + explicit overrides to the effective six bridge flags."""
    from policy.manipulation.skills.articulated_open.leg_bridge import (
        resolve_bridge_flags,
    )

    flags = resolve_bridge_flags(bool(condition.get("legacy_bridge", False)), condition.get("bridge_flags"))
    return {name: bool(getattr(flags, name)) for name in (
        "fix_dcpc_order", "dcpc_goal_commanded", "leg_rate_50hz",
        "arm_lidar_mask", "arm_target_rate_limit", "depth_delay",
    )}


# --- P4 conditions ------------------------------------------------------------------------------
P4_CONDITIONS: dict[str, dict[str, Any]] = {
    "cond1_no_force": {"force_n": 0.0, "duration_s": 0.0, "start_s": [0.0, 0.0]},
    "cond2_20n_2s": {"force_n": 20.0, "duration_s": 2.0, "start_s": [5.0, 15.0]},
    "cond3_gaussian_arm": {
        "force_n": 0.0,
        "duration_s": 0.0,
        "start_s": [0.0, 0.0],
        "arm_action": "gaussian",
        "arm_action_std": 1.0,
        "num_episodes": 128,
        "steps": 600,
        "label": "training env, no bridge",
    },
}
P4_DEFAULTS = {"num_episodes": 256, "steps": 600, "seed": 42}
P4_CONDITION_ORDER = tuple(P4_CONDITIONS)


def sample_gaussian_arm_targets(
    seed: int, num_envs: int, steps: int, *, std: float = 1.0
) -> np.ndarray:
    """(steps, envs, 6) untrained Gaussian absolute arm joint targets, same RNG draw as P3 arm actions."""
    import numpy as np

    rng = np.random.default_rng(int(seed))
    return rng.normal(
        0.0, float(std), size=(int(steps), int(num_envs), 6)
    ).astype(np.float32)


# --- P2 scaling rule ----------------------------------------------------------------------------
P2_EPISODES_INITIAL = 1024
P2_EPISODES_EXTEND = 4096
P2_EXTEND_MAX_MINUTES = 10.0
S18_EVAL_SCRIPT = "policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py"
S18_EVAL_SCRIPT_EVIDENCE = (
    "outputs/s18_status/box_c_run.md:24-28 and docs/jeplo_box_runbook.md:681-695 "
    "record eval_jeplo_lab3.py producing no_fall 0.9790 (v2) / 0.9888 (v1 arm-stowed)"
)


def p2_extend_decision(elapsed_minutes: float) -> bool:
    """Extend the 1024-episode P2 run to 4096 only when the initial run took under 10 min."""
    return float(elapsed_minutes) < float(P2_EXTEND_MAX_MINUTES)


# --- base tilt / fall detection -----------------------------------------------------------------
def tilt_deg_from_quat_xyzw(quat: Any) -> np.ndarray:
    """Angle between the body z-axis and world up for xyzw quaternions, in degrees."""
    import numpy as np

    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"quaternion last dim must be 4, got {q.shape}")
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    zz = 1.0 - 2.0 * (x * x + y * y)  # third column of the rotation matrix: body z in world
    return np.degrees(np.arccos(np.clip(zz, -1.0, 1.0)))


def fall_flags(
    root_z: Any,
    tilt_deg: Any,
    *,
    initial_z: float | Any,
    max_tilt_deg: float = 45.0,
    max_drop_m: float = 0.15,
) -> np.ndarray:
    """Fall mask: tilt above threshold or root dropped below initial - drop.

    ``initial_z`` may be a scalar or a per-env / broadcastable array (e.g. ``(N,)`` against
    ``root_z`` shaped ``(T, N)``); it is never converted with ``float()``.
    """
    import numpy as np

    rz = np.asarray(root_z, dtype=np.float64)
    tilt = np.asarray(tilt_deg, dtype=np.float64)
    if rz.shape != tilt.shape:
        raise ValueError(f"root_z/tilt_deg shape mismatch: {rz.shape} vs {tilt.shape}")
    init = np.asarray(initial_z, dtype=np.float64)
    return (tilt > float(max_tilt_deg)) | (rz < init - float(max_drop_m))


def tilt_percentiles(values: Any, percentiles: Sequence[float] = (50, 90, 95, 99, 100)) -> dict[str, float]:
    """Percentiles of per-episode tilt values (degrees); empty input -> zeros."""
    import numpy as np

    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return {f"p{int(p)}": 0.0 for p in percentiles}
    return {f"p{int(p)}": float(np.percentile(arr, float(p))) for p in percentiles}


def force_windows(
    num_episodes: int,
    control_dt: float,
    *,
    start_s: tuple[float, float],
    duration_s: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-episode force start step, end step (exclusive) and horizontal direction (radians)."""
    if int(num_episodes) <= 0:
        raise ValueError(f"num_episodes must be > 0, got {num_episodes!r}")
    if float(control_dt) <= 0.0:
        raise ValueError(f"control_dt must be > 0, got {control_dt!r}")
    lo, hi = float(start_s[0]), float(start_s[1])
    if lo < 0.0 or hi < lo:
        raise ValueError(f"invalid start_s range {start_s!r}")
    import numpy as np

    rng = np.random.default_rng(int(seed))
    starts_s = rng.uniform(lo, hi, size=int(num_episodes))
    start_steps = np.floor(starts_s / float(control_dt)).astype(np.int64)
    dur_steps = round(float(duration_s) / float(control_dt))
    end_steps = start_steps + max(0, dur_steps)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=int(num_episodes))
    return start_steps, end_steps, angles


def horizontal_force_vectors(angles: np.ndarray, force_n: float) -> np.ndarray:
    """World-frame horizontal force vectors (n, 3) with zero z component."""
    import numpy as np

    a = np.asarray(angles, dtype=np.float64)
    return np.stack([float(force_n) * np.cos(a), float(force_n) * np.sin(a), np.zeros_like(a)], axis=-1)


# --- IL pipeline helpers ------------------------------------------------------------------------
def find_pretrained_model_dir(root: Path) -> Path | None:
    """Return the newest LeRobot pretrained_model dir (config.json) under a training output dir."""
    root = Path(root)
    if not root.is_dir():
        return None
    candidates = sorted(
        (p.parent for p in root.rglob("config.json") if p.parent.name == "pretrained_model"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


TRACEBACK_MARKER = "Traceback (most recent call last)"


def log_offset(path: Path) -> int:
    """Current byte size of a log file (0 if absent), for checking new output only."""
    path = Path(path)
    return path.stat().st_size if path.is_file() else 0


def log_has_traceback_since(path: Path, offset: int) -> bool:
    """True when bytes appended after ``offset`` contain a Python traceback marker."""
    path = Path(path)
    if not path.is_file():
        return False
    with open(path, "rb") as fh:
        fh.seek(max(0, int(offset)))
        data = fh.read()
    return TRACEBACK_MARKER.encode("utf-8") in data


def parse_steps_from_log_line(line: str) -> int | None:
    """Best-effort step counter from a lerobot-train log line (`step: 30000` / `step=30000`)."""
    m = re.search(r"\bstep[ =:]?\s*(\d[\d,]*)\b", str(line), re.IGNORECASE)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_steps_per_sec(log_text: str, fallback_steps: int, fallback_seconds: float) -> float:
    """Extract steps/s from a lerobot-train log, else use measured wall clock of the smoke run."""
    for pattern in (r"([0-9.]+)\s*steps?/s", r"steps_per_second[=:]?\s*([0-9.]+)", r"([0-9.]+)\s*it/s"):
        m = re.search(pattern, str(log_text), re.IGNORECASE)
        if m:
            try:
                val = float(m.group(1))
                if val > 0:
                    return val
            except ValueError:
                continue
    if fallback_seconds <= 0:
        raise ValueError("fallback_seconds must be > 0")
    return float(fallback_steps) / float(fallback_seconds)


# --- G4 drawer recipe variants ------------------------------------------------------------------
# L0 lab (all switches off); L1 = L0 + staged_reset_buffer; L2 = L1 + start_open_curriculum
# (training starts 0.10 m open, eval closed); L3 = L2 + push_or_hook and zero handle friction,
# opt-in only when P1/audit says the gripper cannot hold the handle. success_termination and
# stage_gating stay off in every variant.
DRAWER_VARIANTS: dict[str, dict[str, Any]] = {
    "L0_lab": {"success_termination": False, "stage_gating": False, "staged_reset_buffer": False,
               "start_open_curriculum": False, "push_or_hook": False},
    "L1_staged_reset": {"success_termination": False, "stage_gating": False, "staged_reset_buffer": True,
                        "start_open_curriculum": False, "push_or_hook": False},
    "L2_start_open": {"success_termination": False, "stage_gating": False, "staged_reset_buffer": True,
                      "start_open_curriculum": True, "push_or_hook": False},
    "L3_hook_zero_friction": {"success_termination": False, "stage_gating": False, "staged_reset_buffer": True,
                              "start_open_curriculum": True, "push_or_hook": True},
}
DRAWER_VARIANT_ORDER = ("L0_lab", "L1_staged_reset", "L2_start_open", "L3_hook_zero_friction")
DRAWER_L3_VARIANT = "L3_hook_zero_friction"
DRAWER_USABLE_RATE = 0.50
DRAWER_VARIANT_MINUTES = 45.0
DRAWER_EVAL_EVERY = 50
DRAWER_ROLLOUT_COUNT = 500


def drawer_variant_config(
    base_cfg: Mapping[str, Any], variant: str, *, eval_closed_start: bool = False
) -> dict[str, Any]:
    """Copy a parsed teacher.yaml and set recipe switches/label for a named L variant."""
    if variant not in DRAWER_VARIANTS:
        raise ValueError(f"unknown drawer variant {variant!r}; expected one of {list(DRAWER_VARIANT_ORDER)}")
    cfg = json.loads(json.dumps(base_cfg, default=str))
    recipe = cfg.setdefault("recipe", {})
    switches = recipe.setdefault("switches", {})
    for name, value in DRAWER_VARIANTS[variant].items():
        switches[name] = bool(value)
    if eval_closed_start:
        switches["start_open_curriculum"] = False  # eval and rollouts always start closed
    if variant == DRAWER_L3_VARIANT:
        cfg["box_g_l3"] = {"zero_handle_friction": True}
    recipe["name"] = f"lab_{variant}" + ("_eval_closed" if eval_closed_start else "")
    recipe["label"] = f"LAB baseline + {variant}" + (
        " (eval closed start)" if eval_closed_start else ""
    )
    return cfg


def l3_gripper_unholdable_from_evidence(evidence: Any) -> bool:
    """True only when P1/audit evidence explicitly says the gripper cannot hold the handle."""
    if evidence is True:
        return True
    if not isinstance(evidence, Mapping):
        return False
    for key in ("gripper_cannot_hold_handle", "cannot_hold_handle", "l3_required"):
        if evidence.get(key) is True:
            return True
    verdict = str(evidence.get("verdict") or evidence.get("gripper_verdict") or "").strip().lower()
    if verdict in {"cannot_hold", "cannot_hold_handle", "unholdable", "gripper_cannot_hold_handle"}:
        return True
    return any(
        l3_gripper_unholdable_from_evidence(evidence[key])
        for key in ("p1", "audit", "l3")
        if key in evidence
    )


def zero_handle_friction_requested(cfg: Mapping[str, Any]) -> bool:
    """True when a box_g_l3 variant teacher config asks to zero handle friction."""
    block = cfg.get("box_g_l3")
    return isinstance(block, Mapping) and bool(block.get("zero_handle_friction", False))


def zero_out_handle_friction_cfg(env_cfg: Any) -> bool:
    """Set the cabinet handle material event friction ranges to (0, 0) on a loaded env cfg."""
    events = getattr(env_cfg, "events", None)
    term = getattr(events, "cabinet_physics_material", None)
    params = getattr(term, "params", None)
    if not isinstance(params, dict):
        return False
    params["static_friction_range"] = (0.0, 0.0)
    params["dynamic_friction_range"] = (0.0, 0.0)
    return True


def drawer_usable(eval_payload: Mapping[str, Any], *, min_rate: float = DRAWER_USABLE_RATE) -> bool:
    """True when the deterministic eval success_rate_33 reaches the usable threshold."""
    if not isinstance(eval_payload, Mapping):
        return False
    modes = eval_payload.get("modes") if "modes" in eval_payload else eval_payload
    det = modes.get("deterministic") if isinstance(modes, Mapping) else None
    if not isinstance(det, Mapping):
        return False
    pred = det.get("predicate_33")
    rate = pred.get("success_rate_33") if isinstance(pred, Mapping) else None
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        return False
    return float(rate) >= float(min_rate)


def next_checkpoint_file(run_dir: Path, seen: Sequence[str]) -> Path | None:
    """Newest model_<iter>.pt not yet in ``seen`` (training writes checkpoints atomically)."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return None
    seen_set = set(seen)
    ckpts = sorted(
        (p for p in run_dir.glob("model_*.pt") if p.name not in seen_set),
        key=lambda p: p.stat().st_mtime,
    )
    return ckpts[-1] if ckpts else None


def write_json(path: str | Path, payload: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out
