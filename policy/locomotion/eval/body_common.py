"""Shared CPU helpers for the joint-body evaluation scripts (no simulator or torch imports).

Sibling modules load by file path so scripts skip ``policy.locomotion.__init__`` (needs Isaac Lab).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EVAL_DIR = Path(__file__).resolve().parent
BODIES_DIR = REPO_ROOT / "policy/locomotion/bodies"
CARDS_DIR = BODIES_DIR / "cards"
CONFIGS_DIR = EVAL_DIR / "configs"

Z_95 = 1.959963984540054

_LOADED: dict[str, Any] = {}


def _load_path(name: str, path: Path):
    cached = _LOADED.get(name)
    if cached is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        cached = module
        _LOADED[name] = module
    return cached


def boxg_common():
    return _load_path("_body_eval_boxg_common", REPO_ROOT / "scripts/box_g/boxg_common.py")


def replay_eval_core():
    return _load_path("_body_eval_replay_core", EVAL_DIR / "replay_eval_core.py")


def arm_kinematics():
    return _load_path(
        "_body_eval_arm_kinematics",
        REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2/arm_kinematics.py",
    )


def joint_names_module():
    return _load_path("_body_eval_env_joint_names", REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3/env/joint_names.py")


def deploy_defaults_module():
    return _load_path(
        "_body_eval_deploy_defaults",
        REPO_ROOT / "policy/locomotion/plugins/jeplo_lab3/deploy/jepa_encoder_infer.py",
    )


def policy_joint_names() -> list[str]:
    """Action order used by the env and logs: POLICY_JOINT_NAMES then ARM_JOINT_NAMES."""
    mod = joint_names_module()
    return list(mod.POLICY_JOINT_NAMES) + list(mod.ARM_JOINT_NAMES)


def default_leg_pose() -> list[float]:
    """GO2_ARX5 default leg pose by joint name, in POLICY_JOINT_NAMES order."""
    mods = joint_names_module()
    defaults = deploy_defaults_module().DEFAULT_JOINT_POS
    missing = [n for n in mods.POLICY_JOINT_NAMES if n not in defaults]
    if missing:
        raise KeyError(f"default leg pose missing joints by name: {missing}")
    return [float(defaults[n]) for n in mods.POLICY_JOINT_NAMES]


def torch_ops_module():
    return _load_path(
        "_body_eval_torch_ops",
        REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2/torch_ops.py",
    )


def layout_spec_module():
    return _load_path(
        "_body_eval_layout_spec",
        REPO_ROOT / "policy/locomotion/jeplo_layout/layout_spec.py",
    )


def whole_body_layout():
    """Load ``joint_body_layout`` without executing ``policy/locomotion/__init__.py``."""
    key = "_body_eval_whole_body_layout"
    cached = _LOADED.get(key)
    if cached is not None:
        return cached
    pkg_name = "_body_eval_jeplo_layout_pkg"
    if pkg_name not in sys.modules:
        import types

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(REPO_ROOT / "policy/locomotion/jeplo_layout")]
        sys.modules[pkg_name] = pkg
    spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.whole_body_layout",
        REPO_ROOT / "policy/locomotion/jeplo_layout/whole_body_layout.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _LOADED[key] = (module, module.joint_body_layout())
    return _LOADED[key]


def leg_bridge_defaults() -> tuple[float, ...]:
    bridge = _load_path(
        "_body_eval_leg_bridge",
        REPO_ROOT / "policy/manipulation/skills/articulated_open/leg_bridge.py",
    )
    return tuple(float(v) for v in bridge.DEFAULT_ARM_STEP_LIMIT_RAD)


# ---- intervals ---------------------------------------------------------------------------------
def wilson_interval_95(successes: int, n: int) -> tuple[float, float]:
    """Wilson score 95% interval, reusing the repo harness."""
    report = boxg_common().wilson_summary(int(successes), int(n))
    return float(report["wilson_lo"]), float(report["wilson_hi"])


def wilson_report(successes: int, n: int) -> dict[str, Any]:
    raw = boxg_common().wilson_summary(int(successes), int(n))
    return {
        "count": int(raw["successes"]),
        "n": int(raw["n"]),
        "rate": float(raw["rate"]),
        "wilson_lo": float(raw["wilson_lo"]),
        "wilson_hi": float(raw["wilson_hi"]),
    }


def _wilson_bounds(p: float, n: int, z: float) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe_diff_interval(
    successes_a: int, n_a: int, successes_b: int, n_b: int, z: float = Z_95
) -> dict[str, Any]:
    """95% Newcombe (1998) method 10 hybrid Wilson interval for p_a - p_b (no continuity correction)."""
    if n_a <= 0 or n_b <= 0:
        raise ValueError("n_a and n_b must be > 0")
    pa = int(successes_a) / int(n_a)
    pb = int(successes_b) / int(n_b)
    la, ua = _wilson_bounds(pa, int(n_a), z)
    lb, ub = _wilson_bounds(pb, int(n_b), z)
    diff = pa - pb
    lo = diff - math.sqrt((pa - la) ** 2 + (ub - pb) ** 2)
    hi = diff + math.sqrt((ua - pa) ** 2 + (pb - lb) ** 2)
    return {
        "method": "newcombe_1998_method10",
        "diff": diff,
        "lo": max(-1.0, lo),
        "hi": min(1.0, hi),
        "p_a": pa,
        "p_b": pb,
        "wilson_a": [la, ua],
        "wilson_b": [lb, ub],
        "n_a": int(n_a),
        "n_b": int(n_b),
    }


def compare_pairs(cells: Mapping[str, Mapping[str, Any]], pairs: Sequence[str]) -> list[dict[str, Any]]:
    """Newcombe 95% intervals for the named cell pairs (``"a-b"``); cells need ``no_fall``/``n``."""
    rows = []
    for pair in pairs:
        a, b = str(pair).split("-")
        if a not in cells or b not in cells:
            raise KeyError(f"pair {pair!r} references unknown cell")
        ca, cb = cells[a], cells[b]
        interval = newcombe_diff_interval(ca["no_fall"], ca["n"], cb["no_fall"], cb["n"])
        rows.append({"pair": str(pair), "cell_a": a, "cell_b": b, **interval})
    return rows


# ---- replay arm file and streams ---------------------------------------------------------------
def load_replay_arm(path: str | Path) -> dict[str, Any]:
    """Load and validate replay_arm.npz (joint positions, episode bounds, names, dt, source hash)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"replay_arm.npz not found: {p}")
    with np.load(p, allow_pickle=False) as data:
        required = ("joint_positions", "episode_bounds", "joint_names", "dt", "source_path", "source_sha256")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"{p}: missing keys {missing}")
        pos = np.asarray(data["joint_positions"], dtype=np.float64)
        bounds = np.asarray(data["episode_bounds"], dtype=np.int64)
        names = [str(v) for v in np.asarray(data["joint_names"]).reshape(-1)]
        dt = float(data["dt"])
        source_path = str(data["source_path"])
        sha = str(data["source_sha256"])
    if pos.ndim != 2 or pos.shape[1] != 6 or pos.shape[0] == 0:
        raise ValueError(f"{p}: joint_positions must be (T, 6), got {pos.shape}")
    if not np.isfinite(pos).all():
        raise ValueError(f"{p}: joint_positions contains non-finite values")
    if names != [f"joint{i}" for i in range(1, 7)]:
        raise ValueError(f"{p}: joint_names must be joint1..joint6, got {names}")
    if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] == 0:
        raise ValueError(f"{p}: episode_bounds must be (E, 2), got {bounds.shape}")
    if int(bounds[0, 0]) != 0 or int(bounds[-1, 1]) != pos.shape[0]:
        raise ValueError(f"{p}: episode_bounds must cover 0..{pos.shape[0]}")
    if np.any(bounds[:, 1] <= bounds[:, 0]) or np.any(bounds[1:, 0] != bounds[:-1, 1]):
        raise ValueError(f"{p}: episode_bounds must be contiguous non-empty episodes")
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"{p}: dt must be > 0, got {dt}")
    if len(sha) != 64:
        raise ValueError(f"{p}: source_sha256 must be a sha256 hex digest")
    return {
        "joint_positions": pos,
        "episode_bounds": bounds,
        "joint_names": names,
        "dt": dt,
        "source_path": source_path,
        "source_sha256": sha,
        "path": str(p),
    }


def replay_episodes(replay: Mapping[str, Any]) -> list[np.ndarray]:
    pos = np.asarray(replay["joint_positions"], dtype=np.float64)
    bounds = np.asarray(replay["episode_bounds"], dtype=np.int64)
    return [pos[int(a) : int(b)].copy() for a, b in bounds]


def resample_joint_trajectory(traj: Any, steps: int, speed: float) -> np.ndarray:
    """(steps, 6) targets from a 20 Hz demo: ``speed`` frames per control step (linear interp, last held).

    ``speed=0.4`` is the true recorded speed (1.0x), ``1.0`` is the old 2.5x one-frame-per-step playback.
    """
    arr = np.asarray(traj, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] == 0:
        raise ValueError(f"trajectory must be (T, 6), got {arr.shape}")
    if int(steps) <= 0:
        raise ValueError("steps must be > 0")
    if not (math.isfinite(float(speed)) and float(speed) > 0.0):
        raise ValueError("speed must be > 0")
    pos = np.minimum(float(speed) * np.arange(int(steps), dtype=np.float64), arr.shape[0] - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, arr.shape[0] - 1)
    frac = (pos - lo)[:, None]
    return arr[lo] * (1.0 - frac) + arr[hi] * frac


def replay_stream(replay: Mapping[str, Any], num_envs: int, steps: int, speed: float) -> np.ndarray:
    """(steps, num_envs, 6) replay targets; env i plays demo ``i % n_episodes``."""
    episodes = replay_episodes(replay)
    if int(num_envs) <= 0:
        raise ValueError("num_envs must be > 0")
    resampled = [resample_joint_trajectory(ep, steps, speed) for ep in episodes]
    out = np.empty((int(steps), int(num_envs), 6), dtype=np.float64)
    for env_id in range(int(num_envs)):
        out[:, env_id, :] = resampled[env_id % len(resampled)]
    return out


def sample_static_poses(replay: Mapping[str, Any], count: int = 16, seed: int = 42) -> np.ndarray:
    """Deterministic ``count`` distinct arm poses from the replay frames."""
    pos = np.asarray(replay["joint_positions"], dtype=np.float64)
    if int(count) <= 0:
        raise ValueError("count must be > 0")
    if int(count) > pos.shape[0]:
        raise ValueError(f"count {count} exceeds replay frames {pos.shape[0]}")
    idx = np.sort(np.random.default_rng(int(seed)).choice(pos.shape[0], size=int(count), replace=False))
    return pos[idx].copy()


def static_pose_stream(poses: Any, num_envs: int) -> np.ndarray:
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] == 0:
        raise ValueError(f"poses must be (K, 6), got {arr.shape}")
    if int(num_envs) <= 0:
        raise ValueError("num_envs must be > 0")
    return arr[np.arange(int(num_envs)) % arr.shape[0]].astype(np.float64)


def quat_xyzw_from_matrix(rot: Any) -> np.ndarray:
    """Unit quaternion(s) xyzw from rotation matrix(ces) (..., 3, 3)."""
    r = np.asarray(rot, dtype=np.float64)
    single = r.shape == (3, 3)
    mats = r.reshape(-1, 3, 3)
    out = np.empty((mats.shape[0], 4), dtype=np.float64)
    for i, m in enumerate(mats):
        tr = float(m[0, 0] + m[1, 1] + m[2, 2])
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        out[i] = q / np.linalg.norm(q)
    return out[0] if single else out.reshape(r.shape[:-2] + (4,))


def quat_angle_error(q_a: Any, q_b: Any) -> np.ndarray:
    """Angle (rad) between orientation quaternions xyzw, shortest arc."""
    a = np.asarray(q_a, dtype=np.float64)
    b = np.asarray(q_b, dtype=np.float64)
    dot = np.abs(np.sum(a * b, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def hand_path_from_replay(replay: Mapping[str, Any], num_envs: int, steps: int, speed: float) -> dict[str, np.ndarray]:
    """(steps, envs, 3/4) hand target path in the heading frame from FK of the replay joint stream.

    Heading equals base frame when upright at nominal height, so FK poses are used directly (documented approximation).
    """
    kin = arm_kinematics()
    q = replay_stream(replay, num_envs, steps, speed)
    flat = q.reshape(-1, 6)
    try:
        ops = torch_ops_module()
        torch = __import__("torch")
        with torch.no_grad():
            qt = torch.as_tensor(flat, dtype=torch.float64)
            pos_t, rot_t = ops.forward_kinematics(qt)
            pos = pos_t.numpy()
            rot = rot_t.numpy()
    except Exception:  # noqa: BLE001 - CPU-only hosts without torch use the numpy chain
        pos, rot = kin.forward_kinematics(flat)
    quat = quat_xyzw_from_matrix(rot)
    return {
        "hand_pos": pos.reshape(int(steps), int(num_envs), 3),
        "hand_quat": quat.reshape(int(steps), int(num_envs), 4),
    }


def stowed_hand_pose(arm_q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """FK hand pose (pos, quat xyzw) in the base/heading frame for a joint vector."""
    kin = arm_kinematics()
    pos, rot = kin.forward_kinematics(np.asarray(arm_q, dtype=np.float64).reshape(1, 6))
    return pos[0], quat_xyzw_from_matrix(rot[0])


# ---- rate limiter ------------------------------------------------------------------------------
def rate_limit_targets(
    raw_targets: Any,
    *,
    initial_q: Any = None,
    step_limits_rad: Sequence[float] | None = None,
) -> dict[str, Any]:
    """50 Hz per-joint target limiter plus clipped-sample share (same delta clip as ``leg_bridge.ArmTargetRateLimiter``)."""
    raw = np.asarray(raw_targets, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[2] != 6:
        raise ValueError(f"raw_targets must be (steps, envs, 6), got {raw.shape}")
    steps, envs, _ = raw.shape
    limits = np.asarray(
        leg_bridge_defaults() if step_limits_rad is None else step_limits_rad, dtype=np.float64
    )
    if limits.shape != (6,):
        raise ValueError(f"step_limits_rad must have 6 values, got {limits.shape}")
    if initial_q is None:
        cur = np.zeros((envs, 6), dtype=np.float64)
    else:
        init = np.asarray(initial_q, dtype=np.float64)
        if init.shape == (6,):
            init = np.tile(init, (envs, 1))
        elif init.shape != (envs, 6):
            raise ValueError(f"initial_q must be (6,) or ({envs}, 6), got {init.shape}")
        cur = init.copy()
    out = np.empty_like(raw)
    clipped_mask = np.empty_like(raw, dtype=bool)
    for t in range(steps):
        delta = raw[t] - cur
        clipped = np.abs(delta) > limits[None, :]
        clipped_mask[t] = clipped
        cur = cur + np.clip(delta, -limits[None, :], limits[None, :])
        out[t] = cur
    return {
        "limited": out,
        "clipped_share": float(clipped_mask.mean()),
        "clipped_any_share": float(clipped_mask.any(axis=-1).mean()),
        "clipped_joint_share": [float(v) for v in clipped_mask.mean(axis=(0, 1))],
        "max_raw_step_rad": [float(v) for v in np.abs(np.diff(raw, axis=0)).max(axis=(0, 1))] if steps > 1 else [0.0] * 6,
        "step_limits_rad": [float(v) for v in limits],
    }


# ---- body cards --------------------------------------------------------------------------------
CARD_REQUIRED = (
    "schema",
    "name",
    "robot",
    "sensors",
    "command",
    "rate_hz",
    "checkpoint_path",
    "licence",
    "native_task_id",
    "task_config",
    "backend",
    "trained_leg_gains",
)


def _body_command_module():
    path = REPO_ROOT / "policy/interfaces/body_command.py"
    name = "_body_eval_body_command"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


def command_specs_by_name() -> dict[str, Any]:
    """All CommandSpec objects declared in policy/interfaces/body_command.py, keyed by spec name."""
    module = _body_command_module()
    spec_type = module.CommandSpec
    return {
        value.name: value
        for value in vars(module).values()
        if isinstance(value, spec_type)
    }


def _command_fields(spec: Any) -> list[dict[str, Any]]:
    return [
        {
            "name": f.name,
            "dim": f.dim,
            "unit": f.unit,
            "frame": f.frame,
            "low": f.low,
            "high": f.high,
        }
        for f in spec.fields
    ]


def command_spec_reference(spec_name: str = "hand_pose_base_vel") -> list[dict[str, Any]]:
    """Command fields/ranges straight from policy/interfaces/body_command.py (by file path)."""
    specs = command_specs_by_name()
    if spec_name not in specs:
        raise ValueError(f"unknown command spec {spec_name!r}; known: {sorted(specs)}")
    return _command_fields(specs[spec_name])


def expected_joint_names() -> list[str]:
    return policy_joint_names()


def validate_card(card: Mapping[str, Any]) -> None:
    if not isinstance(card, Mapping):
        raise ValueError("card must be a mapping")
    missing = [k for k in CARD_REQUIRED if k not in card]
    if missing:
        raise ValueError(f"card missing fields {missing}")
    if card.get("schema") != 1:
        raise ValueError("card schema must be 1")
    if not isinstance(card["name"], str) or not card["name"]:
        raise ValueError("card name must be a non-empty string")
    if not isinstance(card["robot"], str) or not card["robot"]:
        raise ValueError("card robot must be a non-empty string")
    if not isinstance(card["sensors"], list) or not all(isinstance(s, str) for s in card["sensors"]):
        raise ValueError("card sensors must be a list of sensor ids")
    cmd = card["command"]
    specs = command_specs_by_name()
    spec_name = cmd.get("spec") if isinstance(cmd, Mapping) else None
    if not isinstance(cmd, Mapping) or spec_name not in specs:
        raise ValueError(
            f"card command must name a CommandSpec from policy/interfaces/body_command.py: known {sorted(specs)}"
        )
    spec = specs[str(spec_name)]
    expected_fields = _command_fields(spec)
    if list(cmd.get("fields", [])) != expected_fields:
        raise ValueError(f"card command.fields do not match {spec.name}")
    if int(cmd.get("dim", -1)) != int(spec.dim):
        raise ValueError(f"card command.dim does not match {spec.name}")
    if float(card["rate_hz"]) != 50.0:
        raise ValueError(f"card rate_hz must be 50, got {card['rate_hz']!r}")
    if "arm_mode" in card:
        from policy.interfaces.body_command import arm_mode

        arm_mode(card["arm_mode"])
    if "joint_names" in card or "action" in card:
        raise ValueError("card must not copy joint_names or action (read them from task yaml / joint_names / default pose)")
    if "licence" not in card or not isinstance(card["licence"], str) or not card["licence"]:
        raise ValueError("card licence must be a non-empty string")
    if not isinstance(card["native_task_id"], str) or not card["native_task_id"]:
        raise ValueError("card native_task_id must be a non-empty string")
    if not isinstance(card["backend"], str) or ":" not in card["backend"]:
        raise ValueError("card backend must be a lazy module:Class string")
    if not isinstance(card["task_config"], str) or not card["task_config"]:
        raise ValueError("card task_config must name the joint-body task yaml")
    if not isinstance(card["checkpoint_path"], str) or not card["checkpoint_path"]:
        raise ValueError("card checkpoint_path must be a non-empty string")
    gains = card.get("trained_leg_gains")
    if not isinstance(gains, Mapping) or not {"stiffness", "damping", "relative_range"} <= set(gains):
        raise ValueError("card trained_leg_gains needs stiffness, damping and relative_range")
    for key in ("stiffness", "damping", "relative_range"):
        if not isinstance(gains[key], (int, float)) or isinstance(gains[key], bool):
            raise ValueError(f"card trained_leg_gains.{key} must be a number")
    if float(gains["stiffness"]) <= 0.0 or float(gains["damping"]) <= 0.0 or not 0.0 <= float(gains["relative_range"]) <= 1.0:
        raise ValueError("card trained_leg_gains values out of range")
    if card.get("reference_no_fall") is not None and not 0.0 <= float(card["reference_no_fall"]) <= 1.0:
        raise ValueError("card reference_no_fall must be in [0, 1] or null")


def load_card(name: str, cards_dir: str | Path | None = None) -> dict[str, Any]:
    directory = Path(cards_dir) if cards_dir is not None else CARDS_DIR
    path = directory / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"body card not found: {path}")
    with open(path, encoding="utf-8") as fh:
        card = yaml.safe_load(fh)
    validate_card(card)
    card["_path"] = str(path)
    return card


def available_cards(cards_dir: str | Path | None = None) -> list[str]:
    directory = Path(cards_dir) if cards_dir is not None else CARDS_DIR
    return sorted(p.stem for p in directory.glob("*.yaml"))


def action_mapping(task_name: str = "joint_body_v1") -> dict[str, Any]:
    """Offset/scale/soft limits in POLICY_JOINT_NAMES + ARM order, read from the task yaml."""
    cfg = task_config(task_name)
    robot_cfg = cfg["robot"]
    joints = policy_joint_names()
    legs = joints[:12]
    arms = joints[12:]
    arm_cfg_names = list(robot_cfg["arm_joint_names"])
    if arm_cfg_names != arms:
        raise ValueError(f"task yaml arm_joint_names {arm_cfg_names} != joint_names arm {arms}")
    leg_defaults = default_leg_pose()
    offset = np.array(
        [float(leg_defaults[i]) for i in range(len(legs))]
        + [float(robot_cfg["arm_offset"][n]) for n in arms],
        dtype=np.float64,
    )
    scale = np.array(
        [float(robot_cfg["leg_action_scale"])] * len(legs)
        + [float(robot_cfg["arm_action_scale"])] * len(arms),
        dtype=np.float64,
    )
    soft_low = np.array([float(robot_cfg["arm_soft_limits"][n][0]) for n in arms], dtype=np.float64)
    soft_high = np.array([float(robot_cfg["arm_soft_limits"][n][1]) for n in arms], dtype=np.float64)
    return {"offset": offset, "scale": scale, "arm_soft_low": soft_low, "arm_soft_high": soft_high}


def actions_to_targets(actions: Any, mapping: Mapping[str, Any]) -> np.ndarray:
    """(..., 18) offset actions -> joint position targets (arm clipped to soft limits)."""
    a = np.asarray(actions, dtype=np.float64)
    targets = np.asarray(mapping["offset"]) + np.asarray(mapping["scale"]) * a
    arm = np.clip(targets[..., 12:], mapping["arm_soft_low"], mapping["arm_soft_high"])
    out = targets.copy()
    out[..., 12:] = arm
    return out


def targets_to_actions(targets: Any, mapping: Mapping[str, Any]) -> np.ndarray:
    """(..., 18) joint position targets -> offset actions (inverse of actions_to_targets)."""
    t = np.asarray(targets, dtype=np.float64)
    arm = np.clip(t[..., 12:], mapping["arm_soft_low"], mapping["arm_soft_high"])
    clipped = np.concatenate([t[..., :12], arm], axis=-1)
    return (clipped - np.asarray(mapping["offset"])) / np.asarray(mapping["scale"])


def load_eval_config(filename: str) -> dict[str, Any]:
    path = CONFIGS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"eval config not found: {path}")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---- per-step log ring buffer and size plan ----------------------------------------------------
LOG_FIELD_DIMS: dict[str, int] = {
    "base_pos": 3,
    "base_quat": 4,
    "base_lin_vel": 3,
    "base_ang_vel": 3,
    "joint_pos": 18,
    "joint_targets": 18,
    "torques": 18,
    "foot_contact": 4,
    "hand_pos": 3,
    "hand_quat": 4,
    "hand_target_pos": 3,
    "hand_target_quat": 4,
    "command": 10,
    "fall_reason": 1,
}
LOG_FIELDS: tuple[str, ...] = tuple(LOG_FIELD_DIMS)
LOG_FLOAT_DIM = sum(LOG_FIELD_DIMS.values())
LOG_N_FALL = 32
LOG_N_SURVIVE = 32


def log_size_plan(*, cells: int, envs: int, steps: int) -> dict[str, Any]:
    """Byte sizes for the GPU ring buffer and the saved first-32-falling/32-surviving npz logs."""
    ring_bytes = int(envs) * int(steps) * LOG_FLOAT_DIM * 4
    saved_envs = min(int(envs), LOG_N_FALL + LOG_N_SURVIVE)
    saved_bytes_per_cell = saved_envs * int(steps) * LOG_FLOAT_DIM * 4
    total_saved = int(cells) * saved_bytes_per_cell
    return {
        "fields": list(LOG_FIELDS),
        "field_dims": dict(LOG_FIELD_DIMS),
        "floats_per_step": LOG_FLOAT_DIM,
        "bytes_per_step": LOG_FLOAT_DIM * 4,
        "ring_buffer_bytes": ring_bytes,
        "saved_envs_per_cell": saved_envs,
        "saved_bytes_per_cell_uncompressed": saved_bytes_per_cell,
        "total_saved_bytes_uncompressed": total_saved,
        "under_2gb": bool(total_saved < 2 * 1024**3 and ring_bytes < 2 * 1024**3),
    }


def select_log_episodes(fall_step: Sequence[int], *, max_fall: int = LOG_N_FALL, max_survive: int = LOG_N_SURVIVE) -> dict[str, list[int]]:
    """First ``max_fall`` episodes by fall time (ties by env id) and first ``max_survive`` survivors."""
    steps = list(fall_step)
    falling = sorted((int(t), i) for i, t in enumerate(steps) if int(t) >= 0)
    surviving = [i for i, t in enumerate(steps) if int(t) < 0]
    return {
        "falling": [i for _, i in falling[: int(max_fall)]],
        "surviving": surviving[: int(max_survive)],
    }


def whole_body_config_module():
    return _load_path(
        "_body_eval_whole_body_config",
        REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/config.py",
    )


def task_config(name: str = "joint_body_v1") -> dict[str, Any]:
    """Task config through the task's own loader (supports ``extends`` overlays)."""
    return whole_body_config_module().load_config(name)


def task_config_path(name: str = "joint_body_v1") -> Path:
    module = whole_body_config_module()
    path = Path(name)
    if not path.suffix:
        path = module.CONFIG_DIR / f"{name}.yaml"
    return path if path.is_absolute() else REPO_ROOT / path


def _rotation_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    x, y, z = a
    c, s = math.cos(angle), math.sin(angle)
    c1 = 1.0 - c
    return np.array(
        [
            [x * x * c1 + c, x * y * c1 - z * s, x * z * c1 + y * s],
            [y * x * c1 + z * s, y * y * c1 + c, y * z * c1 - x * s],
            [z * x * c1 - y * s, z * y * c1 + x * s, z * z * c1 + c],
        ]
    )


def sample_hand_targets(
    family: str, count: int, seed: int, *, task_name: str = "joint_body_v1"
) -> dict[str, np.ndarray]:
    """Batched static hand targets (heading frame) for one family: reachable/low/high/stowed."""
    if family not in ("reachable", "low", "high", "stowed"):
        raise ValueError(f"unknown family {family!r}")
    if int(count) <= 0:
        raise ValueError("count must be > 0")
    kin = arm_kinematics()
    cfg = task_config(task_name)
    targets_cfg = cfg["targets"]
    nominal_h = float(cfg["observation"]["nominal_base_height_m"])
    mapping = action_mapping(task_name)
    soft_lo = mapping["arm_soft_low"]
    soft_hi = mapping["arm_soft_high"]
    rng = np.random.default_rng(int(seed))
    n = int(count)
    pos = np.zeros((n, 3), dtype=np.float64)
    quat = np.zeros((n, 4), dtype=np.float64)

    def reachable_one() -> tuple[np.ndarray, np.ndarray]:
        q = soft_lo + (soft_hi - soft_lo) * rng.random(6)
        p, r = kin.forward_kinematics(q)
        direction = rng.normal(size=3)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        radius = float(targets_cfg["reachable"]["position_radius_m"]) * rng.random() ** (1.0 / 3.0)
        local = direction * radius
        axis = rng.normal(size=3)
        angle = math.radians(float(targets_cfg["reachable"]["rotation_radius_deg"])) * rng.random() ** (1.0 / 3.0)
        r_off = _rotation_from_axis_angle(axis, angle)
        return p + r @ local, r @ r_off

    if family == "stowed":
        default_q = np.zeros(6, dtype=np.float64)
        p, r = kin.forward_kinematics(default_q)
        pos[:] = p
        quat[:] = quat_xyzw_from_matrix(r)
        return {"hand_pos": pos, "hand_quat": quat}

    for i in range(n):
        if family == "reachable":
            p, r = reachable_one()
        else:
            band_key = "low" if family == "low" else "high"
            h_lo, h_hi = (float(v) for v in targets_cfg[band_key]["height_m"])
            r_lo, r_hi = (float(v) for v in targets_cfg["radius_m"])
            psi_lo, psi_hi = (float(v) for v in targets_cfg["psi_deg"])
            x_min = float(targets_cfg["x_min_m"])
            box_lo = np.asarray(targets_cfg["body_box_min_m"], dtype=np.float64) - float(
                targets_cfg["body_box_margin_m"]
            )
            box_hi = np.asarray(targets_cfg["body_box_max_m"], dtype=np.float64) + float(
                targets_cfg["body_box_margin_m"]
            )
            p, r = reachable_one()
            for _ in range(int(targets_cfg["max_tries"])):
                radius = rng.uniform(r_lo, r_hi)
                psi = math.radians(rng.uniform(psi_lo, psi_hi))
                height = rng.uniform(h_lo, h_hi)
                cand = np.array(
                    [radius * math.cos(psi), radius * math.sin(psi), height - nominal_h], dtype=np.float64
                )
                if cand[0] <= x_min:
                    continue
                if np.all(cand >= box_lo) and np.all(cand <= box_hi):
                    continue
                p = cand
                break
            lim = math.radians(float(targets_cfg["orientation_deg"][1]))
            roll, pitch, yaw = rng.uniform(-lim, lim, size=3)
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            r = rz @ ry @ rx
        pos[i] = p
        quat[i] = quat_xyzw_from_matrix(r)
    return {"hand_pos": pos, "hand_quat": quat}


def _torch_quat_xyzw_from_matrix(rot: Any) -> Any:
    """Vectorized torch xyzw unit quaternion(s) from rotation matrix (..., 3, 3)."""
    import torch

    m = rot
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    w = torch.sqrt(torch.clamp(1.0 + trace, min=1e-12)) * 0.5
    x = (m[..., 2, 1] - m[..., 1, 2]) / (4.0 * w)
    y = (m[..., 0, 2] - m[..., 2, 0]) / (4.0 * w)
    z = (m[..., 1, 0] - m[..., 0, 1]) / (4.0 * w)
    q = torch.stack([x, y, z, w], dim=-1)
    small = trace < -0.99
    if bool(small.any()):
        m_s = m[small]
        diag = torch.stack([m_s[..., 0, 0], m_s[..., 1, 1], m_s[..., 2, 2]], dim=-1)
        largest = diag.argmax(dim=-1)
        q_s = torch.zeros(m_s.shape[:-2] + (4,), dtype=m.dtype, device=m.device)
        for axis in range(3):
            sel = largest == axis
            if not bool(sel.any()):
                continue
            sub = m_s[sel]
            i, j, k = axis, (axis + 1) % 3, (axis + 2) % 3
            r = torch.sqrt(
                torch.clamp(1.0 + sub[..., i, i] - sub[..., j, j] - sub[..., k, k], min=1e-12)
            ) * 0.5
            q_s[sel, i] = r
            q_s[sel, j] = (sub[..., j, i] + sub[..., i, j]) / (4.0 * r)
            q_s[sel, k] = (sub[..., k, i] + sub[..., i, k]) / (4.0 * r)
            q_s[sel, 3] = (sub[..., k, j] - sub[..., j, k]) / (4.0 * r)
        q[small] = q_s  # q_s holds only the rows that need the fallback
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)


def reachable_pose_set_path() -> Path:
    """Reachable pose set npz named by the arm-aware v2 config used in training."""
    arm_cfg = yaml.safe_load(
        (REPO_ROOT / "policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml").read_text(
            encoding="utf-8"
        )
    )
    path = Path(arm_cfg["reachable_pose_set"]["npz_path"])
    return path if path.is_absolute() else REPO_ROOT / path


def draw_training_hand_targets(
    family: str,
    count: int,
    seed: int,
    task_name: str,
    *,
    reachable_poses_path: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Draw static hand targets with the training HandTargetSampler, reachable pose set and torch FK."""
    import torch

    hand_targets = _load_path(
        "_body_eval_hand_targets",
        REPO_ROOT / "policy/locomotion/tasks/whole_body_v1/hand_targets.py",
    )
    ops = torch_ops_module()
    cfg = task_config(task_name)
    poses_path = Path(reachable_poses_path) if reachable_poses_path is not None else reachable_pose_set_path()
    if not poses_path.is_file():
        raise FileNotFoundError(f"reachable pose set npz not found: {poses_path}")
    with np.load(poses_path, allow_pickle=False) as data:
        if "poses" not in data:
            raise ValueError(f"{poses_path}: missing 'poses' array")
        poses = torch.as_tensor(np.asarray(data["poses"], dtype=np.float32), device=device)
    arm_names = list(cfg["robot"]["arm_joint_names"])
    if poses.ndim != 2 or poses.shape[1] != len(arm_names):
        raise ValueError(f"{poses_path}: poses must be (M, {len(arm_names)}), got {tuple(poses.shape)}")
    if poses.shape[0] == 0 or not bool(torch.isfinite(poses).all()):
        raise ValueError(f"{poses_path}: poses must be non-empty and finite")

    def fk(q: Any) -> tuple[Any, Any]:
        pos, rot = ops.forward_kinematics(q)
        return pos, _torch_quat_xyzw_from_matrix(rot)

    generator = torch.Generator(device=torch.device(device)).manual_seed(int(seed))
    sampler = hand_targets.HandTargetSampler(
        cfg,
        poses,
        fk,
        int(count),
        device,
        generator=generator,
        default_arm_q=torch.zeros(len(arm_names), device=device, dtype=torch.float32),
    )
    sampler.sample(None, family)
    pos, quat = sampler.current()
    return {
        "hand_pos": pos.detach().cpu().numpy().astype(np.float64),
        "hand_quat": quat.detach().cpu().numpy().astype(np.float64),
    }


def look_targets_equal_parts(task_name: str, count: int, seed: int) -> dict[str, Any]:
    """Static hand targets from the configured look poses in equal parts, order shuffled by seed."""
    count = int(count)
    if count <= 0:
        raise ValueError("count must be > 0")
    targets = task_config(task_name).get("targets") or {}
    raw = targets.get("look_pose_file")
    if not raw:
        raise ValueError(f"{task_name}: targets.look_pose_file is not configured")
    path = Path(raw)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"look pose file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    poses = data.get("look_poses") if isinstance(data, Mapping) else None
    if not isinstance(poses, Mapping) or not poses:
        raise ValueError(f"{path}: look_poses must be a non-empty mapping")
    names = [str(name) for name in poses]
    q = np.asarray([np.asarray(poses[name], dtype=np.float64).reshape(-1) for name in names], dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 6 or not np.isfinite(q).all():
        raise ValueError(f"{path}: each look pose must be 6 finite joint values")
    k = len(names)
    base, extra = divmod(count, k)
    counts = [base + (1 if i < extra else 0) for i in range(k)]
    labels = np.concatenate([np.full(c, i, dtype=np.int64) for i, c in enumerate(counts)])
    rng = np.random.default_rng(int(seed))
    rng.shuffle(labels)
    chosen = q[labels]
    kin = arm_kinematics()
    pos, rot = kin.forward_kinematics(chosen)
    return {
        "hand_pos": np.asarray(pos, dtype=np.float64),
        "hand_quat": quat_xyzw_from_matrix(rot),
        "pose_names": names,
        "pose_counts": {names[i]: int(counts[i]) for i in range(k)},
        "selection": "poses in file order assigned in equal parts (remainder to the first poses), order shuffled by seed",
    }


def assert_targets_forward(hand_pos: Any, min_x: float, scenario_name: str) -> float:
    """Raise unless every target x is strictly beyond ``min_x`` (no target behind the robot)."""
    x = np.asarray(hand_pos, dtype=np.float64)[..., 0]
    actual = float(x.min()) if x.size else float("inf")
    if not actual > float(min_x):
        raise ValueError(
            f"{scenario_name}: drawn hand target x={actual:.4f} m is not > {float(min_x):.4f} m"
        )
    return actual


def split_observation(obs: Any, extras: Any = None) -> tuple[Any, Any]:
    """(policy_obs, depth_or_None) from TensorDict/dict/plain tensor."""
    policy_obs = None
    depth = None
    if obs is not None and hasattr(obs, "keys"):
        keys = list(obs.keys())
        if "policy" in keys:
            policy_obs = obs["policy"]
            if "depth" in keys:
                depth = obs["depth"]
    if policy_obs is None:
        policy_obs = obs
    if depth is None and isinstance(extras, Mapping):
        observations = extras.get("observations")
        if isinstance(observations, Mapping):
            depth = observations.get("depth")
        elif observations is not None and hasattr(observations, "keys") and "depth" in observations:
            depth = observations["depth"]
        if depth is None:
            depth = extras.get("depth")
    return policy_obs, depth


def unpack_observations(out: Any) -> tuple[Any, Any]:
    if isinstance(out, tuple):
        return out[0], (out[1] if len(out) > 1 else {})
    return out, {}


class StepLogRing:
    """Fixed-width per-step ring buffer on the compute device; gathers selected episodes."""

    def __init__(self, capacity: int, num_envs: int, device: Any) -> None:
        import torch

        self.capacity = int(capacity)
        self.num_envs = int(num_envs)
        self.device = device
        self._torch = torch
        self._offsets: dict[str, tuple[int, int]] = {}
        start = 0
        for name in LOG_FIELDS:
            dim = LOG_FIELD_DIMS[name]
            self._offsets[name] = (start, dim)
            start += dim
        self.buf = torch.zeros((self.capacity, self.num_envs, LOG_FLOAT_DIM), dtype=torch.float32, device=device)
        self.write_idx = 0
        self.filled = 0

    def write(self, values: Mapping[str, Any]) -> None:
        torch = self._torch
        vec = torch.zeros((self.num_envs, LOG_FLOAT_DIM), dtype=torch.float32, device=self.device)
        for name, (start, dim) in self._offsets.items():
            value = values.get(name)
            if value is None:
                continue
            t = torch.as_tensor(value, dtype=torch.float32, device=self.device)
            if t.ndim == 1:
                t = t.reshape(-1, 1)
            if t.shape != (self.num_envs, dim):
                raise ValueError(f"log field {name} shape {tuple(t.shape)} != ({self.num_envs}, {dim})")
            vec[:, start : start + dim] = t
        self.buf[self.write_idx] = vec
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.filled = min(self.filled + 1, self.capacity)

    def chronological_indices(self) -> Any:
        torch = self._torch
        if self.filled < self.capacity:
            return torch.arange(self.filled, device=self.device)
        return torch.cat(
            [
                torch.arange(self.write_idx, self.capacity, device=self.device),
                torch.arange(0, self.write_idx, device=self.device),
            ]
        )

    def gather(self, env_ids: Sequence[int]) -> dict[str, np.ndarray]:
        torch = self._torch
        order = self.chronological_indices()
        idx = torch.tensor([int(i) for i in env_ids], device=self.device, dtype=torch.long)
        block = self.buf.index_select(0, order).index_select(1, idx).transpose(0, 1)  # (E, steps, D)
        out = {}
        for name, (start, dim) in self._offsets.items():
            out[name] = block[:, :, start : start + dim].detach().cpu().numpy().astype(np.float32)
        return out


LEG_GAIN_SPECS: dict[str, dict[str, float]] = {
    "training": {"stiffness": 25.0, "damping": 0.5, "relative_range": 0.1},
    "old_test": {"stiffness": 30.0, "damping": 1.0, "relative_range": 0.3},
}


def leg_gain_spec(name: str) -> dict[str, float]:
    if name not in LEG_GAIN_SPECS:
        raise ValueError(f"unknown leg_gains {name!r}; expected one of {sorted(LEG_GAIN_SPECS)}")
    return dict(LEG_GAIN_SPECS[name])


def _require_method(obj: Any, name: str):
    fn = getattr(obj, name)
    if not callable(fn):
        raise TypeError(f"{type(obj).__name__}.{name} is not callable")
    return fn


def apply_leg_gains(raw_env: Any, spec: Mapping[str, float] | str, env_ids: Any = None) -> None:
    """Write leg stiffness/damping (with a relative range) per env via ``set_leg_gains``."""
    cfg = leg_gain_spec(spec) if isinstance(spec, str) else dict(spec)
    fn = _require_method(raw_env, "set_leg_gains")
    fn(float(cfg["stiffness"]), float(cfg["damping"]), float(cfg["relative_range"]), env_ids=env_ids)


def _gain_stats(tensor: Any, torch: Any) -> tuple[float, float]:
    t = torch.as_tensor(tensor, dtype=torch.float32)
    if t.numel() == 0:
        raise ValueError("leg_gains returned an empty tensor")
    return float(t.min().item()), float(t.max().item())


def read_leg_gains(raw_env: Any) -> dict[str, float]:
    """Min/max leg stiffness/damping currently on the actuator (``env.leg_gains()``)."""
    fn = _require_method(raw_env, "leg_gains")
    import torch

    value = fn()
    if not (isinstance(value, tuple) and len(value) == 2):
        raise TypeError(f"env.leg_gains() must return (stiffness, damping), got {type(value).__name__}")
    stiffness, damping = value
    s_lo, s_hi = _gain_stats(stiffness, torch)
    d_lo, d_hi = _gain_stats(damping, torch)
    return {
        "stiffness_min": s_lo,
        "stiffness_max": s_hi,
        "damping_min": d_lo,
        "damping_max": d_hi,
    }


def merge_gain_ranges(current: Mapping[str, float] | None, latest: Mapping[str, float]) -> dict[str, float]:
    if not current:
        return dict(latest)
    return {
        "stiffness_min": min(float(current["stiffness_min"]), float(latest["stiffness_min"])),
        "stiffness_max": max(float(current["stiffness_max"]), float(latest["stiffness_max"])),
        "damping_min": min(float(current["damping_min"]), float(latest["damping_min"])),
        "damping_max": max(float(current["damping_max"]), float(latest["damping_max"])),
    }


def disk_tensor(torch, value: Any, device: Any):
    if value is None:
        raise ValueError("required tensor value is None")
    if hasattr(value, "to"):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def state_value(torch, state: Mapping[str, Any], key: str, device: Any, shape: tuple[int, ...]) -> Any:
    if key not in state:
        raise KeyError(f"body_state() missing required key {key!r}")
    out = disk_tensor(torch, state[key], device)
    if tuple(out.shape) != tuple(shape):
        raise ValueError(f"body_state[{key!r}] shape {tuple(out.shape)} != {shape}")
    return out


def joint_pos_action_order(state: Mapping[str, Any], n: int, device: Any, torch) -> Any:
    leg = state_value(torch, state, "leg_joint_pos", device, (n, 12))
    arm = state_value(torch, state, "arm_joint_pos", device, (n, 6))
    return torch.cat([leg, arm], dim=-1)


def actions_from_targets(targets: Any, mapping: Mapping[str, Any], torch) -> Any:
    device = targets.device
    offset = torch.as_tensor(mapping["offset"], dtype=torch.float32, device=device)
    scale = torch.as_tensor(mapping["scale"], dtype=torch.float32, device=device)
    low = torch.as_tensor(mapping["arm_soft_low"], dtype=torch.float32, device=device)
    high = torch.as_tensor(mapping["arm_soft_high"], dtype=torch.float32, device=device)
    clipped = targets.clone()
    clipped[:, 12:] = torch.minimum(torch.maximum(clipped[:, 12:], low), high)
    return (clipped - offset) / scale


def read_torques(raw_env: Any, torch, device: Any, num_envs: int) -> Any:
    """Applied torques (N,18) in action order from the robot actuator data (required)."""
    data = raw_env._robot.data
    tq_raw = data.applied_torque
    ids = list(raw_env._leg_joint_ids) + list(raw_env._arm_joint_ids)
    if len(ids) != 18:
        raise ValueError(f"expected 18 action joint ids, got {len(ids)}")
    tq = disk_tensor(torch, tq_raw, device)
    if tq.ndim != 2 or tq.shape[0] != num_envs or tq.shape[1] <= max(ids):
        raise ValueError(f"applied_torque shape {tuple(tq.shape)} cannot index ids {ids}")
    return tq[:, ids]


def read_foot_contacts(raw_env: Any, torch, device: Any, num_envs: int) -> Any:
    """Foot contacts (N,4) from the contact sensor net forces (required, > 1 N)."""
    forces_raw = raw_env._contact_sensor.data.net_forces_w
    feet = raw_env._feet_ids_cs
    forces = disk_tensor(torch, forces_raw, device)
    if forces.ndim != 3 or forces.shape[0] != num_envs or forces.shape[2] < 3:
        raise ValueError(f"net_forces_w shape {tuple(forces.shape)} invalid")
    foot = forces[:, list(feet), :3]
    return (torch.linalg.norm(foot, dim=-1) > 1.0).float()


def read_robot_extras(raw_env: Any, torch, device: Any, num_envs: int) -> tuple[Any, Any]:
    return (
        read_torques(raw_env, torch, device, num_envs),
        read_foot_contacts(raw_env, torch, device, num_envs),
    )


def seed_env(env: Any, seed: int) -> None:
    fn = _require_method(env, "seed")
    fn(int(seed))


def launch_app(args: Any, *, enable_cameras: bool | None = None):
    """Create the Isaac Sim AppLauncher (AppLauncher(args)) before any env policy imports."""
    if enable_cameras is not None:
        args.enable_cameras = bool(enable_cameras)
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(args)
    return launcher.app


def setup_whole_body_play(
    args: Any,
    num_envs: int,
    capture: bool = False,
    configure_cfg: Any = None,
    task_id: str | None = None,
):
    """Create a registered play env task in ONE launch; UNTESTED IN SIMULATOR."""
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    import policy.locomotion  # noqa: F401 - registers platforms
    from common.cerberus_compat.cfg_registry import load_env_cfg
    from policy.locomotion.plugins.jeplo_lab3.env.register import (
        WHOLE_BODY_PLAY_TASK_ID,
        register_whole_body,
    )

    register_whole_body()
    task_id = WHOLE_BODY_PLAY_TASK_ID if task_id is None else str(task_id)
    env_cfg = load_env_cfg(task_id)
    if hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "num_envs"):
        env_cfg.scene.num_envs = int(num_envs)
    elif hasattr(env_cfg, "num_envs"):
        env_cfg.num_envs = int(num_envs)
    else:
        raise ValueError("env cfg exposes neither scene.num_envs nor num_envs")
    env_cfg.seed = int(getattr(args, "seed", 42))
    if getattr(args, "device", None):
        env_cfg.sim.device = str(args.device)
    if capture:
        from policy.locomotion.core.script_utils import ensure_capture_visualizer

        ensure_capture_visualizer(env_cfg)
    if configure_cfg is not None:
        configure_cfg(env_cfg)
    env = gym.make(task_id, cfg=env_cfg, render_mode=None)
    raw_env = env.unwrapped
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    return env, raw_env


def load_body_backend(
    name: str,
    *,
    checkpoint: str | None = None,
    device: str | None = None,
    random_init: bool = False,
    policy_path: str | None = None,
):
    """Register the body cards and build the named backend through the registry."""
    from common.cerberus_policies import registry
    from policy.locomotion.bodies import body_config, register_bodies

    register_bodies()
    cfg = body_config(name)
    cfg.update({"checkpoint": checkpoint, "device": device, "random_init": bool(random_init)})
    if policy_path is not None:
        cfg["policy_path"] = policy_path
    return registry.get_backend("body", name, config=cfg)


# ---- config hash / resume ---------------------------------------------------------------------
def file_sha256(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"config input not found: {p}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def config_hash(payload: Any) -> str:
    canonical = json.dumps(json_safe(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def load_resume(path: str | Path, expected_hash: str) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("config_hash") != expected_hash:
        return None
    return data


# ---- episode start state capture / restore ---------------------------------------------------
STATE_FIELDS = (
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_b",
    "root_ang_vel_b",
    "joint_pos",
    "joint_vel",
    "leg_stiffness",
    "leg_damping",
    "payload_kg",
    "env_origin",
    "terrain_level",
    "terrain_col",
)
STATE_TOLERANCE_KEYS = {
    "root_pos_w": "root_pos_m",
    "root_quat_w": "root_quat",
    "root_lin_vel_b": "root_lin_vel_mps",
    "root_ang_vel_b": "root_ang_vel_radps",
    "joint_pos": "joint_pos_rad",
    "joint_vel": "joint_vel_radps",
    "leg_stiffness": "leg_gain",
    "leg_damping": "leg_gain",
    "payload_kg": "payload_kg",
    "env_origin": "env_origin_m",
    "terrain_level": "terrain_cell",
    "terrain_col": "terrain_cell",
}


def _np_value(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def capture_start_state(raw_env: Any, torch: Any, env_ids: Sequence[int] | None = None) -> dict[str, np.ndarray]:
    """Full episode start state (robot, gains, payload, terrain) for the selected envs."""
    del torch
    state = _require_method(raw_env, "body_state")()
    num_envs = int(raw_env.num_envs)
    ids = np.arange(num_envs, dtype=np.int64) if env_ids is None else np.asarray(list(env_ids), dtype=np.int64)
    robot = getattr(raw_env, "_robot", None)
    data = getattr(robot, "data", None)
    joint_pos = _np_value(getattr(data, "joint_pos", state.get("joint_pos")))
    joint_vel = getattr(data, "joint_vel", None)
    if joint_vel is None:
        raise KeyError("env robot data has no joint_vel for episode recording")
    joint_vel = _np_value(joint_vel)
    stiffness, damping = _require_method(raw_env, "leg_gains")()
    stiffness = _np_value(stiffness)
    damping = _np_value(damping)
    payload = state.get("payload_mass")
    if payload is None:
        payload = _require_method(raw_env, "payload_mass")()
    payload = _np_value(payload).astype(np.float64).reshape(-1)
    terrain = getattr(raw_env, "_terrain", None)
    if terrain is not None:
        env_origin = _np_value(terrain.env_origins).astype(np.float64)
        terrain_level = _np_value(terrain.terrain_levels).astype(np.int64).reshape(-1)
        cols = getattr(raw_env, "_env_terrain_cols", None)
        terrain_col = (
            _np_value(cols).astype(np.int64).reshape(-1)
            if cols is not None
            else np.zeros(num_envs, dtype=np.int64)
        )
    else:
        env_origin = np.zeros((num_envs, 3), dtype=np.float64)
        terrain_level = np.zeros(num_envs, dtype=np.int64)
        terrain_col = np.zeros(num_envs, dtype=np.int64)
    fields = {
        "root_pos_w": _np_value(state["root_pos_w"]).astype(np.float64),
        "root_quat_w": _np_value(state["root_quat_w"]).astype(np.float64),
        "root_lin_vel_b": _np_value(state["root_lin_vel_b"]).astype(np.float64),
        "root_ang_vel_b": _np_value(state["root_ang_vel_b"]).astype(np.float64),
        "joint_pos": joint_pos.astype(np.float64),
        "joint_vel": joint_vel.astype(np.float64),
        "leg_stiffness": stiffness.astype(np.float64),
        "leg_damping": damping.astype(np.float64),
        "payload_kg": payload,
        "env_origin": env_origin,
        "terrain_level": terrain_level,
        "terrain_col": terrain_col,
    }
    return {name: values[ids].copy() for name, values in fields.items()}


def _quat_to_matrix_np(quat: Any) -> np.ndarray:
    x, y, z, w = (float(v) for v in np.asarray(quat, dtype=np.float64).reshape(-1))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _find_gain_actuator(raw_env: Any, stiffness: Any) -> Any:
    robot = getattr(raw_env, "_robot", None)
    actuators = getattr(robot, "actuators", None) or {}
    for actuator in actuators.values():
        a_stiff = getattr(actuator, "stiffness", None)
        if a_stiff is None or tuple(a_stiff.shape) != tuple(stiffness.shape):
            continue
        if getattr(actuator, "damping", None) is None:
            continue
        try:
            import torch

            same = torch.allclose(a_stiff.to(torch.float32), stiffness.to(torch.float32), atol=1e-5)
        except Exception:  # noqa: BLE001 - non-tensor actuator stiffness cannot match leg_gains()
            same = False
        if same:
            return actuator
    raise AttributeError("no robot actuator matches env.leg_gains() for restore")


def restore_start_state(
    raw_env: Any,
    torch: Any,
    start_state: Mapping[str, Any],
    env_id: int,
    tolerance: Mapping[str, float],
) -> dict[str, Any]:
    """Write a recorded episode start state into one env and return read-back differences.

    Root velocity is recorded as COM velocity in the root-link frame, so rotate it to world before
    writing. Read-back mismatches are returned (filming marks REPLAY DIFFERS), not raised.
    """
    robot = getattr(raw_env, "_robot", None)
    if robot is None:
        raise AttributeError("env has no _robot to restore state into")
    device = torch.device(raw_env.device)
    ids = torch.tensor([int(env_id)], device=device, dtype=torch.long)
    root_pos = np.asarray(start_state["root_pos_w"], dtype=np.float64).reshape(3)
    root_quat = np.asarray(start_state["root_quat_w"], dtype=np.float64).reshape(4) / max(
        float(np.linalg.norm(start_state["root_quat_w"])), 1e-12
    )
    root_pose = torch.tensor([[*root_pos, *root_quat]], device=device, dtype=torch.float32)
    if hasattr(robot, "write_root_pose_to_sim_index"):
        robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
    else:  # Lab 2.x fallback
        robot.write_root_pose_to_sim(root_pose, env_ids=ids)
    rot = _quat_to_matrix_np(root_quat)
    lin_w = rot @ np.asarray(start_state["root_lin_vel_b"], dtype=np.float64).reshape(3)
    ang_w = rot @ np.asarray(start_state["root_ang_vel_b"], dtype=np.float64).reshape(3)
    root_vel = torch.tensor([[*lin_w, *ang_w]], device=device, dtype=torch.float32)
    if hasattr(robot, "write_root_velocity_to_sim_index"):
        robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=ids)
    else:  # Lab 2.x fallback
        robot.write_root_velocity_to_sim(root_vel, env_ids=ids)
    joint_pos = torch.as_tensor(
        np.asarray(start_state["joint_pos"], dtype=np.float32).reshape(1, -1), device=device
    )
    joint_vel = torch.as_tensor(
        np.asarray(start_state["joint_vel"], dtype=np.float32).reshape(1, -1), device=device
    )
    if hasattr(robot, "write_joint_position_to_sim_index") and hasattr(
        robot, "write_joint_velocity_to_sim_index"
    ):
        robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=ids)
    else:  # Lab 2.x fallback (same fallback as whole_body_env._arm_reset)
        robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=ids)

    stiffness_now, _damping_now = _require_method(raw_env, "leg_gains")()
    actuator = _find_gain_actuator(raw_env, stiffness_now)
    stiffness_target = torch.as_tensor(
        np.asarray(start_state["leg_stiffness"], dtype=np.float32).reshape(1, -1), device=device
    )
    damping_target = torch.as_tensor(
        np.asarray(start_state["leg_damping"], dtype=np.float32).reshape(1, -1), device=device
    )
    a_stiff = actuator.stiffness
    a_damp = actuator.damping
    a_stiff[ids] = stiffness_target.to(device=a_stiff.device, dtype=a_stiff.dtype)
    a_damp[ids] = damping_target.to(device=a_damp.device, dtype=a_damp.dtype)

    _require_method(raw_env, "set_payload_mass")(
        float(np.asarray(start_state["payload_kg"]).reshape(-1)[0]), env_ids=[int(env_id)]
    )
    terrain = getattr(raw_env, "_terrain", None)
    if terrain is not None:
        origin = torch.as_tensor(
            np.asarray(start_state["env_origin"], dtype=np.float32).reshape(1, 3),
            device=terrain.env_origins.device,
            dtype=terrain.env_origins.dtype,
        )
        terrain.env_origins[ids.to(terrain.env_origins.device)] = origin
        level = torch.as_tensor(
            np.asarray(start_state["terrain_level"], dtype=np.int64).reshape(1),
            device=terrain.terrain_levels.device,
            dtype=terrain.terrain_levels.dtype,
        )
        level_ids = ids.to(terrain.terrain_levels.device)
        terrain.terrain_levels[level_ids] = level
        cols = getattr(raw_env, "_env_terrain_cols", None)
        if cols is not None:
            col = torch.as_tensor(
                np.asarray(start_state["terrain_col"], dtype=np.int64).reshape(1),
                device=cols.device,
                dtype=cols.dtype,
            )
            cols[ids.to(cols.device)] = col
    scene = getattr(raw_env, "scene", None)
    if scene is not None and hasattr(scene, "write_data_to_sim"):
        scene.write_data_to_sim()

    got = capture_start_state(raw_env, torch, [int(env_id)])
    want = {name: np.asarray(start_state[name]) for name in STATE_FIELDS}
    diffs: dict[str, float] = {}
    mismatches: list[dict[str, Any]] = []
    for name in STATE_FIELDS:
        tol_key = STATE_TOLERANCE_KEYS[name]
        if tol_key not in tolerance:
            raise KeyError(f"restore tolerance missing {tol_key!r}")
        diff = float(np.max(np.abs(got[name] - want[name])))
        diffs[tol_key] = max(diffs.get(tol_key, 0.0), diff)
        limit = float(tolerance[tol_key])
        if not diff <= limit:
            mismatches.append(
                {
                    "field": name,
                    "tolerance_key": tol_key,
                    "diff": diff,
                    "tolerance": limit,
                }
            )
    return {"diffs": diffs, "mismatches": mismatches, "ok": not mismatches}


# ---- shared evaluation loop -------------------------------------------------------------------
def _quat_slerp_path(torch, q0: Any, q1: Any, alpha: Any) -> Any:
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1 = torch.where(dot < 0.0, -q1, q1)
    dot = (q0 * q1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    theta = torch.acos(dot)
    sin_t = torch.sin(theta)
    t = alpha.unsqueeze(-1) if alpha.ndim == 2 else alpha
    small = sin_t.abs() < 1e-6
    w0 = torch.where(small, 1.0 - t, torch.sin((1.0 - t) * theta) / sin_t.clamp_min(1e-7))
    w1 = torch.where(small, t, torch.sin(t * theta) / sin_t.clamp_min(1e-7))
    out = w0 * q0 + w1 * q1
    return out / torch.linalg.norm(out, dim=-1, keepdim=True).clamp_min(1e-12)


def card_env_config_name(card: Mapping[str, Any]) -> str:
    """Whole-body env config declared by a body card; defaults to its task_config."""
    name = (card.get("env_config") or card.get("task_config")) if isinstance(card, Mapping) else None
    if not isinstance(name, str) or not name:
        raise ValueError("body card needs a non-empty env_config or task_config for the env config name")
    return name


def apply_card_config(env_cfg: Any, card: Mapping[str, Any]) -> dict[str, Any]:
    """Load the task config named by the body card into an existing WholeBodyEnvCfg."""
    name = card_env_config_name(card)
    body_cfg = task_config(name)
    env_cfg.config_name = name
    env_cfg.body_config = None
    switches = body_cfg.get("switches") or {}
    for key in (
        "hand_goal_seen",
        "hand_rewards",
        "arm_driver",
        "terrain_sensor",
        "network",
        "warm_start",
        "reward_table",
    ):
        if hasattr(env_cfg, key) and key in switches:
            setattr(env_cfg, key, switches[key])
    return body_cfg


def body_sensors(raw_env: Any, torch: Any, device: Any, num_envs: int, state: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Measured body roll/pitch/height and arm-lock mask for body backends that use them."""
    if state is None:
        state = _require_method(raw_env, "body_state")()
    root_quat = state_value(torch, state, "root_quat_w", device, (num_envs, 4))
    qx, qy, qz, qw = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
    pitch = torch.asin((2.0 * (qw * qy - qx * qz)).clamp(-1.0, 1.0))
    roll = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    if hasattr(raw_env, "_measured_base_height"):
        height = disk_tensor(torch, raw_env._measured_base_height(), device).reshape(-1)[:num_envs].to(torch.float32)
    else:
        root_pos = state_value(torch, state, "root_pos_w", device, (num_envs, 3))
        height = root_pos[:, 2]
    locked = getattr(raw_env, "arm_lock_mask", None)
    mask = locked() if callable(locked) else None
    if mask is None:
        arm_locked = torch.zeros(num_envs, dtype=torch.bool, device=device)
    else:
        arm_locked = disk_tensor(torch, mask, device).reshape(-1)[:num_envs] > 0.5
    sensors = {
        "body_roll": roll,
        "body_pitch": pitch,
        "body_height": height,
        "arm_locked": arm_locked,
    }
    if isinstance(state, Mapping) and state.get("arm_joint_pos") is not None:
        arm_q = disk_tensor(torch, state["arm_joint_pos"], device).reshape(num_envs, -1).to(torch.float32)
        sensors["arm_joint_pos"] = arm_q
    return sensors


def run_eval_loop(
    env: Any,
    body: Any,
    *,
    body_name: str,
    node_kind: str,
    node_id: str,
    steps: int,
    n_score: int,
    dt: float,
    gains_spec: Mapping[str, float],
    command: Mapping[str, Any],
    log_path: str | Path | None = None,
    write_logs: bool = True,
    capture_metrics: bool = False,
    tilt_deg: float = 45.0,
    drop_m: float = 0.15,
    drop_is_fall: bool = True,
    on_step: Any = None,
    stop_step: int | None = None,
    on_started: Any = None,
    restore: Mapping[str, Any] | None = None,
    restore_env_id: int | None = None,
    restore_tolerance: Mapping[str, float] | None = None,
    capture_record: bool = False,
    on_reset: Any = None,
    steer: Any = None,
    trunk_contact_fn: Any = None,
) -> dict[str, Any]:
    """One reset/step/fall/log loop shared by the fall test and body test (all env calls on ``raw_env``).

    ``drop_is_fall=False`` keeps the drop out of the score (a crouch is allowed) but still reports it in ``fell_old_all``.
    ``restore`` replays a recorded episode start state into ``restore_env_id`` right after reset and asserts it.
    """
    import torch

    if not hasattr(env, "unwrapped"):
        raise TypeError("env must be the vector-env wrapper exposing unwrapped (raw_env)")
    raw_env = env.unwrapped
    if raw_env is env:
        raise TypeError("env and env.unwrapped are the same object; pass the wrapper")
    num_envs = int(env.num_envs)
    n_score = int(n_score)
    steps = int(steps)
    if not 1 <= n_score <= num_envs:
        raise ValueError(f"n_score {n_score} outside 1..{num_envs}")
    if restore is not None:
        if restore_env_id is None or not 0 <= int(restore_env_id) < num_envs:
            raise ValueError(f"restore_env_id {restore_env_id!r} outside 0..{num_envs - 1}")
        if restore_tolerance is None:
            raise ValueError("restore_tolerance is required with restore")
    device = torch.device(env.device)
    mapping = action_mapping("joint_body_v1")
    joints = policy_joint_names()
    offset = torch.as_tensor(mapping["offset"], dtype=torch.float32, device=device)
    scale = torch.as_tensor(mapping["scale"], dtype=torch.float32, device=device)
    arm_low = torch.as_tensor(mapping["arm_soft_low"], dtype=torch.float32, device=device)
    arm_high = torch.as_tensor(mapping["arm_soft_high"], dtype=torch.float32, device=device)

    base_lin_raw = torch.as_tensor(command["base_lin_vel"], dtype=torch.float32, device=device)
    base_yaw_raw = torch.as_tensor(command["base_yaw_rate"], dtype=torch.float32, device=device)
    lin_path = base_lin_raw if base_lin_raw.ndim == 3 else None
    yaw_path = base_yaw_raw if base_yaw_raw.ndim == 3 else None
    if lin_path is not None:
        if lin_path.shape != (steps, num_envs, 2):
            raise ValueError(f"base_lin_vel path {tuple(lin_path.shape)} != ({steps}, {num_envs}, 2)")
        base_lin = lin_path[0]
    else:
        base_lin = base_lin_raw
    if yaw_path is not None:
        if yaw_path.shape != (steps, num_envs, 1):
            raise ValueError(f"base_yaw_rate path {tuple(yaw_path.shape)} != ({steps}, {num_envs}, 1)")
        base_yaw = yaw_path[0]
    else:
        base_yaw = base_yaw_raw
    if base_lin.shape != (num_envs, 2):
        raise ValueError(f"base_lin_vel shape {tuple(base_lin.shape)} != ({num_envs}, 2)")
    if base_yaw.shape != (num_envs, 1):
        raise ValueError(f"base_yaw_rate shape {tuple(base_yaw.shape)} != ({num_envs}, 1)")
    base_lin_init, base_yaw_init = base_lin, base_yaw
    hand_pos_in = torch.as_tensor(command["hand_pos"], dtype=torch.float32, device=device)
    hand_quat_in = torch.as_tensor(command["hand_quat"], dtype=torch.float32, device=device)
    is_path = hand_pos_in.ndim == 3
    static_smooth = bool(command.get("static_smooth", False))
    move_duration = float(command.get("move_duration_s", 1.0))
    if is_path:
        if hand_pos_in.shape != (steps, num_envs, 3) or hand_quat_in.shape != (steps, num_envs, 4):
            raise ValueError(
                f"hand path shapes {tuple(hand_pos_in.shape)}/{tuple(hand_quat_in.shape)} != "
                f"({steps}, {num_envs}, 3/4)"
            )
        path_pos, path_quat = hand_pos_in, hand_quat_in
        target_pos_const = target_quat_const = None
    else:
        if hand_pos_in.shape != (num_envs, 3) or hand_quat_in.shape != (num_envs, 4):
            raise ValueError(
                f"static hand target shapes {tuple(hand_pos_in.shape)}/{tuple(hand_quat_in.shape)} != "
                f"({num_envs}, 3/4)"
            )
        target_pos_const, target_quat_const = hand_pos_in, hand_quat_in
        path_pos = path_quat = None

    arm_targets = command.get("arm_targets")
    if arm_targets is not None:
        arm_targets = torch.as_tensor(arm_targets, dtype=torch.float32, device=device)
        if arm_targets.shape != (steps, num_envs, 6):
            raise ValueError(f"arm_targets shape {tuple(arm_targets.shape)} != ({steps}, {num_envs}, 6)")
    initial_arm_stowed = bool(command.get("initial_arm_stowed", False))

    # Pre-reset: configure gains, payload, base command, arm start/override so reset's first observation is right.
    apply_leg_gains(raw_env, gains_spec, None)
    if "payload_kg" in command:
        _require_method(raw_env, "set_payload_mass")(float(command["payload_kg"]), env_ids=None)
    if path_pos is not None:
        hp0, hq0 = path_pos[0], path_quat[0]
    else:
        hp0, hq0 = target_pos_const, target_quat_const
    _require_method(raw_env, "set_command")(hp0, hq0, base_lin, base_yaw, env_ids=None)
    if arm_targets is not None:
        _require_method(raw_env, "set_arm_joint_targets")(arm_targets[0], env_ids=None)
    elif initial_arm_stowed:
        _require_method(raw_env, "set_arm_joint_targets")(torch.zeros(num_envs, 6, device=device), env_ids=None)
    precise_cmd = command.get("precise_body_commands")
    if precise_cmd is not None and arm_targets is not None:
        _require_method(raw_env, "set_precise_command")(
            arm_targets[0], precise_cmd["roll"][0], precise_cmd["pitch"][0], precise_cmd["height"][0],
            env_ids=None,
        )

    out = env.reset()
    obs_container, extra = unpack_observations(out)
    policy_obs, depth = split_observation(obs_container, extra)
    policy_obs = torch.as_tensor(policy_obs, dtype=torch.float32, device=device)
    if depth is not None:
        depth = torch.as_tensor(depth, dtype=torch.float32, device=device)
    if on_reset is not None:
        on_reset(raw_env)
        if hasattr(env, "get_observations"):
            refreshed = env.get_observations()
            obs_container, extra = unpack_observations(refreshed)
            policy_obs, depth = split_observation(obs_container, extra)
            policy_obs = torch.as_tensor(policy_obs, dtype=torch.float32, device=device)
            if depth is not None:
                depth = torch.as_tensor(depth, dtype=torch.float32, device=device)
    restore_report = None
    if restore is not None:
        restore_report = restore_start_state(
            raw_env, torch, restore["start_state"], int(restore_env_id), restore_tolerance
        )
        # Re-apply the original pre-reset command so the refreshed observation sees the same target/command.
        cmd_rec = restore.get("command") or {}
        r_hp = cmd_rec.get("reset_hand_pos", hp0)
        r_hq = cmd_rec.get("reset_hand_quat", hq0)
        r_hp = torch.as_tensor(np.asarray(r_hp), dtype=torch.float32, device=device).reshape(1, 3)
        r_hq = torch.as_tensor(np.asarray(r_hq), dtype=torch.float32, device=device).reshape(1, 4)
        _require_method(raw_env, "set_command")(
            r_hp.expand(num_envs, 3), r_hq.expand(num_envs, 4), base_lin, base_yaw, env_ids=None
        )
        if arm_targets is not None:
            _require_method(raw_env, "set_arm_joint_targets")(arm_targets[0], env_ids=None)
            if precise_cmd is not None:
                _require_method(raw_env, "set_precise_command")(
                    arm_targets[0], precise_cmd["roll"][0], precise_cmd["pitch"][0],
                    precise_cmd["height"][0], env_ids=None,
                )
        elif bool(cmd_rec.get("initial_arm_stowed", initial_arm_stowed)):
            _require_method(raw_env, "set_arm_joint_targets")(torch.zeros(num_envs, 6, device=device), env_ids=None)
        if hasattr(env, "get_observations"):
            refreshed = env.get_observations()
            obs_container, extra = unpack_observations(refreshed)
            policy_obs, depth = split_observation(obs_container, extra)
            policy_obs = torch.as_tensor(policy_obs, dtype=torch.float32, device=device)
            if depth is not None:
                depth = torch.as_tensor(depth, dtype=torch.float32, device=device)
    start_state_capture = capture_start_state(raw_env, torch) if capture_record else None
    if on_started is not None:
        on_started()
    body.reset(list(range(num_envs)))

    if arm_targets is None:
        _require_method(raw_env, "release_command")()

    if not is_path and static_smooth:
        hand_state = _require_method(raw_env, "hand_state")()
        if not (isinstance(hand_state, tuple) and len(hand_state) == 2):
            raise TypeError("env.hand_state() must return (pos, quat)")
        p0 = disk_tensor(torch, hand_state[0], device)
        q0 = disk_tensor(torch, hand_state[1], device)
        if p0.shape != (num_envs, 3) or q0.shape != (num_envs, 4):
            raise ValueError(f"hand_state shapes {tuple(p0.shape)}/{tuple(q0.shape)} invalid")
        if not (math.isfinite(move_duration) and move_duration > 0.0):
            raise ValueError(f"move_duration_s must be > 0, got {move_duration}")
        alpha = torch.clamp(torch.arange(steps, device=device, dtype=torch.float32) * dt / move_duration, 0.0, 1.0)
        a3 = alpha.view(steps, 1, 1)
        path_pos = p0.unsqueeze(0) * (1.0 - a3) + target_pos_const.unsqueeze(0) * a3
        q0e = q0.unsqueeze(0).expand(steps, -1, -1)
        qte = target_quat_const.unsqueeze(0).expand(steps, -1, -1)
        path_quat = _quat_slerp_path(torch, q0e, qte, alpha.view(steps, 1).expand(steps, num_envs))

    gains_seen = read_leg_gains(raw_env)
    record_context = None
    if capture_record:
        record_context = {
            "start_state": start_state_capture,
            "path_pos": None if path_pos is None else path_pos.detach().cpu().numpy().astype(np.float64),
            "path_quat": None if path_quat is None else path_quat.detach().cpu().numpy().astype(np.float64),
            "target_pos_const": None
            if target_pos_const is None
            else target_pos_const.detach().cpu().numpy().astype(np.float64),
            "target_quat_const": None
            if target_quat_const is None
            else target_quat_const.detach().cpu().numpy().astype(np.float64),
            "reset_hand_pos": _np_value(hp0).astype(np.float64),
            "reset_hand_quat": _np_value(hq0).astype(np.float64),
            "base_lin_vel": base_lin_init.detach().cpu().numpy().astype(np.float64),
            "base_yaw_rate": base_yaw_init.detach().cpu().numpy().astype(np.float64),
            "arm_targets": None
            if arm_targets is None
            else arm_targets.detach().cpu().numpy().astype(np.float64),
            "static_smooth": static_smooth,
            "move_duration_s": move_duration,
            "initial_arm_stowed": initial_arm_stowed,
            "payload_kg": command.get("payload_kg"),
            "steps": steps,
            "dt": float(dt),
        }
    ring = StepLogRing(steps, num_envs, device) if write_logs else None
    pos_err = np.zeros((steps, n_score), dtype=np.float32) if capture_metrics else None
    ori_err = np.zeros((steps, n_score), dtype=np.float32) if capture_metrics else None
    vel_err = np.zeros((steps, n_score), dtype=np.float32) if capture_metrics else None
    heights = np.zeros((steps, n_score), dtype=np.float32) if capture_metrics else None
    pitches = np.zeros((steps, n_score), dtype=np.float32) if capture_metrics else None
    rolls = np.zeros((steps, n_score), dtype=np.float32) if capture_metrics else None
    base_xy = np.zeros((steps, n_score, 2), dtype=np.float32) if capture_metrics else None
    speed = np.zeros((steps, n_score), dtype=np.float32) if capture_metrics else None
    trunk_contact = np.zeros((steps, n_score), dtype=np.float32) if capture_metrics else None
    steer_history = (
        {"base_lin_vel": [], "base_yaw_rate": []} if (capture_record and steer is not None) else None
    )

    fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
    fell_old = torch.zeros(num_envs, dtype=torch.bool, device=device)
    fell_env = torch.zeros(num_envs, dtype=torch.bool, device=device)
    fall_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
    reason_code = torch.zeros(num_envs, dtype=torch.long, device=device)
    initial_z = None
    env_fall_steps = 0
    body_obs = {"policy": policy_obs, "depth": depth} if depth is not None else policy_obs
    # Bodies that drive the arm directly also command the body pose; log it for eval.
    record_body_command = bool(getattr(body, "drives_arm_directly", False))
    body_command_path = (
        torch.zeros((steps, num_envs, 3), dtype=torch.float32, device=device) if record_body_command else None
    )

    try:
        with torch.no_grad():
            for step in range(steps):
                state = _require_method(raw_env, "body_state")()
                if not isinstance(state, Mapping):
                    raise TypeError("body_state() must return a mapping")
                root_pos = state_value(torch, state, "root_pos_w", device, (num_envs, 3))
                root_quat = state_value(torch, state, "root_quat_w", device, (num_envs, 4))
                root_z = root_pos[:, 2]
                if initial_z is None:
                    initial_z = root_z.clone()
                # Angle between body z and world z, from an xyzw quaternion (same rule as boxg_common, on the GPU).
                xy2 = root_quat[:, :2].square().sum(-1) / root_quat.square().sum(-1).clamp_min(1e-12)
                tilt = torch.rad2deg(torch.acos((1.0 - 2.0 * xy2).clamp(-1.0, 1.0)))
                drop = root_z < (initial_z - float(drop_m))
                tilt_fall = tilt > float(tilt_deg)
                old_now = tilt_fall | drop
                scored_drop = drop if drop_is_fall else torch.zeros_like(drop)
                scored_now = tilt_fall | scored_drop
                old_reason = torch.where(
                    tilt_fall,
                    torch.ones(num_envs, device=device),
                    torch.where(scored_drop, torch.full((num_envs,), 2.0, device=device), torch.zeros(num_envs, device=device)),
                )

                if path_pos is not None:
                    hp_t, hq_t = path_pos[step], path_quat[step]
                else:
                    hp_t, hq_t = target_pos_const, target_quat_const
                if steer is not None:
                    base_lin_t, base_yaw_t = steer(step, state)
                    base_lin_t = base_lin_t.to(device=device, dtype=torch.float32)
                    base_yaw_t = base_yaw_t.to(device=device, dtype=torch.float32)
                    if steer_history is not None:
                        steer_history["base_lin_vel"].append(base_lin_t.detach().cpu().numpy())
                        steer_history["base_yaw_rate"].append(base_yaw_t.detach().cpu().numpy())
                else:
                    base_lin_t = lin_path[step] if lin_path is not None else base_lin
                    base_yaw_t = yaw_path[step] if yaw_path is not None else base_yaw
                _require_method(raw_env, "set_command")(hp_t, hq_t, base_lin_t, base_yaw_t, env_ids=None)
                if arm_targets is not None:
                    _require_method(raw_env, "set_arm_joint_targets")(arm_targets[step], env_ids=None)
                    if precise_cmd is not None:
                        _require_method(raw_env, "set_precise_command")(
                            arm_targets[step], precise_cmd["roll"][step], precise_cmd["pitch"][step],
                            precise_cmd["height"][step], env_ids=None,
                        )
                command_tensor = torch.cat([hp_t, hq_t, base_lin_t, base_yaw_t], dim=-1)

                body_act_obs = body_obs
                if getattr(body, "uses_body_sensors", False):
                    body_act_obs = {"policy": policy_obs, "sensors": body_sensors(raw_env, torch, device, num_envs, state)}
                    if depth is not None:
                        body_act_obs["depth"] = depth
                targets = disk_tensor(torch, body.act(body_act_obs, command_tensor), device)
                if targets.shape != (num_envs, 18):
                    raise ValueError(f"body.act returned {tuple(targets.shape)}, expected ({num_envs}, 18)")
                if record_body_command:
                    _require_method(raw_env, "set_arm_joint_targets")(targets[:, 12:].clone(), env_ids=None)
                    body_cmd = getattr(body, "body_command", None)
                    if body_cmd is not None:
                        _require_method(raw_env, "set_body_command")(body_cmd, env_ids=None)
                        body_command_path[step] = body_cmd.to(device=device, dtype=torch.float32)
                effective = targets.clone()
                effective[:, 12:] = torch.minimum(torch.maximum(effective[:, 12:], arm_low), arm_high)
                if arm_targets is not None:
                    effective[:, 12:] = torch.minimum(torch.maximum(arm_targets[step], arm_low), arm_high)
                actions = (effective - offset) / scale

                out = env.step(actions)
                obs_next, _rew, dones, extras = out
                next_obs, next_depth = split_observation(obs_next, extras)
                next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
                if next_depth is not None:
                    next_depth = torch.as_tensor(next_depth, dtype=torch.float32, device=device)

                env_fall = disk_tensor(torch, _require_method(raw_env, "fall_mask")(), device).reshape(-1) > 0.5
                if env_fall.shape != (num_envs,):
                    raise ValueError(f"fall_mask shape {tuple(env_fall.shape)} != ({num_envs},)")
                env_fall_steps += int(env_fall.sum().item())
                new_fall = (scored_now | env_fall) & ~fallen
                if bool(new_fall.any()):
                    tri = torch.where(
                        env_fall,
                        torch.full((num_envs,), 3.0, device=device),
                        torch.where(tilt_fall, torch.ones(num_envs, device=device), old_reason),
                    )
                    reason_code = torch.where(new_fall, tri.long(), reason_code)
                    fall_step = torch.where(
                        new_fall, torch.full((num_envs,), step, dtype=torch.long, device=device), fall_step
                    )
                fell_old |= old_now
                fell_env |= env_fall
                fallen |= scored_now | env_fall
                per_step_reason = torch.where(
                    env_fall, torch.full((num_envs,), 3.0, device=device), old_reason
                )

                if capture_metrics:
                    hand_pos = state_value(torch, state, "hand_pos_heading", device, (num_envs, 3))
                    hand_quat = state_value(torch, state, "hand_quat_heading", device, (num_envs, 4))
                    # Hard robots read the hand command in the base frame (contract.md); compare there.
                    hard_mask = getattr(raw_env, "hard_ground_mask", None)
                    if hard_mask is not None and "hand_pos_base" in state:
                        hard = disk_tensor(torch, hard_mask, device).reshape(-1)[:num_envs] > 0.5
                        hand_pos_b = state_value(torch, state, "hand_pos_base", device, (num_envs, 3))
                        hand_quat_b = state_value(torch, state, "hand_quat_base", device, (num_envs, 4))
                        hand_pos = torch.where(hard.unsqueeze(-1), hand_pos_b, hand_pos)
                        hand_quat = torch.where(hard.unsqueeze(-1), hand_quat_b, hand_quat)
                    lin_vel_b = state_value(torch, state, "root_lin_vel_b", device, (num_envs, 3))
                    speed_horizontal = torch.linalg.norm(lin_vel_b[:, :2], dim=-1)
                    pos_e = torch.linalg.norm(hand_pos - hp_t, dim=-1)
                    dot = (hand_quat * hq_t).sum(dim=-1).abs().clamp(0.0, 1.0)
                    ori_e = 2.0 * torch.acos(dot)
                    vel_e = torch.linalg.norm(lin_vel_b[:, :2] - base_lin, dim=-1)
                    qx, qy, qz, qw = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
                    pitch = torch.asin((2.0 * (qw * qy - qx * qz)).clamp(-1.0, 1.0))
                    roll = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
                    pos_err[step] = pos_e[:n_score].detach().cpu().numpy()
                    ori_err[step] = ori_e[:n_score].detach().cpu().numpy()
                    vel_err[step] = vel_e[:n_score].detach().cpu().numpy()
                    heights[step] = root_z[:n_score].detach().cpu().numpy()
                    pitches[step] = pitch[:n_score].detach().cpu().numpy()
                    rolls[step] = roll[:n_score].detach().cpu().numpy()
                    base_xy[step] = root_pos[:n_score, :2].detach().cpu().numpy()
                    speed[step] = speed_horizontal[:n_score].detach().cpu().numpy()
                    if trunk_contact_fn is not None:
                        trunk_contact[step] = disk_tensor(torch, trunk_contact_fn(raw_env), device).reshape(-1)[
                            :n_score
                        ].detach().cpu().numpy()

                if ring is not None:
                    torques, contacts = read_robot_extras(raw_env, torch, device, num_envs)
                    ring.write(
                        {
                            "base_pos": root_pos,
                            "base_quat": root_quat,
                            "base_lin_vel": state_value(torch, state, "root_lin_vel_b", device, (num_envs, 3)),
                            "base_ang_vel": state_value(torch, state, "root_ang_vel_b", device, (num_envs, 3)),
                            "joint_pos": joint_pos_action_order(state, num_envs, device, torch),
                            "joint_targets": effective,
                            "torques": torques,
                            "foot_contact": contacts,
                            "hand_pos": state_value(torch, state, "hand_pos_heading", device, (num_envs, 3)),
                            "hand_quat": state_value(torch, state, "hand_quat_heading", device, (num_envs, 4)),
                            "hand_target_pos": hp_t,
                            "hand_target_quat": hq_t,
                            "command": command_tensor,
                            "fall_reason": per_step_reason,
                        }
                    )

                if dones is not None:
                    done = disk_tensor(torch, dones, device).reshape(-1)[:num_envs] > 0.5
                    if bool(done.any()):
                        ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
                        body.reset(ids.tolist())
                        if getattr(body, "drives_arm_directly", False):
                            _require_method(raw_env, "clear_arm_joint_targets")(ids.tolist())
                        apply_leg_gains(raw_env, gains_spec, ids)
                        gains_seen = merge_gain_ranges(gains_seen, read_leg_gains(raw_env))
                policy_obs = next_obs
                depth = next_depth
                body_obs = {"policy": policy_obs, "depth": depth} if depth is not None else policy_obs
                if on_step is not None:
                    on_step(step, raw_env)
                if stop_step is not None and step >= int(stop_step):
                    break
    finally:
        _require_method(raw_env, "release_command")()

    gains_seen = merge_gain_ranges(gains_seen, read_leg_gains(raw_env))
    fall_step_np = fall_step.detach().cpu().numpy()
    reason_np = reason_code.detach().cpu().numpy()
    log_info = None
    if ring is not None:
        selection = select_log_episodes(fall_step_np[:n_score])
        chosen = selection["falling"] + selection["surviving"]
        arrays = ring.gather(chosen)
        payload = {
            "schema": np.asarray(1, dtype=np.int64),
            "body": np.asarray(body_name),
            node_kind: np.asarray(node_id),
            "joint_names": np.asarray(joints),
            "steps": np.asarray(steps, dtype=np.int64),
            "step_dt_s": np.asarray(dt),
            "episode_ids": np.asarray(chosen, dtype=np.int64),
            "fell": np.asarray([int(fall_step_np[i] >= 0) for i in chosen], dtype=np.int8),
            "fall_step_index": np.asarray([int(fall_step_np[i]) for i in chosen], dtype=np.int64),
            "fall_reason_code": np.asarray([int(reason_np[i]) for i in chosen], dtype=np.int64),
            "fall_reason_names": np.asarray(["survive", "tilt", "drop", "env_fall"]),
            "field_names": np.asarray(LOG_FIELDS),
        }
        for name, arr in arrays.items():
            payload[name] = arr
        if log_path is not None:
            out_log = Path(log_path)
            out_log.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out_log, **payload)
        log_info = {
            "path": None if log_path is None else str(log_path),
            "n_falling_saved": len(selection["falling"]),
            "n_surviving_saved": len(selection["surviving"]),
            "episode_ids": chosen,
            "bytes": int(sum(arr.nbytes for arr in payload.values())),
        }
    metrics = None
    if capture_metrics:
        metrics = {
            "pos_err": pos_err,
            "ori_err": ori_err,
            "vel_err": vel_err,
            "heights": heights,
            "pitches": pitches,
            "rolls": rolls,
            "base_xy": base_xy,
            "speed": speed,
            "trunk_contact": trunk_contact,
        }
    result = {
        "steps": steps,
        "n_envs": num_envs,
        "n_score": n_score,
        "joint_names": joints,
        "fall_step_all": fall_step_np,
        "fallen_all": fallen.detach().cpu().numpy(),
        "fell_old_all": fell_old.detach().cpu().numpy(),
        "fell_env_all": fell_env.detach().cpu().numpy(),
        "reason_all": reason_np,
        "env_fall_steps": int(env_fall_steps),
        "gains": gains_seen,
        "log": log_info,
        "metrics": metrics,
    }
    if body_command_path is not None:
        result["body_command_path"] = body_command_path.detach().cpu().numpy()
    if restore_report is not None:
        result["restore_diffs"] = restore_report["diffs"]
        result["restore_mismatches"] = restore_report["mismatches"]
        result["restore_ok"] = restore_report["ok"]
    if record_context is not None:
        if steer_history is not None:
            record_context["base_lin_vel_path"] = np.asarray(steer_history["base_lin_vel"], dtype=np.float64)
            record_context["base_yaw_rate_path"] = np.asarray(steer_history["base_yaw_rate"], dtype=np.float64)
        elif lin_path is not None:
            record_context["base_lin_vel_path"] = lin_path.detach().cpu().numpy().astype(np.float64)
        if yaw_path is not None:
            record_context["base_yaw_rate_path"] = yaw_path.detach().cpu().numpy().astype(np.float64)
        result["record_context"] = record_context
    return result


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: str | Path, payload: Any) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


__all__ = [
    "CARDS_DIR",
    "LEG_GAIN_SPECS",
    "LOG_FIELDS",
    "LOG_FIELD_DIMS",
    "LOG_FLOAT_DIM",
    "LOG_N_FALL",
    "LOG_N_SURVIVE",
    "StepLogRing",
    "action_mapping",
    "actions_from_targets",
    "actions_to_targets",
    "apply_leg_gains",
    "arm_kinematics",
    "available_cards",
    "boxg_common",
    "compare_pairs",
    "config_hash",
    "default_leg_pose",
    "disk_tensor",
    "expected_joint_names",
    "file_sha256",
    "hand_path_from_replay",
    "joint_names_module",
    "joint_pos_action_order",
    "json_safe",
    "launch_app",
    "layout_spec_module",
    "leg_bridge_defaults",
    "leg_gain_spec",
    "load_body_backend",
    "load_card",
    "load_eval_config",
    "load_replay_arm",
    "load_resume",
    "log_size_plan",
    "merge_gain_ranges",
    "newcombe_diff_interval",
    "policy_joint_names",
    "quat_angle_error",
    "quat_xyzw_from_matrix",
    "rate_limit_targets",
    "read_foot_contacts",
    "read_leg_gains",
    "read_robot_extras",
    "read_torques",
    "replay_episodes",
    "replay_eval_core",
    "replay_stream",
    "resample_joint_trajectory",
    "run_eval_loop",
    "sample_hand_targets",
    "sample_static_poses",
    "seed_env",
    "select_log_episodes",
    "setup_whole_body_play",
    "split_observation",
    "state_value",
    "static_pose_stream",
    "stowed_hand_pose",
    "targets_to_actions",
    "task_config",
    "torch_ops_module",
    "unpack_observations",
    "validate_card",
    "whole_body_layout",
    "wilson_interval_95",
    "wilson_report",
    "write_json",
    "assert_targets_forward",
    "capture_start_state",
    "draw_training_hand_targets",
    "reachable_pose_set_path",
    "restore_start_state",
    "task_config_path",
    "whole_body_config_module",
]
