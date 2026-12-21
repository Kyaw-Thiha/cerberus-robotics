"""Per-env arm command mixture sampler for arm-aware v2.1 leg training (pure numpy; sim untested)."""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[4]
SPEC_PATH = _REPO_ROOT / "common/cerberus_description/go2_arx5_spec.py"

CONFIG_PATH = Path(__file__).with_name("configs") / "arm_aware_v2_1.yaml"
LEG_BRIDGE_PATH = _REPO_ROOT / "policy/manipulation/skills/articulated_open/leg_bridge.py"
MODE_NAMES: tuple[str, ...] = ("ik_goals", "demo_replay", "joint_target_jumps", "ee_pushes", "carry")
CARRY_SPEED_NAMES: tuple[str, ...] = ("min", "midpoint", "max")
WARM_START_POLICY = "arm_aware_v2"
WARM_START_ITERATION = 18965

_LEG_BRIDGE: Any | None = None
_GO2_SPEC: Any | None = None


def _load_leg_bridge():
    """Load the bridge module by path (cached); only its pure numpy rate limiter is used."""
    global _LEG_BRIDGE
    if _LEG_BRIDGE is None:
        spec = importlib.util.spec_from_file_location("_leg_bridge_for_v21_sampler", LEG_BRIDGE_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _LEG_BRIDGE = module
    return _LEG_BRIDGE


def _load_go2_spec():
    """Load the pure Go2+ARX5 spec by path (no package/isaaaclab imports)."""
    global _GO2_SPEC
    if _GO2_SPEC is None:
        spec = importlib.util.spec_from_file_location("_go2_arx5_spec_for_v21_sampler", SPEC_PATH)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _GO2_SPEC = module
    return _GO2_SPEC


def arm_joint_names() -> tuple[str, ...]:
    return tuple(_load_go2_spec().ARX5_ARM_JOINTS)


def default_step_limits_rad() -> tuple[float, ...]:
    """Per-joint 50 Hz target step limits from ``leg_bridge.DEFAULT_ARM_STEP_LIMIT_RAD``."""
    bridge = _load_leg_bridge()
    return tuple(float(v) for v in bridge.DEFAULT_ARM_STEP_LIMIT_RAD)


def spec_limits_rad() -> tuple[np.ndarray, np.ndarray]:
    """``(low, high)`` ARX5 joint limits in canonical ``joint1..joint6`` order."""
    limits = _load_go2_spec().ARX5_JOINT_LIMITS_RAD
    names = arm_joint_names()
    lows = np.array([limits[n][0] for n in names], dtype=np.float64)
    highs = np.array([limits[n][1] for n in names], dtype=np.float64)
    return lows, highs


def sampler_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """True when the plugin training env is switched to the v2.1 widened sampler."""
    env = os.environ if environ is None else environ
    raw = str(env.get("CERBERUS_ARM_SAMPLER", "")).strip().lower()
    return raw in ("1", "true", "yes", "on", "v21", "v2.1", "arm_aware_v2_1")


def resolve_config_path(path: str | Path | None = None, environ: Mapping[str, str] | None = None) -> Path:
    """Resolve the sampler YAML, honoring CERBERUS_V21_SAMPLER_CONFIG for box-local overrides."""
    env = os.environ if environ is None else environ
    override = str(env.get("CERBERUS_V21_SAMPLER_CONFIG", "")).strip()
    if override:
        p = Path(override)
    elif path is not None and str(path).strip():
        p = Path(path)
    else:
        p = CONFIG_PATH
    return p if p.is_absolute() else _REPO_ROOT / p


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else CONFIG_PATH
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config {p} did not parse to a mapping")
    return data


def _interval(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a [low, high] pair, got {value!r}")
    lo, hi = float(value[0]), float(value[1])
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi:
        raise ValueError(f"{name} has invalid bounds {value!r}")
    return lo, hi


def _ranges_from_config(config: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    ranges = config["joint_target_jumps"]["joint_ranges_rad"]
    names = arm_joint_names()
    missing = [n for n in names if n not in ranges]
    unknown = [n for n in ranges if n not in names]
    if missing or unknown:
        raise ValueError(f"joint_ranges_rad key mismatch: missing={missing}, unknown={unknown}")
    lows, highs = [], []
    spec_low, spec_high = spec_limits_rad()
    for i, name in enumerate(names):
        lo, hi = _interval(ranges[name], f"joint_ranges_rad.{name}")
        if lo < spec_low[i] - 1e-12 or hi > spec_high[i] + 1e-12:
            raise ValueError(
                f"joint_ranges_rad.{name} {[lo, hi]} outside ARX5 spec "
                f"{[float(spec_low[i]), float(spec_high[i])]}"
            )
        lows.append(lo)
        highs.append(hi)
    return np.array(lows), np.array(highs)


def capability_carry_speeds(capability_config: str | Path) -> dict[str, float]:
    """Carry-test speeds from a capabilities YAML: min, midpoint, max forward speed (m/s)."""
    path = Path(capability_config)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"capability config not found: {path}")
    with open(path, encoding="utf-8") as f:
        cap = yaml.safe_load(f) or {}
    try:
        lo = float(cap["min_nonzero_speed"])
        hi = float(cap["max_speed"]["vx"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: missing min_nonzero_speed or max_speed.vx") from exc
    if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= 0.0 or hi <= lo:
        raise ValueError(f"{path}: invalid carry speed bounds min={lo}, max={hi}")
    return {"min": lo, "midpoint": 0.5 * (lo + hi), "max": hi}


def carry_pose_from_config(config: Mapping[str, Any]) -> np.ndarray:
    """Validated 6-D folded carry arm pose from the ``carry`` config block."""
    pose = np.asarray(config["carry"]["arm_joint_pos_rad"], dtype=np.float64).reshape(-1)
    return pose


def validate_config(config: Mapping[str, Any]) -> None:
    """Raise ValueError on malformed v2.1 sampler config or contract violations."""
    for block in ("sampler", "mixture", "ik_goals", "demo_replay", "joint_target_jumps", "ee_pushes", "carry"):
        if not isinstance(config.get(block), Mapping):
            raise ValueError(f"config missing mapping block {block!r}")
    ws = config.get("warm_start")
    if not isinstance(ws, Mapping):
        raise ValueError("config missing warm_start mapping")
    if str(ws.get("policy")) != WARM_START_POLICY:
        raise ValueError(f"warm_start.policy must be {WARM_START_POLICY!r}, got {ws.get('policy')!r}")
    if int(ws.get("iteration", -1)) != WARM_START_ITERATION:
        raise ValueError(f"warm_start.iteration must be {WARM_START_ITERATION}, got {ws.get('iteration')!r}")
    if ws.get("not_v1") is not True:
        raise ValueError("warm_start.not_v1 must be true (v2 iteration 18965, never v1)")

    sampler = config["sampler"]
    if float(sampler["control_dt_s"]) <= 0.0:
        raise ValueError("sampler.control_dt_s must be > 0")
    init = np.asarray(sampler["initial_joint_pos_rad"], dtype=float).reshape(-1)
    if init.shape != (6,) or not np.isfinite(init).all():
        raise ValueError(f"sampler.initial_joint_pos_rad must be 6 finite values, got {init}")
    low, high = spec_limits_rad()
    if (init < low - 1e-12).any() or (init > high + 1e-12).any():
        raise ValueError("sampler.initial_joint_pos_rad outside ARX5 spec limits")

    weights = config["mixture"]["weights"]
    if set(weights) != set(MODE_NAMES):
        raise ValueError(f"mixture.weights keys must be {list(MODE_NAMES)}, got {sorted(weights)}")
    vals = [float(weights[m]) for m in MODE_NAMES]
    if any(not np.isfinite(v) or v < 0.0 for v in vals) or abs(sum(vals) - 1.0) > 1e-6:
        raise ValueError(f"mixture.weights must be non-negative and sum to 1.0, got {vals}")
    if sum(1 for v in vals if v > 0.0) == 0:
        raise ValueError("mixture.weights must select at least one mode")

    _interval(config["ik_goals"]["resample_interval_s"], "ik_goals.resample_interval_s")
    if not str(config["ik_goals"].get("npz_path", "")).strip():
        raise ValueError("ik_goals.npz_path must be non-empty")

    demo = config["demo_replay"]
    if float(demo["demo_dt_s"]) <= 0.0:
        raise ValueError("demo_replay.demo_dt_s must be > 0")
    width = int(demo["expected_joint_width"])
    indices = [int(v) for v in demo["arm_joint_indices"]]
    if width < 1 or len(indices) != 6 or len(set(indices)) != 6:
        raise ValueError(f"demo_replay arm_joint_indices must be 6 unique indices, got {indices}")
    if min(indices) < 0 or max(indices) >= width:
        raise ValueError(f"demo_replay arm_joint_indices {indices} outside width {width}")
    if not isinstance(demo.get("sources"), list) or not demo["sources"]:
        raise ValueError("demo_replay.sources must be a non-empty list")
    names = set()
    source_weight = 0.0
    for src in demo["sources"]:
        if not isinstance(src, Mapping) or not str(src.get("name", "")).strip():
            raise ValueError("each demo_replay source needs a name")
        if not str(src.get("hdf5_path", "")).strip():
            raise ValueError(f"demo source {src['name']} needs hdf5_path")
        if src["name"] in names:
            raise ValueError(f"duplicate demo source name {src['name']!r}")
        names.add(src["name"])
        w = float(src.get("weight", 1.0))
        if not np.isfinite(w) or w < 0.0:
            raise ValueError(f"demo source {src['name']} weight must be >= 0")
        source_weight += w
    if source_weight <= 0.0:
        raise ValueError("at least one demo_replay source weight must be > 0")

    jumps = config["joint_target_jumps"]
    _interval(jumps["jump_interval_s"], "joint_target_jumps.jump_interval_s")
    _ranges_from_config(config)
    limits = jumps.get("step_limits_rad")
    if limits is not None:
        lim = np.asarray(limits, dtype=float).reshape(-1)
        if lim.shape != (6,) or not np.isfinite(lim).all() or (lim <= 0.0).any():
            raise ValueError("joint_target_jumps.step_limits_rad must be null or 6 positive values")

    pushes = config["ee_pushes"]
    p_lo, p_hi = _interval(pushes["interval_s"], "ee_pushes.interval_s")
    if p_lo < 2.0 - 1e-12 or p_hi > 4.0 + 1e-12:
        raise ValueError(f"ee_pushes.interval_s must lie in [2, 4] s, got {[p_lo, p_hi]}")
    m_lo, m_hi = _interval(pushes["magnitude_n"], "ee_pushes.magnitude_n")
    if m_lo < 0.0 or m_hi > 20.0:
        raise ValueError(f"ee_pushes.magnitude_n must lie in [0, 20] N, got {[m_lo, m_hi]}")
    if float(pushes["duration_s"]) < 0.0:
        raise ValueError("ee_pushes.duration_s must be >= 0")
    if str(pushes.get("direction")) != "unit_sphere_uniform":
        raise ValueError(f"unsupported ee_pushes.direction {pushes.get('direction')!r}")
    if str(pushes.get("base_goal_mode", "ik_goals")) != "ik_goals":
        raise ValueError("ee_pushes.base_goal_mode must be 'ik_goals'")
    torque = np.asarray(pushes.get("torque_nm", (0.0, 0.0, 0.0)), dtype=float).reshape(-1)
    if torque.shape != (3,) or not np.isfinite(torque).all():
        raise ValueError("ee_pushes.torque_nm must be 3 finite values")

    carry = config["carry"]
    pose = carry_pose_from_config(config)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError(f"carry.arm_joint_pos_rad must be 6 finite values, got {pose}")
    spec_low, spec_high = spec_limits_rad()
    if (pose < spec_low - 1e-12).any() or (pose > spec_high + 1e-12).any():
        raise ValueError("carry.arm_joint_pos_rad outside ARX5 spec limits")
    jump_low, jump_high = _ranges_from_config(config)
    if (pose < jump_low - 1e-12).any() or (pose > jump_high + 1e-12).any():
        raise ValueError("carry.arm_joint_pos_rad outside the v2 narrowed joint ranges")
    if carry.get("object_held", True) is not True:
        raise ValueError("carry.object_held must be true (carry holds the cube)")
    if list(carry.get("speed_names", CARRY_SPEED_NAMES)) != list(CARRY_SPEED_NAMES):
        raise ValueError(f"carry.speed_names must be {list(CARRY_SPEED_NAMES)}")
    if not str(carry.get("capability_config", "")).strip():
        raise ValueError("carry.capability_config must be non-empty")
    try:
        speeds = capability_carry_speeds(str(carry["capability_config"]))
    except (OSError, ValueError) as exc:
        raise ValueError(f"carry.capability_config invalid: {exc}") from exc
    if not (0.0 < speeds["min"] < speeds["midpoint"] < speeds["max"]):
        raise ValueError(f"carry speeds must be strictly increasing and positive, got {speeds}")


def load_pose_set(npz_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the v2 reachable-pose-set ``(poses, ee_positions)`` arrays."""
    path = Path(npz_path)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(
            f"reachable pose set npz not found: {path} (generate with reachable_pose_set.py on the box)"
        )
    with np.load(path) as loaded:
        poses = np.asarray(loaded["poses"], dtype=np.float64)
        ee = np.asarray(loaded["ee_positions"], dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 6 or poses.shape[0] == 0:
        raise ValueError(f"{path}: poses must have shape (N>0, 6), got {poses.shape}")
    if ee.shape != (poses.shape[0], 3):
        raise ValueError(f"{path}: ee_positions must have shape ({poses.shape[0]}, 3), got {ee.shape}")
    if not (np.isfinite(poses).all() and np.isfinite(ee).all()):
        raise ValueError(f"{path}: poses/ee_positions contain non-finite values")
    low, high = spec_limits_rad()
    if (poses < low - 1e-6).any() or (poses > high + 1e-6).any():
        raise ValueError(f"{path}: poses outside ARX5 joint limits")
    return poses, ee


def _demo_sort_key(name: str) -> tuple[int, Any]:
    tail = str(name).rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, str(name))


def _traverse(group: Any, path: str) -> Any:
    node = group
    for part in str(path).split("/"):
        if not part:
            continue
        node = node[part]
    return node


def _clean_demo_array(
    joint_pos: np.ndarray,
    *,
    arm_indices: Sequence[int],
    expected_width: int,
    name: str,
) -> tuple[np.ndarray, int]:
    arr = np.asarray(joint_pos, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != int(expected_width):
        raise ValueError(
            f"{name}: joint_pos shape {arr.shape}, expected (T, {expected_width})"
        )
    if arr.shape[0] < 2:
        raise ValueError(f"{name}: demo needs at least 2 frames, got {arr.shape[0]}")
    q = arr[:, [int(i) for i in arm_indices]].copy()
    if not np.isfinite(q).all():
        raise ValueError(f"{name}: arm joint trajectory contains non-finite values")
    low, high = spec_limits_rad()
    clipped_q = np.clip(q, low, high)
    clipped = int(np.sum(np.abs(clipped_q - q) > 1e-6))
    return clipped_q, clipped


def _clean_injected_demo(
    arr: np.ndarray,
    *,
    arm_indices: Sequence[int],
    expected_width: int,
    name: str,
) -> tuple[np.ndarray, int]:
    """Injected demos may be arm-only (T, 6) or full recorder rows (T, expected_width)."""
    if arr.ndim == 2 and arr.shape[1] == len(arm_indices):
        if arr.shape[0] < 2:
            raise ValueError(f"{name}: demo needs at least 2 frames, got {arr.shape[0]}")
        q = arr.copy()
        if not np.isfinite(q).all():
            raise ValueError(f"{name}: arm joint trajectory contains non-finite values")
        low, high = spec_limits_rad()
        clipped_q = np.clip(q, low, high)
        return clipped_q, int(np.sum(np.abs(clipped_q - q) > 1e-6))
    return _clean_demo_array(
        arr, arm_indices=arm_indices, expected_width=expected_width, name=name
    )


def load_demo_trajectories_hdf5(
    hdf5_path: str | Path,
    *,
    obs_path: str = "obs/joint_pos",
    arm_joint_indices: Sequence[int] = (8, 13, 14, 15, 16, 17),
    expected_joint_width: int = 20,
    include_failed: bool = False,
) -> dict[str, Any]:
    """Read ``data/demo_N/<obs_path>`` arm joint targets from one scripted-demo HDF5 (lazy h5py)."""
    path = Path(hdf5_path)
    if not path.is_file():
        raise FileNotFoundError(f"demo HDF5 not found: {path}")
    import h5py

    trajectories: list[np.ndarray] = []
    names: list[str] = []
    clipped_total = 0
    with h5py.File(path, "r") as fh:
        if "data" not in fh:
            raise ValueError(f"{path}: missing 'data' group")
        data = fh["data"]
        demo_names = sorted((k for k in data if str(k).startswith("demo_")), key=_demo_sort_key)
        if not demo_names:
            raise ValueError(f"{path}: no demo_* groups under data/")
        for name in demo_names:
            episode = data[name]
            success = bool(episode.attrs["success"]) if "success" in episode.attrs else True
            if not include_failed and not success:
                continue
            try:
                node = _traverse(episode, obs_path)
            except KeyError as exc:
                raise ValueError(f"{path}: {name} missing {obs_path}") from exc
            q, clipped = _clean_demo_array(
                np.asarray(node, dtype=np.float64),
                arm_indices=arm_joint_indices,
                expected_width=expected_joint_width,
                name=f"{path}:{name}",
            )
            trajectories.append(q)
            names.append(str(name))
            clipped_total += clipped
    if not trajectories:
        raise ValueError(f"{path}: no usable demo trajectories found")
    return {
        "trajectories": trajectories,
        "names": names,
        "clipped_values": clipped_total,
        "frames": int(sum(t.shape[0] for t in trajectories)),
    }


def load_demo_sources(
    sources: Sequence[Mapping[str, Any]],
    *,
    obs_path: str = "obs/joint_pos",
    arm_joint_indices: Sequence[int] = (8, 13, 14, 15, 16, 17),
    expected_joint_width: int = 20,
) -> dict[str, Any]:
    """Load enabled HDF5 demo sources; optional missing files are recorded and skipped."""
    trajs: list[np.ndarray] = []
    traj_sources: list[str] = []
    weights: dict[str, float] = {}
    meta: list[dict[str, Any]] = []
    for src in sources:
        if src.get("enabled", True) is False:
            meta.append({"name": src["name"], "status": "disabled", "demos": 0, "frames": 0})
            continue
        path = Path(str(src["hdf5_path"]))
        if not path.is_absolute():
            path = _REPO_ROOT / path
        weight = float(src.get("weight", 1.0))
        if not path.is_file():
            if bool(src.get("optional", False)):
                meta.append(
                    {
                        "name": src["name"],
                        "status": "skipped_missing",
                        "hdf5_path": str(path),
                        "demos": 0,
                        "frames": 0,
                    }
                )
                continue
            raise FileNotFoundError(f"demo source {src['name']}: HDF5 not found: {path}")
        loaded = load_demo_trajectories_hdf5(
            path,
            obs_path=obs_path,
            arm_joint_indices=arm_joint_indices,
            expected_joint_width=expected_joint_width,
        )
        for q in loaded["trajectories"]:
            trajs.append(q)
            traj_sources.append(str(src["name"]))
        weights[str(src["name"])] = weight
        meta.append(
            {
                "name": src["name"],
                "status": "loaded",
                "hdf5_path": str(path),
                "demos": len(loaded["trajectories"]),
                "frames": loaded["frames"],
                "clipped_values": loaded["clipped_values"],
                "weight": weight,
            }
        )
    return {
        "trajectories": trajs,
        "trajectory_sources": traj_sources,
        "source_weights": weights,
        "source_meta": meta,
        "clipped_values": int(sum(m.get("clipped_values", 0) for m in meta)),
        "total_frames": int(sum(t.shape[0] for t in trajs)),
    }


@dataclass
class _EnvState:
    mode: str
    goal_q: np.ndarray
    limiter: Any
    next_goal_s: float = 0.0
    next_push_s: float = float("inf")
    push_start_s: float = float("-inf")
    push_end_s: float = float("-inf")
    push_force_n: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    demo_traj: np.ndarray | None = None
    demo_start_idx: int = 0
    demo_t0_s: float = 0.0
    jump_target: np.ndarray | None = None
    next_jump_s: float = float("inf")
    carry_speed_mps: float = 0.0


class WidenedArmSampler:
    """Per-env mixture sampler; call :meth:`reset` on episode reset and :meth:`step` at 50 Hz."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        num_envs: int,
        seed: int | None = None,
        poses: np.ndarray | None = None,
        ee_positions: np.ndarray | None = None,
        demos: Sequence[np.ndarray] | Mapping[str, Sequence[np.ndarray]] | None = None,
        step_limits_rad: Sequence[float] | None = None,
    ) -> None:
        self.config = dict(load_config() if config is None else config)
        validate_config(self.config)
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError(f"num_envs must be > 0, got {num_envs}")
        self.seed = int(self.config["sampler"]["seed"] if seed is None else seed)
        self.control_dt_s = float(self.config["sampler"]["control_dt_s"])
        self._weights = np.array(
            [float(self.config["mixture"]["weights"][m]) for m in MODE_NAMES], dtype=np.float64
        )
        self._initial_q = np.asarray(
            self.config["sampler"]["initial_joint_pos_rad"], dtype=np.float64
        )
        self._jump_low, self._jump_high = _ranges_from_config(self.config)
        self._carry_pose = carry_pose_from_config(self.config)
        speeds = capability_carry_speeds(str(self.config["carry"]["capability_config"]))
        self._carry_speeds = np.array([speeds[k] for k in CARRY_SPEED_NAMES], dtype=np.float64)
        if step_limits_rad is None:
            configured = self.config["joint_target_jumps"].get("step_limits_rad")
            self.step_limits = (
                np.asarray(configured, dtype=np.float64)
                if configured is not None
                else np.asarray(default_step_limits_rad(), dtype=np.float64)
            )
        else:
            self.step_limits = np.asarray(step_limits_rad, dtype=np.float64)
        if self.step_limits.shape != (6,) or not (self.step_limits > 0.0).all():
            raise ValueError(f"step_limits_rad must be 6 positive values, got {self.step_limits}")

        if poses is None:
            poses, ee_positions = load_pose_set(self.config["ik_goals"]["npz_path"])
        self._poses = np.asarray(poses, dtype=np.float64)
        if self._poses.ndim != 2 or self._poses.shape[1] != 6 or self._poses.shape[0] == 0:
            raise ValueError(f"poses must have shape (N>0, 6), got {self._poses.shape}")
        if not np.isfinite(self._poses).all():
            raise ValueError("poses contain non-finite values")
        self._ee_positions = (
            None
            if ee_positions is None
            else np.asarray(ee_positions, dtype=np.float64)
        )

        self._demo_meta: list[dict[str, Any]] = []
        self._demo_clipped = 0
        self._demo_total_frames = 0
        self._demo_trajs: list[np.ndarray] = []
        self._demo_src_per_traj: list[int] = []
        self._demo_src_names: list[str] = []
        self._demo_src_probs: np.ndarray = np.zeros(0, dtype=np.float64)
        self._init_demos(demos)
        self._rngs = [
            np.random.default_rng(np.random.SeedSequence([self.seed, env_id]))
            for env_id in range(self.num_envs)
        ]
        self._states: list[_EnvState | None] = [None] * self.num_envs

    def _init_demos(
        self, demos: Sequence[np.ndarray] | Mapping[str, Sequence[np.ndarray]] | None
    ) -> None:
        demo_cfg = self.config["demo_replay"]
        if demos is None:
            if float(self.config["mixture"]["weights"]["demo_replay"]) <= 0.0:
                return
            loaded = load_demo_sources(
                demo_cfg["sources"],
                obs_path=str(demo_cfg["obs_path"]),
                arm_joint_indices=[int(i) for i in demo_cfg["arm_joint_indices"]],
                expected_joint_width=int(demo_cfg["expected_joint_width"]),
            )
            self._demo_trajs = loaded["trajectories"]
            self._demo_meta = loaded["source_meta"]
            self._demo_clipped = loaded["clipped_values"]
            self._demo_total_frames = loaded["total_frames"]
            self._demo_src_names = [
                m["name"] for m in self._demo_meta if m.get("demos", 0) > 0
            ]
            name_to_idx = {name: i for i, name in enumerate(self._demo_src_names)}
            self._demo_src_per_traj = [
                name_to_idx[name] for name in loaded["trajectory_sources"]
            ]
            weights = {
                m["name"]: float(m.get("weight", 1.0))
                for m in self._demo_meta
                if m.get("demos", 0) > 0
            }
        else:
            if isinstance(demos, Mapping):
                source_map = {str(k): list(v) for k, v in demos.items()}
            else:
                source_map = {"injected": list(demos)}
            self._demo_src_names = list(source_map.keys())
            cfg_weights = {
                str(src["name"]): float(src.get("weight", 1.0))
                for src in demo_cfg["sources"]
            }
            weights = {name: cfg_weights.get(name, 1.0) for name in self._demo_src_names}
            self._demo_meta = []
            for si, src in enumerate(self._demo_src_names):
                src_frames = 0
                for j, arr in enumerate(source_map[src]):
                    q, clipped = _clean_injected_demo(
                        np.asarray(arr, dtype=np.float64),
                        arm_indices=demo_cfg["arm_joint_indices"],
                        expected_width=int(demo_cfg["expected_joint_width"]),
                        name=f"demo[{src}][{j}]",
                    )
                    self._demo_trajs.append(q)
                    self._demo_src_per_traj.append(si)
                    self._demo_clipped += clipped
                    src_frames += int(q.shape[0])
                self._demo_total_frames += src_frames
                self._demo_meta.append(
                    {
                        "name": src,
                        "status": "injected",
                        "demos": len(source_map[src]),
                        "frames": src_frames,
                    }
                )
        if not self._demo_trajs:
            return
        src_weights = np.array(
            [weights.get(name, 1.0) for name in self._demo_src_names], dtype=np.float64
        )
        if (src_weights < 0.0).any() or src_weights.sum() <= 0.0:
            raise ValueError("demo source weights must be non-negative with positive sum")
        self._demo_src_probs = src_weights / src_weights.sum()
        self._trajs_by_source: dict[int, list[int]] = {}
        for j, si in enumerate(self._demo_src_per_traj):
            self._trajs_by_source.setdefault(int(si), []).append(j)

    def _sample_ik_pose(self, rng: np.random.Generator) -> np.ndarray:
        return self._poses[int(rng.integers(0, self._poses.shape[0]))].copy()

    def _sample_demo(self, rng: np.random.Generator) -> tuple[int, int]:
        if not self._demo_trajs:
            raise ValueError("demo_replay mode selected but no demo trajectories are loaded")
        si = int(rng.choice(len(self._demo_src_names), p=self._demo_src_probs))
        candidates = self._trajs_by_source[si]
        ti = candidates[int(rng.integers(0, len(candidates)))]
        start = int(rng.integers(0, self._demo_trajs[ti].shape[0]))
        return ti, start

    def _new_limiter(self, initial: np.ndarray):
        bridge = _load_leg_bridge()
        return bridge.ArmTargetRateLimiter(self.step_limits, initial=initial.copy())

    def _zero_state(self, i: int, mode: str, now_s: float) -> _EnvState:
        return _EnvState(
            mode=mode,
            goal_q=np.zeros(6, dtype=np.float64),
            limiter=self._new_limiter(self._initial_q),
            next_goal_s=now_s,
            next_push_s=now_s,
            demo_t0_s=now_s,
            next_jump_s=now_s,
        )

    def reset(
        self,
        env_ids: Sequence[int] | np.ndarray | None = None,
        *,
        now_s: float = 0.0,
        initial_q: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Select a new mode per env and sample its initial arm target; returns command dict."""
        if not np.isfinite(float(now_s)):
            raise ValueError(f"now_s must be finite, got {now_s}")
        ids = list(range(self.num_envs)) if env_ids is None else [int(i) for i in env_ids]
        if any(i < 0 or i >= self.num_envs for i in ids):
            raise ValueError(f"env_ids out of range [0, {self.num_envs}): {ids}")
        if initial_q is None:
            initial = np.tile(self._initial_q, (len(ids), 1))
        else:
            arr = np.asarray(initial_q, dtype=np.float64)
            if arr.shape == (6,):
                initial = np.tile(arr, (len(ids), 1))
            elif arr.shape == (len(ids), 6):
                initial = arr.copy()
            elif arr.shape == (self.num_envs, 6):
                initial = arr[ids].copy()
            else:
                raise ValueError(
                    f"initial_q shape {arr.shape} does not match ({len(ids)}, 6) or (6,)"
                )
        self._now_s = float(now_s)
        for pos, i in enumerate(ids):
            rng = self._rngs[i]
            mode = MODE_NAMES[int(rng.choice(len(MODE_NAMES), p=self._weights))]
            q_init = initial[pos]
            st = self._zero_state(i, mode, float(now_s))
            st.limiter.reset(initial=q_init)
            jump_cfg = self.config["joint_target_jumps"]
            j_lo, j_hi = _interval(jump_cfg["jump_interval_s"], "jump_interval_s")
            if mode == "ik_goals":
                st.goal_q = self._sample_ik_pose(rng)
                r_lo, r_hi = _interval(
                    self.config["ik_goals"]["resample_interval_s"], "resample_interval_s"
                )
                st.next_goal_s = float(now_s) + float(rng.uniform(r_lo, r_hi))
            elif mode == "ee_pushes":
                st.goal_q = self._sample_ik_pose(rng)
                r_lo, r_hi = _interval(
                    self.config["ik_goals"]["resample_interval_s"], "resample_interval_s"
                )
                st.next_goal_s = float(now_s) + float(rng.uniform(r_lo, r_hi))
                push_cfg = self.config["ee_pushes"]
                p_lo, p_hi = _interval(push_cfg["interval_s"], "ee_pushes.interval_s")
                st.next_push_s = float(now_s) + float(rng.uniform(p_lo, p_hi))
            elif mode == "demo_replay":
                ti, start = self._sample_demo(rng)
                st.demo_traj = self._demo_trajs[ti]
                st.demo_start_idx = start
                st.demo_t0_s = float(now_s)
                raw = st.demo_traj[start]
                st.goal_q = (
                    st.limiter.step(raw)
                    if bool(self.config["demo_replay"].get("rate_limited", True))
                    else raw.copy()
                )
            elif mode == "carry":
                st.goal_q = st.limiter.step(self._carry_pose)
                st.carry_speed_mps = float(
                    self._carry_speeds[int(rng.integers(0, self._carry_speeds.shape[0]))]
                )
            else:  # joint_target_jumps
                target = rng.uniform(self._jump_low, self._jump_high)
                st.jump_target = target
                st.next_jump_s = float(now_s) + float(rng.uniform(j_lo, j_hi))
                st.goal_q = st.limiter.step(target)
            self._states[i] = st
        return self._outputs(ids)

    def _outputs(self, ids: Sequence[int]) -> dict[str, np.ndarray]:
        k = len(ids)
        modes = np.array([self._states[i].mode for i in ids], dtype="<U32")
        mode_ids = np.array(
            [MODE_NAMES.index(self._states[i].mode) for i in ids], dtype=np.int64
        )
        goals = np.stack([self._states[i].goal_q for i in ids], axis=0).astype(np.float64)
        active = np.zeros(k, dtype=bool)
        force = np.zeros((k, 3), dtype=np.float64)
        base_cmd = np.zeros((k, 3), dtype=np.float64)
        for pos, i in enumerate(ids):
            st = self._states[i]
            if st.mode == "ee_pushes" and st.push_start_s <= float(self._now_s) < st.push_end_s:
                active[pos] = True
                force[pos] = st.push_force_n
            if st.mode == "carry":
                base_cmd[pos, 0] = st.carry_speed_mps
        return {
            "arm_goal_q": goals,
            "mode": modes,
            "mode_id": mode_ids,
            "ee_push_active": active,
            "ee_push_force_n": force,
            "base_vel_cmd": base_cmd,
        }

    def _resample_push(self, st: _EnvState, rng: np.random.Generator, now_s: float) -> None:
        push_cfg = self.config["ee_pushes"]
        m_lo, m_hi = _interval(push_cfg["magnitude_n"], "ee_pushes.magnitude_n")
        mag = float(rng.uniform(m_lo, m_hi))
        direction = rng.normal(0.0, 1.0, size=3)
        norm = float(np.linalg.norm(direction))
        direction = direction / norm if norm > 1e-12 else np.array([0.0, 0.0, -1.0])
        st.push_force_n = direction * mag
        st.push_start_s = float(now_s)
        st.push_end_s = float(now_s) + float(push_cfg["duration_s"])

    def step(
        self,
        now_s: float,
        env_ids: Sequence[int] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Advance per-env timers and rate limiters at ``now_s`` (call every 50 Hz control step)."""
        now = float(now_s)
        if not np.isfinite(now):
            raise ValueError(f"now_s must be finite, got {now_s}")
        self._now_s = now
        ids = list(range(self.num_envs)) if env_ids is None else [int(i) for i in env_ids]
        if any(i < 0 or i >= self.num_envs for i in ids):
            raise ValueError(f"env_ids out of range [0, {self.num_envs}): {ids}")
        ik_cfg = self.config["ik_goals"]
        r_lo, r_hi = _interval(ik_cfg["resample_interval_s"], "ik_goals.resample_interval_s")
        push_cfg = self.config["ee_pushes"]
        p_lo, p_hi = _interval(push_cfg["interval_s"], "ee_pushes.interval_s")
        demo_cfg = self.config["demo_replay"]
        demo_dt = float(demo_cfg["demo_dt_s"])
        demo_rate_limited = bool(demo_cfg.get("rate_limited", True))
        jump_cfg = self.config["joint_target_jumps"]
        j_lo, j_hi = _interval(jump_cfg["jump_interval_s"], "jump_interval_s")
        for i in ids:
            st = self._states[i]
            if st is None:
                raise RuntimeError(f"env {i} reset() must be called before step()")
            rng = self._rngs[i]
            if st.mode in ("ik_goals", "ee_pushes"):
                if now >= st.next_goal_s:
                    st.goal_q = self._sample_ik_pose(rng)
                    st.next_goal_s = now + float(rng.uniform(r_lo, r_hi))
                if st.mode == "ee_pushes":
                    while now >= st.next_push_s:
                        event_t = st.next_push_s
                        self._resample_push(st, rng, event_t)
                        st.next_push_s = event_t + float(rng.uniform(p_lo, p_hi))
            elif st.mode == "demo_replay":
                if st.demo_traj is None:
                    raise RuntimeError(f"env {i} demo mode has no trajectory")
                elapsed = max(0.0, now - st.demo_t0_s)
                idx = st.demo_start_idx + int(np.floor(elapsed / demo_dt + 1e-9))
                if idx >= st.demo_traj.shape[0]:
                    ti, start = self._sample_demo(rng)
                    st.demo_traj = self._demo_trajs[ti]
                    st.demo_start_idx = start
                    st.demo_t0_s = now
                    idx = start
                raw = st.demo_traj[idx]
                st.goal_q = st.limiter.step(raw) if demo_rate_limited else raw.copy()
            elif st.mode == "carry":
                st.goal_q = st.limiter.step(self._carry_pose)
            else:  # joint_target_jumps
                if now >= st.next_jump_s:
                    st.jump_target = rng.uniform(self._jump_low, self._jump_high)
                    st.next_jump_s = now + float(rng.uniform(j_lo, j_hi))
                st.goal_q = st.limiter.step(st.jump_target)
        return self._outputs(ids)

    def manifest(self) -> dict[str, Any]:
        """Serialisable description of this sampler instance (CPU-prep manifest, no simulator claims)."""
        return {
            "schema": "cerberus.arm_aware_v2_1.widened_sampler/1",
            "status": "CPU_PREP_NOT_RUN",
            "seed": self.seed,
            "num_envs": self.num_envs,
            "control_dt_s": self.control_dt_s,
            "mixture_weights": {m: float(w) for m, w in zip(MODE_NAMES, self._weights)},
            "reachable_poses": int(self._poses.shape[0]),
            "demo_trajectories": len(self._demo_trajs),
            "demo_frames": int(self._demo_total_frames),
            "demo_clipped_values": int(self._demo_clipped),
            "demo_sources": self._demo_meta,
            "step_limits_rad": [float(v) for v in self.step_limits],
            "step_limits_source": str(LEG_BRIDGE_PATH.relative_to(_REPO_ROOT)),
            "joint_ranges_rad": {
                name: [float(self._jump_low[i]), float(self._jump_high[i])]
                for i, name in enumerate(arm_joint_names())
            },
            "carry": {
                "arm_joint_pos_rad": [float(v) for v in self._carry_pose],
                "object_held": True,
                "capability_config": str(self.config["carry"]["capability_config"]),
                "speeds_mps": {
                    name: float(value)
                    for name, value in zip(CARRY_SPEED_NAMES, self._carry_speeds)
                },
                "base_vel_output": "base_vel_cmd (E,3) = [speed, 0, 0] in carry mode, else zeros",
            },
            "warm_start": dict(self.config.get("warm_start", {})),
            "note": "pure CPU sampler; UNTESTED IN SIMULATOR",
        }


__all__ = [
    "CARRY_SPEED_NAMES",
    "CONFIG_PATH",
    "MODE_NAMES",
    "WARM_START_ITERATION",
    "WARM_START_POLICY",
    "WidenedArmSampler",
    "capability_carry_speeds",
    "carry_pose_from_config",
    "default_step_limits_rad",
    "load_config",
    "load_demo_sources",
    "load_demo_trajectories_hdf5",
    "load_pose_set",
    "resolve_config_path",
    "sampler_enabled",
    "spec_limits_rad",
    "validate_config",
]
