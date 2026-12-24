"""Loader, zero-phase smoothing, episode split and window sampler for precise-body references.

Reference channels follow QuadArm-VLA Appendix D.2: arm joints, arm-mount roll and pitch, base
velocity and commands; body height is our addition. Fallen episodes are dropped and every channel
is low-pass filtered with a zero-phase Butterworth filter whose cutoffs live in the dataset config.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CONFIG_DIR: Path = Path(__file__).with_name("configs")
REQUIRED_ARRAYS: tuple[str, ...] = (
    "arm_joint_pos",
    "body_roll",
    "body_pitch",
    "body_height",
    "base_lin_vel",
    "base_yaw_rate",
    "command",
    "fall",
    "episode_id",
    "done",
)
REQUIRED_META: tuple[str, ...] = (
    "body",
    "checkpoint_sha256",
    "config_hash",
    "rate_hz",
    "joint_names",
    "units",
)


def load_dataset_config(name_or_path: str | Path = "dataset_v1") -> dict[str, Any]:
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / f"{name_or_path}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"precise dataset config not found at {path}")
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    smoothing = cfg.get("smoothing")
    if not isinstance(smoothing, Mapping):
        raise ValueError("dataset config missing smoothing block")
    if smoothing.get("filter") != "butterworth":
        raise ValueError("dataset smoothing.filter must be butterworth")
    if not bool(smoothing.get("zero_phase")):
        raise ValueError("dataset smoothing.zero_phase must be true")
    if int(smoothing.get("order", 0)) < 1:
        raise ValueError("dataset smoothing.order must be >= 1")
    cutoffs = smoothing.get("cutoffs_hz")
    if not isinstance(cutoffs, Mapping):
        raise ValueError("dataset smoothing.cutoffs_hz must be a mapping")
    rate = float(cfg["rate_hz"])
    for name in ("body_roll", "body_pitch", "body_height"):
        value = float(cutoffs[name])
        if not 0.0 < value < rate / 2.0:
            raise ValueError(f"cutoff for {name} must be in (0, {rate / 2}) Hz, got {value}")
    joints = list(cfg["joint_names"])
    arm_cutoffs = cutoffs.get("arm_joint_pos")
    if not isinstance(arm_cutoffs, Mapping) or sorted(arm_cutoffs) != sorted(joints):
        raise ValueError("smoothing.cutoffs_hz.arm_joint_pos must have one cutoff per joint name")
    for name in joints:
        value = float(arm_cutoffs[name])
        if not 0.0 < value < rate / 2.0:
            raise ValueError(f"cutoff for arm_joint_pos.{name} must be in (0, {rate / 2}) Hz, got {value}")
    sampler = cfg.get("sampler")
    if not isinstance(sampler, Mapping):
        raise ValueError("dataset config missing sampler block")
    window = int(sampler.get("window_steps", 0))
    if window < 1:
        raise ValueError("dataset sampler.window_steps must be >= 1")
    fraction = float(sampler.get("val_fraction", 0.0))
    if not 0.0 <= fraction < 1.0:
        raise ValueError("dataset sampler.val_fraction must be in [0, 1)")
    return cfg


def _butterworth_biquad(cutoff_hz: float, rate_hz: float, order: int = 2) -> tuple[np.ndarray, np.ndarray]:
    if order != 2:
        raise ValueError(f"only 2nd-order Butterworth is implemented, got order {order}")
    if not 0.0 < float(cutoff_hz) < float(rate_hz) / 2.0:
        raise ValueError(f"cutoff {cutoff_hz} Hz outside (0, {rate_hz / 2})")
    w = math.tan(math.pi * float(cutoff_hz) / float(rate_hz))
    norm = 1.0 / (1.0 + math.sqrt(2.0) * w + w * w)
    b = np.array([w * w, 2.0 * w * w, w * w], dtype=np.float64) * norm
    a = np.array([1.0, 2.0 * (w * w - 1.0) * norm, (1.0 - math.sqrt(2.0) * w + w * w) * norm], dtype=np.float64)
    return b, a


def _lfilter_const_init(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Direct-form II transposed filter started at steady state for x[0]."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    y0 = x[0]
    z0 = y0 * (1.0 - b[0])
    z1 = y0 * (1.0 - b[0] - b[1] + a[1])
    for i, value in enumerate(x):
        y = b[0] * value + z0
        z0 = b[1] * value - a[1] * y + z1
        z1 = b[2] * value - a[2] * y
        out[i] = y
    return out


def zero_phase_butterworth(
    signal: Sequence[float] | np.ndarray,
    cutoff_hz: float,
    rate_hz: float,
    order: int = 2,
) -> np.ndarray:
    """Zero-phase low-pass filter: forward and reverse 2nd-order Butterworth with edge padding."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"signal must be 1D, got shape {x.shape}")
    if x.shape[0] < 4 * int(order) + 1:
        return x.copy()
    b, a = _butterworth_biquad(cutoff_hz, rate_hz, order)
    pad = min(3 * int(order), x.shape[0] - 1)
    padded = np.pad(x, (pad, pad), mode="reflect")
    forward = _lfilter_const_init(padded, b, a)
    backward = _lfilter_const_init(forward[::-1], b, a)[::-1]
    return backward[pad:-pad]


def _load_one_shard(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    npz_path = Path(path)
    if npz_path.suffix != ".npz":
        npz_path = npz_path.with_suffix(".npz")
    yaml_path = npz_path.with_suffix(".yaml")
    if not npz_path.is_file():
        raise FileNotFoundError(f"rollout shard not found: {npz_path}")
    if not yaml_path.is_file():
        raise FileNotFoundError(f"rollout shard metadata not found: {yaml_path}")
    with np.load(npz_path) as loaded:
        arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
    with open(yaml_path, encoding="utf-8") as handle:
        meta = yaml.safe_load(handle)
    if not isinstance(meta, Mapping):
        raise ValueError(f"{yaml_path}: metadata must be a mapping")
    missing_meta = sorted(set(REQUIRED_META) - set(meta))
    if missing_meta:
        raise ValueError(f"{yaml_path}: missing metadata keys {missing_meta}")
    missing = sorted(set(REQUIRED_ARRAYS) - set(arrays))
    if missing:
        raise ValueError(f"{npz_path}: missing arrays {missing}")
    arm = arrays["arm_joint_pos"]
    if arm.ndim != 3 or arm.shape[2] != len(meta["joint_names"]):
        raise ValueError(f"{npz_path}: arm_joint_pos shape {arm.shape} does not match joint_names")
    steps, num_envs = int(arm.shape[0]), int(arm.shape[1])
    expected_tail = {
        "arm_joint_pos": (len(meta["joint_names"]),),
        "body_roll": (),
        "body_pitch": (),
        "body_height": (),
        "base_lin_vel": (2,),
        "base_yaw_rate": (),
        "command": (10,),
        "fall": (),
        "episode_id": (),
        "done": (),
    }
    for name in REQUIRED_ARRAYS:
        arr = arrays[name]
        want = (steps, num_envs, *expected_tail[name])
        if arr.shape != want:
            raise ValueError(f"{npz_path}: array {name!r} shape {arr.shape} != {want}")
        if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
            raise ValueError(f"{npz_path}: array {name!r} contains non-finite values")
    return arrays, dict(meta)


def episodes_from_shard(arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Split one shard into per-(env, episode_id) episodes in step order."""
    steps, num_envs = arrays["arm_joint_pos"].shape[:2]
    episodes: list[dict[str, Any]] = []
    for env_id in range(num_envs):
        ids = np.asarray(arrays["episode_id"])[:, env_id]
        for episode_id in np.unique(ids):
            mask = ids == episode_id
            if not bool(mask.any()):
                continue
            idx = np.nonzero(mask)[0]
            ep = {name: np.asarray(arrays[name])[idx, env_id].copy() for name in REQUIRED_ARRAYS}
            ep["source_env"] = int(env_id)
            ep["source_episode_id"] = int(episode_id)
            ep["metadata"] = dict(meta)
            episodes.append(ep)
    return episodes


def smooth_episode(episode: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Filter arm joints, roll, pitch and height in place on a copy (short episodes stay raw)."""
    out = {key: (np.array(value, copy=True) if isinstance(value, np.ndarray) else value) for key, value in episode.items()}
    smoothing = cfg["smoothing"]
    rate = float(cfg["rate_hz"])
    order = int(smoothing["order"])
    cutoffs = smoothing["cutoffs_hz"]
    names = list(cfg["joint_names"])
    for j, name in enumerate(names):
        out["arm_joint_pos"][:, j] = zero_phase_butterworth(
            out["arm_joint_pos"][:, j], float(cutoffs["arm_joint_pos"][name]), rate, order
        )
    for key in ("body_roll", "body_pitch", "body_height"):
        out[key] = zero_phase_butterworth(out[key], float(cutoffs[key]), rate, order)
    return out


def load_dataset(
    shard_paths: Sequence[str | Path],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load shards with checks, split by episode, drop fallen episodes and smooth the rest."""
    if not shard_paths:
        raise ValueError("at least one shard path is required")
    cfg = dict(load_dataset_config() if config is None else config)
    rate = float(cfg["rate_hz"])
    joint_names = list(cfg["joint_names"])
    episodes: list[dict[str, Any]] = []
    dropped_falls = 0
    for path in shard_paths:
        arrays, meta = _load_one_shard(path)
        if abs(float(meta["rate_hz"]) - rate) > 1e-9:
            raise ValueError(f"{path}: rate_hz {meta['rate_hz']} != config {rate}")
        if list(meta["joint_names"]) != joint_names:
            raise ValueError(f"{path}: joint_names {meta['joint_names']} != config {joint_names}")
        for ep in episodes_from_shard(arrays, meta):
            if bool(np.any(ep["fall"])):
                dropped_falls += 1
                continue
            episodes.append(smooth_episode(ep, cfg))
    if len(episodes) < 2 and float(cfg["sampler"].get("val_fraction", 0.0)) > 0.0:
        raise ValueError(f"need at least 2 fall-free episodes for a split, got {len(episodes)}")
    if not episodes:
        raise ValueError(f"no fall-free episodes found (dropped {dropped_falls} fallen episodes)")
    return {
        "config": cfg,
        "episodes": episodes,
        "dropped_falls": dropped_falls,
        "n_episodes": len(episodes),
    }


def split_by_episode(
    episodes: Sequence[Mapping[str, Any]],
    *,
    val_fraction: float = 0.0,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministic train/val split over whole episodes (never splits inside an episode)."""
    ordered = sorted(
        (dict(ep) for ep in episodes),
        key=lambda ep: (int(ep.get("source_env", 0)), int(ep.get("source_episode_id", 0)), ep["arm_joint_pos"].shape[0]),
    )
    n = len(ordered)
    if n == 0:
        raise ValueError("cannot split an empty episode list")
    if not 0.0 <= float(val_fraction) < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    if float(val_fraction) == 0.0 or n < 2:
        return {"train": ordered, "val": []}
    n_val = max(1, int(round(n * float(val_fraction))))
    n_val = min(n_val, n - 1)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n)
    val_idx = set(int(i) for i in order[:n_val])
    train = [ordered[i] for i in range(n) if i not in val_idx]
    val = [ordered[i] for i in range(n) if i in val_idx]
    return {"train": train, "val": val}


WINDOW_FIELDS: tuple[str, ...] = (
    "arm_joint_pos",
    "body_roll",
    "body_pitch",
    "body_height",
    "base_lin_vel",
    "base_yaw_rate",
    "command",
)


def sample_window(
    episodes: Sequence[Mapping[str, Any]],
    rng: np.random.Generator,
    window_steps: int,
    *,
    start: int | None = None,
) -> dict[str, Any]:
    """One window of commands and reference states from a fall-free episode (full transitions)."""
    window_steps = int(window_steps)
    if window_steps < 1:
        raise ValueError(f"window_steps must be >= 1, got {window_steps}")
    if not episodes:
        raise ValueError("episodes must not be empty")
    eligible = [i for i, ep in enumerate(episodes) if ep["arm_joint_pos"].shape[0] >= window_steps]
    if not eligible:
        raise ValueError(f"no episode has at least {window_steps} steps")
    episode_index = int(eligible[int(rng.integers(0, len(eligible)))])
    episode = episodes[episode_index]
    length = int(episode["arm_joint_pos"].shape[0])
    start = int(rng.integers(0, length - window_steps + 1)) if start is None else int(start)
    if not 0 <= start <= length - window_steps:
        raise ValueError(f"start {start} outside 0..{length - window_steps}")
    sl = slice(start, start + window_steps)
    out: dict[str, Any] = {
        name: np.asarray(episode[name][sl], dtype=np.float32).copy() for name in WINDOW_FIELDS
    }
    out["episode_index"] = episode_index
    out["start"] = start
    return out


class WindowSampler:
    """Deterministic sampler of reference windows for the leg policy."""

    def __init__(
        self,
        episodes: Sequence[Mapping[str, Any]],
        window_steps: int,
        seed: int = 42,
    ) -> None:
        if not episodes:
            raise ValueError("WindowSampler needs at least one episode")
        self.episodes = list(episodes)
        self.window_steps = int(window_steps)
        self.rng = np.random.default_rng(int(seed))

    def sample(self, *, start: int | None = None) -> dict[str, Any]:
        return sample_window(self.episodes, self.rng, self.window_steps, start=start)

    def sample_batch(self, count: int) -> dict[str, np.ndarray]:
        if int(count) < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        windows = [self.sample() for _ in range(int(count))]
        return {name: np.stack([w[name] for w in windows], axis=0) for name in WINDOW_FIELDS}


__all__ = [
    "REQUIRED_ARRAYS",
    "WINDOW_FIELDS",
    "WindowSampler",
    "episodes_from_shard",
    "load_dataset",
    "load_dataset_config",
    "sample_window",
    "smooth_episode",
    "split_by_episode",
    "zero_phase_butterworth",
]
