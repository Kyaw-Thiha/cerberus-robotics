"""Command guard: pulls hand targets into the S24 reachable map and limits target speed and turn rate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[2] / "policy/locomotion/bodies/configs/command_guard.yaml"


@dataclass(frozen=True)
class CommandGuardConfig:
    """One reachable table: least/greatest radius per height and heading direction, plus motion limits."""

    z_grid: np.ndarray
    psi_grid: np.ndarray
    psi_min_deg: np.ndarray
    psi_max_deg: np.ndarray
    r_min: np.ndarray
    r_max: np.ndarray
    max_hand_speed_mps: float
    max_turn_rate_rad_s: float


def load_config(path: str | Path | None = None) -> CommandGuardConfig:
    """Load and validate the reach table and motion limits from YAML."""
    p = CONFIG_PATH if path is None else Path(path)
    with open(p, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or not isinstance(raw.get("reachable"), dict):
        raise ValueError(f"{p}: command guard config must be a mapping with a reachable section")
    reach = raw["reachable"]
    limits = raw.get("limits")
    if not isinstance(limits, Mapping):
        raise ValueError(f"{p}: command guard config needs a limits mapping")
    z = np.asarray(reach.get("z_grid_m"), dtype=np.float64)
    psi = np.asarray(reach.get("psi_grid_deg"), dtype=np.float64)
    if z.ndim != 1 or z.size < 2 or not np.all(np.isfinite(z)) or np.any(np.diff(z) <= 0.0):
        raise ValueError(f"{p}: reachable.z_grid_m must be increasing with at least 2 finite nodes")
    if psi.ndim != 1 or psi.size < 2 or not np.all(np.isfinite(psi)) or np.any(np.diff(psi) <= 0.0):
        raise ValueError(f"{p}: reachable.psi_grid_deg must be increasing with at least 2 finite nodes")
    if psi[0] > 0.0 or psi[-1] < 0.0:
        raise ValueError(f"{p}: reachable.psi_grid_deg must straddle 0")
    psi_min = np.asarray(reach.get("psi_min_deg"), dtype=np.float64)
    psi_max = np.asarray(reach.get("psi_max_deg"), dtype=np.float64)
    if psi_min.shape != (z.size,) or psi_max.shape != (z.size,):
        raise ValueError(f"{p}: psi_min_deg/psi_max_deg must have one value per z node ({z.size},)")
    if not (np.all(np.isfinite(psi_min)) and np.all(np.isfinite(psi_max))):
        raise ValueError(f"{p}: direction limits must be finite")
    if np.any(psi_min > psi_max) or np.any(psi_min < psi[0] - 1e-3) or np.any(psi_max > psi[-1] + 1e-3):
        raise ValueError(f"{p}: direction limits must satisfy psi_grid[0] <= min <= max <= psi_grid[-1]")
    shape = (z.size, psi.size)
    r_min = np.asarray(reach.get("r_min_m"), dtype=np.float64)
    r_max = np.asarray(reach.get("r_max_m"), dtype=np.float64)
    if r_min.shape != shape or r_max.shape != shape:
        raise ValueError(f"{p}: r_min_m/r_max_m must be {shape}, got {r_min.shape}/{r_max.shape}")
    if not (np.all(np.isfinite(r_min)) and np.all(np.isfinite(r_max))):
        raise ValueError(f"{p}: reachable radial bounds must be finite")
    if np.any(r_min < 0.0) or np.any(r_min > r_max):
        raise ValueError(f"{p}: reachable radial bounds must satisfy 0 <= r_min_m <= r_max_m")
    max_speed = float(limits["max_hand_speed_mps"])
    max_turn = float(limits["max_turn_rate_rad_s"])
    if not (math.isfinite(max_speed) and max_speed > 0.0) or not (math.isfinite(max_turn) and max_turn > 0.0):
        raise ValueError(f"{p}: hand speed and turn-rate limits must be > 0")
    return CommandGuardConfig(
        z_grid=z,
        psi_grid=psi,
        psi_min_deg=psi_min,
        psi_max_deg=psi_max,
        r_min=r_min,
        r_max=r_max,
        max_hand_speed_mps=max_speed,
        max_turn_rate_rad_s=max_turn,
    )


def _as_numpy_batch(value: Any, width: int, name: str) -> tuple[np.ndarray, tuple[int, ...] | None]:
    """Return a float64 (N, width) array plus the original batch shape for a 1-D input."""
    if hasattr(value, "detach"):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    arr = np.asarray(arr, dtype=np.float64)
    squeeze = None
    if arr.ndim == 1:
        if arr.shape[0] != width:
            raise ValueError(f"{name} must have last dim {width}, got shape {arr.shape}")
        arr = arr.reshape(1, width)
        squeeze = ()
    elif arr.ndim == 2:
        if arr.shape[1] != width:
            raise ValueError(f"{name} must have last dim {width}, got shape {arr.shape}")
    else:
        raise ValueError(f"{name} must be (N, {width}) or ({width},), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr, squeeze


def _restore_type(value: Any, arr: np.ndarray, squeeze: tuple[int, ...] | None) -> Any:
    if squeeze is not None:
        arr = arr.reshape(-1)
    if hasattr(value, "detach"):
        return value.new_tensor(arr)
    return arr


def _bilinear(matrix: np.ndarray, z_grid: np.ndarray, psi_grid: np.ndarray,
              z: np.ndarray, psi: np.ndarray) -> np.ndarray:
    zi = np.clip(np.searchsorted(z_grid, z) - 1, 0, z_grid.size - 2)
    zi = np.where(z <= z_grid[0], 0, np.where(z >= z_grid[-1], z_grid.size - 2, zi))
    pj = np.clip(np.searchsorted(psi_grid, psi) - 1, 0, psi_grid.size - 2)
    pj = np.where(psi <= psi_grid[0], 0, np.where(psi >= psi_grid[-1], psi_grid.size - 2, pj))
    t = np.clip((z - z_grid[zi]) / (z_grid[zi + 1] - z_grid[zi]), 0.0, 1.0)
    u = np.clip((psi - psi_grid[pj]) / (psi_grid[pj + 1] - psi_grid[pj]), 0.0, 1.0)
    return (
        matrix[zi, pj] * (1.0 - t) * (1.0 - u)
        + matrix[zi + 1, pj] * t * (1.0 - u)
        + matrix[zi, pj + 1] * (1.0 - t) * u
        + matrix[zi + 1, pj + 1] * t * u
    )



def _pull_reachable(pos: Any, cfg: CommandGuardConfig) -> np.ndarray:
    """Nearest point in the single reach table; targets inside are unchanged.

    Cylindrical clamp: z into the height grid, azimuth into the direction grid, then radius
    into the bilinearly interpolated least/greatest radius at that (z, azimuth).
    """
    if hasattr(pos, "detach"):
        arr = pos.detach().cpu().numpy()
    else:
        arr = np.asarray(pos)
    arr = np.asarray(arr, dtype=np.float64)
    single = arr.ndim == 1
    pts = np.atleast_2d(arr)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"hand_pos must be (N, 3) or (3,), got shape {arr.shape}")
    z = np.clip(pts[:, 2], cfg.z_grid[0], cfg.z_grid[-1])
    radius = np.hypot(pts[:, 0], pts[:, 1])
    psi = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    psi_lo = np.interp(z, cfg.z_grid, cfg.psi_min_deg)
    psi_hi = np.interp(z, cfg.z_grid, cfg.psi_max_deg)
    psi = np.clip(psi, psi_lo, psi_hi)
    lo = _bilinear(cfg.r_min, cfg.z_grid, cfg.psi_grid, z, psi)
    hi = _bilinear(cfg.r_max, cfg.z_grid, cfg.psi_grid, z, psi)
    clamped = np.clip(radius, lo, hi)
    angle = np.radians(psi)
    out = np.stack([clamped * np.cos(angle), clamped * np.sin(angle), z], axis=1)
    return out[0] if single else out


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-9):
        raise ValueError("hand_quat has zero length")
    return q / norm


def _slerp_limit(q0: np.ndarray, q1: np.ndarray, max_angle: np.ndarray) -> np.ndarray:
    """Move each q0 toward q1 (xyzw) by at most max_angle."""
    dot = np.sum(q0 * q1, axis=-1)
    q1 = np.where((dot < 0.0)[:, None], -q1, q1)
    dot = np.abs(np.clip(dot, -1.0, 1.0))
    half_angle = np.arccos(dot)
    rot_angle = 2.0 * half_angle
    frac = np.where(rot_angle > 1e-9, np.minimum(1.0, max_angle / np.maximum(rot_angle, 1e-9)), 1.0)
    sin_half = np.sqrt(np.clip(1.0 - dot * dot, 0.0, 1.0))
    small = sin_half < 1e-6
    safe_sin = np.where(small, 1.0, sin_half)
    w0 = np.sin((1.0 - frac) * half_angle) / safe_sin
    w1 = np.sin(frac * half_angle) / safe_sin
    blended = w0[:, None] * q0 + w1[:, None] * q1
    linear = q0 + frac[:, None] * (q1 - q0)
    out = np.where(small[:, None], linear, blended)
    return _normalize_quat(out)


class CommandGuard:
    """Batched hand command filter with per-robot previous-target state."""

    def __init__(self, config: CommandGuardConfig | None = None) -> None:
        self.config = load_config() if config is None else config
        self._prev_pos: np.ndarray | None = None
        self._prev_quat: np.ndarray | None = None
        self._want_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def reset(self, env_ids: Any = None, *, hand_pos: Any = None, hand_quat: Any = None) -> None:
        """Clear or re-seed rate-limit state for ``env_ids`` (all robots when None, none when empty)."""
        seed_pos = seed_quat = None
        if hand_pos is not None or hand_quat is not None:
            if hand_pos is None or hand_quat is None:
                raise ValueError("hand_pos and hand_quat must be given together for a seed")
            seed_pos = _as_numpy_batch(hand_pos, 3, "hand_pos")[0].copy()
            seed_quat = _normalize_quat(_as_numpy_batch(hand_quat, 4, "hand_quat")[0])
            if seed_pos.shape[0] != seed_quat.shape[0]:
                raise ValueError("seed hand_pos and hand_quat need the same row count")
        self._want_cache = None
        if env_ids is None:
            if seed_pos is None:
                self._prev_pos = self._prev_quat = None
            else:
                self._prev_pos, self._prev_quat = seed_pos, seed_quat
            return
        ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return
        if self._prev_pos is None or self._prev_quat is None:
            if seed_pos is None or ids.size != seed_pos.shape[0] or not np.array_equal(ids, np.arange(ids.size)):
                return
            self._prev_pos, self._prev_quat = seed_pos, seed_quat
            return
        if seed_pos is None:
            self._prev_pos[ids] = np.nan
            self._prev_quat[ids] = np.nan
            return
        if seed_pos.shape[0] == ids.size:
            self._prev_pos[ids] = seed_pos
            self._prev_quat[ids] = seed_quat
        elif seed_pos.shape[0] > int(ids.max()):
            self._prev_pos[ids] = seed_pos[ids]
            self._prev_quat[ids] = seed_quat[ids]
        else:
            raise ValueError(f"seed rows {seed_pos.shape[0]} do not cover env ids {ids.tolist()}")

    def apply(self, hand_pos: Any, hand_quat: Any, dt: float) -> tuple[Any, Any]:
        """Return guarded (hand_pos, hand_quat) for the same batch shape and type as the input."""
        if not (math.isfinite(float(dt)) and float(dt) > 0.0):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        pos, pos_squeeze = _as_numpy_batch(hand_pos, 3, "hand_pos")
        quat, quat_squeeze = _as_numpy_batch(hand_quat, 4, "hand_quat")
        if pos.shape[0] != quat.shape[0]:
            raise ValueError(f"hand_pos batch {pos.shape[0]} != hand_quat batch {quat.shape[0]}")
        quat = _normalize_quat(quat.copy())
        n = pos.shape[0]
        if (self._want_cache is not None and self._want_cache[0].shape == pos.shape
                and np.array_equal(self._want_cache[0], pos) and np.array_equal(self._want_cache[1], quat)):
            want_pos, want_quat = self._want_cache[2], self._want_cache[3]
        else:
            want_pos = _pull_reachable(pos, self.config)
            want_quat = quat
            self._want_cache = (pos.copy(), quat.copy(), want_pos.copy(), want_quat.copy())
        if self._prev_pos is None or self._prev_pos.shape[0] != n:
            self._prev_pos = np.full((n, 3), np.nan)
            self._prev_quat = np.full((n, 4), np.nan)
        seeded = np.all(np.isfinite(self._prev_pos), axis=-1) & np.all(np.isfinite(self._prev_quat), axis=-1)
        out_pos = want_pos.copy()
        out_quat = want_quat.copy()
        if np.any(seeded):
            prev = self._prev_pos[seeded]
            delta = want_pos[seeded] - prev
            dist = np.linalg.norm(delta, axis=-1)
            max_step = self.config.max_hand_speed_mps * float(dt)
            frac = np.where(dist > max_step, max_step / np.maximum(dist, 1e-12), 1.0)
            out_pos[seeded] = prev + delta * frac[:, None]
            out_quat[seeded] = _slerp_limit(
                self._prev_quat[seeded], want_quat[seeded],
                np.full(prev.shape[0], self.config.max_turn_rate_rad_s * float(dt)),
            )
        self._prev_pos = out_pos.copy()
        self._prev_quat = out_quat.copy()
        return (
            _restore_type(hand_pos, out_pos, pos_squeeze),
            _restore_type(hand_quat, out_quat, quat_squeeze),
        )


__all__ = [
    "CONFIG_PATH",
    "CommandGuard",
    "CommandGuardConfig",
    "load_config",
]
