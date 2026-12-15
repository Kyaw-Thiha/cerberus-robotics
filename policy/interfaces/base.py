"""Shared pure-Python controller interface and base-command rules.

A controller interface declares its command spec, validates commands, and converts them to plain
numpy env actions (the existing Lab arm action layout plus the sanitized base velocity).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from planning.interfaces.capabilities import Capabilities, load_capabilities

REPO_ROOT = Path(__file__).resolve().parents[2]
INTERFACE_CONFIG_DIR = REPO_ROOT / "configs" / "interfaces"


class ControllerInterface(ABC):
    """Common contract for the two leg-policy + arm controller interfaces."""

    name: str

    @abstractmethod
    def command_spec(self) -> dict[str, Any]:
        """Names, dims and limits of the command (loaded from a YAML)."""

    @abstractmethod
    def validate(self, cmd: Any) -> np.ndarray:
        """Validate ``cmd`` and return it as a float64 array; raise ValueError when invalid."""

    @abstractmethod
    def to_env_action(
        self, cmd: Any, state: Mapping[str, Any] | None = None
    ) -> np.ndarray:
        """Map a validated command to a plain numpy env action."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Machine-readable description used by the support matrix / docs."""


def load_interface_config(name_or_path: str | Path) -> dict[str, Any]:
    p = Path(name_or_path)
    if not p.suffix:
        p = INTERFACE_CONFIG_DIR / f"{name_or_path}.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"interface config not found at {p}")
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{p}: malformed YAML: {exc}") from exc
    if not isinstance(doc, Mapping):
        raise ValueError(f"{p}: interface config must be a mapping")
    return dict(doc)


def load_capabilities_for(capability_name: str) -> Capabilities:
    """Load configs/capabilities/<name>.yaml through the existing pure-Python loader."""
    return load_capabilities(capability_name)


def _clamp_gap(value: float, min_nonzero: float, max_abs: float) -> float:
    if value == 0.0:
        return 0.0
    mag = abs(value)
    if mag < min_nonzero:
        return 0.0
    return math.copysign(min(mag, max_abs), value)


def sanitize_base_velocity(
    vx: float, vy: float, wz: float, caps: Capabilities
) -> np.ndarray:
    """Apply JEPLO base-command rules from the capability config.

    * a nonzero planar axis (vx, vy) below ``min_nonzero_speed`` is clamped to 0 (never bumped);
    * a hard zero command stays exactly zero;
    * backward vx is clipped to ``backward_range`` or zeroed if backward motion is not allowed;
    * velocities are clipped to the config maxima; wz to the drive/in-place yaw limit.
    """
    vals = (float(vx), float(vy), float(wz))
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"base velocity must be finite, got {vals}")
    vx, vy, wz = vals
    if vx == 0.0 and vy == 0.0 and wz == 0.0:
        return np.zeros(3, dtype=float)

    if vx > 0.0:
        vx = _clamp_gap(vx, caps.min_nonzero_speed, caps.max_vx)
    elif vx < 0.0:
        if not caps.backward_allowed or abs(vx) < caps.min_nonzero_speed:
            vx = 0.0
        else:
            lo, hi = caps.backward_range
            lo = max(lo, -caps.max_vx)
            vx = min(max(vx, lo), hi)
    if vy != 0.0:
        if caps.max_vy <= 0.0:
            vy = 0.0
        else:
            vy = _clamp_gap(vy, caps.min_nonzero_speed, caps.max_vy)
    translating = vx != 0.0 or vy != 0.0
    if translating:
        wz_limit = caps.yaw_rate_drive_max
    else:
        wz_limit = caps.yaw_rate_inplace_max if caps.inplace_rotation_allowed else 0.0
    wz = max(-wz_limit, min(wz_limit, wz)) if wz_limit > 0.0 else 0.0
    return np.array([vx, vy, wz], dtype=float)


def base_limits_dict(caps: Capabilities) -> dict[str, Any]:
    return {
        "min_nonzero_speed": caps.min_nonzero_speed,
        "max_speed": {"vx": caps.max_vx, "vy": caps.max_vy, "wz": caps.max_wz},
        "backward_allowed": caps.backward_allowed,
        "backward_range": list(caps.backward_range),
        "yaw_rate_drive_max": caps.yaw_rate_drive_max,
        "yaw_rate_inplace_max": caps.yaw_rate_inplace_max,
        "inplace_rotation_allowed": caps.inplace_rotation_allowed,
    }


def float_list(value: Any, length: int, what: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (length,):
        raise ValueError(f"{what} must have shape ({length},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{what} must be finite")
    return arr


def named_values(cmd: Any, names: Sequence[str], what: str) -> dict[str, float]:
    """Accept a mapping keyed by channel name or a sequence in ``names`` order."""
    if isinstance(cmd, Mapping):
        expected = set(names)
        keys = set(cmd)
        missing = sorted(expected - keys)
        unknown = sorted(keys - expected)
        if missing or unknown:
            raise ValueError(f"{what} mapping invalid: missing {missing}, unknown {unknown}")
        out: dict[str, float] = {}
        for name in names:
            try:
                value = float(cmd[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{what}[{name!r}] must be numeric, got {cmd[name]!r}") from exc
            if not math.isfinite(value):
                raise ValueError(f"{what}[{name!r}] must be finite")
            out[name] = value
        return out
    if isinstance(cmd, Sequence) and not isinstance(cmd, (str, bytes)):
        if len(cmd) != len(names):
            raise ValueError(f"{what} must have {len(names)} values ({list(names)}), got {len(cmd)}")
        arr = np.asarray(cmd, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{what} values must be finite")
        return {name: float(arr[i]) for i, name in enumerate(names)}
    raise ValueError(f"{what} must be a mapping or a sequence of {len(names)} numbers")
