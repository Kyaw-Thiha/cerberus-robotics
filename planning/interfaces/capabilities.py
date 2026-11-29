"""Policy capability config: the only place a planner learns what the locomotion policy can do."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CAPABILITY_DIR = Path(__file__).resolve().parents[2] / "configs" / "capabilities"
_SOURCES = ("measured", "assumed")


class CapabilityError(ValueError):
    pass


@dataclass(frozen=True)
class Response:
    lag_s: float
    gain_vx: float
    gain_wz: float
    source: str
    turn_drift_rad_per_rad: float
    turn_drift_source: str


@dataclass(frozen=True)
class Capabilities:
    name: str
    min_nonzero_speed: float
    max_vx: float
    max_vy: float
    max_wz: float
    straight_speed_range: tuple[float, float]
    tight_speed: float
    yaw_rate_drive_max: float
    yaw_rate_inplace_max: float
    inplace_rotation_allowed: bool
    backward_allowed: bool
    backward_range: tuple[float, float]
    command_rate_hz: float
    response: Response

    def validate(self) -> None:
        m = self.min_nonzero_speed
        if m < 0:
            raise CapabilityError("min_nonzero_speed must be >= 0")
        lo, hi = self.straight_speed_range
        if not (m <= lo <= hi <= self.max_vx):
            raise CapabilityError(f"straight_speed_range {self.straight_speed_range} must lie in [min_nonzero_speed={m}, max_vx={self.max_vx}]")
        if not (m <= self.tight_speed <= hi):
            raise CapabilityError("tight_speed must lie in [min_nonzero_speed, straight_speed_range[1]]")
        if self.yaw_rate_drive_max > self.max_wz or self.yaw_rate_inplace_max > self.max_wz:
            raise CapabilityError("yaw-rate limits exceed max_speed.wz")
        if self.backward_allowed:
            b_lo, b_hi = self.backward_range
            if not (b_lo <= b_hi < 0 and -b_hi >= m):
                raise CapabilityError(f"backward_range {self.backward_range} must be negative with |speed| >= min_nonzero_speed")
        if self.command_rate_hz <= 0:
            raise CapabilityError("command_rate_hz must be positive")
        if self.response.source not in _SOURCES or self.response.turn_drift_source not in _SOURCES:
            raise CapabilityError(f"response sources must be one of {_SOURCES}")
        if self.response.lag_s < 0:
            raise CapabilityError("response.lag_s must be >= 0")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Capabilities:
        try:
            ms, r = d["max_speed"], d["response"]
            caps = cls(
                name=str(d["name"]), min_nonzero_speed=float(d["min_nonzero_speed"]),
                max_vx=float(ms["vx"]), max_vy=float(ms.get("vy", 0.0)), max_wz=float(ms["wz"]),
                straight_speed_range=(float(d["straight_speed_range"][0]), float(d["straight_speed_range"][1])),
                tight_speed=float(d["tight_speed"]), yaw_rate_drive_max=float(d["yaw_rate_drive_max"]),
                yaw_rate_inplace_max=float(d["yaw_rate_inplace_max"]),
                inplace_rotation_allowed=bool(d["inplace_rotation_allowed"]),
                backward_allowed=bool(d["backward_allowed"]),
                backward_range=(float(d["backward_range"][0]), float(d["backward_range"][1])),
                command_rate_hz=float(d["command_rate_hz"]),
                response=Response(float(r["lag_s"]), float(r["gain_vx"]), float(r["gain_wz"]), str(r["source"]),
                                  float(r["turn_drift_rad_per_rad"]), str(r["turn_drift_source"])),
            )
        except KeyError as exc:
            raise CapabilityError(f"capability config is missing field {exc}") from exc
        caps.validate()
        return caps


def load_capabilities(name_or_path: str | Path) -> Capabilities:
    p = Path(name_or_path)
    if not p.suffix:
        p = CAPABILITY_DIR / f"{name_or_path}.yaml"
    if not p.exists():
        raise CapabilityError(f"no capability config {p}")
    return Capabilities.from_dict(yaml.safe_load(p.read_text()))
