"""Route post-processing: a shallow corner is a drive-through, not a stop.

Measured (session 17, the real house routes r1-r3): every commanded stop the follower makes is a route pose with
``stop_here`` set, and the state lattice marks one at every heading-bin change. With 16 bins a one-bin change is
22.5 deg, so a winding corridor route carries 14-15 stops and the tour spends its time stopping and restarting.
JEPLO can yaw continuously while driving (drive yaw is clipped at +-1 rad/s by the capability shaper), so a corner
that only asks for a few tens of degrees needs no hard zero at all -- the follower simply steers through it.

This module clears ``stop_here`` on such poses and nothing else: the geometry of the route is never changed, so the
plan, the clearance check and the per-link audit all see the same path. A corner is kept as a stop when

* the turn exceeds ``max_turn_deg`` (a real corner, where stopping and rotating in place is what the policy wants),
* the pose is on a door segment (doorway alignment is the one place the tour aligns deliberately), or
* the local clearance is below the footprint's circumscribed radius plus ``clearance_margin_m`` (turning there while
  driving would brush the wall).

No numbers are inlined: they come from ``configs/planning/default.yaml`` (``local.stop_merge``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from planning.interfaces.types import GridMap, Route, RoutePose, wrap_angle


@dataclass(frozen=True)
class StopMergeConfig:
    enabled: bool = True
    max_turn_deg: float = 25.0        # tight space: drive the corner through if it is this shallow
    open_turn_deg: float = 60.0       # roomy space: a corner this shallow is also driven through
    open_clearance_m: float = 0.90    # "roomy" = clearance at least this (the capability config's fast clearance)
    clearance_margin_m: float = 0.05  # ... and at least the footprint circumscribed radius + this
    keep_door_stops: bool = True
    footprint_radius_m: float = 0.0

    @classmethod
    def from_config(cls, params: dict | None, footprint_radius_m: float = 0.0) -> StopMergeConfig:
        """Build from the ``local.stop_merge`` block; a missing block means the documented defaults."""
        p = dict(params or {})
        return cls(enabled=bool(p.get("enabled", cls.enabled)),
                   max_turn_deg=float(p.get("max_turn_deg", cls.max_turn_deg)),
                   open_turn_deg=float(p.get("open_turn_deg", cls.open_turn_deg)),
                   open_clearance_m=float(p.get("open_clearance_m", cls.open_clearance_m)),
                   clearance_margin_m=float(p.get("clearance_margin_m", cls.clearance_margin_m)),
                   keep_door_stops=bool(p.get("keep_door_stops", cls.keep_door_stops)),
                   footprint_radius_m=float(p.get("footprint_radius_m", footprint_radius_m)))


def turn_at(poses: tuple[RoutePose, ...], i: int) -> float:
    """Signed heading change (rad) between the leg arriving at ``i`` and the leg leaving it; 0 on a straight."""
    a, b, c = poses[i - 1].pose, poses[i].pose, poses[i + 1].pose
    in_yaw = math.atan2(b.y - a.y, b.x - a.x)
    out_yaw = math.atan2(c.y - b.y, c.x - b.x)
    if math.hypot(b.x - a.x, b.y - a.y) < 1e-9 or math.hypot(c.x - b.x, c.y - b.y) < 1e-9:
        return 0.0
    return wrap_angle(out_yaw - in_yaw)


def merge_shallow_stops(route: Route, *, clearance: np.ndarray | None = None, grid: GridMap | None = None,
                        cfg: StopMergeConfig | None = None) -> tuple[Route, dict]:
    """Return the route with ``stop_here`` cleared on shallow, roomy corners, plus a report of what was decided."""
    cfg = cfg or StopMergeConfig()
    report = {"enabled": cfg.enabled, "max_turn_deg": cfg.max_turn_deg, "merged": 0, "kept": 0,
              "kept_reasons": {}, "merged_turns_deg": [], "open_merge_turns_deg": []}
    poses = tuple(route.poses)
    if not cfg.enabled or len(poses) < 3:
        report["kept"] = sum(1 for p in poses if p.stop_here)
        return route, report

    out: list[RoutePose] = []
    for i, pose in enumerate(poses):
        if not pose.stop_here or i in (0, len(poses) - 1):
            out.append(pose)
            continue
        turn = abs(turn_at(poses, i))
        reason, room = _keep_reason(pose, turn, clearance, grid, cfg)
        if reason:
            report["kept"] += 1
            report["kept_reasons"][reason] = report["kept_reasons"].get(reason, 0) + 1
            out.append(pose)
            continue
        report["merged"] += 1
        bucket = "open_merge_turns_deg" if math.degrees(turn) > cfg.max_turn_deg else "merged_turns_deg"
        report[bucket].append(round(math.degrees(turn), 1))
        out.append(RoutePose(pose.pose, rotate_here=pose.rotate_here, stop_here=False,
                             door_segment=pose.door_segment))
    return Route(tuple(out), route.meta), report


def _keep_reason(pose: RoutePose, turn: float, clearance: np.ndarray | None, grid: GridMap | None,
                 cfg: StopMergeConfig) -> tuple[str, float]:
    """Why this stop pose stays a stop ("" = merge it), plus the clearance at the pose (-1 when unknown)."""
    room = -1.0
    if clearance is not None and grid is not None:
        iy, ix = grid.cell_of(pose.pose.x, pose.pose.y)
        if not grid.inside(iy, ix):
            return "off the map", room
        room = float(clearance[iy, ix])
    turn_deg = math.degrees(turn)
    if turn_deg > max(cfg.max_turn_deg, cfg.open_turn_deg if room >= cfg.open_clearance_m else 0.0):
        return "turn too large", room
    if cfg.keep_door_stops and pose.door_segment:
        return "door segment", room
    if room >= 0.0 and room < cfg.footprint_radius_m + cfg.clearance_margin_m:
        return "not enough room to turn while driving", room
    return "", room
