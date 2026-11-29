"""Sim-free 2D kinematic harness. HARNESS, NOT SIMULATOR: no physics, no legs, no policy; every result produced with it
must be labelled "harness, not simulator".

* base twist follows the command with a first-order lag and gain from ``capabilities.response`` (rough measured fit
  for JEPLO; ``source`` says measured/assumed);
* rotation drift noise: yaw noise proportional to the rotation commanded (``response.turn_drift_rad_per_rad``,
  an assumption unless its source says measured) and a random translation while turning (``turn_translation_m_per_rad``);
* exact wall geometry: collision is the real oriented rectangle overlapping any occupied grid cell (exact SAT test
  against the cell squares of the 0.05 m ground-truth grid), plus leaving the map.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from planning.global_planner.core.footprints import clearance_map
from planning.interfaces.capabilities import Capabilities
from planning.interfaces.protocols import LocalStatus
from planning.interfaces.types import Cmd, Footprint, GridMap, Pose2D, Route, wrap_angle


@dataclass
class HarnessConfig:
    max_time_s: float = 240.0
    collision_every_n_ticks: int = 2
    goal_tolerance_m: float = 0.35
    turn_translation_m_per_rad: float = 0.02   # ASSUMED: base slides while rotating
    max_replans: int = 3
    seed: int = 0


@dataclass
class EpisodeResult:
    success: bool
    collided: bool
    reason: str
    time_s: float
    path_length_m: float
    min_clearance_m: float
    n_stops: int
    n_rotations: int
    gap_ticks: int
    ticks: int
    heading_rate_jitter: float
    replans: int
    stuck_events: int
    final_dist_m: float
    trace: dict = field(default_factory=dict)


def rect_collides(grid: GridMap, fp: Footprint, pose: Pose2D, _cache: dict | None = None) -> bool:
    """Exact oriented-rectangle vs occupied-cell-square overlap; outside the map counts as occupied."""
    res = grid.resolution_m
    hl, hw = 0.5 * fp.length_m, 0.5 * fp.width_m
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    ex, ey = hl * abs(c) + hw * abs(s), hl * abs(s) + hw * abs(c)
    x0, x1, y0, y1 = pose.x - ex, pose.x + ex, pose.y - ey, pose.y + ey
    ix0, ix1 = int(math.floor((x0 - grid.origin_xy[0]) / res)), int(math.floor((x1 - grid.origin_xy[0]) / res))
    iy0, iy1 = int(math.floor((y0 - grid.origin_xy[1]) / res)), int(math.floor((y1 - grid.origin_xy[1]) / res))
    ny, nx = grid.shape
    if ix0 < 0 or iy0 < 0 or ix1 >= nx or iy1 >= ny:
        return True
    sub = grid.occupied[iy0:iy1 + 1, ix0:ix1 + 1]
    if not sub.any():
        return False
    ys, xs = np.nonzero(sub)
    cx = grid.origin_xy[0] + (xs + ix0 + 0.5) * res - pose.x
    cy = grid.origin_xy[1] + (ys + iy0 + 0.5) * res - pose.y
    h = 0.5 * res
    u = cx * c + cy * s
    v = -cx * s + cy * c
    eu, ev = h * (abs(c) + abs(s)), h * (abs(c) + abs(s))
    hit = (np.abs(u) <= hl + eu) & (np.abs(v) <= hw + ev)  # rectangle axes (cell square projected on them)
    return bool(hit.any())  # world-axis test already satisfied by the sub-window selection


class KinematicRobot:
    def __init__(self, caps: Capabilities, pose: Pose2D, cfg: HarnessConfig, rng: np.random.Generator):
        self.caps, self.cfg, self.rng = caps, cfg, rng
        self.x, self.y, self.yaw = pose.x, pose.y, pose.yaw
        self.vx = self.vy = self.wz = 0.0

    @property
    def pose(self) -> Pose2D:
        return Pose2D(self.x, self.y, self.yaw)

    def step(self, cmd: Cmd, dt: float) -> None:
        r = self.caps.response
        a = dt / (r.lag_s + dt)
        self.vx += a * (r.gain_vx * cmd.vx - self.vx)
        self.vy += a * (r.gain_vx * cmd.vy - self.vy)
        self.wz += a * (r.gain_wz * cmd.wz - self.wz)
        dyaw = self.wz * dt
        noise = r.turn_drift_rad_per_rad * abs(dyaw) * self.rng.standard_normal()
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * self.vx - s * self.vy) * dt
        self.y += (s * self.vx + c * self.vy) * dt
        if abs(dyaw) > 0:
            ang = self.rng.uniform(0, 2 * math.pi)
            slide = self.cfg.turn_translation_m_per_rad * abs(dyaw) * abs(self.rng.standard_normal())
            self.x += slide * math.cos(ang)
            self.y += slide * math.sin(ang)
        self.yaw = wrap_angle(self.yaw + dyaw + noise)


def run_episode(grid: GridMap, fp: Footprint, caps: Capabilities, route: Route, controller,
                cfg: HarnessConfig | None = None, replan: Callable[[Pose2D], Route | None] | None = None,
                limiter: Callable[[Cmd, float], Cmd] | None = None, clearance: np.ndarray | None = None,
                keep_trace: bool = False) -> EpisodeResult:
    """Drive ``route`` with ``controller`` (a LocalPlanner). ``replan(pose)`` serves replan requests."""
    cfg = cfg or HarnessConfig()
    rng = np.random.default_rng(cfg.seed)
    dt = 1.0 / caps.command_rate_hz
    robot = KinematicRobot(caps, route.poses[0].pose, cfg, rng)
    clr = clearance if clearance is not None else clearance_map(grid.occupied, grid.resolution_m)
    controller.reset(route)
    goal = route.goal
    t, ticks, path_len = 0.0, 0, 0.0
    min_clr, collided, replans = math.inf, False, 0
    n_stops = n_rot = gap_ticks = 0
    prev_status = None
    yaw_rates: list[float] = []
    drive_flags: list[bool] = []
    trace: dict[str, list] = {k: [] for k in ("t", "x", "y", "yaw", "vx", "vy", "wz", "status")} if keep_trace else {}
    reason = "timeout"
    last_xy = (robot.x, robot.y)
    min_nz = caps.min_nonzero_speed
    while t < cfg.max_time_s:
        p = robot.pose
        iy, ix = grid.cell_of(p.x, p.y)
        c_here = float(clr[iy, ix]) if grid.inside(iy, ix) else 0.0
        out = controller.step(p, t, c_here)
        cmd = limiter(out.cmd, t) if limiter is not None else out.cmd
        if (0 < abs(cmd.vx) < min_nz - 1e-9) or (0 < abs(cmd.vy) < min_nz - 1e-9):
            gap_ticks += 1
        if out.status != prev_status:
            if out.status in (LocalStatus.STOP, LocalStatus.RECOVER):
                n_stops += 1
            if out.status == LocalStatus.ALIGN:
                n_rot += 1
            prev_status = out.status
        if out.replan_requested and replan is not None and replans < cfg.max_replans:
            new_route = replan(p)
            replans += 1
            if new_route is not None:
                controller.reset(new_route)
                goal = new_route.goal
        robot.step(cmd, dt)
        t += dt
        ticks += 1
        path_len += math.hypot(robot.x - last_xy[0], robot.y - last_xy[1])
        last_xy = (robot.x, robot.y)
        yaw_rates.append(robot.wz)
        drive_flags.append(out.status == LocalStatus.DRIVE)
        if ticks % cfg.collision_every_n_ticks == 0:
            if rect_collides(grid, fp, robot.pose):
                collided, reason = True, "collision"
                break
            iy, ix = grid.cell_of(robot.x, robot.y)
            if grid.inside(iy, ix):
                min_clr = min(min_clr, float(clr[iy, ix]))
        if keep_trace:
            for k, v in zip(trace, (t, robot.x, robot.y, robot.yaw, cmd.vx, cmd.vy, cmd.wz, out.status.value)):
                trace[k].append(v)
        if out.status == LocalStatus.DONE:
            reason = "done"
            break
        if out.status == LocalStatus.FAILED:
            reason = "stuck_failed"
            break
    final = math.hypot(robot.x - goal.x, robot.y - goal.y)
    success = reason == "done" and final <= cfg.goal_tolerance_m and not collided
    jit = 0.0
    wz = np.asarray(yaw_rates)
    df = np.asarray(drive_flags[1:]) & np.asarray(drive_flags[:-1])
    if len(wz) > 2 and df.any():
        jit = float(np.mean(np.abs(np.diff(wz))[df]) / dt)  # mean |angular acceleration| while driving (rad/s^2)
    stuck = len(getattr(controller, "stuck_events", []))
    return EpisodeResult(success, collided, reason, t, path_len, min_clr if math.isfinite(min_clr) else 0.0, n_stops,
                         n_rot, gap_ticks, ticks, jit, replans, stuck, final, trace)
