"""Pure pursuit: pose + path -> ``LocoCommand``-style dict, through the B1 rate limiter.

Pure Python (stdlib + numpy). Registered in the local-planner candidate registry as ``pure_pursuit``. It is the
controller the H4 navigation eval runs on the frozen policy: the policy tracks (vx, vy, wz), so the controller only
has to produce a smooth, feasible twist.

Behaviour:

* goal tolerance (default 0.5 m): inside it the command is zero and ``at_goal`` is True;
* adaptive lookahead: ``clamp(lookahead_gain * speed, min_lookahead, max_lookahead)``;
* slowdown near the goal (``slow_radius_m``) and in sharp turns (the speed factor falls with |alpha|);
* the emitted command always goes through :class:`CommandRateLimiter`, so the controller cannot ask the policy for a
  step change the limiter would refuse.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

from common.cerberus_eval.kinematics import wrap_angle
from common.cerberus_policies.command_limiter import CommandRateLimiter

ZERO_COMMAND = {
    "vx": 0.0,
    "vy": 0.0,
    "wz": 0.0,
    "body_pitch": 0.0,
    "body_height": 0.0,
    "has_body_pitch": False,
    "has_body_height": False,
}


@dataclass(frozen=True)
class PurePursuitConfig:
    lookahead_m: float = 0.6
    min_lookahead_m: float = 0.35
    max_lookahead_m: float = 1.2
    lookahead_gain_s: float = 0.8
    goal_tolerance_m: float = 0.5
    slow_radius_m: float = 1.2
    max_vx: float = 0.8
    max_wz: float = 0.9
    turn_slowdown_rad: float = 1.2
    min_speed_factor: float = 0.25
    dt: float = 0.02
    #: cross-track heading correction (rad/s per metre of lateral offset). Session 12: JEPLO drifted 0.24 m north
    #: of the path in a 0.48 m corridor and could not converge at 0.6 m/s; pure pursuit's lookahead alone is too
    #: weak a lateral term there. 0 disables it (the kinematic callers keep the old behaviour exactly).
    cross_track_gain: float = 0.0
    #: Session 14, from the JEPLO paper (Tables III-IV): the policy was trained on STEP commands whose nonzero planar
    #: speeds are 0.5-1.0 m/s; a speed between 0 and 0.5 m/s is out of distribution and produced the front-leg
    #: shaking, the 0.08 m/s crawl and the doorway wedging. With ``min_command_speed_m_s`` set, a command is either
    #: exactly zero or at least this speed -- never in the untrained gap. 0 keeps the old continuous behaviour.
    min_command_speed_m_s: float = 0.0
    #: ...and the stop is commanded at the capture radius, as an exact zero, letting the policy brake: outside it the
    #: robot does not creep. 0 disables the rule (old behaviour).
    capture_radius_m: float = 0.0
    #: sharp-corner rule: above this heading error (rad) the robot stops and rotates in place -- the trained
    #: in-place rotation mode -- instead of driving a slow arc through the untrained speed band. 0 disables it.
    rotate_in_place_rad: float = 0.0

    def __post_init__(self) -> None:
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.goal_tolerance_m <= 0:
            raise ValueError("goal_tolerance_m must be positive")
        if not (0 < self.min_lookahead_m <= self.max_lookahead_m):
            raise ValueError("need 0 < min_lookahead <= max_lookahead")


def _closest_on_polyline(path: list[tuple[float, float]], xy: tuple[float, float]) -> tuple[float, float, float]:
    """``(arclength_at_closest, closest_x, closest_y)`` of the projection of ``xy`` onto ``path``."""
    best = (math.inf, 0.0, path[0][0], path[0][1])
    s = 0.0
    for (ax, ay), (bx, by) in itertools.pairwise(path):
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        t = 0.0 if seg2 == 0 else max(0.0, min(1.0, ((xy[0] - ax) * dx + (xy[1] - ay) * dy) / seg2))
        px, py = ax + t * dx, ay + t * dy
        d = math.hypot(xy[0] - px, xy[1] - py)
        if d < best[0]:
            best = (d, s + t * math.sqrt(seg2), px, py)
        s += math.sqrt(seg2)
    return best[1], best[2], best[3]


def _point_at_arclength(path: list[tuple[float, float]], s: float) -> tuple[float, float]:
    """The point ``s`` metres along ``path`` (clamped to its ends)."""
    acc = 0.0
    for (ax, ay), (bx, by) in itertools.pairwise(path):
        seg = math.hypot(bx - ax, by - ay)
        if acc + seg >= s and seg > 0:
            t = (s - acc) / seg
            return (ax + t * (bx - ax), ay + t * (by - ay))
        acc += seg
    return path[-1]


def _remaining_arc(path: list[tuple[float, float]], s0: float) -> float:
    """Metres of polyline left after arclength ``s0`` (what the capture radius is measured against)."""
    total = 0.0
    for a, b in zip(path, path[1:], strict=False):
        total += math.hypot(b[0] - a[0], b[1] - a[1])
    return max(0.0, total - float(s0))


def _cross_track(path: list[tuple[float, float]], s0: float, pose: tuple[float, float, float]) -> float:
    """Signed lateral offset of ``pose`` from the path at arclength ``s0``: positive = the robot is LEFT of it.

    With a heading of +x along the path, "left" is +y; a positive result must steer right, i.e. produce a negative
    ``wz``, which is why the caller *adds* ``gain * offset`` to a wz whose sign convention is +ve = turn left.
    """
    here = _point_at_arclength(path, s0)
    ahead = _point_at_arclength(path, s0 + 0.10)
    tx, ty = ahead[0] - here[0], ahead[1] - here[1]
    norm = math.hypot(tx, ty)
    if norm < 1e-9:
        return 0.0
    tx, ty = tx / norm, ty / norm
    return -(tx * (pose[1] - here[1]) - ty * (pose[0] - here[0]))


class PurePursuit:
    """Stateful follower: one instance per robot, ``reset()`` between episodes."""

    def __init__(self, config: PurePursuitConfig | None = None, limiter: CommandRateLimiter | None = None) -> None:
        self.config = config or PurePursuitConfig()
        self.limiter = limiter
        self._last_speed = 0.0

    def reset(self) -> None:
        self._last_speed = 0.0
        if self.limiter is not None:
            self.limiter.reset()

    def at_goal(self, pose: tuple[float, float, float], goal: tuple[float, float]) -> bool:
        return math.hypot(pose[0] - goal[0], pose[1] - goal[1]) <= self.config.goal_tolerance_m

    def lookahead(self) -> float:
        return max(self.config.min_lookahead_m,
                   min(self.config.max_lookahead_m, self.config.lookahead_gain_s * self._last_speed + self.config.min_lookahead_m))

    def command(self, pose: tuple[float, float, float], path: list[tuple[float, float]], *, dt: float | None = None) -> dict:
        """The next ``LocoCommand`` dict for ``pose`` on ``path``."""
        cfg = self.config
        dt = cfg.dt if dt is None else float(dt)
        if len(path) < 2:
            return self._emit(ZERO_COMMAND, dt)
        goal = path[-1]
        if self.at_goal(pose, goal):
            self._last_speed = 0.0
            return self._emit(ZERO_COMMAND, dt)

        s0, _, _ = _closest_on_polyline(path, (pose[0], pose[1]))
        target = _point_at_arclength(path, s0 + self.lookahead())
        dx, dy = target[0] - pose[0], target[1] - pose[1]
        alpha = wrap_angle(math.atan2(dy, dx) - pose[2])
        dist = max(math.hypot(dx, dy), 1e-6)

        remaining = _remaining_arc(path, s0)
        rotate_threshold = math.pi / 2.0
        if cfg.rotate_in_place_rad > 0.0:
            rotate_threshold = min(rotate_threshold, float(cfg.rotate_in_place_rad))
        if cfg.capture_radius_m > 0.0 and remaining <= cfg.capture_radius_m:
            # exact stop, no ramp: the policy brakes better than any slew through 0-0.5 m/s (session 14)
            self._last_speed = 0.0
            return self._emit({**ZERO_COMMAND}, dt)
        if abs(alpha) > rotate_threshold:
            # Pure pursuit's curvature term 2*v*sin(alpha)/dist vanishes at alpha=pi, i.e. a target directly
            # behind commands full speed and almost no yaw: the robot drives away in a huge loop instead of
            # turning round (measured on the scene tour: 14 m travelled away from the next goal). Turn in place.
            v = 0.0
            wz = math.copysign(cfg.max_wz, alpha)
        else:
            speed_factor = min(1.0, math.hypot(goal[0] - pose[0], goal[1] - pose[1]) / cfg.slow_radius_m)
            speed_factor *= max(cfg.min_speed_factor, 1.0 - abs(alpha) / cfg.turn_slowdown_rad)
            v = cfg.max_vx * max(0.0, min(1.0, speed_factor))
            wz = 2.0 * v * math.sin(alpha) / dist
            wz = max(-cfg.max_wz, min(cfg.max_wz, wz))
            # step commands: a moving command is never slower than the policy's trained minimum
            if cfg.min_command_speed_m_s > 0.0 and 0.0 < v < cfg.min_command_speed_m_s:
                v = float(cfg.min_command_speed_m_s)
        if cfg.cross_track_gain > 0.0:
            wz += cfg.cross_track_gain * _cross_track(path, s0, pose)
            wz = max(-cfg.max_wz, min(cfg.max_wz, wz))
        self._last_speed = v
        return self._emit({**ZERO_COMMAND, "vx": v, "wz": wz}, dt)

    def _emit(self, command: dict, dt: float) -> dict:
        if self.limiter is None:
            return dict(command)
        return self.limiter.apply(command, dt)
