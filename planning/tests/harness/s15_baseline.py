"""The "s15-style" follower used for comparison: pure pursuit with a slewed speed, no ALIGN state, no stops, no
command shaper. Reproduces the measured Session 15 behaviour (creeping 0.15-0.45 m/s, ramping through speeds JEPLO was
never trained on). Harness comparison baseline only; it is deliberately not registered as a local planner.
"""

from __future__ import annotations

import math

from planning.interfaces.protocols import LocalOutput, LocalStatus
from planning.interfaces.types import Cmd, Pose2D, Route, wrap_angle

V_MAX = 0.45
V_MIN_CREEP = 0.15
ACCEL = 0.4          # m/s^2 slew
LOOKAHEAD = 0.6
YAW_GAIN = 1.5
YAW_MAX = 1.0
GOAL_TOL = 0.2


class SlewedFollower:
    stuck_events: list = []

    def __init__(self, dt: float = 0.02):
        self.dt = dt
        self.route: Route | None = None
        self.v = 0.0
        self._i = 1

    def reset(self, route: Route) -> None:
        self.route, self._i = route, 1

    def step(self, pose: Pose2D, t: float, clearance_m: float | None = None) -> LocalOutput:
        pts = [p.pose for p in self.route.poses]
        goal = pts[-1]
        if math.hypot(goal.x - pose.x, goal.y - pose.y) < GOAL_TOL:
            self.v = 0.0
            return LocalOutput(Cmd(), LocalStatus.DONE)
        while self._i < len(pts) - 1 and math.hypot(pts[self._i].x - pose.x, pts[self._i].y - pose.y) < LOOKAHEAD:
            self._i += 1
        tx, ty = pts[self._i].x, pts[self._i].y
        err = wrap_angle(math.atan2(ty - pose.y, tx - pose.x) - pose.yaw)
        target = max(V_MIN_CREEP, V_MAX * (1.0 - min(1.0, abs(err) / math.radians(60.0))))
        dist_goal = math.hypot(goal.x - pose.x, goal.y - pose.y)
        target = min(target, max(V_MIN_CREEP, 0.8 * dist_goal))
        self.v += max(-ACCEL * self.dt, min(ACCEL * self.dt, target - self.v))
        wz = max(-YAW_MAX, min(YAW_MAX, YAW_GAIN * err))
        return LocalOutput(Cmd(self.v, 0.0, wz), LocalStatus.DRIVE)
