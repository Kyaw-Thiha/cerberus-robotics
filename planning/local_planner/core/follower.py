"""Route follower: ALIGN / DRIVE / STOP state machine with pure-pursuit steering.

Written for a policy that cannot track small speeds: while aligning the command is v = 0 with a yaw rate, while
driving the speed is a capability value (straight / tight / door), and a stop is a hard zero. No numbers live here;
thresholds come from ``params`` (configs/planning/default.yaml ``local``) and speeds from the capability config.

Route convention: ``poses[i].pose.yaw`` is the departure heading; a pose with ``stop_here`` is a hard stop (corners
and the goal), after which the follower aligns to the next leg before driving.
"""

from __future__ import annotations

import math

from planning.interfaces.capabilities import Capabilities
from planning.interfaces.protocols import LocalStatus
from planning.interfaces.types import Cmd, Pose2D, Route, wrap_angle


class Follower:
    def __init__(self, caps: Capabilities, params: dict):
        self.caps, self.p = caps, params
        self.align_enter = math.radians(float(params["align_enter_deg"]))
        self.align_exit = math.radians(float(params["align_exit_deg"]))
        if self.align_exit >= self.align_enter:
            raise ValueError("align_exit_deg must be below align_enter_deg (hysteresis)")
        self.route: Route | None = None
        self.status = LocalStatus.DONE
        self._i = 1
        self._hold_until = 0.0
        self._finished = False
        self.waypoints_reached = 0

    def reset(self, route: Route) -> None:
        self.route = route
        self._i = 1 if len(route) > 1 else 0
        self.status = LocalStatus.ALIGN
        self._hold_until = 0.0
        self._finished = len(route) <= 1
        if self._finished:
            self.status = LocalStatus.STOP

    # -- geometry -----------------------------------------------------------------------------
    def _leg(self):
        poses = self.route.poses
        a = poses[self._i - 1].pose
        b = poses[self._i].pose
        return a, b

    def _lookahead_point(self, pose: Pose2D) -> tuple[float, float]:
        """Point ``lookahead_m`` ahead along the route from the projection, never past the next stop pose."""
        poses = self.route.poses
        look = float(self.p["lookahead_m"])
        a, end = self._leg()
        dx, dy = end.x - a.x, end.y - a.y
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-9:
            return end.xy
        ux, uy = dx / seg_len, dy / seg_len
        s = max(0.0, (pose.x - a.x) * ux + (pose.y - a.y) * uy)
        if s + look <= seg_len or poses[self._i].stop_here or self._i + 1 >= len(poses):
            s_look = min(seg_len, s + look)
            return (a.x + ux * s_look, a.y + uy * s_look)
        nxt = poses[self._i + 1].pose  # non-stop waypoint: the lookahead runs on into the next leg
        rest = s + look - seg_len
        nl = math.hypot(nxt.x - end.x, nxt.y - end.y)
        f = min(1.0, rest / nl) if nl > 1e-9 else 0.0
        return (end.x + (nxt.x - end.x) * f, end.y + (nxt.y - end.y) * f)

    def _speed(self, clearance_m: float | None, door: bool) -> float:
        c = self.caps
        if door:
            return c.tight_speed
        if clearance_m is None:
            return c.straight_speed_range[0]
        if clearance_m < float(self.p["tight_clearance_m"]):
            return c.tight_speed
        if clearance_m < float(self.p["fast_clearance_m"]):
            return c.straight_speed_range[0]
        return c.straight_speed_range[1]

    def _align_cmd(self, err: float) -> Cmd:
        lim = self.caps.yaw_rate_inplace_max
        return Cmd(0.0, 0.0, max(-lim, min(lim, float(self.p["align_gain"]) * err)))

    # -- main step ----------------------------------------------------------------------------
    def step(self, pose: Pose2D, t: float, clearance_m: float | None = None) -> tuple[Cmd, LocalStatus, str]:
        if self.route is None or self.status == LocalStatus.DONE:
            return Cmd(), LocalStatus.DONE, ""
        poses = self.route.poses
        note = ""
        if self.status == LocalStatus.STOP:
            if t < self._hold_until:
                return Cmd(), LocalStatus.STOP, "hold"
            if self._finished:
                self.status = LocalStatus.DONE
                return Cmd(), LocalStatus.DONE, "route complete"
            self.status = LocalStatus.ALIGN
            note = "stop complete"

        while True:  # advance over reached waypoints (several can be passed in one tick)
            tgt = poses[self._i]
            a, b = self._leg()
            seg_len = math.hypot(b.x - a.x, b.y - a.y)
            proj = ((pose.x - a.x) * (b.x - a.x) + (pose.y - a.y) * (b.y - a.y)) / seg_len if seg_len > 1e-9 else 0.0
            dist = math.hypot(b.x - pose.x, b.y - pose.y)
            past = seg_len > 1e-9 and proj >= seg_len
            if tgt.stop_here:
                if dist <= self._stop_lead() or past:
                    return self._arrive(t)
                break
            if dist <= float(self.p["waypoint_tolerance_m"]) or past:
                self._i += 1
                self.waypoints_reached += 1
                continue
            break

        lx, ly = self._lookahead_point(pose)
        err = wrap_angle(math.atan2(ly - pose.y, lx - pose.x) - pose.yaw)
        if self.status == LocalStatus.ALIGN:
            if abs(err) <= self.align_exit:
                self.status = LocalStatus.DRIVE
                note = "aligned"
            else:
                return self._align_cmd(err), LocalStatus.ALIGN, note
        elif abs(err) > self.align_enter:
            self.status = LocalStatus.ALIGN
            return self._align_cmd(err), LocalStatus.ALIGN, "heading error above threshold"
        door = bool(poses[self._i].door_segment or poses[self._i - 1].door_segment)
        v = self._speed(clearance_m, door)
        lim = self.caps.yaw_rate_drive_max
        wz = max(-lim, min(lim, float(self.p["heading_gain"]) * err))
        self.status = LocalStatus.DRIVE
        return Cmd(v, 0.0, wz), LocalStatus.DRIVE, note

    def _stop_lead(self) -> float:
        """Distance before a stop pose at which the hard zero is issued: fixed lead plus the lag-induced coast."""
        c = self.caps
        return float(self.p["stop_lead_m"]) + c.min_nonzero_speed * c.response.lag_s

    def _arrive(self, t: float) -> tuple[Cmd, LocalStatus, str]:
        self.waypoints_reached += 1
        self._hold_until = t + float(self.p["stop_hold_s"])
        self.status = LocalStatus.STOP
        if self._i >= len(self.route.poses) - 1:
            self._finished = True
            return Cmd(), LocalStatus.STOP, "arrived at goal"
        self._i += 1
        return Cmd(), LocalStatus.STOP, "stop pose reached"
