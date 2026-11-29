"""Stuck detection and the explicit recovery sequence: stop, back up, rotate a little, request a global replan."""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field

from planning.interfaces.capabilities import Capabilities
from planning.interfaces.types import Cmd, Pose2D, wrap_angle

log = logging.getLogger("planning.stuck_recovery")


@dataclass
class StuckParams:
    window_s: float
    min_progress_m: float
    backup_s: float
    rotate_s: float
    max_failures: int
    stop_s: float = 0.3
    min_yaw_progress_rad: float = 0.15  # while aligning, turning counts as progress


@dataclass
class RecoveryOutput:
    cmd: Cmd | None = None            # None: not recovering, the follower's command stands
    replan: bool = False
    failed: bool = False
    events: list[str] = field(default_factory=list)


class StuckRecovery:
    def __init__(self, caps: Capabilities, params: StuckParams):
        self.caps, self.p = caps, params
        self.failures = 0
        self.events: list[str] = []
        self._hist: deque = deque()
        self._phase: str | None = None
        self._phase_t0 = 0.0
        self._turn_sign = 1.0

    def reset_route(self) -> None:
        self._hist.clear()
        self._phase = None

    def _emit(self, msg: str) -> None:
        self.events.append(msg)
        log.warning(msg)

    def update(self, t: float, pose: Pose2D, moving_state: bool) -> RecoveryOutput:
        """``moving_state``: the follower is commanding motion (DRIVE or ALIGN), so lack of progress means stuck."""
        out = RecoveryOutput()
        if self._phase is not None:
            return self._run_phase(t, out)
        if not moving_state:
            self._hist.clear()
            return out
        self._hist.append((t, pose.x, pose.y, pose.yaw))
        while self._hist and t - self._hist[0][0] > self.p.window_s:
            self._hist.popleft()
        t0, x0, y0, yaw0 = self._hist[0]
        if t - t0 >= self.p.window_s * 0.999:
            moved = math.hypot(pose.x - x0, pose.y - y0)
            turned = abs(wrap_angle(pose.yaw - yaw0))
            if moved < self.p.min_progress_m and turned < self.p.min_yaw_progress_rad:
                self.failures += 1
                self._emit(f"t={t:.2f}s STUCK: moved {moved:.3f} m, turned {turned:.2f} rad in {t - t0:.1f} s "
                           f"(failure {self.failures}/{self.p.max_failures}); stopping")
                self._hist.clear()
                if self.failures >= self.p.max_failures:
                    out.failed = True
                    out.cmd = Cmd()
                    self._emit(f"t={t:.2f}s STUCK: {self.failures} failures, reporting failure to the task level")
                    return out
                self._phase, self._phase_t0 = "stop", t
                self._turn_sign = -self._turn_sign
                out.cmd = Cmd()
        return out

    def note_progress(self) -> None:
        """Call when the follower reaches a waypoint: forgive earlier failures."""
        self.failures = 0

    def _run_phase(self, t: float, out: RecoveryOutput) -> RecoveryOutput:
        c = self.caps
        dt = t - self._phase_t0
        if self._phase == "stop":
            out.cmd = Cmd()
            if dt >= self.p.stop_s:
                self._phase, self._phase_t0 = ("backup", t) if c.backward_allowed else ("rotate", t)
                self._emit(f"t={t:.2f}s recovery: {'backing up' if c.backward_allowed else 'rotating (no backward allowed)'}")
        elif self._phase == "backup":
            out.cmd = Cmd(vx=c.backward_range[1] if c.backward_range[1] < 0 else -c.min_nonzero_speed)
            if dt >= self.p.backup_s:
                self._phase, self._phase_t0 = "rotate", t
                self._emit(f"t={t:.2f}s recovery: rotating a little")
        elif self._phase == "rotate":
            out.cmd = Cmd(wz=self._turn_sign * min(1.0, c.yaw_rate_inplace_max) if c.inplace_rotation_allowed else 0.0)
            if dt >= self.p.rotate_s:
                self._phase = None
                out.replan = True
                out.cmd = Cmd()
                self._emit(f"t={t:.2f}s recovery: requesting a global replan")
        return out
