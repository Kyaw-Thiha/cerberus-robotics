"""FollowerChain: follower + stuck recovery + command shaper behind the LocalPlanner protocol."""

from __future__ import annotations

from planning.interfaces.capabilities import Capabilities
from planning.interfaces.protocols import LocalOutput, LocalStatus
from planning.interfaces.types import Cmd, Pose2D, Route
from planning.local_planner.core.command_shaper import CommandShaper
from planning.local_planner.core.follower import Follower
from planning.local_planner.core.stuck_recovery import StuckParams, StuckRecovery


class FollowerChain:
    name = "follower"

    def __init__(self, caps: Capabilities, params: dict):
        self.caps = caps
        self.follower = Follower(caps, params)
        s = params["stuck"]
        self.recovery = StuckRecovery(caps, StuckParams(float(s["window_s"]), float(s["min_progress_m"]),
                                                        float(s["backup_s"]), float(s["rotate_s"]), int(s["max_failures"])))
        self.shaper = CommandShaper(caps, float(params["shaper"]["dwell_s"]))
        self._failed = False
        self._recovering = False

    @property
    def stuck_events(self) -> list[str]:
        return self.recovery.events

    def reset(self, route: Route) -> None:
        self.follower.reset(route)
        self.recovery.reset_route()
        self._recovering = False

    def step(self, pose: Pose2D, t: float, clearance_m: float | None = None) -> LocalOutput:
        if self._failed:
            return LocalOutput(Cmd(), LocalStatus.FAILED, False, "stuck recovery exhausted")
        moving = self.follower.status in (LocalStatus.ALIGN, LocalStatus.DRIVE)
        rec = self.recovery.update(t, pose, moving and not self._recovering)
        if rec.failed:
            self._failed = True
            self.shaper.reset()
            return LocalOutput(Cmd(), LocalStatus.FAILED, False, "stuck recovery exhausted")
        if rec.cmd is not None:
            self._recovering = not rec.replan
            return LocalOutput(self.shaper.shape(rec.cmd, t), LocalStatus.RECOVER, rec.replan,
                               "recovering" if not rec.replan else "replan requested")
        raw, status, note = self.follower.step(pose, t, clearance_m)
        if status == LocalStatus.STOP:
            self.recovery.note_progress() if note in ("stop pose reached", "arrived at goal") else None
        return LocalOutput(self.shaper.shape(raw, t), status, False, note)
