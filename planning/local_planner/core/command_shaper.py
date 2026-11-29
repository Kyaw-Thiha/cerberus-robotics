"""Capability command shaper: the last stage before the robot, valid after ANY controller (ours or Nav2's).

Rules, all from the capability config:
* a nonzero planar speed below ``min_nonzero_speed`` becomes 0 or the minimum, never a value in the gap. Which one is
  decided with hysteresis and a dwell time so a raw command hovering in the gap does not chatter;
* a command is never ramped through the gap: 0 <-> >= min jumps directly; a raw hard zero passes through at once;
* per-axis speeds are clipped to the capability maxima; backward motion is clipped to ``backward_range`` or zeroed;
* yaw is clipped to the drive limit while translating and the in-place limit when not, and zeroed if in-place
  rotation is not allowed.
"""

from __future__ import annotations

import math

from planning.interfaces.capabilities import Capabilities
from planning.interfaces.types import Cmd


class _Axis:
    """Per-axis gap logic for one signed planar speed."""

    def __init__(self, lo_gap: float, dwell_s: float):
        self.min, self.dwell = lo_gap, dwell_s
        self.out = 0.0
        self._since: float | None = None  # time the raw command entered the "wants to flip" side of the gap

    def reset(self) -> None:
        self.out, self._since = 0.0, None

    def step(self, raw: float, t: float, lo: float, hi: float) -> float:
        """``raw`` signed; ``lo``/``hi`` signed bounds of the allowed nonzero range (lo <= -min or hi >= min side)."""
        mag, sign = abs(raw), (1.0 if raw > 0 else -1.0)
        if mag == 0.0:
            self.reset()
            return 0.0
        if self.out != 0.0 and (self.out > 0) != (raw > 0):
            self.reset()  # direction reversal goes through a hard zero
        if mag >= self.min:
            self._since = None
            self.out = sign * min(mag, hi if sign > 0 else -lo)
            return self.out
        # raw is inside the forbidden gap
        upper_half = mag >= 0.5 * self.min
        wants_move = upper_half  # upper half of the gap asks for the minimum, lower half for zero
        moving = self.out != 0.0
        if wants_move == moving:
            self._since = None
            return self.out if moving else 0.0
        if self._since is None:
            self._since = t
        if t - self._since >= self.dwell:
            self._since = None
            self.out = sign * self.min if wants_move else 0.0
        return self.out


class CommandShaper:
    def __init__(self, caps: Capabilities, dwell_s: float):
        self.caps = caps
        self._vx = _Axis(caps.min_nonzero_speed, dwell_s)
        self._vy = _Axis(caps.min_nonzero_speed, dwell_s)

    def reset(self) -> None:
        self._vx.reset()
        self._vy.reset()

    def shape(self, cmd: Cmd, t: float) -> Cmd:
        c = self.caps
        vals = [cmd.vx, cmd.vy, cmd.wz]
        if not all(math.isfinite(v) for v in vals):
            self.reset()
            return Cmd(0.0, 0.0, 0.0)
        # backward: zero it, or clip into the allowed backward range
        if cmd.vx < 0 and not c.backward_allowed:
            vx_raw = 0.0
        else:
            vx_raw = cmd.vx
        if c.backward_allowed:
            b_lo, b_hi = c.backward_range
            lo = max(b_lo, -c.max_vx)
        else:
            b_lo, b_hi, lo = 0.0, 0.0, 0.0
        vx = self._vx.step(vx_raw, t, lo, c.max_vx)
        if vx < 0 and c.backward_allowed:
            vx = max(min(vx, b_hi), b_lo)
        vy = self._vy.step(cmd.vy, t, -c.max_vy, c.max_vy) if c.max_vy > 0 else self._zero_vy()
        translating = vx != 0.0 or vy != 0.0
        limit = c.yaw_rate_drive_max if translating else (c.yaw_rate_inplace_max if c.inplace_rotation_allowed else 0.0)
        wz = max(-limit, min(limit, cmd.wz))
        return Cmd(vx, vy, wz)

    def _zero_vy(self) -> float:
        self._vy.reset()
        return 0.0
