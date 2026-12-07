"""Q4 ladder budget from box-create timestamps (PLAN.md section 5; CONTRACT 3.6).

The ladder session is capped at 2.5 h AND 2.7 USD, both counted from the box CREATE epoch. The clock is injectable
so the boundaries are unit-tested on the laptop: exactly 80 % and exactly 100 %, and the USD cap as the binding one
(2.7 / 1.086559 = 2.4849 h, so the money runs out before the hours).

No environment variable and no shared state is involved: the driver constructs one ``Budget`` and asks it before
every launch and before every relaunch of a crashed Kit process (a crash chain costs its real seconds).
"""

from __future__ import annotations

import time

# PLAN section 5 (Kevin's numbers). Constants so a change is visible in review.
LADDER_CAP_H = 2.5
LADDER_CAP_USD = 2.7
PRICE_USD_H = 1.086559
WARN_FRACTION = 0.8


class Budget:
    """Elapsed/remainder for one ladder session. Pure arithmetic over an injected clock."""

    def __init__(self, session_start_epoch: float, cap_h: float = LADDER_CAP_H,
                 cap_usd: float = LADDER_CAP_USD, price_usd_h: float = PRICE_USD_H,
                 clock=time.time):
        self.start = float(session_start_epoch)
        self.cap_h = float(cap_h)
        self.cap_usd = float(cap_usd)
        self.price = float(price_usd_h)
        self._clock = clock

    # --- measurements ----------------------------------------------------------------------------------------
    def elapsed_h(self) -> float:
        return max(0.0, (self._clock() - self.start) / 3600.0)

    def spent_usd(self) -> float:
        return self.elapsed_h() * self.price

    def fraction_of_hours(self) -> float:
        return self.elapsed_h() / self.cap_h if self.cap_h > 0 else 1.0

    def fraction_of_usd(self) -> float:
        return self.spent_usd() / self.cap_usd if self.cap_usd > 0 else 1.0

    def fraction_used(self) -> float:
        """The larger of the two fractions: whichever cap binds first."""
        return max(self.fraction_of_hours(), self.fraction_of_usd())

    def remaining_h(self) -> float:
        return max(0.0, self.cap_h - self.elapsed_h())

    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd())

    # --- gates -----------------------------------------------------------------------------------------------
    def at_80_percent(self) -> bool:
        return self.fraction_used() >= WARN_FRACTION

    def exhausted(self) -> bool:
        return self.elapsed_h() >= self.cap_h or self.spent_usd() >= self.cap_usd

    def can_start(self, est_h: float = 0.0, est_usd: float | None = None) -> bool:
        """True when the next launch (``est_h`` hours, default cost in USD) still fits under both caps."""
        if self.exhausted():
            return False
        need_usd = self.price * float(est_h) if est_usd is None else float(est_usd)
        return self.remaining_h() >= float(est_h) and self.remaining_usd() >= need_usd

    def describe(self) -> str:
        return (f"{self.elapsed_h():.3f} h / {self.cap_h:.3f} h, ${self.spent_usd():.3f} / ${self.cap_usd:.2f} "
                f"({self.fraction_used() * 100:.0f} % of the tighter cap)")

    def doc(self) -> dict:
        return {
            "started_epoch": self.start,
            "cap_h": self.cap_h,
            "cap_usd": self.cap_usd,
            "price_usd_h": self.price,
            "elapsed_h": round(self.elapsed_h(), 4),
            "spent_usd": round(self.spent_usd(), 4),
            "remaining_h": round(self.remaining_h(), 4),
            "remaining_usd": round(self.remaining_usd(), 4),
            "fraction_used": round(self.fraction_used(), 4),
            "at_80_percent": self.at_80_percent(),
            "exhausted": self.exhausted(),
            "binding": ("usd" if self.fraction_of_usd() >= self.fraction_of_hours() else "hours"),
        }
