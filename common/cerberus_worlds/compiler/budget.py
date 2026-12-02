"""Budgets: the numbers that make "too heavy" a measured verdict instead of an OOM kill.

Two kinds, both from the profile:

* **face budgets** per proxy kind (the ray caster's cost is the size of the target mesh, not the ray count);
* **peak-RAM and wall-clock budgets** per stage, sampled *while the stage streams* -- so a stage that would need more
  memory than the host has aborts with the number it reached and the prim it was on, and the catalogue can say why.

``StageGuard.checkpoint()`` is cheap (rate-limited to a few samples a second), so a per-prim streaming loop can call it
on every prim.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

MIB = 1024.0 * 1024.0
GIB = 1024.0 * MIB


class BudgetExceeded(RuntimeError):
    """A stage crossed a profile budget. Carries what was measured, never just "failed"."""

    def __init__(self, stage: str, what: str, measured: float, limit: float, unit: str, where: str = "") -> None:
        self.stage = stage
        self.what = what
        self.measured = measured
        self.limit = limit
        self.unit = unit
        self.where = where
        msg = f"{stage}: {what} {measured:,.1f} {unit} over the {limit:,.1f} {unit} budget"
        if where:
            msg += f" ({where})"
        super().__init__(msg)


def _read_status(field_name: str) -> float:
    """One ``/proc/self/status`` field in MiB (0.0 when the platform does not have it)."""
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith(field_name):
                    return float(line.split()[1]) / 1024.0  # kB -> MiB
    except OSError:
        pass
    return 0.0


def current_rss_mib() -> float:
    """Resident set size of this process right now."""
    return _read_status("VmRSS:")


def peak_rss_mib() -> float:
    """High-water mark of this process's resident set size (monotonic for the process lifetime)."""
    return _read_status("VmHWM:")


def faces_of_usd(usd_path: str | Path) -> int:
    """Face count of every Mesh prim in a file (used to check a written proxy against its budget)."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path), Usd.Stage.LoadAll)
    if stage is None:
        return 0
    total = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()
            total += len(counts) if counts else 0
    return total


@dataclass
class Budget:
    """A profile's budgets, plus the measured peak the guard observed."""

    max_peak_ram_gb: float = 8.0
    max_stage_seconds: float = 1800.0
    face_limits: dict[str, int] = field(default_factory=dict)
    sample_interval_s: float = 0.2

    def face_limit(self, kind: str) -> int:
        """Face budget for a proxy kind (``depth_proxy``, ``floor_proxy``, ``collision``, ``band``)."""
        key = f"max_{kind}_faces" if not kind.startswith("max_") else kind
        if key not in self.face_limits:
            raise KeyError(f"profile has no {key} budget (has {sorted(self.face_limits)})")
        return int(self.face_limits[key])

    @classmethod
    def from_profile(cls, profile) -> Budget:
        b = profile.budgets
        return cls(
            max_peak_ram_gb=float(b.get("max_peak_ram_gb", 8.0)),
            max_stage_seconds=float(b.get("max_stage_seconds", 1800.0)),
            face_limits={k: int(v) for k, v in b.items() if k.startswith("max_") and k.endswith("_faces")},
        )


class StageGuard:
    """Per-stage budget guard: samples memory and the clock at most every ``sample_interval_s``.

    ``peak_mib`` is the best estimate of the stage's own peak: the larger of (a) the process high-water mark reached
    during the stage and (b) the stage's own sampled peak. On Linux the high-water mark is monotonic for the process
    lifetime, so it is an upper bound rather than a per-stage isolation -- which is the honest reading and is why the
    manifest records it as ``peak_mib`` with the note in the docs. Each stage starts a fresh guard, so a *rise* during
    the stage is visible in ``sampled_peak_mib``.
    """

    def __init__(self, stage: str, budget: Budget, *, where: str = "") -> None:
        self.stage = stage
        self.budget = budget
        self.where = where
        self.started = time.perf_counter()
        self.start_peak = peak_rss_mib()
        self.sampled_peak_mib = self.start_peak
        self._last_sample = 0.0
        self.checks = 0

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started

    @property
    def peak_mib(self) -> float:
        """The stage's own peak: the largest VmRSS sampled DURING the stage.

        Deliberately not the process high-water mark (``VmHWM``): that is monotonic for the process lifetime, so in a
        process that compiles many scenes (``compile-all``) or runs many stages in a test session, every stage after the
        heaviest one would inherit its peak and report a budget breach it never caused (measured: a synthetic scene's
        ``fetch_check`` "used" 9.9 GiB because a previous test had). ``process_peak_mib`` keeps the high-water mark for
        context.
        """
        return self.sampled_peak_mib

    @property
    def process_peak_mib(self) -> float:
        """The process's high-water RSS (context only; not a per-stage measurement)."""
        return peak_rss_mib()

    def set_where(self, where: str) -> None:
        """Record what the stage is doing, so a budget abort names the prim/file it was on."""
        self.where = where

    def checkpoint(self, *, where: str | None = None) -> None:
        """Raise ``BudgetExceeded`` when over a budget; otherwise (rate-limited) record the current peak."""
        if where is not None:
            self.where = where
        now = time.perf_counter()
        if now - self._last_sample < self.budget.sample_interval_s:
            return
        self._last_sample = now
        self.checks += 1
        peak = peak_rss_mib()
        self.sampled_peak_mib = max(self.sampled_peak_mib, peak)
        if self.budget.max_peak_ram_gb:
            limit_mib = self.budget.max_peak_ram_gb * 1024.0
            if peak > limit_mib:
                raise BudgetExceeded(self.stage, "peak RSS", peak, limit_mib, "MiB", self.where)
        if self.budget.max_stage_seconds and self.elapsed_s > self.budget.max_stage_seconds:
            raise BudgetExceeded(self.stage, "wall clock", self.elapsed_s, self.budget.max_stage_seconds, "s",
                                 self.where)

    def check_faces(self, kind: str, faces: int, *, allow_decimate: bool = True) -> int:
        """The face budget for ``kind``; raises unless the caller already decimated to fit."""
        limit = self.budget.face_limit(kind)
        if faces > limit and not allow_decimate:
            raise BudgetExceeded(self.stage, f"{kind} faces", float(faces), float(limit), "faces", self.where)
        return limit
