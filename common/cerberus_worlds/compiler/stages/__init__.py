"""The stages, in pipeline order, and the one-line contract each one implements.

A stage is a module with:

* ``NAME`` -- the stage's name (its cache key and its entry in the manifest);
* ``KIND`` -- ``"cpu"`` (Tier 1: needs only USD file access) or ``"gpu"`` (Tier 2: needs the Isaac app);
* ``NEEDS`` -- the stages it reads products from (their keys chain into this stage's cache key, so changing an upstream
  product invalidates everything downstream by itself);
* ``run(ctx)`` -- do the work, return a JSON-able dict (it becomes the stage's ``detail`` in the manifest). Raise to fail:
  the runner turns an exception into a recorded failure with its traceback, and a ``BudgetExceeded`` into a recorded
  budget verdict. A stage that cannot run in this environment returns ``{"status": "skipped", "reason": ...}`` instead of
  pretending to pass.

``stages/__init__.py`` imports nothing heavy on purpose: the runner imports each stage module lazily by name.
"""

from __future__ import annotations

STAGE_MODULES: tuple[str, ...] = (
    "fetch_check",
    "inspect",
    "materials",
    "band_geometry",
    "proxies",
    "occupancy",
    "doors_rooms",
    "articulation_audit",
    "lighting",
    "validate",
    "smoke",
    "tour_candidates",
    "report",
)

__all__ = ["STAGE_MODULES"]
