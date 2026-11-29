"""Scene compiler: turn a raw scene dataset scene into a validated, cached package a robot can be driven in.

The problem this solves, in one sentence: a raw GRScenes scene gives geometry and materials, and nothing else the
planner, the sensors or physics need -- so every session rebuilt the same derived files by hand, one scene at a time,
rediscovering the same failures (session 16: a 51.7 M-triangle retail floor was OOM-killed because the whole render
geometry was used as the ray-caster target and the physics collider).

Stages, in order (see ``docs/scene_compiler.md``)::

    fetch_check -> inspect -> materials -> band_geometry -> proxies -> occupancy -> doors_rooms
                -> lighting (GPU) -> validate -> smoke (GPU) -> tour_candidates -> report

Tier 1 is everything up to ``validate`` plus ``tour_candidates``; it needs only USD file access (``pxr``/``usd-core``),
no simulator, so all 99 GRScenes scenes can be compiled on a CPU box. Tier 2 adds the two Isaac-dependent stages.

Nothing here imports ``pxr``, ``numpy`` or Isaac Lab at module level: the CLI must run before the Isaac app exists
(importing ``pxr`` first breaks ``omni.usd``), and ``types``/``cache`` must stay importable by the world backend.
"""

from __future__ import annotations

COMPILER_VERSION = "1.0.0"
"""Bumped whenever a stage's output could change for the same inputs; part of every cache key."""

PACKAGE_SCHEMA_VERSION = 1
"""Version of the package layout (file names, manifest keys) that ``plain_usd_backend`` reads."""
