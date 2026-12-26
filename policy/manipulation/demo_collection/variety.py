"""Variety generator for demo scenes (pure numpy). Nothing is recorded here.

Each episode draws its cell on the test-area grid (the scene list supplies the cells and
the cell layout sampler), a robot start within 10 cm and 15 degrees, and simulator-only
variation: weight, friction, mild light and table colour, and a small hand push in a third
of episodes. The script-facing layout never contains the object's weight.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

VARIETY_SIZES: tuple[int, ...] = (25, 50, 100, 200)
WEIGHT_KG_RANGE = (0.05, 0.6)
FRICTION_RANGE = (0.5, 1.2)
LIGHT_INTENSITY_RANGE = (0.9, 1.1)
TABLE_COLOUR_BASE = (0.55, 0.50, 0.45)
TABLE_COLOUR_JITTER = 0.05
ROBOT_START_XY_RADIUS_M = 0.10
ROBOT_START_YAW_DEG = 15.0
HAND_PUSH_M_RANGE = (0.01, 0.03)
HAND_PUSH_EVERY = 3  # one episode in three


def robot_start_offset(rng: np.random.Generator, nominal_xy: Sequence[float], nominal_yaw: float) -> tuple[list[float], float]:
    """Robot start within 10 cm (disc) and 15 degrees of nominal."""
    radius = ROBOT_START_XY_RADIUS_M * np.sqrt(float(rng.uniform(0.0, 1.0)))
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    xy = [float(nominal_xy[0]) + radius * np.cos(angle), float(nominal_xy[1]) + radius * np.sin(angle)]
    yaw = float(nominal_yaw) + float(np.radians(rng.uniform(-ROBOT_START_YAW_DEG, ROBOT_START_YAW_DEG)))
    return xy, yaw


def simulator_params(rng: np.random.Generator, episode_index: int) -> dict[str, Any]:
    """Simulator-side variation only; the script never receives these numbers."""
    push_m = np.zeros(3)
    if int(episode_index) % HAND_PUSH_EVERY == 0:
        direction = rng.normal(size=2)
        norm = float(np.linalg.norm(direction))
        direction = direction / max(norm, 1e-12)
        push_m[:2] = direction * float(rng.uniform(*HAND_PUSH_M_RANGE))
    colour = [float(c + rng.uniform(-TABLE_COLOUR_JITTER, TABLE_COLOUR_JITTER)) for c in TABLE_COLOUR_BASE]
    return {
        "mass_kg": float(rng.uniform(*WEIGHT_KG_RANGE)),
        "friction": float(rng.uniform(*FRICTION_RANGE)),
        "light_intensity": float(rng.uniform(*LIGHT_INTENSITY_RANGE)),
        "table_colour_rgb": colour,
        "hand_push_m": push_m.tolist(),
    }


def generate_scenes(
    skill: str,
    cells: Sequence[Any],
    layout_sampler: Callable[[Any, np.random.Generator], dict[str, Any]],
    *,
    sizes: Sequence[int] = VARIETY_SIZES,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Nested 25/50/100/200 sets; every prefix of 25 adds one sample in each cell."""
    cells = list(cells)
    if not cells:
        raise ValueError("cells must not be empty")
    max_n = max(int(s) for s in sizes)
    if max_n % len(cells) != 0:
        raise ValueError(f"largest set {max_n} is not a multiple of {len(cells)} cells")
    scenes: list[dict[str, Any]] = []
    for index in range(max_n):
        cell = cells[index % len(cells)]
        level = index // len(cells)
        rng = np.random.default_rng([int(seed), index, 17])
        layout = dict(layout_sampler(cell, rng))
        simulator = simulator_params(rng, index)
        layout.setdefault("skill", skill)
        layout["scene_id"] = f"{skill}_variety_{index:03d}"
        scenes.append(
            {
                "scene_id": str(layout["scene_id"]),
                "skill": str(skill),
                "cell": (int(cell["row"]), int(cell["col"])),
                "level": int(level),
                "layout": layout,
                "simulator": simulator,
            }
        )
    # Only the layout block is visible to a skill script; simulator carries the object's weight.
    for scene in scenes:
        if "mass_kg" in scene["layout"] or "weight" in scene["layout"]:
            raise ValueError("script-facing layout must not carry object weight")
    return {
        "skill": str(skill),
        "seed": int(seed),
        "cells": cells,
        "sizes": {int(n): scenes[: int(n)] for n in sizes},
        "scenes": scenes,
    }


def filter_solved_by_both_bodies(
    scenes: Sequence[Mapping[str, Any]],
    results_by_body: Mapping[str, Mapping[str, bool]],
) -> dict[str, Any]:
    """Keep a scene only when every given body solved it, reporting each body's own rate."""
    bodies = sorted(results_by_body)
    if not bodies:
        raise ValueError("results_by_body must name at least one body")
    kept = []
    for scene in scenes:
        sid = str(scene["scene_id"])
        if all(bool(results_by_body[b].get(sid, False)) for b in bodies):
            kept.append(scene)
    rates = {}
    for body in bodies:
        solved = sum(1 for scene in scenes if bool(results_by_body[body].get(str(scene["scene_id"]), False)))
        rates[body] = solved / len(scenes) if scenes else 0.0
    return {
        "kept": kept,
        "n_input": len(scenes),
        "n_kept": len(kept),
        "body_rates": rates,
    }
