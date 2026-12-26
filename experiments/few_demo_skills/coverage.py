"""Coverage maps of counted box tries over the skill area cells."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from policy.manipulation.demo_collection import coverage
from experiments.few_demo_skills import scene_lists


def skill_coverage(skill: str, results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Map cell -> counts/rates and a text grid marking empty and failing cells."""
    cells = [(c["row"], c["col"]) for c in scene_lists.area_cells(skill)]
    table = coverage.coverage_map(cells, results)
    return {
        "skill": skill,
        "cells": table,
        "grid": coverage.mark_grid(cells, table, scene_lists.GRID_ROWS, scene_lists.GRID_COLS),
        "text": coverage.render_text(cells, table, scene_lists.GRID_ROWS, scene_lists.GRID_COLS),
    }
