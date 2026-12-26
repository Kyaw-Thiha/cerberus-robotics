"""Coverage map tool: counts successes per area cell and marks empty or failure cells."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def coverage_map(cells: Sequence[Any], results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate ``{cell, success}`` records; cells with no records are marked empty."""
    counts = {cell: 0 for cell in cells}
    successes = {cell: 0 for cell in cells}
    for row in results:
        cell = row["cell"]
        if cell not in counts:
            raise KeyError(f"result references unknown cell {cell!r}")
        counts[cell] += 1
        successes[cell] += 1 if bool(row["success"]) else 0
    out = {}
    for cell in cells:
        n = counts[cell]
        k = successes[cell]
        out[cell] = {
            "n": n,
            "successes": k,
            "rate": (k / n) if n else None,
            "empty": n == 0,
            "has_failure": n > 0 and k < n,
        }
    return out


def mark_grid(cells: Sequence[Any], table: Mapping[Any, Mapping[str, Any]], rows: int, cols: int) -> list[list[str]]:
    """Grid of markers: ``..`` empty, ``!!`` any failure, ``ok`` all succeeded."""
    grid = [[".." for _ in range(cols)] for _ in range(rows)]
    for cell in cells:
        row, col = cell
        entry = table[cell]
        if entry["empty"]:
            mark = ".."
        elif entry["has_failure"]:
            mark = "!!"
        else:
            mark = "ok"
        grid[int(row)][int(col)] = mark
    return grid


def render_text(cells: Sequence[Any], table: Mapping[Any, Mapping[str, Any]], rows: int, cols: int) -> str:
    grid = mark_grid(cells, table, rows, cols)
    lines = [" ".join(row) for row in grid]
    lines.append("legend: ok all succeeded, !! has failures, .. empty cell")
    return "\n".join(lines)
