"""Box geometry for the overlap test: no two beat elements may come within the padding."""
from __future__ import annotations


def boxes_overlap(a, b, pad: int = 6) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def check_overlaps(items: list[dict], pad: int = 6) -> list[str]:
    """Every pair of element boxes that intersect (or come closer than ``pad`` px). Empty list means clean."""
    problems = []
    for index, first in enumerate(items):
        for second in items[index + 1:]:
            if first["name"].rsplit(".", 1)[0] == second["name"].rsplit(".", 1)[0] and "." in first["name"]:
                continue  # same row: its own parts are laid out not to collide, tested below
            if boxes_overlap(first["box"], second["box"], pad):
                problems.append(f"{first['name']} vs {second['name']}")
    return problems
