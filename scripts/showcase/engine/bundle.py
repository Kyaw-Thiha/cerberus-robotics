"""The recording bundle the engine builds a film from.

A bundle is data only: chapter windows, panels, beats, source video paths, the copy and the style. The engine never
reads a simulator log; ``cerberus/readers.py`` turns tour logs, rooms/stops and flags into a bundle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Chapter:
    stem: str
    room: str
    panel: str
    source: Path            # the recorded render for this chapter's window
    start: float
    duration: float
    beat: str = ""
    hole: str = ""          # "place" segment for the floor plan, if the reader knows it
    film: tuple[str, ...] = ()
    raw: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Comparison:
    left: Chapter
    right: Chapter
    duration: float


@dataclass
class Bundle:
    chapters: dict[str, Chapter]
    films: dict[str, list[str]]
    copy: dict
    style_path: Path
    comparison: dict[str, Comparison] = field(default_factory=dict)
    hero: Path | None = None
    data_dir: Path | None = None
    plan: object | None = None             # FloorPlan for the room-card thumbnail
    panel_builder: object | None = None    # callable(chapter, duration, out) -> Path, supplied by the reader
    robot_at: object | None = None         # callable(chapter) -> (x, y) | None, supplied by the reader

    def chapter(self, stem: str) -> Chapter:
        return self.chapters[stem]


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
