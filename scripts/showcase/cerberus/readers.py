"""Cerberus-side readers: turn the recorder artefacts into the engine's recording bundle.

The engine (``showcase.engine``) knows nothing about tours, Isaac, `tour.npz` or `plan_s16.json`. This module is the
only place that does: it reads the footage plan, the recorded renders, the logs (for the robot dot on the floor plan)
and the place grid, and hands the engine one documented bundle:

    Bundle(chapters, films, copy, style_path, comparison, hero, data_dir, plan, panel_builder, robot_at)

``panel_builder`` renders a data panel from a tour log with ``scripts/render_data_panel.py``; ``robot_at`` returns the
robot position at a chapter's start for the room-card thumbnail. An empty implementation of both is all a bundle needs
(the demo does exactly that).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from ..engine.bundle import Bundle, Chapter, Comparison
from ..engine.cards import FloorPlan

REPO = Path(__file__).resolve().parents[3]
PACKAGE = Path(__file__).resolve().parent
DEFAULT_PLAN = REPO / "configs" / "films" / "film_plan_s17b.yaml"
DEFAULT_COPY = PACKAGE / "film_copy.yaml"
DEFAULT_STYLE = PACKAGE / "film_style.yaml"


def _chapter(entry: dict, data_dir: Path) -> Chapter:
    stem = entry["stem"]
    route = entry.get("route", "")
    if entry["panel"] == "slam":
        source = data_dir / "_clips" / "06_slam_map_building.mp4"
    else:
        source = data_dir / route / f"{route}.mp4"
    return Chapter(stem=stem, room=entry["room"], panel=entry["panel"], source=source,
                   start=float(entry["start"]), duration=float(entry["duration"]),
                   beat=entry.get("beat", ""), hole=entry.get("hole", ""),
                   film=tuple(entry.get("films") or ()), raw=entry)


def robot_at(data_dir: Path, route: str, t: float) -> tuple[float, float] | None:
    npz = data_dir / route / "tour.npz"
    if not npz.is_file():
        return None
    log = np.load(npz, allow_pickle=True)
    times = np.asarray(log["t"], dtype=float)
    index = int(np.argmin(np.abs(times - t)))
    pos = np.asarray(log["root_pos"], dtype=float)[index]
    return float(pos[0]), float(pos[1])


def panel_builder(data_dir: Path, copy: dict, fps: int = 25):
    """Return a callable that renders one data panel from the chapter's own tour log."""

    def build(chapter: Chapter, duration: float, out: Path) -> Path:
        tour = data_dir / chapter.raw["route"]
        cmd = [sys.executable, REPO / "scripts" / "render_data_panel.py",
               "--log", tour / "tour.npz", "--panel", chapter.panel,
               "--width", 960, "--height", 1080, "--fps", fps,
               "--start", f"{chapter.start:.3f}", "--duration", f"{duration:.3f}",
               "--caption", copy["panel_captions"].get(chapter.panel, ""),
               "--rooms", data_dir / "stops.json", "--out", out]
        if chapter.panel == "footprint":
            cmd += ["--footprint", "0.604,0.324", "--door-zones", tour / "plan_s16.json"]
        if chapter.panel == "gait":
            cmd += ["--gait-window", f"{duration + 1.0:.1f}"]
        env = {**__import__("os").environ}
        env["PYTHONPATH"] = str(REPO) + (__import__("os").pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True, env=env)
        return out

    return build


def load_bundle(plan_path: Path | str = DEFAULT_PLAN, data_dir: Path | str | None = None,
                copy_path: Path | str = DEFAULT_COPY, style_path: Path | str = DEFAULT_STYLE) -> Bundle:
    plan = yaml.safe_load(Path(plan_path).read_text(encoding="utf-8"))
    copy = yaml.safe_load(Path(copy_path).read_text(encoding="utf-8"))
    data = Path(data_dir) if data_dir else REPO / "outputs" / "scratch" / "s17f2" / "r2data"
    chapters = {}
    for entry in plan["chapters"]:
        chapter = _chapter(entry, data)
        chapters[chapter.stem] = chapter
    comparison = {}
    for key in ("short", "extended"):
        spec = plan["comparison"][key]
        left_route = plan["comparison"]["left_route"]
        right_route = plan["comparison"]["right_route"]
        comparison[key] = Comparison(
            left=Chapter(stem=f"cmp_{key}_left", room="", panel="", source=data / left_route / f"{left_route}.mp4",
                         start=float(spec["left"]["start"]), duration=float(spec["left"]["duration"])),
            right=Chapter(stem=f"cmp_{key}_right", room="", panel="", source=data / right_route / f"{right_route}.mp4",
                          start=float(spec["right"]["start"]), duration=float(spec["right"]["duration"])),
            duration=float(spec["left"]["duration"]))
    floor_plan = None
    grid = data / "place_grid.npz"
    if grid.is_file():
        floor_plan = FloorPlan(grid)
    return Bundle(chapters=chapters, films={k: list(v["order"]) for k, v in plan["films"].items()}, copy=copy,
                  style_path=Path(style_path), comparison=comparison,
                  hero=data / "_clips" / "title_hero.mp4", data_dir=data, plan=floor_plan,
                  panel_builder=panel_builder(data, copy),
                  robot_at=lambda chapter: robot_at(data, chapter.raw.get("route", ""), chapter.start))


def flags_windows(flags_path: Path | str) -> dict[str, list[tuple[float, float]]]:
    """Read D's flags.json into {clip: [(t0, t1)]}; an empty dict if the file is absent."""
    path = Path(flags_path)
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    out = {}
    for clip, flags in (data.get("clips") or {}).items():
        out[clip] = [(float(f["t_start_s"]), float(f["t_end_s"])) for f in flags]
    return out
