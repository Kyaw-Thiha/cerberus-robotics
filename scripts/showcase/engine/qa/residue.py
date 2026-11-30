"""Beat-residue check: after a beat has dissolved, the right half must be the panel, not the beat card.

Each chapter was assembled from a right-half video kept in ``_work/<stem>_right_fit.mp4``; the chapter's right half is
cropped back out at instants after the dissolve and compared against that panel. A beat that reappeared (or text that
came back) shows up as a large mean absolute difference.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..compose import sh

THRESHOLD = 4.0  # mean absolute difference out of 255


def frame_gray(path: Path, t: float, crop: str | None = None) -> np.ndarray:
    out = path.parent / f"_resid_{path.stem}_{t:.2f}.png"
    vf = f"{crop}," if crop else ""
    sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-vf", f"{vf}format=gray",
        "-frames:v", "1", out])
    data = np.asarray(Image.open(out).convert("L"), dtype=float)
    out.unlink(missing_ok=True)
    return data


def diff_images(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two grayscale arrays (255.0 when the shapes differ)."""
    if a.shape != b.shape:
        return 255.0
    return float(np.abs(a.astype(float) - b.astype(float)).mean())


def compare(chapter_file: Path, panel_file: Path, hold: float, duration: float,
            offsets: tuple[float, ...] = (0.3, 1.0, 2.0)) -> float:
    diffs = []
    for offset in offsets:
        t = hold + 0.5 + offset
        if t >= duration - 0.1:
            continue
        got = frame_gray(chapter_file, t, "crop=960:1080:960:0")
        want = frame_gray(panel_file, t, None)
        diffs.append(diff_images(got, want))
    return max(diffs) if diffs else 0.0


def check_residue(folder: Path, chapters: list[dict] | None = None) -> list[dict]:
    """Rows for every beat chapter found in the folder's chapters.json (or the given list)."""
    import json

    folder = Path(folder)
    if chapters is None:
        chapters = json.loads((folder / "chapters.json").read_text())
    rows = []
    for chapter in chapters:
        stem = chapter.get("stem", "")
        beat = chapter.get("beat") or ""
        if not beat:
            continue
        panel = folder / "_work" / f"{stem}_right_fit.mp4"
        chapter_file = folder / f"{stem}.mp4"
        if not panel.is_file() or not chapter_file.is_file():
            rows.append({"stem": stem, "fail": True, "max_diff": -1.0, "reason": "missing input"})
            continue
        worst = compare(chapter_file, panel, float(chapter.get("beat_hold_s") or 0.0),
                        float(chapter.get("duration_s") or chapter.get("duration") or 0.0))
        rows.append({"stem": stem, "max_diff": round(worst, 3), "fail": worst > THRESHOLD})
    return rows
