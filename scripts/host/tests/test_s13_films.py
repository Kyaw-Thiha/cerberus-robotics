"""The s13 film builder: only present clips become chapters, the stack strip is drawn, NOTES stays honest."""

from __future__ import annotations

import numpy as np
from PIL import Image

from scripts.host import s13_films


def test_a_missing_clip_is_not_a_chapter(tmp_path):
    # a zero-byte file has no duration, and a missing one does not exist: neither may become a chapter
    (tmp_path / "02_adapted_chase_map.mp4").write_bytes(b"")
    spec = s13_films.chapter_manifest(tmp_path, s13_films.SHORT, tmp_path, "t", "s")
    assert spec["chapters"] == []


def test_the_stack_strip_is_a_lower_third_with_the_module_highlighted(tmp_path):
    out = s13_films.stack_strip("SLAM", "caption text", tmp_path / "lt.png")
    with Image.open(out) as image:
        assert image.size == (s13_films.WIDTH, s13_films.LOWER_H)
        rgb = np.asarray(image.convert("RGB"))
    # the highlight colour (212, 120, 42) appears on exactly one chip
    hot = (np.abs(rgb.astype(int) - np.array([212, 120, 42])).sum(axis=2) < 12)
    assert hot.sum() > 500
    # the caption row is not empty
    assert rgb[s13_films.LOWER_H - 40:, :, :].std() > 1.0


def test_notes_never_claim_a_missing_chapter(tmp_path):
    notes = s13_films.write_notes(tmp_path, ["02_adapted_chase_map"], ["06_slam_map_building"], {})
    text = notes.read_text()
    assert "06_slam_map_building" in text and "left out" in text.lower()
    assert f"python3 scripts/host/s13_films.py --folder {tmp_path}" in text
