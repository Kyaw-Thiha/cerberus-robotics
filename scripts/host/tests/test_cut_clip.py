"""The cutter must keep the requested window's duration (output-side seek, not a keyframe guess)."""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

import cut_clip


def make_clip(path: Path) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(20):
        frame = np.full((120, 160, 3), i * 8 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_cut_keeps_the_requested_duration(tmp_path):
    src = make_clip(tmp_path / "m.mp4")
    out = tmp_path / "cut.mp4"
    assert cut_clip.main(["--clip", str(src), "--start", "0.5", "--end", "1.5", "--out", str(out)]) == 0
    info = cut_clip.probe(out)
    assert abs(info["duration_s"] - 1.0) < 0.15
    assert info["frames"] >= 9
