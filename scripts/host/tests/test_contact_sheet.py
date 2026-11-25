"""The contact sheet must contain the first and last frame plus at least ten labelled samples."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import contact_sheet


def make_clip(path: Path, seconds: float = 2.0, fps: int = 10) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(int(seconds * fps)):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:] = (40 + i * 5 % 200, 90, 140)
        cv2.putText(frame, str(i), (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


def test_sheet_has_first_last_and_at_least_twelve_frames(tmp_path):
    clip = make_clip(tmp_path / "c.mp4")
    out = tmp_path / "sheet.png"
    assert contact_sheet.main(["--clip", str(clip), "--out", str(out), "--frames", "12",
                               "--keep-frames", str(tmp_path / "frames")]) == 0
    assert out.is_file()
    image = Image.open(out)
    assert image.width >= 480
    frames = sorted((tmp_path / "frames").glob("*.png"))
    assert len(frames) >= 12
    times = [float(p.stem.split("_")[-1]) for p in frames]
    assert min(times) == 0.0
    assert max(times) >= 1.9
