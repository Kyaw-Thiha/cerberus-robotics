"""Residue test: synthetic images, including a frame that must be flagged."""
import numpy as np

from showcase.engine.qa.residue import THRESHOLD, diff_images


def test_identical_frames_pass():
    frame = np.full((1080, 960), 40.0, dtype=float)
    assert diff_images(frame, frame) == 0.0


def test_beat_text_left_behind_fails():
    panel = np.full((1080, 960), 20.0, dtype=float)
    residue = panel.copy()
    residue[300:360, 150:700] = 200.0   # a keyword row that came back
    assert diff_images(residue, panel) > THRESHOLD


def test_shape_mismatch_is_a_failure():
    assert diff_images(np.zeros((10, 10)), np.zeros((10, 11))) == 255.0
