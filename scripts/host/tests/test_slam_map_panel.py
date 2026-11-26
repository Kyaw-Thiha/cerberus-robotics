"""The 06 map panel: the map must grow, both trajectories must be drawn, and the ATE wording must be exact.

Drawn from the same arrays the scorer measured, so what the clip shows and what the numbers say cannot drift apart.
"""

from __future__ import annotations

import numpy as np
import slam_map_panel as panel


def square_hits(n_scans: int = 4, per_scan: int = 200) -> np.ndarray:
    """World-frame hits on a 4 x 3 m rectangle outline, one batch per scan."""
    rng = np.random.default_rng(0)
    xs = rng.uniform(0.0, 4.0, per_scan)
    ys = np.where(rng.random(per_scan) < 0.5, 0.0, 3.0)
    frame = np.stack([xs, ys, np.full(per_scan, 0.4)], axis=1)
    return np.tile(frame, (n_scans, 1, 1))


def test_labels_name_the_backend_the_data_and_the_ate():
    lines = panel.frame_labels(3, 12.34, 0.123)
    assert lines[0].startswith("KISS-ICP") and "simulator LiDAR" in lines[0] and "one run" in lines[0]
    assert "0.123 m" in lines[2]
    assert lines[3] == "t = 12.3 s"
    assert panel.frame_labels(0, 0.0, None)[2].startswith("t = "), "no ATE means no ATE line"


def test_bounds_cover_the_map_and_both_trajectories():
    hits = square_hits()
    gt = np.array([[0.0, 0.0], [4.0, 3.0]])
    est = np.array([[-0.2, 0.1], [4.2, 2.9]])
    xmin, xmax, ymin, ymax = panel.fit_bounds(hits, gt, est)
    assert xmin < -0.2 and xmax > 4.2 and ymin < 0.0 and ymax > 3.0


def test_projector_keeps_one_scale_and_puts_up_as_up():
    projector = panel.Projector((0.0, 4.0, 0.0, 3.0), (960, 1080))
    low = projector(np.array([[2.0, 1.0]]))[0]
    high = projector(np.array([[2.0, 2.0]]))[0]
    assert high[1] < low[1], "+y must move up the image"
    right = projector(np.array([[3.0, 1.5]]))[0]
    assert right[0] > low[0]


def test_the_map_grows_and_the_frames_differ():
    hits = square_hits(n_scans=4)
    t = np.arange(len(hits)) * 0.1
    gt = np.stack([np.linspace(0.0, 3.0, len(hits)), np.linspace(0.0, 2.0, len(hits))], axis=1)
    est = gt + 0.05
    frames = panel.render_frames(hits, gt, est, t, size=(480, 540), ate_m=0.05)
    assert len(frames) == 4
    assert frames[0].shape == (540, 480, 3)
    map_pixels = [(frame != panel.BACKGROUND).any(axis=2).sum() for frame in frames]
    assert map_pixels == sorted(map_pixels), "the accumulated map must not shrink"
    assert map_pixels[-1] > map_pixels[0], "the last frame must show more map than the first"
    assert not np.array_equal(frames[0], frames[-1])


def test_only_every_nth_scan_can_be_drawn():
    hits = square_hits(n_scans=6)
    t = np.arange(6) * 0.1
    gt = np.stack([np.linspace(0, 1, 6), np.zeros(6)], axis=1)
    frames = panel.render_frames(hits, gt, gt, t, size=(320, 360), every=3)
    assert len(frames) == 2
