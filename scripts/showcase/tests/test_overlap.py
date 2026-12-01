"""Overlap test: synthetic boxes, including a case that must fail."""
from showcase.engine.qa.overlap import boxes_overlap, check_overlaps


def item(name, box):
    return {"name": name, "box": box}


def test_far_apart_boxes_pass():
    items = [item("a", (0, 0, 100, 100)), item("b", (200, 0, 300, 100))]
    assert check_overlaps(items) == []


def test_touching_within_padding_fails():
    # 3 px apart, padding is 6: must be reported
    items = [item("a", (0, 0, 100, 100)), item("b", (103, 0, 200, 100))]
    assert check_overlaps(items)


def test_plain_overlap_fails():
    items = [item("a", (0, 0, 100, 100)), item("b", (50, 50, 150, 150))]
    assert boxes_overlap(items[0]["box"], items[1]["box"])


def test_beats_from_the_shipped_copy_have_no_overlaps():
    from pathlib import Path

    from showcase.engine.beats import beat_layout
    from showcase.engine.style import Style

    root = Path(__file__).resolve().parents[1]
    style = Style(root / "cerberus" / "film_style.yaml")
    copy = __import__("yaml").safe_load((root / "cerberus" / "film_copy.yaml").read_text(encoding="utf-8"))
    for key in copy["beats"]:
        assert check_overlaps(beat_layout(style, copy, key)) == [], key
