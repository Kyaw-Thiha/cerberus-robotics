import math

import pytest

from common.cerberus_worlds import obstacle_course as oc


def test_course_has_every_element_with_the_required_heights():
    course = oc.build_course()
    names = [e.name for e in course.elements]
    assert names == ["box_low", "box_mid", "box_high", "ramp", "slalom", "gap"]
    assert course.element("box_low").boxes[0].height == pytest.approx(0.10)
    assert course.element("box_mid").boxes[0].height == pytest.approx(0.20)
    assert course.element("box_high").boxes[0].height == pytest.approx(0.30)


def test_no_box_exceeds_the_height_ceiling():
    for box in oc.build_course().boxes():
        assert box.height <= oc.MAX_BOX_HEIGHT_M + 1e-9


def test_a_taller_box_is_refused():
    with pytest.raises(ValueError):
        oc.single_box("too_tall", (0.0, 0.0), 0.0, 0.35)


def test_lanes_are_at_least_the_pitch_apart():
    course = oc.build_course()
    centres = [course.element(n).boxes[0].center_xy[0] for n in ("box_low", "box_mid", "box_high", "ramp")]
    steps = [b - a for a, b in zip(centres, centres[1:], strict=False)]
    assert all(s >= oc.LANE_PITCH_M - 1e-6 for s in steps)


def test_ramp_is_two_risers_with_treads_not_a_staircase():
    ramp = oc.build_course().element("ramp")
    heights = sorted({round(b.height, 3) for b in ramp.boxes})
    assert heights == [pytest.approx(0.15), pytest.approx(0.30)]
    assert all(b.size_xy[1] == pytest.approx(oc.TREAD_M) for b in ramp.boxes)


def test_narrow_gap_leaves_the_clear_width():
    gap = oc.narrow_gap("gap", (0.0, 0.0), 0.0)
    inner = sorted((b.center_xy[0] - b.size_xy[0] / 2, b.center_xy[0] + b.size_xy[0] / 2) for b in gap.boxes)
    # left wall ends at -0.35, right wall starts at +0.35 -> 0.70 m clear
    assert inner[0][1] == pytest.approx(-0.35)
    assert inner[1][0] == pytest.approx(0.35)


def test_gap_below_the_minimum_is_refused():
    with pytest.raises(ValueError):
        oc.narrow_gap("tight", (0.0, 0.0), 0.0, clear_m=0.5)
    with pytest.raises(ValueError):
        oc.slalom("tight", (0.0, 0.0), 0.0, gap_m=0.4)


def test_lane_pitch_below_minimum_is_refused():
    with pytest.raises(ValueError):
        oc.build_course(pitch_m=1.0)


def test_course_rotation_and_origin_move_every_box():
    straight = oc.build_course((0.0, 0.0), 0.0)
    moved = oc.build_course((10.0, -4.0), math.pi / 2)
    for a, b in zip(straight.boxes(), moved.boxes(), strict=True):
        # a quarter turn about the origin maps (x, y) -> (-y, x)
        assert b.center_xy[0] == pytest.approx(-a.center_xy[1] + 10.0, abs=1e-6)
        assert b.center_xy[1] == pytest.approx(a.center_xy[0] - 4.0, abs=1e-6)
        assert b.size_xy == a.size_xy


def test_route_goes_through_every_element_in_order():
    course = oc.build_course()
    route = course.route()
    assert len(route) == 2 * len(course.elements)
    assert route[0] == course.elements[0].entry_xy
    assert route[-1] == course.elements[-1].exit_xy


def test_span_covers_all_lanes():
    width, depth = oc.lane_span_m(oc.build_course())
    assert width >= 5 * oc.LANE_PITCH_M      # six lanes
    assert depth > 0.0


def test_to_dict_is_json_safe():
    import json

    json.dumps(oc.build_course().to_dict())


def test_in_line_arrangement_spaces_lanes_along_the_walk_direction():
    course = oc.build_course(arrangement="in_line")
    ys = [course.element(n).entry_xy[1] for n in ("box_low", "box_mid", "box_high", "ramp")]
    assert all(b - a >= oc.LANE_SPACING_M - 1e-6 for a, b in zip(ys, ys[1:], strict=False))
    width, depth = oc.lane_span_m(course)
    assert depth > width * 2          # a corridor, not a hall


def test_unknown_arrangement_is_refused():
    with pytest.raises(ValueError):
        oc.build_course(arrangement="staircase")


class _Grid:
    """Minimal occupancy stub: a numpy grid plus resolution and origin."""

    def __init__(self, arr, res=0.1, origin=(0.0, 0.0)):
        self.grid = arr
        self.resolution_m = res
        self.origin_xy = origin


def _open_room(ny=80, nx=80, res=0.1):
    import numpy as np

    a = np.full((ny, nx), 1, dtype="int8")
    a[3:ny - 3, 3:nx - 3] = 0
    return _Grid(a, res)


def test_place_elements_moves_lanes_into_free_space():
    import numpy as np

    a = np.full((80, 80), 1, dtype="int8")
    a[3:77, 3:40] = 0        # left hall
    a[3:77, 44:77] = 0       # right hall, separated by a wall
    course = oc.build_course((4.0, 4.0), 0.0)  # starts inside the left hall
    placed = oc.place_elements(course, _Grid(a), min_approach_m=0.2, min_gap_m=1.2, step_m=0.25, search_m=6.0)
    assert len(placed.elements) == len(course.elements)
    assert placed.arrangement == "placed"
    for element in placed.elements:
        for box in element.boxes:
            ix = int(box.center_xy[0] / 0.1)
            iy = int(box.center_xy[1] / 0.1)
            assert a[iy, ix] == 0


def test_place_elements_keeps_the_minimum_gap():
    import math

    course = oc.build_course((4.0, 4.0), 0.0)
    placed = oc.place_elements(course, _open_room(), min_approach_m=0.2, min_gap_m=1.2, step_m=0.25, search_m=8.0)
    for i, a in enumerate(placed.elements):
        for b in placed.elements[i + 1:]:
            for ba in a.boxes:
                for bb in b.boxes:
                    assert math.dist(ba.center_xy, bb.center_xy) >= 1.2 - 1e-9


def test_place_elements_raises_when_nothing_fits():
    import numpy as np
    import pytest

    solid = _Grid(np.ones((40, 40), dtype="int8"))
    with pytest.raises(ValueError, match="no free spot"):
        oc.place_elements(oc.build_course((2.0, 2.0), 0.0), solid, step_m=0.5, search_m=2.0)


def test_narrow_profile_fits_a_house_and_keeps_the_gaps():
    wide = oc.build_course()
    narrow = oc.build_course(box_len_m=0.6, slalom_wall_m=0.6, gap_wall_m=0.4)
    assert oc.lane_span_m(narrow)[0] < oc.lane_span_m(wide)[0]
    # heights are untouched by the profile
    assert [b.height for b in narrow.element("box_low").boxes] == [0.10]
    assert [b.height for b in narrow.element("box_high").boxes] == [0.30]
    # the narrow gap still leaves 0.70 m between the walls
    inner = sorted((b.center_xy[0] - b.size_xy[0] / 2, b.center_xy[0] + b.size_xy[0] / 2)
                   for b in oc.narrow_gap("gap", (0.0, 0.0), 0.0, width=0.4).boxes)
    assert round(inner[0][1], 3) == -0.35 and round(inner[1][0], 3) == 0.35
    # the ramp keeps its risers and treads
    ramp = narrow.element("ramp")
    assert all(b.size_xy[1] == pytest.approx(oc.TREAD_M) for b in ramp.boxes)
    assert sorted(round(b.height, 2) for b in ramp.boxes) == [0.15, 0.3]
