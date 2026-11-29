"""Parametric obstacle course: lanes of box and step primitives laid out in a scene's largest open area.

The course exists to show terrain capability and to be *sensed*: every element is a solid box whose top face is high
enough to show up in the policy's height scan and whose sides block the LiDAR. The layout is pure geometry here (no
USD, no simulator) so it can be tested on a laptop; :mod:`scripts.host.build_obstacle_course` turns the boxes into
`UsdGeom.Cube` prims with collision and rebuilds the scene's sense proxies so the course is visible to the policy.

Elements (the handoff's list, increasing difficulty, separate lanes at least ``LANE_PITCH_M`` apart):

===========  ==========================================================  ==================
element      geometry                                                    why that number
===========  ==========================================================  ==================
``box_low``   1.0 x 0.6 m box, 0.10 m tall                                  first step up
``box_mid``   1.0 x 0.6 m box, 0.20 m tall                                  mid step
``box_high``  1.0 x 0.6 m box, 0.30 m tall                                  the documented ceiling
``ramp``      two 0.15 m risers with 0.50 m treads, up then down           no steep stairs
``slalom``    three 0.5 m boxes with 0.80 m gaps                           gap the body must thread
``gap``       two 0.5 m walls leaving a 0.70 m opening                     narrowest passage
===========  ==========================================================  ==================

The 0.30 m ceiling is deliberate: JEPLO was trained to 0.40 m on its own terrain, but the house floor proxy was not
validated that high, so this generator refuses anything taller (``MAX_BOX_HEIGHT_M``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

LANE_PITCH_M = 1.2          # minimum centre-to-centre distance between lanes (side-by-side)
LANE_SPACING_M = 3.5        # centre-to-centre distance when the lanes run in line (corridor layout)
GRID_COLUMNS = 2            # lanes per row in the "grid" arrangement (2 columns x 3 rows)
ARRANGEMENTS = ("side_by_side", "in_line", "grid")
MAX_BOX_HEIGHT_M = 0.30     # hard ceiling for a single box
MIN_CLEAR_WIDTH_M = 0.7     # the narrow gap
SLALOM_GAP_M = 0.8
RISER_M = 0.15
TREAD_M = 0.5
BOX_LEN_M = 1.0
BOX_WIDTH_M = 0.6
WALL_LEN_M = 1.2
WALL_THICK_M = 0.2
LANE_LEN_M = 2.0            # depth of a lane (the robot walks along +y through it)
BASE_THICK_M = 0.02         # boxes start just above the floor so nothing is coplanar with it


@dataclass(frozen=True)
class Box:
    """One axis-aligned box in the scene frame, bottom at ``base_z`` and ``height`` tall."""

    name: str
    center_xy: tuple[float, float]
    size_xy: tuple[float, float]
    height: float
    base_z: float = BASE_THICK_M

    @property
    def top_z(self) -> float:
        return self.base_z + self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "center_xy": [round(self.center_xy[0], 3), round(self.center_xy[1], 3)],
            "size_xy": [round(self.size_xy[0], 3), round(self.size_xy[1], 3)],
            "height": round(self.height, 3),
            "base_z": round(self.base_z, 3),
            "top_z": round(self.top_z, 3),
        }


@dataclass(frozen=True)
class Element:
    """One course element: a named group of boxes plus the way the robot crosses it."""

    name: str
    kind: str
    boxes: tuple[Box, ...]
    entry_xy: tuple[float, float]
    exit_xy: tuple[float, float]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "entry_xy": [round(self.entry_xy[0], 3), round(self.entry_xy[1], 3)],
            "exit_xy": [round(self.exit_xy[0], 3), round(self.exit_xy[1], 3)],
            "boxes": [b.to_dict() for b in self.boxes],
            "notes": self.notes,
        }


@dataclass
class Course:
    elements: list[Element] = field(default_factory=list)
    origin_xy: tuple[float, float] = (0.0, 0.0)
    heading_rad: float = 0.0
    arrangement: str = "side_by_side"

    def boxes(self) -> list[Box]:
        return [b for e in self.elements for b in e.boxes]

    def element(self, name: str) -> Element:
        for e in self.elements:
            if e.name == name:
                return e
        raise KeyError(f"no element {name!r}; have {[e.name for e in self.elements]}")

    def route(self) -> list[tuple[float, float]]:
        """Waypoints through every element in order: entry, exit, entry, exit, ..."""
        points: list[tuple[float, float]] = []
        for e in self.elements:
            points.extend([e.entry_xy, e.exit_xy])
        return points

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin_xy": [round(self.origin_xy[0], 3), round(self.origin_xy[1], 3)],
            "heading_rad": round(self.heading_rad, 4),
            "arrangement": self.arrangement,
            "box_len_m": BOX_LEN_M,
            "lane_pitch_m": LANE_PITCH_M,
            "lane_spacing_m": LANE_SPACING_M,
            "max_box_height_m": MAX_BOX_HEIGHT_M,
            "elements": [e.to_dict() for e in self.elements],
        }


def _rotate(local: tuple[float, float], heading: float) -> tuple[float, float]:
    c, s = math.cos(heading), math.sin(heading)
    x, y = local
    return (c * x - s * y, s * x + c * y)


def _translate(local: tuple[float, float], origin: tuple[float, float], heading: float) -> tuple[float, float]:
    rx, ry = _rotate(local, heading)
    return (origin[0] + rx, origin[1] + ry)


def single_box(name: str, lane_xy: tuple[float, float], heading: float, height: float,
               *, size_xy: tuple[float, float] = (BOX_LEN_M, BOX_WIDTH_M)) -> Element:
    """One box the robot steps onto and off, entering from -y and leaving at +y (local frame)."""
    if height > MAX_BOX_HEIGHT_M + 1e-9:
        raise ValueError(f"{name}: height {height} m exceeds the {MAX_BOX_HEIGHT_M} m ceiling")
    cx, cy = lane_xy
    box = Box(name=f"{name}_box", center_xy=_translate((0.0, 0.0), (cx, cy), heading),
              size_xy=size_xy, height=height)
    entry = _translate((0.0, -LANE_LEN_M / 2.0), (cx, cy), heading)
    exit_ = _translate((0.0, LANE_LEN_M / 2.0), (cx, cy), heading)
    return Element(name=name, kind="box", boxes=(box,), entry_xy=entry, exit_xy=exit_,
                   notes=f"{height:.2f} m box, size {size_xy[0]:.2f} x {size_xy[1]:.2f} m")


def ramp(name: str, lane_xy: tuple[float, float], heading: float) -> Element:
    """Two 0.15 m risers with 0.5 m treads: a step up, a landing, a step down (no steep stairs)."""
    cx, cy = lane_xy
    boxes = []
    # tread 1 (0.15 m) centred at y=0, tread 2 (0.30 m) at y=+0.5: up, then the mirrored pair is not needed because
    # the robot walks over the top and drops: the "down" side is the same two boxes seen from the other end.
    for index, (offset_y, height) in enumerate(((-0.25, RISER_M), (0.25, 2 * RISER_M))):
        boxes.append(Box(name=f"{name}_tread{index + 1}",
                         center_xy=_translate((0.0, offset_y), (cx, cy), heading),
                         size_xy=(BOX_LEN_M, TREAD_M), height=height))
    entry = _translate((0.0, -LANE_LEN_M / 2.0), (cx, cy), heading)
    exit_ = _translate((0.0, LANE_LEN_M / 2.0), (cx, cy), heading)
    return Element(name=name, kind="ramp", boxes=tuple(boxes), entry_xy=entry, exit_xy=exit_,
                   notes=f"two {RISER_M:.2f} m risers, {TREAD_M:.2f} m treads, up then down")


def slalom(name: str, lane_xy: tuple[float, float], heading: float, *, gap_m: float = SLALOM_GAP_M,
           wall_m: float = 1.0) -> Element:
    """Three offset walls with ``gap_m`` openings the body has to thread.

    ``wall_m`` is how far each wall reaches across the lane. The default (1.0 m, so a 2.0 m lane) needs a wide room;
    a house needs the narrow profile (0.6 m walls in a 1.2 m lane). The GAP is the number that matters for the policy
    and it is kept at ``gap_m`` either way.
    """
    if gap_m < MIN_CLEAR_WIDTH_M:
        raise ValueError(f"{name}: slalom gap {gap_m} m is below {MIN_CLEAR_WIDTH_M} m")
    if wall_m <= 0:
        raise ValueError(f"{name}: wall_m must be positive")
    cx, cy = lane_xy
    boxes = []
    lateral = wall_m / 2.0 + 0.05
    for index, (offset_y, sign) in enumerate(((-0.6, +1), (0.0, -1), (0.6, +1)), start=1):
        boxes.append(Box(name=f"{name}_wall{index}",
                         center_xy=_translate((sign * lateral, offset_y), (cx, cy), heading),
                         size_xy=(wall_m, WALL_THICK_M), height=MAX_BOX_HEIGHT_M))
    entry = _translate((0.0, -LANE_LEN_M / 2.0), (cx, cy), heading)
    exit_ = _translate((0.0, LANE_LEN_M / 2.0), (cx, cy), heading)
    return Element(name=name, kind="slalom", boxes=tuple(boxes), entry_xy=entry, exit_xy=exit_,
                   notes=f"three offset walls, {gap_m:.2f} m gaps")


def narrow_gap(name: str, lane_xy: tuple[float, float], heading: float,
               *, clear_m: float = MIN_CLEAR_WIDTH_M, width: float = 0.8) -> Element:
    """Two walls leaving one ``clear_m`` opening in the middle of the lane (``width`` = each wall's thickness)."""
    if clear_m < MIN_CLEAR_WIDTH_M - 1e-9:
        raise ValueError(f"{name}: gap {clear_m} m is below {MIN_CLEAR_WIDTH_M} m")
    if width <= 0:
        raise ValueError(f"{name}: wall width must be positive")
    cx, cy = lane_xy
    half = clear_m / 2.0
    boxes = []
    for index, sign in enumerate((-1, +1)):
        # the wall's inner face sits at +-half: centre it half a wall-width further out
        lateral = sign * (half + width / 2.0)
        boxes.append(Box(name=f"{name}_wall{index + 1}",
                         center_xy=_translate((lateral, 0.0), (cx, cy), heading),
                         size_xy=(width, WALL_THICK_M), height=MAX_BOX_HEIGHT_M))
    entry = _translate((0.0, -LANE_LEN_M / 2.0), (cx, cy), heading)
    exit_ = _translate((0.0, LANE_LEN_M / 2.0), (cx, cy), heading)
    return Element(name=name, kind="gap", boxes=tuple(boxes), entry_xy=entry, exit_xy=exit_,
                   notes=f"{clear_m:.2f} m clear opening")


def build_course(origin_xy: tuple[float, float] = (0.0, 0.0), heading_rad: float = 0.0,
                 *, pitch_m: float = LANE_PITCH_M, arrangement: str = "side_by_side",
                 box_len_m: float = BOX_LEN_M, slalom_wall_m: float = 1.0,
                 gap_wall_m: float = 0.8) -> Course:
    """The full course: six lanes, increasing difficulty, either beside each other or in line.

    ``side_by_side`` lays the lanes along the lane tangent (needs a wide open area: ~7.7 m). ``in_line`` stacks them
    along the walking direction (needs a ~1.4 m wide corridor but ~19 m of length). ``grid`` puts two lanes per row and
    stacks three rows (~3.6 x 8.6 m), which is what fits a real retail floor -- a store has 1.2 m aisles and no 8 m
    square, and a course that does not fit is not a course.
    """
    if arrangement not in ARRANGEMENTS:
        raise ValueError(f"arrangement must be one of {ARRANGEMENTS}, got {arrangement!r}")
    if pitch_m < LANE_PITCH_M - 1e-9:
        raise ValueError(f"lane pitch {pitch_m} m is below the {LANE_PITCH_M} m separation")
    course = Course(origin_xy=origin_xy, heading_rad=heading_rad)
    lanes = [
        ("box_low", lambda xy: single_box("box_low", xy, heading_rad, 0.10, size_xy=(box_len_m, BOX_WIDTH_M))),
        ("box_mid", lambda xy: single_box("box_mid", xy, heading_rad, 0.20, size_xy=(box_len_m, BOX_WIDTH_M))),
        ("box_high", lambda xy: single_box("box_high", xy, heading_rad, 0.30, size_xy=(box_len_m, BOX_WIDTH_M))),
        ("ramp", lambda xy: ramp("ramp", xy, heading_rad)),
        ("slalom", lambda xy: slalom("slalom", xy, heading_rad, wall_m=slalom_wall_m)),
        ("gap", lambda xy: narrow_gap("gap", xy, heading_rad, width=gap_wall_m)),
    ]
    for index, (_name, factory) in enumerate(lanes):
        offset = index - (len(lanes) - 1) / 2.0
        if arrangement == "side_by_side":
            lane_local = (offset * pitch_m, 0.0)
        elif arrangement == "in_line":
            lane_local = (0.0, offset * LANE_SPACING_M)
        else:  # grid: two columns, rows stacked along the walk direction
            row, col = divmod(index, GRID_COLUMNS)
            lane_local = ((col - (GRID_COLUMNS - 1) / 2.0) * pitch_m, row * LANE_SPACING_M)
        course.elements.append(factory(_translate(lane_local, origin_xy, heading_rad)))
    course.arrangement = arrangement
    return course


def shift_element(element: Element, dx: float, dy: float) -> Element:
    """The same element moved by ``(dx, dy)`` -- used to place lanes one by one."""
    boxes = tuple(
        Box(name=b.name, center_xy=(b.center_xy[0] + dx, b.center_xy[1] + dy), size_xy=b.size_xy,
            height=b.height, base_z=b.base_z)
        for b in element.boxes
    )
    return Element(name=element.name, kind=element.kind, boxes=boxes,
                   entry_xy=(element.entry_xy[0] + dx, element.entry_xy[1] + dy),
                   exit_xy=(element.exit_xy[0] + dx, element.exit_xy[1] + dy), notes=element.notes)


def place_elements(course: Course, grid: Any, *, min_approach_m: float = 0.25, min_gap_m: float = LANE_PITCH_M,
                   step_m: float = 0.25, search_m: float = 12.0) -> Course:
    """Place each lane of ``course`` in its own clear spot instead of one rectangle.

    A real store has no 3.6 x 8.6 m square, so requiring one means no course. Each element instead goes where its own
    boxes fit (all sample points free), its entry and exit have ``min_approach_m`` of clearance, and it keeps
    ``min_gap_m`` from every element already placed -- searched nearest-first to where the element already is, so the
    course still reads as one course running through the space rather than six unrelated props.
    """
    import math

    import numpy as np

    grid_arr = np.asarray(grid.grid)
    free = grid_arr == 0
    res = float(grid.resolution_m)
    origin = tuple(getattr(grid, "origin_xy", (0.0, 0.0)))
    try:
        from planning.footprint import clearance_field

        clearance = clearance_field(grid_arr, res)
    except Exception:  # noqa: BLE001 - a grid without cv2 still gets the free-cell check
        clearance = np.where(free, 1.0, 0.0)

    def free_at(x: float, y: float) -> bool:
        ix = int((x - origin[0]) / res)
        iy = int((y - origin[1]) / res)
        return 0 <= iy < free.shape[0] and 0 <= ix < free.shape[1] and bool(free[iy, ix])

    def clearance_at(x: float, y: float) -> float:
        ix = int((x - origin[0]) / res)
        iy = int((y - origin[1]) / res)
        if not (0 <= iy < free.shape[0] and 0 <= ix < free.shape[1]):
            return 0.0
        return float(clearance[iy, ix])

    placed: list[Element] = []
    for element in course.elements:
        anchor = element.boxes[0].center_xy
        best = None
        steps = int(search_m / step_m) + 1
        for radius in range(steps):
            ring = max(1, radius)
            for dx_i in range(-ring, ring + 1):
                for dy_i in range(-ring, ring + 1):
                    if max(abs(dx_i), abs(dy_i)) != ring:
                        continue
                    dx, dy = dx_i * step_m, dy_i * step_m
                    candidate = shift_element(element, dx, dy)
                    if any(not free_at(b.center_xy[0] + sx * b.size_xy[0] / 2.0,
                                       b.center_xy[1] + sy * b.size_xy[1] / 2.0)
                           for b in candidate.boxes for sx in (-1, 0, 1) for sy in (-1, 0, 1)):
                        continue
                    if any(not free_at(*pt) or clearance_at(*pt) < min_approach_m
                           for pt in (candidate.entry_xy, candidate.exit_xy)):
                        continue
                    if any(math.dist(b.center_xy, other.center_xy) < min_gap_m
                           for b in candidate.boxes for p in placed for other in p.boxes):
                        continue
                    best = candidate
                    break
                if best:
                    break
            if best:
                break
        if best is None:
            raise ValueError(f"no free spot for element {element.name!r} within {search_m} m of "
                             f"({anchor[0]:.2f}, {anchor[1]:.2f})")
        placed.append(best)
    return Course(elements=placed, origin_xy=course.origin_xy, heading_rad=course.heading_rad,
                  arrangement="placed")


def lane_span_m(course: Course) -> tuple[float, float]:
    """(width, depth) of the course's bounding box in metres -- what the open area must accommodate."""
    xs = [c for b in course.boxes() for c in (b.center_xy[0] - b.size_xy[0] / 2, b.center_xy[0] + b.size_xy[0] / 2)]
    ys = [c for b in course.boxes() for c in (b.center_xy[1] - b.size_xy[1] / 2, b.center_xy[1] + b.size_xy[1] / 2)]
    return (max(xs) - min(xs), max(ys) - min(ys))
