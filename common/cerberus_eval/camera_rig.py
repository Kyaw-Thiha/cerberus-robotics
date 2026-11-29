"""Camera rig for the scene: an EGO camera rigidly on the base, a yaw-only CHASE camera, a fixed OVERVIEW camera.

Pure geometry (poses, pose logging) is separated from the Isaac side (prim creation, capture) so the parts that can
be wrong silently -- the camera-to-base transform and the pose log -- are testable without a GPU.

Conventions
-----------
* the robot base frame is the Go2 body frame: +X forward, +Y left, +Z up;
* a camera looks along its own -Z with +Y up, so its orientation is built from the desired forward and up vectors
  rather than from a hand-rolled Euler chain (the source of most "the camera points the wrong way" bugs);
* every frame logs the base and camera world poses (``cerberus.poses.v1``), which is what ``scripts/host/clip_qa.py``
  checks: EGO/CHASE rigid within 2 cm / 2 degrees, OVERVIEW fixed, and the robot visible in CHASE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

POSE_SCHEMA = "cerberus.poses.v1"


# ---- pure geometry ---------------------------------------------------------------------------------------------

def rotation_from_forward(forward: np.ndarray, world_up: np.ndarray | None = None) -> np.ndarray:
    """3x3 rotation whose columns are the camera axes (X right, Y up, Z backward)."""
    up = np.array([0.0, 0.0, 1.0]) if world_up is None else np.asarray(world_up, dtype=float)
    f = np.asarray(forward, dtype=float)
    f = f / (np.linalg.norm(f) or 1.0)
    if abs(float(np.dot(f, up))) > 0.999:  # looking straight up/down: pick another reference
        up = np.array([1.0, 0.0, 0.0])
    right = np.cross(f, up)
    right = right / (np.linalg.norm(right) or 1.0)
    true_up = np.cross(right, f)
    return np.column_stack([right, true_up, -f])


def forward_from_yaw_pitch(yaw_rad: float, pitch_down_rad: float) -> np.ndarray:
    """Unit forward vector for a yaw (about +Z, 0 = +X) and a downward pitch."""
    return np.array([math.cos(pitch_down_rad) * math.cos(yaw_rad),
                     math.cos(pitch_down_rad) * math.sin(yaw_rad),
                     -math.sin(pitch_down_rad)])


def quat_from_matrix(R: np.ndarray) -> tuple[float, float, float, float]:
    """(w, x, y, z) from a rotation matrix."""
    m = np.asarray(R, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    # normalise and canonicalise the sign (w >= 0) so two logs of the same pose compare equal
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    return (w, x, y, z)


def quat_multiply(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, ...]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def quat_to_matrix(quat_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotate_vector(vec, quat_wxyz) -> np.ndarray:
    """Rotate a vector by a WXYZ quaternion (three.js-style, no scipy dependency)."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    vx, vy, vz = (float(v) for v in vec)
    # t = 2 * cross(q.xyz, v); v' = v + w*t + cross(q.xyz, t)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.array([vx + w * tx + (y * tz - z * ty),
                     vy + w * ty + (z * tx - x * tz),
                     vz + w * tz + (x * ty - y * tx)])


def yaw_of(quat_wxyz: tuple[float, float, float, float]) -> float:
    w, x, y, z = quat_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def clear_boom(base_pos: np.ndarray, base_yaw: float, *, distance: float, height: float, occupancy,
               min_distance: float = 0.6, step: float = 0.1) -> tuple[float, bool]:
    """Shorten the chase boom so the camera stays in free space: never through a wall, never closer than 0.6 m.

    ``occupancy`` is a :class:`planning.occupancy.OccupancyGrid` (only ``is_free`` is used). Returns the usable
    distance and whether it was pulled in.
    """
    fwd = np.array([math.cos(base_yaw), math.sin(base_yaw), 0.0])
    usable = min(float(min_distance), float(distance))
    d = usable
    while d <= distance + 1e-9:
        eye = np.asarray(base_pos, dtype=float) + np.array([0.0, 0.0, height]) - d * fwd
        if occupancy.is_free(float(eye[0]), float(eye[1]), inflated=True):
            usable = d
        else:
            break
        d += step
    return usable, usable < distance - 1e-9


def free_distance_ahead(base_pos: np.ndarray, yaw: float, occupancy, *, max_m: float = 1.5,
                        step: float = 0.1) -> float:
    """How far the body can drive straight ahead before the inflated grid blocks it (saturated at ``max_m``).

    Used to notice that the robot is facing a wall: a chase camera behind such a robot fills its frame with that
    wall, which is exactly the blank white frame the still check rejects.
    """
    if occupancy is None:
        return float(max_m)
    fwd = np.array([math.cos(float(yaw)), math.sin(float(yaw)), 0.0])
    d = step
    while d <= max_m + 1e-9:
        probe = np.asarray(base_pos, dtype=float) + d * fwd
        if not occupancy.is_free(float(probe[0]), float(probe[1]), inflated=True):
            return float(d - step)
        d += step
    return float(max_m)


def chase_adjust_for_wall(base_pos: np.ndarray, yaw: float, occupancy, *, height: float,
                          wall_m: float = 1.0) -> tuple[float, float]:
    """Extra eye height (m) and downward pitch (deg) when a wall is close ahead of the body.

    At ``wall_m`` the adjustment is zero; as the free distance ahead falls to zero it adds up to 0.25 m of height and
    1.5 degrees of pitch, so the frame shows floor and robot instead of a blank wall. The yaw is untouched: the robot
    must stay in frame, and turning the camera away from it is not a fix. The pitch is capped at 1.5 degrees because
    the clip gate requires the chase frame's world pitch/roll to stay within 2 degrees over a clip (a 2.0 cap landed
    exactly on the boundary and failed by rounding); the height bump does the rest of the anti-blank-wall work.
    """
    ahead = free_distance_ahead(base_pos, yaw, occupancy, max_m=wall_m)
    if ahead >= wall_m:
        return 0.0, 0.0
    t = 1.0 - ahead / wall_m
    return 0.25 * t * (float(height) / 0.9), 1.5 * t


def chase_pose(base_pos: np.ndarray, base_yaw: float, *, distance: float = 1.6, height: float = 0.9,
               pitch_down_deg: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Eye behind the base along its yaw, looking forward and down: world position + rotation matrix."""
    fwd = np.array([math.cos(base_yaw), math.sin(base_yaw), 0.0])
    eye = np.asarray(base_pos, dtype=float) + np.array([0.0, 0.0, height]) - distance * fwd
    look = forward_from_yaw_pitch(base_yaw, math.radians(pitch_down_deg))
    return eye, rotation_from_forward(look)


def effective_hfov(hfov_deg: float, sensor_width: int, crop_width: int) -> float:
    """Horizontal FOV left after a centre crop of the rendered frame (session 14: portrait tile from a 16:9 render).

    The camera renders 16:9 and the composite tile is 9:16, so the delivered image is the centre strip. The pose log
    must record the FOV of the DELIVERED pixels, not of the sensor, or every projection in the gate is wrong.
    """
    if crop_width >= sensor_width:
        return float(hfov_deg)
    ratio = float(crop_width) / float(sensor_width)
    return math.degrees(2.0 * math.atan(ratio * math.tan(math.radians(float(hfov_deg)) / 2.0)))


def tile_crop_box(frame_width: int, frame_height: int, tile_width: int, tile_height: int) -> tuple[int, int, int, int]:
    """Centre crop (x0, y0, x1, y1) of ``frame`` with the tile's aspect, as large as fits.

    No stretching and no bars: the tile is filled by real render pixels. A 1920x1080 render cropped to 960x1080 is a
    native 1:1 crop (the crop is exactly half the width); a tile taller than the frame's aspect only trims the sides.
    """
    fw, fh = int(frame_width), int(frame_height)
    tw, th = int(tile_width), int(tile_height)
    if fw <= 0 or fh <= 0 or tw <= 0 or th <= 0:
        return 0, 0, fw, fh
    target_aspect = tw / th
    frame_aspect = fw / fh
    if frame_aspect > target_aspect:          # too wide: trim the sides
        w = int(round(fh * target_aspect))
        h = fh
    else:                                      # too tall: trim top and bottom
        w = fw
        h = int(round(fw / target_aspect))
    x0 = max(0, (fw - w) // 2)
    y0 = max(0, (fh - h) // 2)
    return x0, y0, x0 + w, y0 + h


def look_at(eye: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Camera rotation that points at ``target`` from ``eye``, and the resulting downward pitch in degrees.

    Session 14: the chase camera used to look along the base yaw at a fixed pitch, which put the robot on the bottom
    edge of the frame (owner feedback: "only the robot's head is visible"). Aiming at a point above the robot's
    centre keeps the whole body in frame, and the pitch falls out of the geometry instead of being a constant.
    """
    eye = np.asarray(eye, dtype=float)
    direction = np.asarray(target, dtype=float) - eye
    horizontal = float(np.linalg.norm(direction[:2]))
    pitch = math.degrees(math.atan2(-float(direction[2]), horizontal)) if horizontal > 1e-9 else 90.0
    return rotation_from_forward(direction), pitch


# ---- chase camera policy (session 14) --------------------------------------------------------------------------
#
# Owner feedback: the camera could not see the robot leaving a room through a door, and in the open it framed only
# the head. The policy below keeps a set of candidate camera positions around the robot, scores each one by how much
# of the robot it actually sees (projection inside the frame with a margin, line of sight clear in the occupancy
# grid, eye in free space), and switches between them with hysteresis so the frame never jumps. Near a doorway it
# holds the camera in the room the robot is leaving and watches it walk out, then hands back to the follow camera.


#: Height of the Go2 ``base`` origin above the floor when standing (the fused body's layout constant).
BASE_HEIGHT_M = 0.335


@dataclass(frozen=True)
class ChaseCandidate:
    """One candidate camera placement, relative to the robot: bearing 0 = directly behind it.

    ``height_m`` is measured from the FLOOR, not from the base origin: the handoff's "2.0-2.5 m behind and 1.2-1.6 m
    up" is a camera height over the floor, which is what a viewer reads.
    """

    name: str
    bearing_deg: float
    distance_m: float
    height_m: float
    aim_lift_m: float = 0.35   # aim this far above the base origin: robot in the lower-middle third


DEFAULT_CANDIDATES: tuple[ChaseCandidate, ...] = (
    ChaseCandidate("behind_high", 0.0, 2.2, 1.45),
    ChaseCandidate("behind_left", 22.0, 2.2, 1.38),
    ChaseCandidate("behind_right", -22.0, 2.2, 1.38),
    ChaseCandidate("above_behind", 0.0, 1.9, 1.60, 0.45),
    ChaseCandidate("wide", 0.0, 2.5, 1.30, 0.30),
    # This house's passages are 0.48-0.55 m: a camera 2.2 m behind a robot in one of them sits inside another room,
    # behind a wall corner. The near candidates are the fallback that keeps the robot on screen there -- a closer,
    # higher boom, still looking down at the whole body (measured on the real grid: at 2.2 m the centre ray crossed a
    # wall in every frame of a corridor walk).
    ChaseCandidate("close_high", 0.0, 1.45, 1.60, 0.40),
    ChaseCandidate("close_left", 24.0, 1.15, 1.45, 0.38),
    ChaseCandidate("close", 0.0, 0.85, 1.30, 0.35),
) + tuple(
    # a denser ring: in a narrow, turning corridor the only clear line of sight is often a specific bearing at a
    # specific distance, so the policy samples the space instead of guessing one pose
    ChaseCandidate(f"ring_b{bearing:+.0f}_d{dist:.1f}_h{height:.1f}", float(bearing), float(dist), float(height),
                   0.36)
    for bearing in (-30, 0, 30)
    for dist in (2.2, 1.4, 0.85)
    for height in (1.55,)
) + tuple(
    # side and ahead: when the robot turns a corner, the only clear line of sight is from the corridor it is walking
    # INTO, so the policy is allowed to walk ahead of it (a leading shot) instead of losing it behind a wall
    ChaseCandidate(f"lead_b{bearing:+.0f}_d{dist:.1f}", float(bearing), float(dist), 1.50, 0.36)
    for bearing in (-140, -115, -90, 90, 115, 140)
    for dist in (1.9, 1.3)
)


# Session 16 item 2: the dollhouse cutaway. The camera rides above the walls (hotspots at 2.4-2.9 m over the floor,
# measured against this house's 2.4-2.7 m walls) so a wall between camera and robot is rare, and the ceiling is
# hidden by ``common.cerberus_eval.cutaway``; floors, walls and furniture stay in the shot. Strong smoothing comes
# from the same CriticallyDamped2 the chase policy uses (filter_hz 0.6 here: slower, no hunting).
DOLLHOUSE_CANDIDATES: tuple[ChaseCandidate, ...] = (
    # high and close: with the ceiling hidden this sees the robot from about 60-70 degrees above, so the 2-D line of
    # sight between camera and robot is short (about 1 m) and a wall rarely sits between them, while the frame still
    # holds floor, wall and furniture (a straight-down shot was a white, monochrome frame and failed the still
    # heuristics). Measured need: the ring without it left the robot hidden for 2.08 s on the house route.
    ChaseCandidate("doll_high", 0.0, 1.0, 2.9, 0.05),
    # the two closest/highest options: measured gap 0.56 s on r3 without them
    ChaseCandidate("doll_close_high", 0.0, 0.55, 3.0, 0.02),
    ChaseCandidate("doll_higher", 0.0, 1.6, 3.05, 0.10),
    ChaseCandidate("doll_behind", 0.0, 2.6, 2.55, 0.25),
    ChaseCandidate("doll_behind_left", 22.0, 2.5, 2.55, 0.25),
    ChaseCandidate("doll_behind_right", -22.0, 2.5, 2.55, 0.25),
    ChaseCandidate("doll_above", 0.0, 1.7, 2.85, 0.10),
    ChaseCandidate("doll_wide", 0.0, 3.0, 2.45, 0.30),
    ChaseCandidate("doll_side_left", 60.0, 2.2, 2.50, 0.25),
    ChaseCandidate("doll_side_right", -60.0, 2.2, 2.50, 0.25),
)

PRESETS: dict[str, tuple[ChaseCandidate, ...]] = {"chase": DEFAULT_CANDIDATES, "dollhouse": DOLLHOUSE_CANDIDATES}


def preset_candidates(name: str) -> tuple[ChaseCandidate, ...]:
    """Candidate ring by preset name; an unknown name is an error, never a silent default."""
    if name not in PRESETS:
        raise KeyError(f"unknown camera preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]


def candidate_eyes(base_pos: np.ndarray, base_yaw: float,
                   candidates: tuple[ChaseCandidate, ...] = DEFAULT_CANDIDATES
                   ) -> list[tuple[ChaseCandidate, np.ndarray]]:
    """World eye positions for every candidate: behind the robot at its smoothed yaw, offset by the bearing."""
    pos = np.asarray(base_pos, dtype=float)
    out = []
    for cand in candidates:
        bearing = math.radians(float(cand.bearing_deg))
        yaw = float(base_yaw) + bearing
        back = np.array([math.cos(yaw), math.sin(yaw), 0.0]) * float(cand.distance_m)
        # height over the floor: subtract the standing base height, so 1.45 m means 1.45 m above the ground
        eye_z = float(pos[2]) - BASE_HEIGHT_M + float(cand.height_m)
        out.append((cand, np.array([pos[0] - back[0], pos[1] - back[1], eye_z])))
    return out


def score_camera(eye: np.ndarray, target: np.ndarray, *, base_pos: np.ndarray, base_quat_wxyz,
                 occupancy, blocked, hfov_deg: float, width: int, height: int,
                 margin: float = 0.05) -> tuple[float, dict]:
    """How good is this eye position? Mostly "how much of the robot is in frame and unoccluded".

    Returns a score (higher is better) and the per-candidate evidence, so a clip's log can say WHY a candidate won.
    """
    from common.cerberus_eval import robot_visibility as rv

    R, pitch = look_at(eye, target)
    q = quat_from_matrix(R)
    info: dict[str, Any] = {"eye": [round(float(v), 3) for v in np.asarray(eye)], "pitch_deg": round(pitch, 2)}
    score = 0.0
    if occupancy is not None:
        if not occupancy.is_free(float(eye[0]), float(eye[1]), inflated=True):
            score -= 40.0
            info["eye_free"] = False
        else:
            info["eye_free"] = True
    if pitch < 10.0 or pitch > 32.0:
        # outside the handoff's look-down band (15-25 deg, with slack): the frame either loses the floor or turns
        # into a top-down shot, and switching to/from it produces the pitch jump the clip gate rejects
        score -= 60.0
        info["pitch_in_range"] = False
    else:
        info["pitch_in_range"] = True
    vis = rv.frame_visibility(np.asarray(base_pos, dtype=float), tuple(float(v) for v in base_quat_wxyz),
                              np.asarray(eye, dtype=float), q, hfov_deg=hfov_deg, width=width,
                              height=height, margin=margin, blocked=blocked)
    info.update({"inside_share": vis["inside_share"], "visible": vis["visible"],
                 "occluded_centre": vis["occluded_centre"], "occluded_head": vis["occluded_head"]})
    score += 10.0 * float(vis["inside_share"])
    if vis["visible"]:
        score += 6.0
    if vis["occluded_centre"]:
        score -= 8.0
    if vis["occluded_head"]:
        score -= 5.0
    return score, info


class ChasePolicy:
    """Pick, smooth and hold a chase camera pose. Pure geometry; no Isaac, no stage.

    ``step`` is called once per rendered frame with the robot's live pose and returns ``(eye, target, info)``.
    """

    def __init__(self, *, candidates: tuple[ChaseCandidate, ...] = DEFAULT_CANDIDATES,
                 occupancy=None, hfov_deg: float = 38.6, width: int = 960, height: int = 1080,
                 margin: float = 0.05, filter_hz: float = 0.8, switch_margin: float = 1.2,
                 hold_s: float = 0.8, throat_clearance_m: float = 0.58, doorway_release_m: float = 1.0,
                 doorway_max_hold_m: float = 4.5, doorway_hold: bool = False,
                 doorway_back_m: float = 1.5, doorway_height_m: float = 1.9, doorway_nudges: int = 2,
                 lateral_m: float = 0.0) -> None:
        self.candidates = tuple(candidates)
        self.occupancy = occupancy
        self.hfov_deg = float(hfov_deg)
        self.width, self.height = int(width), int(height)
        self.margin = float(margin)
        self.filter_hz = float(filter_hz)
        self.switch_margin = float(switch_margin)
        self.hold_s = float(hold_s)
        self.throat_clearance_m = float(throat_clearance_m)
        self.doorway_radius_m = float(throat_clearance_m)  # kept for callers that still pass it
        self.doorway_release_m = float(doorway_release_m)
        self.doorway_max_hold_m = float(doorway_max_hold_m)
        # Session 14 froze the camera wherever the chase boom happened to be when the robot entered a throat, and
        # that lost line of sight in 46 of 47 throats: 1.8 m back along the executed track sits OFF the door axis,
        # behind a jamb. Session 15 puts the anchor ON the axis, ``doorway_back_m`` behind the throat and
        # ``doorway_height_m`` up (the "watch the doorway from the room being left" shot), and nudges it toward the
        # throat when line of sight degrades. Still opt-in so a caller that does not want the hold is unchanged.
        self.doorway_hold = bool(doorway_hold)
        self.doorway_back_m = float(doorway_back_m)
        self.doorway_height_m = float(doorway_height_m)
        self.doorway_nudges = int(doorway_nudges)
        self.blocked = None
        if occupancy is not None:
            from common.cerberus_eval import robot_visibility as rv

            self.blocked = rv.grid_blocked_lookup(occupancy.grid, occupancy.origin_xy, occupancy.resolution_m)
        self._eye_filter = CriticallyDamped2(self.filter_hz)
        self._aim_filter = CriticallyDamped2(self.filter_hz)
        # The robot's own executed track, newest last. A camera placed ON the track behind the robot always has a
        # clear line of sight (the track is where the planner proved the hull fits), and it swings round a corner the
        # way a dolly would -- which is the shot the owner asked for. Candidate poses are the fallback when even the
        # track point is occluded by furniture.
        self._track: list[np.ndarray] = []
        self.track_mode = True
        self._last_visible_eye: np.ndarray | None = None
        # a lateral offset for the hero shot: the camera sits behind-LEFT of the robot instead of dead astern
        self.lateral_m = float(lateral_m)
        self.current: str | None = None
        self._challenger: str | None = None
        self._challenger_s = 0.0
        self._door: dict | None = None
        self._door_anchor: np.ndarray | None = None
        self.log: list[dict] = []

    # -- doorway ---------------------------------------------------------------------------------------------
    def clearance_at(self, x: float, y: float, *, max_m: float = 1.0) -> float:
        """Distance (m) from (x, y) to the nearest blocked cell of the raw grid, capped at ``max_m``.

        This is what makes a doorway a doorway here: the house's passages are 0.48-0.55 m, so a robot whose own
        clearance is under ~0.55 m is inside a throat, i.e. at a door. No route or door list is needed (the renderer
        is created before the planner runs), and the trigger is the physical narrowness the camera has to survive.
        """
        occ = self.occupancy
        if occ is None:
            return float(max_m)
        import numpy as np

        grid = np.asarray(occ.grid)
        res = float(occ.resolution_m)
        ox, oy = float(occ.origin_xy[0]), float(occ.origin_xy[1])
        ix = int((float(x) - ox) // res)
        iy = int((float(y) - oy) // res)
        r = max(1, int(round(max_m / res)))
        ny, nx = grid.shape
        y0, y1 = max(0, iy - r), min(ny, iy + r + 1)
        x0, x1 = max(0, ix - r), min(nx, ix + r + 1)
        # BLOCKED only (1): an UNKNOWN cell means "not mapped", which is not a wall -- counting it made the
        # clearance small everywhere and stopped the doorway hold from ever triggering (measured on the real grid)
        blocked = np.argwhere(grid[y0:y1, x0:x1] == 1)
        if blocked.size == 0:
            return float(max_m)
        dx = (blocked[:, 1] + x0 + 0.5) * res + ox - float(x)
        dy = (blocked[:, 0] + y0 + 0.5) * res + oy - float(y)
        return float(min(max_m, float(np.hypot(dx, dy).min())))

    def _emergency_pose(self, pos, base_quat_wxyz, yaw: float):
        """A pose that sees the whole robot, searched on a ring around it; None when not even that works.

        Ordered from the usual chase geometry outwards: behind at a usable height first, then the sides, then in
        front. Only used when every candidate is occluded, so the frame never holds a blind shot while a visible one
        exists.
        """
        from common.cerberus_eval import robot_visibility as rv

        floor_z = float(pos[2]) - BASE_HEIGHT_M
        aim = np.asarray(pos, dtype=float) + np.array([0.0, 0.0, 0.35])
        for back, height in ((1.2, 1.9), (0.8, 1.6), (0.5, 1.2), (1.8, 1.5), (2.2, 2.2),
                             (0.7, 2.3), (1.1, 2.3), (1.5, 2.3)):
            for offset_deg in (0.0, 20.0, -20.0, 45.0, -45.0, 75.0, -75.0, 110.0, -110.0, 180.0):
                ang = float(yaw) + math.pi + math.radians(offset_deg)
                eye = np.array([float(pos[0]) + math.cos(ang) * back,
                                float(pos[1]) + math.sin(ang) * back, floor_z + height])
                # NOT the inflated grid here: a 0.5 m corridor's centre line is exactly at the inflation radius, so
                # the inflated test rejected every pose that could see the robot inside a passage
                if self.occupancy is not None and not self.occupancy.is_free(float(eye[0]), float(eye[1]),
                                                                             inflated=False):
                    continue
                R, _pitch = look_at(eye, aim)
                vis = rv.frame_visibility(pos, base_quat_wxyz, eye, quat_from_matrix(R), hfov_deg=self.hfov_deg,
                                          width=self.width, height=self.height, margin=self.margin,
                                          blocked=self.blocked)
                if vis["visible"]:
                    return eye, aim, {"candidate": "emergency", "visible": True,
                                      "inside_share": vis["inside_share"]}
        return None

    def _throat_is_short(self, pos: np.ndarray, yaw: float) -> bool:
        """A DOOR is a short constriction; a corridor is not -- free space must open up within ~1.5 m ahead.

        The house's passages are 0.48-0.55 m wide, so clearance alone cannot tell a doorway from a long corridor:
        freezing the camera inside a corridor would hold a static shot for metres. Sampling clearance ahead along the
        heading separates them: past a door the next room is open within about a metre and a half.
        """
        for ahead in (1.0, 1.5):
            x = float(pos[0]) + math.cos(float(yaw)) * ahead
            y = float(pos[1]) + math.sin(float(yaw)) * ahead
            if self.clearance_at(x, y) >= 0.8:
                return True
        return False

    def _doorway_anchor(self, door: dict) -> tuple[np.ndarray | None, float]:
        """The camera spot in the room being LEFT: on the door axis, behind the throat, raised.

        Sitting on the axis is the point of it: the throat is the only hole in the wall between this room and the
        next one, so a camera behind the throat on that axis sees the robot approach, cross and walk out. Session 14
        put the camera 1.8 m back along the executed TRACK, which at a corner is off-axis and behind a jamb -- it lost
        line of sight in 46 of 47 throats. Shorter booms are tried in turn; ``None`` when none has line of sight.
        """
        throat = np.array([door["xy"][0], door["xy"][1]], dtype=float)
        axis = np.array([door["dir"][0], door["dir"][1]], dtype=float)
        floor_z = float(door["floor_z"])
        from common.cerberus_eval import robot_visibility as rv

        for back in (self.doorway_back_m, 1.25, 1.0, 0.75, 0.55):
            xy = throat - axis * float(back)
            if self.occupancy is not None and not self.occupancy.is_free(float(xy[0]), float(xy[1]),
                                                                         inflated=True):
                continue
            eye = np.array([xy[0], xy[1], floor_z + self.doorway_height_m])
            if self.blocked is not None and rv.segment_blocked(eye, throat, self.blocked):
                continue
            return eye, float(back)
        return None, 0.0

    def _doorway_step(self, base_pos: np.ndarray, target: np.ndarray, dt: float,
                      eye_now: np.ndarray, yaw: float) -> tuple[np.ndarray, np.ndarray, dict] | None:
        """Watch the doorway from the room being left until the robot is :attr:`doorway_release_m` past it.

        Trigger: the robot's own clearance drops below :attr:`throat_clearance_m` (this house's passages are
        0.48-0.55 m, so that means it is in a door throat). The camera takes the axis spot behind the throat at
        :attr:`doorway_height_m` and keeps aiming at the robot; once the robot is ``doorway_release_m`` beyond the
        throat and clear of it, the follow camera takes over again -- "seen walking out, then followed". When line of
        sight degrades the anchor steps toward the throat (never through it), and a hold that still cannot see the
        robot releases, so the follow camera -- which can pick another pose -- takes over instead of showing a wall.
        """
        if not getattr(self, "doorway_hold", False):
            return None
        pos = np.asarray(base_pos, dtype=float)
        clearance = self.clearance_at(float(pos[0]), float(pos[1]))
        active = self._door
        if active is None:
            if clearance > self.throat_clearance_m or not self._throat_is_short(pos, yaw):
                return None
            self._door = {"xy": (float(pos[0]), float(pos[1])),
                          "dir": (math.cos(float(yaw)), math.sin(float(yaw))),
                          "floor_z": float(pos[2]) - BASE_HEIGHT_M,
                          "clearance_m": round(clearance, 3), "nudges": 0}
            anchor, back = self._doorway_anchor(self._door)
            if anchor is None:
                # no axis spot with line of sight: hold where the camera already is (raised), which at least keeps
                # the frame still while the robot crosses; the release rules below bound how long that lasts
                anchor = np.array(eye_now, dtype=float)
                anchor[2] = max(float(anchor[2]), self._door["floor_z"] + self.doorway_height_m)
                back = -1.0
            self._door_anchor = anchor
            self._door["back_m"] = round(float(back), 2)
            self.log.append({"event": "doorway_hold", "at": [round(float(pos[0]), 2), round(float(pos[1]), 2)],
                             "clearance_m": round(clearance, 3), "anchor": [round(float(v), 2) for v in anchor],
                             "back_m": round(float(back), 2)})
            return anchor, target, {"doorway": True, "candidate": "doorway_hold",
                                    "clearance_m": round(clearance, 3)}

        door = active
        assert self._door_anchor is not None
        axis = np.array([door["dir"][0], door["dir"][1]], dtype=float)
        along = (float(pos[0]) - door["xy"][0]) * axis[0] + (float(pos[1]) - door["xy"][1]) * axis[1]
        distance = math.hypot(float(pos[0]) - door["xy"][0], float(pos[1]) - door["xy"][1])
        past = along > self.doorway_release_m and clearance > self.throat_clearance_m + 0.15
        too_far = distance > self.doorway_max_hold_m
        if not past and not too_far and self.blocked is not None:
            from common.cerberus_eval import robot_visibility as rv

            if rv.segment_blocked(self._door_anchor, target, self.blocked) \
                    and int(door.get("nudges", 0)) < self.doorway_nudges:
                # step toward the throat by 0.25 m but never through it: closer to the doorway, still the room
                # being left, and still the doorway-watch shot
                throat = np.array([door["xy"][0], door["xy"][1]], dtype=float)
                floor_z = float(door["floor_z"])
                back = float(door.get("back_m", self.doorway_back_m))
                start_back = back if back > 0 else self.doorway_back_m
                for candidate_back in (max(0.35, start_back - 0.25), 0.35):
                    xy = throat - axis * float(candidate_back)
                    if self.occupancy is not None and not self.occupancy.is_free(
                            float(xy[0]), float(xy[1]), inflated=True):
                        continue
                    eye = np.array([xy[0], xy[1], floor_z + self.doorway_height_m])
                    if rv.segment_blocked(eye, throat, self.blocked):
                        continue
                    self._door_anchor = eye
                    door["back_m"] = round(float(candidate_back), 2)
                    door["nudges"] = int(door.get("nudges", 0)) + 1
                    self.log.append({"event": "doorway_nudge", "back_m": round(float(candidate_back), 2),
                                     "along_m": round(along, 2)})
                    break
            if rv.segment_blocked(self._door_anchor, target, self.blocked) \
                    and int(door.get("nudges", 0)) >= self.doorway_nudges:
                self.log.append({"event": "doorway_release_lost_los", "distance_m": round(distance, 2)})
                self._door = None
                self._door_anchor = None
                return None
        if past or too_far:
            self.log.append({"event": "doorway_release", "along_m": round(along, 2),
                             "distance_m": round(distance, 2),
                             "clearance_m": round(clearance, 3), "reason": "past" if past else "too_far"})
            self._door = None
            self._door_anchor = None
            return None
        return np.array(self._door_anchor, dtype=float), target, {"doorway": True, "candidate": "doorway_hold",
                                                                  "clearance_m": round(clearance, 3)}

    def _track_eye(self, pos: np.ndarray, *, behind_m: float = 1.8, height_m: float = 1.62) -> np.ndarray | None:
        """The point ``behind_m`` back along the robot's executed track, raised to ``height_m`` over the floor.

        Returns None until the track is long enough, or when that point is inside a wall (the track can be shorter
        than the boom at the start of a run).
        """
        track = self._track
        track.append(np.asarray(pos, dtype=float).copy())
        if len(track) < 3:
            return None
        # walk backwards along the track until behind_m of path is covered
        accumulated = 0.0
        index = len(track) - 1
        while index > 0 and accumulated < behind_m:
            accumulated += float(np.linalg.norm(track[index][:2] - track[index - 1][:2]))
            index -= 1
        if accumulated < 0.6 * behind_m:
            # the track is still shorter than a sane boom (the first second of a run): a camera at the robot's own
            # position is a lens into its flank (measured: the hero shot opened on the trunk filling the frame), so
            # the candidate set places the camera instead
            return None
        point = track[index]
        floor_z = float(pos[2]) - BASE_HEIGHT_M
        eye = np.array([point[0], point[1], floor_z + float(height_m)])
        if self.lateral_m:
            # shift sideways relative to the ROBOT's heading (behind-left when the offset is positive)
            heading = float(getattr(self, "_last_yaw", 0.0))
            eye[0] += -math.sin(heading) * self.lateral_m
            eye[1] += math.cos(heading) * self.lateral_m
        if self.occupancy is not None and not self.occupancy.is_free(float(eye[0]), float(eye[1]), inflated=True):
            # slide forward along the track until the eye is in free space (never inside a wall)
            for step_back in range(index + 1, len(track)):
                candidate = track[step_back]
                if self.occupancy.is_free(float(candidate[0]), float(candidate[1]), inflated=True):
                    return np.array([candidate[0], candidate[1], floor_z + float(height_m)])
            return None
        return eye

    # -- main step -------------------------------------------------------------------------------------------
    def step(self, *, base_pos, base_quat_wxyz, yaw: float, dt: float) -> tuple[np.ndarray, np.ndarray, dict]:
        pos = np.asarray(base_pos, dtype=float)
        self._last_yaw = float(yaw)
        target = pos + np.array([0.0, 0.0, 0.35])
        eye_now = (self._eye_filter.first if isinstance(self._eye_filter.first, np.ndarray)
                   else np.array(self._eye_filter.second if self._eye_filter.second is not None else pos, dtype=float))

        held = self._doorway_step(pos, target, dt, eye_now, yaw)
        if held is not None:
            eye, aim, info = held
            eye = np.asarray(self._eye_filter.update(eye, dt), dtype=float)
            aim = np.asarray(self._aim_filter.update(aim, dt), dtype=float)
            return eye, aim, info

        if getattr(self, "track_mode", False):
            track_eye = self._track_eye(pos)
            if track_eye is not None:
                aim = pos + np.array([0.0, 0.0, 0.35])
                R, pitch = look_at(track_eye, aim)
                q = quat_from_matrix(R)
                from common.cerberus_eval import robot_visibility as rv

                vis = rv.frame_visibility(pos, tuple(float(v) for v in base_quat_wxyz), track_eye, q,
                                          hfov_deg=self.hfov_deg, width=self.width, height=self.height,
                                          margin=self.margin, blocked=self.blocked)
                if vis["visible"]:
                    self._last_visible_eye = np.asarray(track_eye, dtype=float)
                    self.current = "track"
                    eye = np.asarray(self._eye_filter.update(track_eye, dt), dtype=float)
                    aim = np.asarray(self._aim_filter.update(aim, dt), dtype=float)
                    return eye, aim, {"candidate": "track", "visible": True, "pitch_deg": round(float(pitch), 2),
                                      "inside_share": vis["inside_share"]}

        scored = []
        for cand, eye in candidate_eyes(pos, yaw, self.candidates):
            score, detail = score_camera(eye, pos + np.array([0.0, 0.0, cand.aim_lift_m]),
                                         base_pos=pos, base_quat_wxyz=base_quat_wxyz,
                                         occupancy=self.occupancy, blocked=self.blocked,
                                         hfov_deg=self.hfov_deg, width=self.width, height=self.height,
                                         margin=self.margin)
            if cand.name == self.current:
                score += 0.5  # incumbent advantage: a switch must be worth it
            scored.append((score, cand, eye, detail))
        scored.sort(key=lambda row: row[0], reverse=True)
        best_score, best, best_eye, best_detail = scored[0]
        incumbent = next((row for row in scored if row[1].name == self.current), None)
        chosen = best
        if incumbent is not None and self.current != best.name:
            if best_score - incumbent[0] < self.switch_margin:
                chosen = incumbent[1]
            else:
                if self._challenger == best.name:
                    self._challenger_s += dt
                else:
                    self._challenger = best.name
                    self._challenger_s = 0.0
                if self._challenger_s < self.hold_s:
                    chosen = incumbent[1]
                else:
                    self._challenger = None
        # nothing in the candidate set sees the robot: search a ring around it before settling for a blind hold.
        # The held pose is what produced the long hidden stretches the gate measures (2.4-2.8 s), so a visible pose,
        # even an unusual one, wins.
        if not best_detail.get("visible", False):
            emergency = self._emergency_pose(pos, base_quat_wxyz, yaw)
            if emergency is not None:
                eye_e, aim_e, detail_e = emergency
                self.current = "emergency"
                self._last_visible_eye = np.asarray(eye_e, dtype=float)
                self.log.append({"t": None, "event": "emergency_pose", "inside_share": detail_e.get("inside_share")})
                eye = np.asarray(self._eye_filter.update(eye_e, dt), dtype=float)
                aim = np.asarray(self._aim_filter.update(aim_e, dt), dtype=float)
                return eye, aim, detail_e
        # still nothing: keep the last pose that did (a held shot beats a blind cut)
        if not best_detail.get("visible", False) and self._last_visible_eye is not None:
            eye_hold = np.array(self._last_visible_eye, dtype=float)
            eye_hold[2] = float(pos[2]) - BASE_HEIGHT_M + 1.55
            eye = np.asarray(self._eye_filter.update(eye_hold, dt), dtype=float)
            aim = np.asarray(self._aim_filter.update(pos + np.array([0.0, 0.0, 0.35]), dt), dtype=float)
            detail = dict(best_detail)
            detail["candidate"] = "hold"
            detail["visible"] = False
            return eye, aim, detail
        if chosen.name != self.current:
            self.log.append({"t": None, "event": "camera_switch", "from": self.current, "to": chosen.name,
                             "score": round(float(best_score), 2)})
        self.current = chosen.name
        eye = next(row[2] for row in scored if row[1].name == chosen.name)
        if detail.get("visible", False):
            self._last_visible_eye = np.asarray(eye, dtype=float)
        detail = next(row[3] for row in scored if row[1].name == chosen.name)
        aim = pos + np.array([0.0, 0.0, chosen.aim_lift_m])
        eye = np.asarray(self._eye_filter.update(np.asarray(eye, dtype=float), dt), dtype=float)
        aim = np.asarray(self._aim_filter.update(aim, dt), dtype=float)
        detail = dict(detail)
        detail["candidate"] = chosen.name
        detail["score"] = round(float(best_score), 2)
        return eye, aim, detail


class CriticallyDamped2:
    """A critically damped second-order low-pass (two identical first-order lags at ``freq_hz``).

    Gate v3 asks for the chase target to be filtered at about 1.5 Hz in position and yaw so the scene's
    high-frequency motion (gait bobbing, physics contacts) does not shake the frame. Two equal time constants give
    the critically damped response ``w0^2 / (s + w0)^2``: no overshoot, no ringing. ``update`` returns the filtered
    value; ``value`` is the current state, and the same class is used by ``scripts/host/clip_qa.py`` to score the
    residual high-frequency energy of a logged camera track.
    """

    def __init__(self, freq_hz: float = 1.5) -> None:
        if freq_hz <= 0:
            raise ValueError("freq_hz must be positive")
        self.tau = 1.0 / (2.0 * math.pi * float(freq_hz))
        self.first: float | np.ndarray | None = None
        self.second: float | np.ndarray | None = None

    def reset(self, value) -> None:
        self.first = np.array(value, dtype=float)
        self.second = np.array(value, dtype=float)

    def update(self, value, dt: float):
        target = np.asarray(value, dtype=float)
        if self.first is None:
            self.reset(target)
        k = float(dt) / (self.tau + float(dt))  # exact first-order discretisation, stable for any dt > 0
        self.first = self.first + k * (target - self.first)
        self.second = self.second + k * (self.first - self.second)
        return self.second if isinstance(value, np.ndarray) or np.ndim(value) else float(self.second)


@dataclass
class PoseLog:
    """Per-frame world poses of the base and every camera, in the schema clip_qa reads."""

    camera: str
    width: int
    height: int
    hfov_deg: float
    frames: list[dict[str, Any]] = field(default_factory=list)

    def append(self, *, t: float, base_pos, base_quat_wxyz, cam_pos, cam_quat_wxyz) -> None:
        self.frames.append({
            "t": round(float(t), 4),
            "base_pos": [round(float(v), 5) for v in base_pos],
            # stored xyzw, the convention pxr and the QA gate use
            "base_quat_xyzw": [round(float(v), 6) for v in (base_quat_wxyz[1], base_quat_wxyz[2],
                                                            base_quat_wxyz[3], base_quat_wxyz[0])],
            "cam_pos": [round(float(v), 5) for v in cam_pos],
            "cam_quat_xyzw": [round(float(v), 6) for v in (cam_quat_wxyz[1], cam_quat_wxyz[2],
                                                           cam_quat_wxyz[3], cam_quat_wxyz[0])],
        })

    def payload(self) -> dict[str, Any]:
        return {"schema": POSE_SCHEMA, "camera": self.camera, "width": self.width, "height": self.height,
                "hfov_deg": self.hfov_deg, "frames": self.frames}

    def write(self, path: Path | str) -> Path:
        from common.cerberus_eval.atomic_io import write_json_atomic

        return write_json_atomic(path, self.payload())


# ---- Isaac side ------------------------------------------------------------------------------------------------

@dataclass
class CameraSpec:
    name: str
    kind: str                     # "ego" | "chase" | "overview" | "closeup"
    resolution: tuple[int, int]
    hfov_deg: float = 90.0
    offset: tuple[float, float, float] = (0.30, 0.0, 0.08)   # ego/closeup: in the base frame
    pitch_down_deg: float = 17.0
    distance: float = 1.6         # chase
    height: float = 0.9
    near_clip_m: float = 0.05     # walls/cushions closer than this are hidden instead of filling the frame
    world_pose: tuple[float, float, float, float, float] | None = None  # overview: x, y, z, yaw, pitch


def focal_length_for(hfov_deg: float, horizontal_aperture_mm: float = 20.955) -> float:
    return (horizontal_aperture_mm / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def _current_stage():
    """The open USD stage: ``omni.usd``'s context when Kit is running, ``pxr.Usd``'s context otherwise.

    ``pxr.Usd.GetContext`` does not exist in the USD build that ships with Isaac Sim 6.2 (measured 2026-11-23:
    ``AttributeError: module 'pxr.Usd' has no attribute 'GetContext'``), and importing ``pxr`` before ``omni.usd``
    breaks the Kit context anyway, so ask omni.usd first.
    """
    try:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if stage is not None:
            return stage
    except (ImportError, AttributeError):
        pass
    from pxr import Usd

    return Usd.GetContext().GetStage()


class CameraRig:
    """Creates the camera prims, keeps the chase camera behind the robot, and captures RGB frames.

    ``robot_prim_path`` is the base-link prim (e.g. ``/World/envs/env_0/Robot/Geometry/base``): the EGO camera is
    parented *under* it, so its transform to the base is constant by construction and the QA gate can verify it.
    """

    def __init__(self, *, robot_prim_path: str, specs: list[CameraSpec], stage: Any = None,
                 segment_robot: bool = False):
        from pxr import Gf, Usd, UsdGeom

        self._Usd, self._UsdGeom, self._Gf = Usd, UsdGeom, Gf
        self.stage = stage or _current_stage()
        self.robot_prim_path = robot_prim_path
        self.specs = {spec.name: spec for spec in specs}
        self.paths: dict[str, str] = {}
        self._render_products: dict[str, Any] = {}
        self._annotators: dict[str, Any] = {}
        self._seg_annotators: dict[str, Any] = {}
        self._sem_annotators: dict[str, Any] = {}
        self._robot_labelled = False
        self.segment_robot = bool(segment_robot)
        self._chase_yaw: float | None = None
        self._yaw_filter: CriticallyDamped2 | None = None
        self._eye_filter: CriticallyDamped2 | None = None
        self.filter_hz: float = 1.5
        # Session 14: a policy-based chase camera. When set, it replaces the single fixed boom (candidate positions,
        # line-of-sight scoring, doorway hold); when None the session-13 chase geometry is used unchanged.
        self.chase_policy: ChasePolicy | None = None
        self.visibility_log: list[dict] = []
        self._authored: dict[str, tuple[np.ndarray, tuple[float, ...]]] = {}
        self._create()

    # -- prims
    def _create(self) -> None:
        UsdGeom = self._UsdGeom
        for spec in self.specs.values():
            # All cameras are world prims placed from the articulation pose each frame. Parenting the EGO camera
            # under the base prim inherited that prim's own rotation (the fused ARX5 base link is rolled 90 deg),
            # which produced sideways frames; a world prim with an explicit body-frame offset does not.
            path = f"/World/cerberus_cameras/{spec.name}"
            camera = UsdGeom.Camera.Define(self.stage, path)
            camera.CreateFocalLengthAttr(focal_length_for(spec.hfov_deg))
            camera.CreateHorizontalApertureAttr(20.955)
            camera.CreateClippingRangeAttr(self._Gf.Vec2f(max(0.02, float(spec.near_clip_m)), 1000.0))
            xform = UsdGeom.Xformable(camera)
            xform.AddTranslateOp()
            xform.AddOrientOp()
            self.paths[spec.name] = path
            self._place_static(spec)

    def _place_static(self, spec: CameraSpec) -> None:
        if spec.kind == "ego":
            self._set_local(spec.name, np.array(spec.offset), spec.pitch_down_deg)
        elif spec.kind == "closeup":
            # a fixed pose relative to the robot, to the front-right, looking at the arm
            self._set_local(spec.name, np.array(spec.offset), spec.pitch_down_deg)
        elif spec.kind == "overview" and spec.world_pose is not None:
            x, y, z, yaw, pitch = spec.world_pose
            self._set_world(spec.name, np.array([x, y, z]), yaw, pitch)

    def _set_local(self, name: str, offset: np.ndarray, pitch_down_deg: float) -> None:
        """Position/orient the camera in its parent's frame (used for the EGO camera under the base)."""
        R = rotation_from_forward(forward_from_yaw_pitch(0.0, math.radians(pitch_down_deg)))
        q = quat_from_matrix(R)
        self._write_xform(name, offset, q)

    def _set_world(self, name: str, eye: np.ndarray, yaw: float, pitch_down_deg: float) -> None:
        R = rotation_from_forward(forward_from_yaw_pitch(yaw, math.radians(pitch_down_deg)))
        q = quat_from_matrix(R)
        self._write_xform(name, eye, q)

    def _write_xform(self, name: str, pos: np.ndarray, quat_wxyz: tuple[float, ...]) -> None:
        prim = self.stage.GetPrimAtPath(self.paths[name])
        xform = self._UsdGeom.Xformable(prim)
        ops = {op.GetOpName(): op for op in xform.GetOrderedXformOps()}
        translate = ops.get("xformOp:translate") or xform.AddTranslateOp()
        orient = ops.get("xformOp:orient") or xform.AddOrientOp()
        self._authored[name] = (np.array([float(pos[0]), float(pos[1]), float(pos[2])]), tuple(quat_wxyz))
        translate.Set(self._Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
        w, x, y, z = quat_wxyz
        orient.Set(self._Gf.Quatf(float(w), float(x), float(y), float(z)))

    # -- per-step
    def world_pose(self, name: str) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        """The camera's world pose. On Isaac Lab 3.0 the articulation poses live in Fabric and the USD xforms are not
        refreshed, so the transform this rig authored is authoritative (the stage read is only a fallback)."""
        if name in self._authored:
            pos, quat = self._authored[name]
            return np.array(pos), tuple(quat)
        prim = self.stage.GetPrimAtPath(self.paths[name])
        m = self._UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        t = m.ExtractTranslation()
        q = m.ExtractRotationQuat()
        imag = q.GetImaginary()
        return np.array([t[0], t[1], t[2]]), (q.GetReal(), imag[0], imag[1], imag[2])

    def base_pose(self) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        prim = self.stage.GetPrimAtPath(self.robot_prim_path)
        m = self._UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
        t = m.ExtractTranslation()
        q = m.ExtractRotationQuat()
        imag = q.GetImaginary()
        return np.array([t[0], t[1], t[2]]), (q.GetReal(), imag[0], imag[1], imag[2])

    def update(self, *, low_pass: float = 0.25, base_pos=None, base_quat_wxyz=None, occupancy=None,
               dt: float | None = None) -> None:
        """Place the moving cameras from the robot's live pose.

        `base_pos`/`base_quat_wxyz` should come from the articulation's physics state: on Isaac Lab 3.0 the USD xform
        of the robot is not refreshed, so reading the stage (the fallback) leaves the chase camera parked (measured
        2026-11-23: the logged camera never moved while the robot walked).
        """
        if base_pos is None or base_quat_wxyz is None:
            base_pos, base_quat = self.base_pose()
        else:
            base_pos, base_quat = np.asarray(base_pos, dtype=float), tuple(float(v) for v in base_quat_wxyz)
        yaw = yaw_of(base_quat)
        if self._chase_yaw is None:
            self._chase_yaw = yaw
        else:
            delta = math.atan2(math.sin(yaw - self._chase_yaw), math.cos(yaw - self._chase_yaw))
            self._chase_yaw += low_pass * delta
        # getattr: unit tests drive update() on a rig built without __init__ (no pxr, no stage)
        if getattr(self, "_yaw_filter", None) is None:
            self._yaw_filter = CriticallyDamped2(getattr(self, "filter_hz", 1.5))
            self._eye_filter = CriticallyDamped2(getattr(self, "filter_hz", 1.5))
        step = float(dt) if dt else 1.0 / 30.0
        smoothed_yaw = self._yaw_filter.update(self._chase_yaw, step)
        for spec in self.specs.values():
            if spec.kind != "chase":
                continue
            policy = getattr(self, "chase_policy", None)
            if policy is not None:
                eye, aim, info = policy.step(base_pos=base_pos, base_quat_wxyz=base_quat,
                                             yaw=self._chase_yaw, dt=step)
                R, pitch = look_at(eye, aim)
                info = dict(info)
                info["pitch_deg"] = round(float(pitch), 2)
                self.visibility_log.append(info)
                self._write_xform(spec.name, eye, quat_from_matrix(R))
                continue
            boom = spec.distance
            extra_height, extra_pitch = 0.0, 0.0
            if occupancy is not None:
                boom, _pulled = clear_boom(base_pos, float(smoothed_yaw), distance=spec.distance,
                                           height=spec.height, occupancy=occupancy)
                # a robot facing a wall puts that wall in frame: raise and pitch down instead (session 10)
                extra_height, extra_pitch = chase_adjust_for_wall(base_pos, float(smoothed_yaw), occupancy,
                                                                  height=spec.height)
            # scale the height with a pulled-in boom so the look angle (and the robot in frame) stays the same, but
            # never below 75 % of the nominal height: an eye at knee level looks up at the robot past the floor
            height = spec.height * (boom / spec.distance) if spec.distance > 0 else spec.height
            height = max(0.75 * spec.height, height) + extra_height
            eye, R = chase_pose(base_pos, float(smoothed_yaw), distance=boom, height=height,
                                pitch_down_deg=spec.pitch_down_deg + extra_pitch)
            eye = np.asarray(self._eye_filter.update(np.asarray(eye, dtype=float), step), dtype=float)
            self._write_xform(spec.name, eye, quat_from_matrix(R))
        for spec in self.specs.values():
            if spec.kind != "ego":
                continue
            # body-mounted: world pose = base pose * fixed local offset, with a fixed downward pitch
            R_base = quat_to_matrix(base_quat)
            world = np.asarray(base_pos, dtype=float) + R_base @ np.asarray(spec.offset, dtype=float)
            R_local = rotation_from_forward(forward_from_yaw_pitch(0.0, math.radians(spec.pitch_down_deg)))
            q_world = quat_from_matrix(R_base @ R_local)
            self._write_xform(spec.name, world, q_world)
            self._authored[spec.name] = (np.asarray(world, dtype=float), tuple(float(v) for v in q_world))

    # -- capture
    def _ensure_products(self) -> None:
        if self._render_products or getattr(self, "_vp_windows", None):
            return
        rep = None
        for attempt in range(3):
            try:
                import omni.replicator.core as rep
                break
            except ModuleNotFoundError:
                # the extension is loaded asynchronously after app launch; give it app updates, then retry
                try:
                    import omni.kit.app

                    for _ in range(100):
                        omni.kit.app.get_app().update()
                except Exception:  # noqa: BLE001
                    pass
                rep = None
        if rep is None:
            # Some images ship replicator in extscache without enabling it; a headless viewport capture works
            # without it (verified 2026-11-24: capture_viewport_to_file, ~10 app updates per frame).
            from omni.kit.viewport.utility import create_viewport_window

            self._vp_windows = {}
            for spec in self.specs.values():
                window = create_viewport_window(f"capture_{spec.name}", width=int(spec.resolution[0]),
                                                height=int(spec.resolution[1]))
                window.viewport_api.camera_path = self.paths[spec.name]
                self._vp_windows[spec.name] = window
            print("[camera_rig] using headless viewport capture (no replicator)", flush=True)
            if self.segment_robot:
                print("[camera_rig] no replicator: robot segmentation masks are UNAVAILABLE; the robot-in-world "
                      "gate will fail this clip", flush=True)
            return
        for spec in self.specs.values():
            rp = rep.create.render_product(self.paths[spec.name], spec.resolution)
            annotator = rep.annotators.get("rgb")
            annotator.attach(rp)
            self._render_products[spec.name] = rp
            self._annotators[spec.name] = annotator
            if self.segment_robot:
                try:
                    seg = rep.annotators.get("instance_segmentation")
                    seg.attach(rp)
                    self._seg_annotators[spec.name] = seg
                except Exception as exc:  # noqa: BLE001 - report once; the gate will refuse the clip
                    print(f"[camera_rig] instance_segmentation unavailable ({type(exc).__name__}: {exc})",
                          flush=True)
                try:
                    sem = rep.annotators.get("semantic_segmentation")
                    sem.attach(rp)
                    self._sem_annotators[spec.name] = sem
                except Exception as exc:  # noqa: BLE001
                    print(f"[camera_rig] semantic_segmentation unavailable ({type(exc).__name__}: {exc})",
                          flush=True)

    def label_robot_semantics(self) -> int:
        """Give every robot prim a ``class:robot`` semantic so the semantic AOV can name it.

        Measured session 7: the scene meshes appear in instance segmentation (stable IDs) while the robot's 19 link
        prims are skipped ("renderer instances without a stable ID"), so an instance mask cannot see the robot at all.
        The semantic AOV labels prims by authored semantics instead; this authors them on the robot subtree.
        """
        if getattr(self, "_robot_labelled", False):
            return 0
        from pxr import Semantics, Usd

        root = self.stage.GetPrimAtPath(self.robot_prim_path)
        if not root or not root.IsValid():
            return 0
        labelled = 0
        for prim in Usd.PrimRange(root):
            if not prim or not prim.IsValid():
                continue
            try:
                api = Semantics.SemanticsAPI.Apply(prim, "class")
                api.CreateSemanticTypeAttr().Set("class")
                api.CreateSemanticDataAttr().Set("robot")
                labelled += 1
            except Exception:  # noqa: BLE001 - an unconvertible prim simply stays unlabelled
                continue
        self._robot_labelled = True
        print(f"[camera_rig] labelled {labelled} robot prims class:robot", flush=True)
        return labelled

    def _capture_viewport(self, name: str) -> np.ndarray:
        import os
        import tempfile

        import omni.kit.app
        from PIL import Image

        app = omni.kit.app.get_app()
        window = self._vp_windows[name]
        window.viewport_api.camera_path = self.paths[name]
        for _ in range(2):
            app.update()
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        from omni.kit.viewport.utility import capture_viewport_to_file

        capture_viewport_to_file(window.viewport_api, path)
        for _ in range(120):
            app.update()
            if os.path.getsize(path) > 0:
                break
        try:
            frame = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        finally:
            os.unlink(path)
        return frame

    def capture(self, name: str) -> np.ndarray:
        """One RGB frame (H, W, 3) uint8 (Replicator annotator or the headless viewport fallback).

        `sim.render()` alone leaves the RGB annotator empty on Sim 6.2 (measured 2026-11-23: shape (0,)), so the
        frame is requested through the orchestrator, which blocks until the render products have new data.
        """
        self._ensure_products()
        import omni.kit.app

        # Measured 2026-11-23 on Sim 6.2: rep.orchestrator.step(rt_subframes=1) costs 15.0 s per frame in this
        # 137-light scene, while pumping the app after sim.render() delivers the same 1280x720x4 frame in 0.11 s.
        # The orchestrator is kept only as a fallback for a stack where the pump yields nothing.
        app = omni.kit.app.get_app()
        app.update()
        data = self._annotators[name].get_data()
        if getattr(data, "size", None) == 0:
            import omni.replicator.core as rep

            rep.orchestrator.step(rt_subframes=2)
            data = self._annotators[name].get_data()
        return rgb_from_annotator_data(data)

    def capture_robot_mask(self, name: str) -> np.ndarray | None:
        """Boolean (H, W) robot mask for the frame just rendered, from instance segmentation; None if unavailable.

        Replicator hands back ids plus ``idToLabels`` (a prim path per id). The robot is every id whose label names
        the Robot prim. This is the evidence the "robot in world" gate uses: where the robot ACTUALLY appears in the
        picture, not where the log says it should be.
        """
        if not self.segment_robot or name not in self._seg_annotators:
            return None
        from common.cerberus_eval.robot_mask import instance_ids_and_labels, robot_mask_from_labels

        import omni.kit.app

        app = omni.kit.app.get_app()
        data = self._seg_annotators[name].get_data()
        for _ in range(2):
            if getattr(data, "size", None) == 0 and not isinstance(data, dict):
                app.update()
                data = self._seg_annotators[name].get_data()
                continue
            if isinstance(data, dict) and np.asarray(data.get("data", [])).size == 0:
                app.update()
                data = self._seg_annotators[name].get_data()
                continue
            break
        try:
            import os

            ids, labels = instance_ids_and_labels(data)
            if os.environ.get("CERBERUS_REPLAY_DEBUG") == "1" and not getattr(self, "_mask_debug_done", False):
                self._mask_debug_done = True
                uniq = np.unique(ids)[:16].tolist()
                sample = list(labels.items())[:12]
                print(f"[mask-debug] type={type(data).__name__} keys="
                      f"{list(data)[:6] if isinstance(data, dict) else None} ids_shape={np.asarray(ids).shape} "
                      f"unique={uniq} labels={sample}", flush=True)
        except Exception as exc:  # noqa: BLE001 - a mask that cannot be read is reported, never invented
            print(f"[camera_rig] robot mask read failed ({type(exc).__name__}: {exc})", flush=True)
            return None
        if ids.ndim != 2:
            return None
        mask = robot_mask_from_labels(ids, labels)
        if not mask.any() and name in self._sem_annotators:
            # fall back to the semantic AOV: the robot's prims carry class:robot after label_robot_semantics()
            sem_data = self._sem_annotators[name].get_data()
            try:
                sem_ids, sem_labels = instance_ids_and_labels(sem_data)
                if sem_ids.ndim == 2 and sem_ids.shape == ids.shape:
                    sem_mask = robot_mask_from_labels(sem_ids, sem_labels, markers=("robot",))
                    if sem_mask.any():
                        mask = sem_mask
                        if not getattr(self, "_sem_debug_done", False):
                            self._sem_debug_done = True
                            print(f"[mask-debug] semantic fallback robot pixels={int(mask.sum())}", flush=True)
            except Exception:  # noqa: BLE001
                pass
        if os.environ.get("CERBERUS_REPLAY_DEBUG") == "1" and not getattr(self, "_mask_sum_done", False):
            self._mask_sum_done = True
            print(f"[mask-debug] robot pixels={int(mask.sum())} of {mask.size}", flush=True)
        return mask

    def close(self) -> None:
        for rp in self._render_products.values():
            try:
                rp.destroy()
            except Exception:  # noqa: BLE001 - teardown must never mask the run's verdict
                pass
        self._render_products.clear()
        self._annotators.clear()
        getattr(self, "_seg_annotators", {}).clear()
        getattr(self, "_sem_annotators", {}).clear()


def rgb_from_annotator_data(data) -> np.ndarray:
    """Normalise what a Replicator RGB annotator returns to (H, W, 3) uint8.

    Replicator 1.13 (Sim 6.2) hands back the array itself; older versions wrap it as ``{"data": array}``.
    Measured 2026-11-23: ``data["data"]`` on an ndarray raised ``IndexError: only integers ... are valid indices``.
    """
    import numpy as np

    if isinstance(data, dict):
        data = data.get("data", data)
    rgb = np.asarray(data)
    if rgb.dtype.kind == "f":
        scale = 255.0 if float(np.nanmax(rgb, initial=0.0)) <= 1.5 else 1.0
        rgb = np.clip(rgb * scale, 0, 255).round().astype(np.uint8)
    if rgb.ndim == 3 and rgb.shape[0] in (3, 4) and rgb.shape[1] > 8 and rgb.shape[2] > 8:
        rgb = np.moveaxis(rgb, 0, -1)  # channels-first layouts
    if rgb.ndim == 3:
        if rgb.shape[2] > 3:
            rgb = rgb[..., :3]
        elif rgb.shape[2] < 3:
            rgb = rgb[..., 0]
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=-1)
    rgb = np.ascontiguousarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.uint8)
    return rgb


def pose_log_for(spec: CameraSpec) -> PoseLog:
    return PoseLog(camera=spec.kind, width=spec.resolution[0], height=spec.resolution[1], hfov_deg=spec.hfov_deg)


def write_poses(path: Path | str, log: PoseLog) -> Path:
    return log.write(path)
