"""One grasp chooser for all manipulation skills (pure numpy).

Candidates vary approach angle, turn around the object and grasp height. A candidate is
rejected when the object is too wide for the gripper, a finger or palm would touch the object,
table or floor on the way in, or the hand cannot reach it. The best valid candidate is returned.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from common.cerberus_description.go2_arx5_spec import (
    ARX5_GRIPPER_BOXES_TCP_M,
    GO2_ARX5_MOUNT_XYZ,
    GRIPPER_OPEN_M,
)
from policy.interfaces.arx5_kinematics import load_arx5_chain
from policy.manipulation.go2_arx5_stack import layout

CHOOSER_YAML = Path(__file__).with_name("grasp_chooser.yaml")
MIN_CANDIDATES = 50
MAX_CANDIDATES = 200


@dataclass(frozen=True)
class RobotGeometry:
    """Gripper and arm dimensions read from the robot config and arm chain."""

    opening_m: float
    open_half_m: float
    palm_offset_m: float
    boxes: tuple[tuple[str, np.ndarray, np.ndarray, int], ...]
    mount_xyz: tuple[float, float, float]
    chain_span_m: float


@dataclass(frozen=True)
class ObstacleBox:
    center: np.ndarray
    yaw: float
    half_extents: np.ndarray


@dataclass(frozen=True)
class GraspCandidate:
    grasp_pos: np.ndarray
    quat: np.ndarray
    approach_dir: np.ndarray
    approach_start: np.ndarray
    yaw_rad: float
    pitch_deg: float
    height_frac: float
    turn_deg: float
    yaw_base_rad: float
    score: float = 0.0


@dataclass(frozen=True)
class Rejection:
    candidate: GraspCandidate
    reason: str


@dataclass(frozen=True)
class GraspChoice:
    best: GraspCandidate | None
    rejected: tuple[Rejection, ...] = field(default_factory=tuple)
    candidates: int = 0

    def rejected_reasons(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for item in self.rejected:
            out[item.reason] = out.get(item.reason, 0) + 1
        return out


def load_chooser_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else CHOOSER_YAML
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{cfg_path}: grasp chooser config must be a mapping")
    return dict(data)


@lru_cache(maxsize=1)
def load_robot_geometry() -> RobotGeometry:
    chain = load_arx5_chain()
    span = float(sum(float(np.linalg.norm(jt.origin_xyz)) for jt in chain.joints))
    open_half = float(GRIPPER_OPEN_M)
    boxes = []
    palm_front = None
    for name, (center, half) in ARX5_GRIPPER_BOXES_TCP_M.items():
        shift = 1 if name.startswith("left_") else (-1 if name.startswith("right_") else 0)
        boxes.append((name, np.asarray(center, dtype=float), np.asarray(half, dtype=float), shift))
        if name.startswith("palm_"):
            front = float(center[0] + half[0])
            palm_front = front if palm_front is None else max(palm_front, front)
    return RobotGeometry(
        opening_m=2.0 * open_half,
        open_half_m=open_half,
        palm_offset_m=abs(palm_front),
        boxes=tuple(boxes),
        mount_xyz=tuple(float(v) for v in GO2_ARX5_MOUNT_XYZ),
        chain_span_m=span,
    )

def quat_from_yaw_pitch(yaw: float, pitch: float) -> np.ndarray:
    """Hand quaternion (xyzw) from yaw about z and downward pitch about hand y."""
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    qz = np.array([0.0, 0.0, sy, cy])
    qy = np.array([0.0, sp, 0.0, cp])
    return quat_mul(qz, qy)


def quat_mul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    out = np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )
    return out / max(float(np.linalg.norm(out)), 1e-12)


def quat_to_matrix(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _obb_intersect(c1: np.ndarray, r1: np.ndarray, h1: np.ndarray, c2: np.ndarray, r2: np.ndarray, h2: np.ndarray) -> bool:
    """Separating-axis test for two oriented boxes, rejecting early."""
    d = c2 - c1
    axes1 = (r1[:, 0], r1[:, 1], r1[:, 2])
    axes2 = (r2[:, 0], r2[:, 1], r2[:, 2])
    for i, axis in enumerate(axes1):
        p2 = abs(float(np.dot(axes2[0], axis))) * h2[0] + abs(float(np.dot(axes2[1], axis))) * h2[1] + abs(
            float(np.dot(axes2[2], axis))
        ) * h2[2]
        if abs(float(np.dot(d, axis))) > float(h1[i]) + p2 + 1e-9:
            return False
    for j, axis in enumerate(axes2):
        p1 = abs(float(np.dot(axes1[0], axis))) * h1[0] + abs(float(np.dot(axes1[1], axis))) * h1[1] + abs(
            float(np.dot(axes1[2], axis))
        ) * h1[2]
        if abs(float(np.dot(d, axis))) > p1 + float(h2[j]) + 1e-9:
            return False
    for i in range(3):
        for j in range(3):
            axis = np.cross(axes1[i], axes2[j])
            norm = float(np.linalg.norm(axis))
            if norm <= 1e-8:
                continue
            axis = axis / norm
            p1 = abs(float(np.dot(axes1[0], axis))) * h1[0] + abs(float(np.dot(axes1[1], axis))) * h1[1] + abs(
                float(np.dot(axes1[2], axis))
            ) * h1[2]
            p2 = abs(float(np.dot(axes2[0], axis))) * h2[0] + abs(float(np.dot(axes2[1], axis))) * h2[1] + abs(
                float(np.dot(axes2[2], axis))
            ) * h2[2]
            if abs(float(np.dot(d, axis))) > p1 + p2 + 1e-9:
                return False
    return True

def _box_lowest_z(center: np.ndarray, rot: np.ndarray, half: np.ndarray) -> float:
    return float(center[2] - np.sum(np.abs(rot[2, :]) * half))


def _point_obb_distance(point: np.ndarray, center: np.ndarray, rot: np.ndarray, half: np.ndarray) -> float:
    local = rot.T @ (point - center)
    excess = np.maximum(np.abs(local) - half, 0.0)
    return float(np.linalg.norm(excess))


def _cylinder_intersect(
    center: np.ndarray, rot: np.ndarray, half: np.ndarray,
    cyl_center: np.ndarray, radius: float, z_half: float,
) -> bool:
    """True when an oriented box overlaps a vertical cylinder (box sampling + AABB reject)."""
    ext = np.abs(rot) @ half
    if (
        abs(float(center[0] - cyl_center[0])) > float(ext[0]) + radius
        or abs(float(center[1] - cyl_center[1])) > float(ext[1]) + radius
        or abs(float(center[2] - cyl_center[2])) > float(ext[2]) + z_half
    ):
        return False
    # Sample a 3x3x3 grid in the box; catches box corners/edges entering the cylinder.
    for sx in (-1.0, 0.0, 1.0):
        for sy in (-1.0, 0.0, 1.0):
            for sz in (-1.0, 0.0, 1.0):
                p = center + rot @ (half * np.array([sx, sy, sz]))
                if (
                    math.hypot(float(p[0] - cyl_center[0]), float(p[1] - cyl_center[1])) <= radius
                    and abs(float(p[2] - cyl_center[2])) <= z_half
                ):
                    return True
    # Also catch a cylinder slice passing through the box with no box grid point inside it.
    for k in range(3):
        p = np.array([
            cyl_center[0], cyl_center[1],
            float(cyl_center[2] - z_half + (2.0 * z_half) * k / 2.0),
        ])
        if _point_obb_distance(p, center, rot, half) <= 1e-9:
            return True
    return False

def _hand_boxes(tcp: np.ndarray, rot: np.ndarray, geo: RobotGeometry, open_m: float | None = None):
    """World boxes of palm, link5 and both fingers; fingers slide by the prismatic opening."""
    slide = geo.open_half_m if open_m is None else float(open_m)
    out = []
    for name, center_local, half, shift in geo.boxes:
        local = center_local.copy()
        local[1] += shift * slide
        center = tcp + rot @ local
        out.append((name, center, rot, half))
    return out

def object_width_across(grasp_rot: np.ndarray, object_yaw: float, object_size: np.ndarray, shape: str) -> float:
    """Extent of the object along the hand closing axis."""
    if shape == "cylinder":
        return float(object_size[0])
    closing = grasp_rot[:, 1]
    r_obj = _rot_z(object_yaw)
    local = r_obj.T @ closing
    return float(abs(local[0]) * object_size[0] + abs(local[1]) * object_size[1])


def _yaw_bases(yaw_mode: str, object_pos: np.ndarray, object_yaw: float) -> list[float]:
    psi = math.atan2(float(object_pos[1]), float(object_pos[0]))
    if yaw_mode == "radial":
        return [psi]
    if yaw_mode == "narrow_side":
        candidates = [object_yaw + math.pi / 2.0, object_yaw - math.pi / 2.0]
        return sorted(candidates, key=lambda y: abs(_wrap(y - psi)))
    raise ValueError(f"unknown grasp yaw mode {yaw_mode!r}")


def generate_candidates(
    skill: str,
    scene: SceneGeometry,
    cfg: Mapping[str, Any],
    *,
    current_hand: np.ndarray | None = None,
    yaw_mode: str | None = None,
) -> list[GraspCandidate]:
    """Build the candidate grid from the skill settings in the chooser config."""
    skill_cfg = cfg["skills"][skill]
    mode = str(skill_cfg.get("yaw_mode") if yaw_mode is None else yaw_mode)
    object_pos = scene.object_pos
    bases = _yaw_bases(mode, object_pos, scene.object_yaw)
    if mode == "narrow_side":
        bases = _yaw_bases(mode, object_pos, scene.object_yaw)
    turns = [math.radians(float(v)) for v in skill_cfg["turn_offsets_deg"]]
    pitches = [float(v) for v in skill_cfg["pitch_deg"]]
    heights = [float(v) for v in skill_cfg["height_frac"]]
    standoff = float(cfg["grasp"]["approach_standoff_m"])
    height_pref = float(skill_cfg.get("height_pref", cfg["grasp"]["height_pref"]))
    tilt_pref = float(skill_cfg.get("tilt_pref_deg", cfg["grasp"]["tilt_pref_deg"]))
    weights = cfg["grasp"]
    height_obj = float(scene.object_size[2])
    candidates: list[GraspCandidate] = []
    for base_rank, base_yaw in enumerate(bases):
        for turn in turns:
            yaw = _wrap(base_yaw + turn)
            for pitch_deg in pitches:
                pitch = math.radians(pitch_deg)
                rot = quat_to_matrix(quat_from_yaw_pitch(yaw, pitch))
                approach_dir = rot[:, 0]
                for height_frac in heights:
                    grasp = np.asarray(object_pos, dtype=float).copy()
                    grasp[2] += (height_frac - 0.5) * height_obj
                    approach_start = grasp - approach_dir * standoff
                    score = (
                        float(weights["height_weight"]) * abs(height_frac - height_pref)
                        + float(weights["tilt_weight"]) * abs(pitch_deg - tilt_pref) / 30.0
                        + float(weights["turn_weight"]) * abs(math.degrees(turn)) / 90.0
                        + float(weights["base_rank_weight"]) * base_rank
                    )
                    if current_hand is not None:
                        dist = float(np.linalg.norm(approach_start - np.asarray(current_hand, dtype=float)))
                        score += float(weights["travel_weight"]) * dist
                    candidates.append(
                        GraspCandidate(
                            grasp_pos=grasp,
                            quat=quat_from_yaw_pitch(yaw, pitch),
                            approach_dir=approach_dir,
                            approach_start=approach_start,
                            yaw_rad=yaw,
                            pitch_deg=float(pitch_deg),
                            height_frac=float(height_frac),
                            turn_deg=float(math.degrees(turn)),
                            yaw_base_rad=float(base_yaw),
                            score=float(score),
                        )
                    )
    if not MIN_CANDIDATES <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError(
            f"{skill}: {len(candidates)} grasp candidates outside [{MIN_CANDIDATES}, {MAX_CANDIDATES}]"
        )
    return candidates


@dataclass(frozen=True)
class SceneGeometry:
    object_pos: np.ndarray
    object_yaw: float
    object_size: np.ndarray
    object_shape: str
    support_z: float
    floor_z: float
    nominal_height: float
    body_height_range: tuple[float, float]
    obstacles: tuple[ObstacleBox, ...]
    geometry: RobotGeometry


def rejection_reason(candidate: GraspCandidate, scene: SceneGeometry, cfg: Mapping[str, Any]) -> str | None:
    """Return a rejection rule name, or None when the candidate is valid."""
    grasp_cfg = cfg["grasp"]
    geo = scene.geometry
    rot = quat_to_matrix(candidate.quat)
    opening = geo.opening_m
    if float(scene.object_size[0]) > float(grasp_cfg["object_width_limit"]) * opening:
        # The width across this grasp is checked below for non-round objects; a circular object's
        # diameter is its width in every direction.
        if scene.object_shape == "cylinder":
            return "too_wide"
    width = object_width_across(rot, scene.object_yaw, scene.object_size, scene.object_shape)
    if width > float(grasp_cfg["object_width_limit"]) * opening + 1e-12:
        return "too_wide"

    # Reach check against the shoulder height band: the body may crouch or stand tall.
    mount = np.asarray(geo.mount_xyz, dtype=float)
    h_lo, h_hi = scene.body_height_range
    shoulder_lo = h_lo - scene.nominal_height + float(mount[2])
    shoulder_hi = h_hi - scene.nominal_height + float(mount[2])
    target = candidate.grasp_pos
    dz = 0.0
    if target[2] < shoulder_lo:
        dz = shoulder_lo - target[2]
    elif target[2] > shoulder_hi:
        dz = target[2] - shoulder_hi
    radial = float(np.hypot(target[0] - float(mount[0]), target[1] - float(mount[1])))
    reach_dist = math.hypot(radial, dz)
    reach_max = geo.chain_span_m * float(grasp_cfg["reach_fraction"])
    if reach_dist > reach_max or reach_dist < float(grasp_cfg["min_reach_m"]):
        return "unreachable"

    object_box_center = np.asarray(scene.object_pos, dtype=float)
    object_box_rot = _rot_z(scene.object_yaw)
    object_half = 0.5 * np.asarray(scene.object_size, dtype=float)
    obstacles = [
        (ob.center, _rot_z(ob.yaw), ob.half_extents) for ob in scene.obstacles
    ]
    # Sample the straight approach path; finger clearance stays open for the whole way in.
    n_samples = int(grasp_cfg["approach_samples"])
    floor_limit = float(scene.floor_z) + float(grasp_cfg["floor_clearance_m"])
    for k in range(n_samples + 1):
        t = k / float(n_samples)
        tcp = candidate.approach_start + (candidate.grasp_pos - candidate.approach_start) * t
        for name, center, box_rot, half in _hand_boxes(tcp, rot, geo):
            is_palm = not (name.startswith("left_") or name.startswith("right_"))
            if scene.object_shape == "cylinder":
                hits_object = _cylinder_intersect(
                    center, box_rot, half, object_box_center,
                    0.5 * float(scene.object_size[0]), 0.5 * float(scene.object_size[2]),
                )
            else:
                hits_object = _obb_intersect(center, box_rot, half, object_box_center, object_box_rot, object_half)
            if hits_object:
                return "palm_collision" if is_palm else "finger_collision"
            box_low = _box_lowest_z(center, box_rot, half)
            for obstacle in obstacles:
                ob_center, ob_rot, ob_half = obstacle
                if box_low >= float(ob_center[2]) + float(ob_half[2]) + float(grasp_cfg["floor_clearance_m"]):
                    continue
                if _obb_intersect(center, box_rot, half, ob_center, ob_rot, ob_half):
                    return "table_collision"
            if box_low < floor_limit:
                return "floor_collision"

    return None


@lru_cache(maxsize=1)
def _live_ik_solver():
    from policy.ik.live_ik import LiveBodyIK

    return LiveBodyIK(task_config="joint_body_v4", device="cpu")


def _live_ik_solved(candidates: Sequence[GraspCandidate], nominal_height: float, steps: int) -> list[bool]:
    """Last filter: batched live IK at 2 cm / 5 deg with the body free to crouch and lean."""
    import torch

    n = len(candidates)
    positions = []
    quats = []
    for cand in candidates:
        positions.extend([cand.grasp_pos, cand.approach_start])
        quats.extend([cand.quat, cand.quat])
    pos_t = torch.as_tensor(np.asarray(positions, dtype=np.float32))
    quat_t = torch.as_tensor(np.asarray(quats, dtype=np.float32))
    total = 2 * n
    ik = _live_ik_solver()
    ik.reset(None)
    roll = torch.zeros(total, dtype=torch.float32)
    pitch = torch.zeros(total, dtype=torch.float32)
    height = torch.full((total,), float(nominal_height), dtype=torch.float32)
    pos_tol = 0.02
    ori_tol = math.radians(5.0)
    solved = torch.zeros(total, dtype=torch.bool)
    for _ in range(int(steps)):
        res = ik.solve(pos_t, quat_t, roll, pitch, height)
        roll, pitch, height = res["body_roll"], res["body_pitch"], res["body_height"]
        solved = (res["ik_pos_error"] <= pos_tol) & (res["ik_ori_error"] <= ori_tol)
        if bool(solved.all()):
            break
    return [bool(solved[2 * i]) and bool(solved[2 * i + 1]) for i in range(n)]


def choose_grasp(
    skill: str,
    scene: SceneGeometry,
    cfg: Mapping[str, Any] | None = None,
    *,
    current_hand: np.ndarray | None = None,
    yaw_mode: str | None = None,
) -> GraspChoice:
    """Evaluate every candidate and return the best valid one with its rejections."""
    cfg = dict(load_chooser_config() if cfg is None else cfg)
    candidates = generate_candidates(
        skill, scene, cfg, current_hand=current_hand, yaw_mode=yaw_mode
    )
    rejected: list[Rejection] = []
    valid: list[GraspCandidate] = []
    for cand in candidates:
        reason = rejection_reason(cand, scene, cfg)
        if reason is None:
            valid.append(cand)
        else:
            rejected.append(Rejection(cand, reason))
    if not valid:
        return GraspChoice(None, tuple(rejected), len(candidates))
    valid.sort(key=lambda c: (c.score, c.yaw_rad, c.pitch_deg, c.height_frac))
    top_k = int(cfg["grasp"].get("ik_top_k", 6))
    steps = int(cfg["grasp"].get("ik_steps", 30))
    best: GraspCandidate | None = None
    for start in range(0, len(valid), top_k):
        batch = valid[start:start + top_k]
        solved = _live_ik_solved(batch, scene.nominal_height, steps)
        for cand, ok in zip(batch, solved):
            if ok:
                best = cand
                break
        if best is not None:
            break
        for cand in batch:
            rejected.append(Rejection(cand, "ik_unreachable"))
    return GraspChoice(best, tuple(rejected), len(candidates))

def table_obstacle(nominal_height: float) -> ObstacleBox:
    """The solid table block used by the counter and pick_place scenes, in heading frame."""
    half = np.array([layout.TABLE_DEPTH_X / 2.0, layout.TABLE_WIDTH_Y / 2.0, layout.TABLE_TOP_Z / 2.0])
    center = np.array(
        [
            layout.TABLE_FRONT_X + layout.TABLE_DEPTH_X / 2.0,
            0.0,
            layout.TABLE_TOP_Z / 2.0 - float(nominal_height),
        ]
    )
    return ObstacleBox(center, 0.0, half)


def scene_geometry(
    object_pos: Sequence[float],
    object_yaw: float,
    object_size: Sequence[float],
    *,
    object_shape: str = "box",
    support_z: float | None = None,
    nominal_height: float = 0.38,
    body_height_range: tuple[float, float] = (0.20, 0.42),
    obstacles: Sequence[ObstacleBox] = (),
    include_table: bool = False,
    geometry: RobotGeometry | None = None,
) -> SceneGeometry:
    if support_z is None:
        support_z = -float(nominal_height)
    obs = list(obstacles)
    if include_table:
        obs.append(table_obstacle(nominal_height))
    return SceneGeometry(
        object_pos=np.asarray(object_pos, dtype=float),
        object_yaw=float(object_yaw),
        object_size=np.asarray(object_size, dtype=float),
        object_shape=str(object_shape),
        support_z=float(support_z),
        floor_z=-float(nominal_height),
        nominal_height=float(nominal_height),
        body_height_range=(float(body_height_range[0]), float(body_height_range[1])),
        obstacles=tuple(obs),
        geometry=load_robot_geometry() if geometry is None else geometry,
    )
