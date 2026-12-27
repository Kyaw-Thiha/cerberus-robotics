import math

import numpy as np

from policy.manipulation.demo_collection import scenes, skill_env
from policy.manipulation.skills.object_lift import grasp_chooser as gc


def _cfg():
    return gc.load_chooser_config()


def _scene(skill, layout, *, offset_xy=(0.0, 0.0), floor_clearance=False):
    local = skill_env.env_local_layout(skill, layout)
    spec = scenes.OBJECT_SPECS[local["object"]]
    nominal = 0.38
    pos = np.asarray(local["object_pos_env"], dtype=float).copy()
    pos[0] += offset_xy[0]
    pos[1] += offset_xy[1]
    pos[2] -= nominal
    support = float(layout["support_z"]) - nominal
    if floor_clearance:
        pos[2] = -nominal + 0.005
    return gc.scene_geometry(
        pos, float(local["object_yaw_heading"]), spec["size_m"],
        object_shape=spec["shape"], support_z=support,
        nominal_height=nominal, include_table=(skill != "floor_pick"),
    )


def _candidate(scene, yaw, pitch_deg, height_frac=0.5):
    pitch = math.radians(pitch_deg)
    q = gc.quat_from_yaw_pitch(yaw, pitch)
    rot = gc.quat_to_matrix(q)
    grasp = scene.object_pos.copy()
    grasp[2] += (height_frac - 0.5) * scene.object_size[2]
    approach = grasp - rot[:, 0] * 0.12
    return gc.GraspCandidate(grasp, q, rot[:, 0], approach, yaw, pitch_deg, height_frac, 0.0, yaw, 0.0)


def test_every_skill_has_50_to_200_candidates():
    cfg = _cfg()
    for skill in scenes.SKILLS:
        layout = scenes.sample_layout(skill, scenes.TEST_SEEDS[0])
        scene = _scene(skill, layout)
        candidates = gc.generate_candidates(skill, scene, cfg)
        assert 50 <= len(candidates) <= 200, (skill, len(candidates))


def test_too_wide_object_is_rejected():
    cfg = _cfg()
    scene = gc.scene_geometry(
        [0.5, 0.0, -0.30], 0.0, [0.08, 0.08, 0.10], object_shape="box",
        support_z=-0.38, nominal_height=0.38,
    )
    cand = _candidate(scene, 0.0, 60.0)
    assert gc.rejection_reason(cand, scene, cfg) == "too_wide"


def test_finger_collision_is_rejected():
    cfg = _cfg()
    scene = gc.scene_geometry(
        [0.45, 0.0, -0.30], 0.0, [0.05, 0.05, 0.10], object_shape="box",
        support_z=-0.38, nominal_height=0.38,
    )
    cand = _candidate(scene, 0.0, 90.0)
    # Shift the grasp target sideways so one open finger box passes through the object.
    cand = gc.GraspCandidate(
        cand.grasp_pos + np.array([0.0, 0.035, 0.0]), cand.quat, cand.approach_dir,
        cand.approach_start + np.array([0.0, 0.035, 0.0]), cand.yaw_rad, cand.pitch_deg,
        cand.height_frac, cand.turn_deg, cand.yaw_base_rad, cand.score,
    )
    assert gc.rejection_reason(cand, scene, cfg) == "finger_collision"


def test_palm_collision_is_rejected():
    cfg = _cfg()
    # Tall sugar box approached straight down: the palm reaches the top before the middle.
    scene = gc.scene_geometry(
        [0.38, 0.0, -0.08 + 0.0875], 0.0, [0.038, 0.089, 0.175],
        object_shape="box", support_z=-0.08, nominal_height=0.38, include_table=True,
    )
    cand = _candidate(scene, math.pi / 2.0, 90.0)
    assert gc.rejection_reason(cand, scene, cfg) == "palm_collision"


def test_table_and_floor_collision_are_rejected():
    cfg = _cfg()
    scene = gc.scene_geometry(
        [0.38, 0.0, -0.08 + 0.0875], 0.0, [0.038, 0.089, 0.175],
        object_shape="box", support_z=-0.08, nominal_height=0.38, include_table=True,
    )
    low = _candidate(scene, math.pi / 2.0, 0.0, height_frac=0.05)
    low = gc.GraspCandidate(
        low.grasp_pos - np.array([0.0, 0.0, 0.13]), low.quat, low.approach_dir,
        low.approach_start - np.array([0.0, 0.0, 0.13]), low.yaw_rad, low.pitch_deg,
        low.height_frac, low.turn_deg, low.yaw_base_rad, low.score,
    )
    assert gc.rejection_reason(low, scene, cfg) in ("table_collision", "floor_collision")
    floor_scene = gc.scene_geometry(
        [0.45, 0.0, -0.38 + 0.05], 0.0, [0.068, 0.068, 0.10], object_shape="cylinder",
        support_z=-0.38, nominal_height=0.38,
    )
    cand = _candidate(floor_scene, math.pi / 2.0, 0.0, height_frac=0.05)
    assert gc.rejection_reason(cand, floor_scene, cfg) in ("floor_collision", "finger_collision")


def test_unreachable_hand_is_rejected():
    cfg = _cfg()
    scene = gc.scene_geometry(
        [1.5, 0.0, -0.30], 0.0, [0.01, 0.01, 0.02], object_shape="cylinder",
        support_z=-0.38, nominal_height=0.38,
    )
    cand = _candidate(scene, 0.0, 60.0)
    assert gc.rejection_reason(cand, scene, cfg) == "unreachable"


def test_best_grasp_is_valid_and_aims_at_the_wanted_height():
    cfg = _cfg()
    for skill in scenes.SKILLS:
        for seed in scenes.TEST_SEEDS[:5]:
            layout = scenes.sample_layout(skill, seed)
            scene = _scene(skill, layout)
            choice = gc.choose_grasp(skill, scene, cfg)
            assert choice.best is not None, (skill, seed, choice.rejected_reasons())
            # The can is gripped above its middle to keep the fingers off the floor.
            wanted = 0.7 if skill == "floor_pick" else 0.5
            assert abs(choice.best.height_frac - wanted) <= 0.11
            if skill == "counter_pick":
                assert 0.0 <= choice.best.pitch_deg <= 30.0
            if skill == "floor_pick":
                psi = math.atan2(scene.object_pos[1], scene.object_pos[0])
                assert abs((choice.best.yaw_rad - psi + math.pi) % (2 * math.pi) - math.pi) < 0.35


def test_mesh_derived_gripper_boxes_match_stl_bounds_and_include_link5():
    import struct
    from pathlib import Path

    from common.cerberus_description import go2_arx5_spec

    def load(name):
        data = (Path("third_party/arx-model/X5/X5A/meshes") / f"{name}.STL").read_bytes()
        n = struct.unpack("<I", data[80:84])[0]
        pts = []
        for i in range(n):
            arr = struct.unpack("<12fH", data[84 + i * 50:84 + (i + 1) * 50])
            pts.append(np.array(arr[3:12]).reshape(3, 3))
        return np.concatenate(pts)

    boxes = go2_arx5_spec.ARX5_GRIPPER_BOXES_TCP_M
    assert "link5" in boxes
    assert any(k.startswith("left_") for k in boxes) and any(k.startswith("right_") for k in boxes)
    assert any(k.startswith("palm_") for k in boxes)
    tcp = 0.1502
    link_bounds = {
        "link5": load("link5"), "link6": load("link6"), "link7": load("link7"), "link8": load("link8"),
    }
    for name, (center, half) in boxes.items():
        center = np.asarray(center); half = np.asarray(half)
        lo, hi = center - half, center + half
        if name.startswith("palm_"):
            raw = link_bounds["link6"]
            assert lo[0] + tcp >= raw[:, 0].min() - 0.002 and hi[0] + tcp <= raw[:, 0].max() + 0.002
            assert lo[1] >= raw[:, 1].min() - 0.002 and hi[1] <= raw[:, 1].max() + 0.002
            assert lo[2] >= raw[:, 2].min() - 0.002 and hi[2] <= raw[:, 2].max() + 0.002
        elif name.startswith("left_") or name.startswith("right_"):
            link = "link7" if name.startswith("left_") else "link8"
            raw = link_bounds[link]
            origin = (
                np.array([0.08657, 0.024896, -0.0002436])
                if link == "link7" else np.array([0.08657, -0.0249, -0.00024366])
            )
            rlo = lo - origin + np.array([tcp, 0.0, 0.0])
            rhi = hi - origin + np.array([tcp, 0.0, 0.0])
            assert rlo[0] >= raw[:, 0].min() - 0.002 and rhi[0] <= raw[:, 0].max() + 0.002
            assert rlo[1] >= raw[:, 1].min() - 0.002 and rhi[1] <= raw[:, 1].max() + 0.002
            assert rlo[2] >= raw[:, 2].min() - 0.002 and rhi[2] <= raw[:, 2].max() + 0.002
        elif name == "link5":
            raw = link_bounds["link5"]
            q = np.stack([
                raw[:, 0] - 0.02895, -(raw[:, 1]), -(raw[:, 2] - 0.0865)
            ], axis=1) - np.array([tcp, 0.0, 0.0])
            exp_c = (q.min(0) + q.max(0)) / 2.0
            exp_h = (q.max(0) - q.min(0)) / 2.0
            assert np.allclose(center, exp_c, atol=1e-4)
            assert np.allclose(half, exp_h, atol=1e-4)
    # Aggregate extents match the measured mesh bounds (documented source ranges).
    palm_boxes = [v for k, v in boxes.items() if k.startswith("palm_")]
    xlo = min(c[0] - h[0] for c, h in palm_boxes)
    xhi = max(c[0] + h[0] for c, h in palm_boxes)
    ylo = min(c[1] - h[1] for c, h in palm_boxes)
    yhi = max(c[1] + h[1] for c, h in palm_boxes)
    assert abs((xlo + tcp) - 0.0) < 0.002 and abs((xhi + tcp) - 0.084) < 0.002
    assert abs(ylo + 0.087) < 0.002 and abs(yhi - 0.087) < 0.002


def test_live_ik_filter_accepts_reachable_and_rejects_unreachable():
    cands = []
    for pos in ([0.45, 0.0, -0.30], [1.4, 0.0, 0.2]):
        quat = gc.quat_from_yaw_pitch(0.0, math.radians(60.0))
        direction = gc.quat_to_matrix(quat)[:, 0]
        cands.append(gc.GraspCandidate(
            np.array(pos), quat, direction, np.array(pos) - direction * 0.12,
            0.0, 60.0, 0.5, 0.0, 0.0, 0.0,
        ))
    solved = gc._live_ik_solved(cands, 0.38, 30)
    assert solved[0] is True and solved[1] is False
