import numpy as np
import pytest

from policy.interfaces import command_guard as guard_mod
from policy.locomotion.bodies import build_command_guard as builder
from policy.manipulation.demo_collection import scenes, skill_env
from policy.manipulation.skills.articulated_open import drawer_demo
from policy.manipulation.skills.object_lift import expert as lift_expert
from policy.manipulation.skills.object_lift import grasp_chooser
from policy.manipulation.skills.counter_pick import success as counter_success
from policy.manipulation.skills.floor_pick import success as floor_success
from policy.manipulation.skills.pick_place import success as place_success

_LOADERS = {
    "floor_pick": floor_success,
    "counter_pick": counter_success,
    "pick_place": place_success,
}


@pytest.mark.parametrize("skill", list(_LOADERS))
def test_grip_test_layouts_have_a_grasp_inside_the_guard(skill):
    cfg = guard_mod.load_config()
    params = _LOADERS[skill].load_strict_success()
    max_dist = float(params.get("max_grasp_distance_m", params.get("held_dist_tol_m")))
    vcfg = lift_expert.load_variant_config(skill, "default")
    for seed in scenes.seed_list("dev_quick"):
        lay = scenes.sample_grip_test_layout(skill, seed)
        local = skill_env.env_local_layout(skill, lay)
        spec = scenes.OBJECT_SPECS[local["object"]]
        obj = builder._heading_position(lay, lay["object_pos"])
        obstacles = (grasp_chooser.table_obstacle(0.38),) if skill != "floor_pick" else ()
        scene = grasp_chooser.scene_geometry(
            obj, float(local["object_yaw_heading"]), spec["size_m"],
            object_shape=spec["shape"], support_z=float(lay["support_z"]) - 0.38,
            obstacles=obstacles,
        )
        best = grasp_chooser.choose_grasp(
            skill, scene, vcfg["chooser"], max_grasp_distance_m=max_dist
        ).best
        assert best is not None, (skill, seed)
        lift_z = float(obj[2]) + float(params["lift_height_m"]) + float(vcfg["expert"]["lift_margin_m"])
        pts = np.array([
            best.approach_start, best.grasp_pos,
            [best.grasp_pos[0], best.grasp_pos[1], lift_z],
        ])
        moved = np.linalg.norm(guard_mod._pull_reachable(pts, cfg) - pts, axis=1)
        assert float(moved.max()) <= 0.005, (skill, seed, moved)


def test_drawer_grip_test_layouts_are_inside_the_guard():
    cfg = guard_mod.load_config()
    dcfg = drawer_demo.load_config()
    handle = np.array([
        float(dcfg["collision"]["handle_x_closed_m"]),
        0.0,
        float(dcfg["collision"]["handle_z_m"]),
    ])
    approach = float(dcfg["script"]["approach_offset_m"])
    pull = float(dcfg["script"]["pull_target_fraction"]) * float(dcfg["collision"]["drawer_range_m"])
    for seed in scenes.seed_list("dev_quick"):
        lay = scenes.sample_grip_test_layout("drawer", seed)
        assert max(abs(v) for v in lay["robot_pos"][:2]) <= 0.02 + 1e-12
        assert abs(float(lay["robot_yaw"])) <= np.deg2rad(3.0) + 1e-12
        pts = [
            builder._heading_position(lay, handle + np.array([approach, 0.0, 0.0])),
            builder._heading_position(lay, handle),
        ]
        pts += [
            builder._heading_position(lay, handle + np.array([-d, 0.0, 0.0]))
            for d in np.linspace(0.0, pull, 15)
        ]
        pts = np.asarray(pts)
        moved = np.linalg.norm(guard_mod._pull_reachable(pts, cfg) - pts, axis=1)
        assert float(moved.max()) <= 0.005, (seed, moved)
