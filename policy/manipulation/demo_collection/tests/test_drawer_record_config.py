from pathlib import Path

from policy.manipulation.skills.articulated_open.env_cfg import (
    load_teacher_config,
    look_pose_joint_pos,
    recipe_config,
)

REPO = Path(__file__).resolve().parents[4]
CONFIG = REPO / "policy/manipulation/skills/articulated_open/record_free_base.yaml"


def test_free_base_look_pose_drawer_config():
    cfg = load_teacher_config(str(CONFIG))
    recipe = recipe_config(cfg)
    assert recipe["pin_base"] is False
    assert recipe["cameras"] is True
    assert recipe["start_look_pose"] == "drawer"
    pose = look_pose_joint_pos("drawer")
    assert set(pose) == {"joint1", "joint2", "joint3", "joint4", "joint5", "joint6"}
    assert pose["joint2"] > 1.0
