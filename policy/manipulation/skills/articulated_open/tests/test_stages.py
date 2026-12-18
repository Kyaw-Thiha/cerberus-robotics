import pytest

from policy.manipulation.skills.articulated_open.stages import (
    ENTRY_CONDITIONS,
    StageMachine,
    load_all_stage_machines,
    load_stage_machine,
)


def test_drawer_and_door_stage_names():
    machines = load_all_stage_machines()
    assert set(machines) == {"drawer", "door"}
    assert machines["drawer"].stage_names == (
        "approach_handle",
        "grasp_handle",
        "pull_to_33pct",
        "hold_1s",
    )
    assert machines["door"].stage_names == (
        "approach",
        "grasp_handle",
        "unlatch_turn",
        "swing_to_33pct",
        "hold_1s",
    )


def test_all_reward_weights_are_numeric_first_pass_values():
    total = 0.0
    for machine in load_all_stage_machines().values():
        for stage in machine.stages:
            assert stage.reward_weights, stage.name
            for value in stage.reward_weights.values():
                assert isinstance(value, (int, float)) and not isinstance(value, bool), (
                    stage.name,
                    stage.reward_weights,
                )
                assert value != 0.0
                total += abs(float(value))
    assert total > 0.0


def test_drawer_transitions_are_monotonic():
    m = load_stage_machine("drawer")
    assert m.stage_index({}) == 0
    assert m.stage_index({"ee_at_handle": True}) == 1
    assert m.stage_index({"ee_at_handle": True, "grasp_acquired": True}) == 2
    reached = {
        "ee_at_handle": True,
        "grasp_acquired": True,
        "joint_fraction": 0.33,
        "open_threshold": 0.33,
    }
    assert m.stage_index(reached) == 3
    # below threshold stays in pull_to_33pct once grasp is acquired
    assert m.stage_index({**reached, "joint_fraction": 0.32}) == 2
    # no regression once in hold_1s
    assert m.stage_index({}, current=3) == 3
    assert m.stage_index({"ee_at_handle": True}, current=0) == 1
    assert m.stage_index({"grasp_acquired": True}, current=1) == 2
    new_idx, changed = m.transition(1, {})
    assert (new_idx, changed) == (1, False)
    new_idx, changed = m.transition(1, {"grasp_acquired": True})
    assert (new_idx, changed) == (2, True)
    with pytest.raises(ValueError, match="out of range"):
        m.stage_index({}, current=9)
    with pytest.raises(ValueError, match="unknown stage"):
        m.stage("nope")


def test_door_transitions_require_unlatch_before_swing():
    m = load_stage_machine("door")
    assert m.stage_index({}) == 0
    assert m.stage_index({"ee_at_handle": True}) == 1
    assert m.stage_index({"ee_at_handle": True, "grasp_acquired": True}) == 2
    grasped = {"ee_at_handle": True, "grasp_acquired": True}
    # no swing without unlatch even if the joint fraction is high
    assert m.stage_index({**grasped, "joint_fraction": 0.9, "open_threshold": 0.33}) == 2
    unlatched = {**grasped, "unlatched": True}
    assert m.stage_index(unlatched) == 3
    assert m.stage_index({**unlatched, "joint_fraction": 0.2, "open_threshold": 0.33}) == 3
    assert m.stage_index({**unlatched, "joint_fraction": 0.33, "open_threshold": 0.33}) == 4


def test_entry_condition_callables_on_plain_state():
    assert ENTRY_CONDITIONS["always"]({}) is True
    assert ENTRY_CONDITIONS["ee_at_handle"]({}) is False
    assert ENTRY_CONDITIONS["ee_at_handle"]({"ee_at_handle": True}) is True
    assert ENTRY_CONDITIONS["grasp_acquired"]({"grasp_acquired": 1}) is True
    assert ENTRY_CONDITIONS["unlatched"]({"unlatched": True}) is True
    cond = ENTRY_CONDITIONS["reached_open_fraction"]
    assert cond({"joint_fraction": 0.4, "open_threshold": 0.33}) is True
    assert cond({"joint_fraction": 0.2, "open_threshold": 0.33}) is False
    assert cond({}) is False
    assert cond({"joint_fraction": "x", "open_threshold": 0.33}) is False


def test_invalid_teacher_stage_configs_rejected():
    base = {
        "tasks": {
            "drawer": {
                "skill": "articulated_open",
                "variant": "drawer",
                "stages": [
                    {
                        "name": "approach_handle",
                        "description": "d",
                        "entry_condition": "always",
                        "reward_weights": {"x": "TODO_TUNE"},
                    }
                ],
            }
        }
    }
    assert load_stage_machine("drawer", base).stage_names == ("approach_handle",)

    bad_cond = {**base, "tasks": {"drawer": {**base["tasks"]["drawer"], "stages": [
        {**base["tasks"]["drawer"]["stages"][0], "entry_condition": "nope"}
    ]}}}
    with pytest.raises(ValueError, match="unknown entry_condition"):
        load_stage_machine("drawer", bad_cond)

    bad_weight = {**base, "tasks": {"drawer": {**base["tasks"]["drawer"], "stages": [
        {**base["tasks"]["drawer"]["stages"][0], "reward_weights": {"x": "hardcoded"}}
    ]}}}
    with pytest.raises(ValueError, match="TODO_TUNE"):
        load_stage_machine("drawer", bad_weight)

    missing_field = {**base, "tasks": {"drawer": {**base["tasks"]["drawer"], "stages": [
        {"name": "a", "description": "d", "entry_condition": "always"}
    ]}}}
    with pytest.raises(ValueError, match="missing keys"):
        load_stage_machine("drawer", missing_field)

    dup = {**base, "tasks": {"drawer": {**base["tasks"]["drawer"], "stages": [
        base["tasks"]["drawer"]["stages"][0], base["tasks"]["drawer"]["stages"][0]
    ]}}}
    with pytest.raises(ValueError, match="duplicate stage names"):
        load_stage_machine("drawer", dup)

    with pytest.raises(ValueError, match="unknown teacher task"):
        load_stage_machine("nope", base)
    with pytest.raises(ValueError, match="at least one stage"):
        StageMachine(task="x", variant="x", stages=())
