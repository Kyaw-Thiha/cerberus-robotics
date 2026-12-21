"""Plan validator tests: unknown skills/ids, precondition order, drawer state, schema, step limit."""

from __future__ import annotations

import copy
import json

from planning.task_orchestrator.executor import SkillStep
from planning.task_orchestrator.planner.core.scene import SceneGraph
from planning.task_orchestrator.planner.core.validator import (
    StepListValidator,
    validate_steps,
)


def _step(skill, **params):
    return SkillStep(skill, params)


def chain_a():
    return [
        _step("navigate", target_id="counter"),
        _step("pick", object_id="cube", target_id="counter"),
        _step("navigate", target_id="table"),
        _step("place", object_id="cube", target_id="plate"),
    ]


def chain_b():
    return [
        _step("navigate", target_id="drawer"),
        _step("articulated_open", object_id="drawer", target_id="drawer", action="open"),
        *chain_a(),
    ]


def validator(skills, max_steps=12):
    return StepListValidator(skills, max_steps)


def test_valid_chain_a_and_b(scene, skills):
    for steps in (chain_a(), chain_b()):
        result = validator(skills).validate(steps, scene)
        assert result.valid and result.reasons == ()
        assert bool(result)
    assert validate_steps(chain_a(), scene, skills, max_steps=4).valid


def test_unknown_skill(scene, skills):
    result = validator(skills).validate([_step("teleport", target_id="counter")], scene)
    assert not result.valid
    assert any("unknown skill 'teleport'" in r for r in result.reasons)


def test_unknown_object_id(scene, skills):
    result = validator(skills).validate(
        [_step("pick", object_id="wrench", target_id="counter")], scene)
    assert not result.valid
    assert any("unknown object id 'wrench'" in r for r in result.reasons)


def test_unknown_place_ids(scene, skills):
    cases = [
        [_step("navigate", target_id="balcony")],
        [_step("pick", object_id="cube", target_id="balcony")],
        [_step("pick", object_id="cube", target_id="counter"), _step("place", object_id="cube", target_id="shelf")],
        [_step("articulated_open", object_id="drawer", target_id="handle", action="open")],
    ]
    for steps in cases:
        result = validator(skills).validate(steps, scene)
        assert not result.valid
        assert any("unknown place id" in r for r in result.reasons), result.reasons


def test_place_before_pick_rejected(scene, skills):
    result = validator(skills).validate([_step("place", object_id="cube", target_id="plate")], scene)
    assert not result.valid
    assert any("place before pick" in r and "holding_object" in r for r in result.reasons)


def test_place_wrong_object_rejected(scene, skills):
    steps = [_step("pick", object_id="cube", target_id="counter"), _step("place", object_id="sponge", target_id="plate")]
    result = validator(skills).validate(steps, scene)
    assert not result.valid
    assert any("holding 'cube', not 'sponge'" in r for r in result.reasons)


def test_pick_while_drawer_closed_rejected(scene, skills):
    result = validator(skills).validate([_step("pick", object_id="sponge", target_id="drawer")], scene)
    assert not result.valid
    assert any("container 'drawer' is closed" in r for r in result.reasons)


def test_pick_after_open_drawer_and_place_valid(scene, skills):
    steps = [
        _step("articulated_open", object_id="drawer", target_id="drawer", action="open"),
        _step("pick", object_id="sponge", target_id="drawer"),
        _step("place", object_id="sponge", target_id="plate"),
    ]
    result = validator(skills).validate(steps, scene)
    assert result.valid, result.reasons


def test_close_drawer_again_closes_it(scene, skills):
    steps = [
        _step("articulated_open", object_id="drawer", target_id="drawer", action="open"),
        _step("articulated_open", object_id="drawer", target_id="drawer", action="close"),
        _step("pick", object_id="sponge", target_id="drawer"),
    ]
    result = validator(skills).validate(steps, scene)
    assert not result.valid
    assert any("container 'drawer' is closed" in r for r in result.reasons)


def test_pick_twice_rejected(scene, skills):
    steps = [
        _step("pick", object_id="cube", target_id="counter"),
        _step("pick", object_id="cube", target_id="counter"),
    ]
    result = validator(skills).validate(steps, scene)
    assert not result.valid
    assert any("gripper_empty" in r for r in result.reasons)


def test_non_openable_and_non_place_surface(fixtures_dir, skills):
    raw = json.loads((fixtures_dir / "scene_kitchen.json").read_text(encoding="utf-8"))
    raw["containers"]["bin"] = {
        "category": "bin", "pose": {"x": 0.0, "y": 1.0}, "openable": False, "open": False, "contains": [],
    }
    raw["surfaces"]["shelf"] = {"category": "shelf", "pose": {"x": 0.0, "y": 1.5}, "place_surface": False}
    custom = SceneGraph.from_dict(raw)
    result = validator(skills).validate(
        [_step("articulated_open", object_id="bin", target_id="bin", action="open")], custom)
    assert not result.valid and any("not openable" in r for r in result.reasons)

    steps = [_step("pick", object_id="cube", target_id="counter"), _step("place", object_id="cube", target_id="shelf")]
    result = validator(skills).validate(steps, custom)
    assert not result.valid and any("not a place surface" in r for r in result.reasons)


def test_articulated_open_unknown_or_non_container(scene, skills):
    result = validator(skills).validate([_step("articulated_open", object_id="ghost", target_id="ghost")], scene)
    assert not result.valid and any("unknown object id 'ghost'" in r for r in result.reasons)
    result = validator(skills).validate([_step("articulated_open", object_id="cube", target_id="cube")], scene)
    assert not result.valid and any("not a container" in r for r in result.reasons)


def test_step_limit_rejected(scene, skills):
    result = validator(skills, max_steps=3).validate(chain_a(), scene)
    assert not result.valid
    assert any("exceeds max_steps 3" in r for r in result.reasons)
    assert validator(skills, max_steps=4).validate(chain_a(), scene).valid
    assert not validator(skills, max_steps=5).validate(chain_b(), scene).valid
    assert validator(skills, max_steps=6).validate(chain_b(), scene).valid


def test_empty_and_schema_invalid_rejected(scene, skills):
    empty = validator(skills).validate([], scene)
    assert not empty.valid and any("empty" in r for r in empty.reasons)
    bad = validator(skills).validate([_step("navigate")], scene)
    assert not bad.valid and any("step 1 (navigate)" in r for r in bad.reasons)
    nah = SkillStep("navigate", ["not", "a", "dict"])  # type: ignore[arg-type]
    result = validator(skills).validate([nah], scene)
    assert not result.valid and any("params must be an object" in r for r in result.reasons)


def test_validator_does_not_mutate_scene(scene, skills):
    before = copy.deepcopy(scene.to_dict())
    validator(skills).validate(chain_b(), scene)
    assert scene.to_dict() == before
