"""One image size from the selected policy camera for every skill and the new ACT config."""

from __future__ import annotations

import json

import pytest

from policy.manipulation.algorithms import training_configs as tc
from policy.manipulation.datasets import obs_spec
from policy.manipulation.datasets.obs_spec import load_observation_spec, selected_camera_resolution


def test_every_skill_spec_uses_the_selected_camera_size():
    res = selected_camera_resolution()
    for skill in ("pick_place", "articulated_open", "floor_pick", "counter_pick"):
        spec = load_observation_spec(skill=skill)
        assert spec["env"]["image_resolution"] == [res, res]
        feat = spec["variants"]["vision"]["features"]["observation.images.wrist"]
        assert feat["shape"] == [res, res, 3]
    for skill, scene in (("floor_pick", "flat_open_floor"), ("counter_pick", "lab_counter")):
        spec = load_observation_spec(skill=skill)
        assert spec["env"]["control_rate_hz"] == 25 and spec["env"]["control_dt_s"] == 0.04
        assert spec["action"]["rate_hz"] == 25
        assert spec["env"]["scene"] == scene
    # An explicit recorded size overrides only when a dataset is loaded at its own size.
    old = load_observation_spec(skill="pick_place", image_resolution=[224, 224])
    assert old["env"]["image_resolution"] == [224, 224]
    assert old["variants"]["vision"]["features"]["observation.images.wrist"]["shape"] == [224, 224, 3]


def test_skill_vision_act_config_validates_and_uses_spec_fields():
    cfg = tc.load_training_config(tc.SKILL_ACT_CONFIG_PATH)
    assert cfg["policy"]["n_action_steps"] == 40 and cfg["policy"]["chunk_size"] == 40
    resolved = tc.resolved_config(cfg)
    res = selected_camera_resolution()
    assert resolved["policy"]["input_features"]["observation.images.wrist"] == {
        "type": "VISUAL", "shape": [3, res, res]}


# Field names and dims come from PRECISE_BODY_COMMAND, never retyped in the spec.
from policy.interfaces.body_command import PRECISE_BODY_COMMAND


def test_new_skill_spec_state_and_action_match_precise_body_command():
    for skill in ("floor_pick", "counter_pick"):
        spec = load_observation_spec(skill=skill)
        assert obs_spec.command_spec_for(spec) is PRECISE_BODY_COMMAND
        assert spec["action"]["dim"] == PRECISE_BODY_COMMAND.dim == 13
        assert spec["variants"]["vision"]["features"]["observation.state"]["shape"] == [PRECISE_BODY_COMMAND.dim]
        assert "observation.environment_state" not in spec["variants"]["vision"]["features"]


def test_missing_or_bad_n_action_steps_is_rejected(tmp_path):
    cfg = json.loads(json.dumps(tc.load_training_config(tc.SKILL_ACT_CONFIG_PATH)))
    bad = json.loads(json.dumps(cfg))
    bad["policy"].pop("n_action_steps")
    with pytest.raises(tc.TrainingConfigError, match="n_action_steps"):
        tc.validate_training_config(bad)
    bad = json.loads(json.dumps(cfg))
    bad["policy"]["n_action_steps"] = True
    with pytest.raises(tc.TrainingConfigError, match="n_action_steps"):
        tc.validate_training_config(bad)
