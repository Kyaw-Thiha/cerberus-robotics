import sys
from pathlib import Path

import pytest
import yaml

from policy.manipulation.skills import registry
from policy.manipulation.skills._template import env_cfg

SKILLS_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = SKILLS_ROOT / "_template"


@pytest.fixture(autouse=True)
def _clean_registry():
    registry._reset_for_tests()
    yield
    registry._reset_for_tests()


def test_discover_loads_pick_place_and_articulated_open():
    specs = registry.discover_skills(SKILLS_ROOT)
    names = [s.name for s in specs]
    assert names == ["articulated_open", "counter_pick", "floor_pick", "pick_place"]
    pick = next(s for s in specs if s.name == "pick_place")
    assert pick.family == "manipulation"
    assert ":" in pick.success_predicate_ref
    assert pick.experts == ("scripted", "rl_teacher", "mimic", "external")
    assert pick.tasks == {}
    assert pick.randomization_profile_ref == "randomization.yaml"
    art = next(s for s in specs if s.name == "articulated_open")
    expected_tasks = {
        "drawer",
        "cabinet_door",
        "room_door",
        "close_drawer",
        "close_cabinet_door",
        "close_room_door",
    }
    assert set(art.tasks) == expected_tasks
    assert all(t["env_task_id"] for t in art.tasks.values())


def test_template_loads_and_stubs_raise_not_implemented():
    spec = registry.load_skill(TEMPLATE_DIR)
    assert spec.name == "template_skill"
    assert spec.strict_success
    assert (TEMPLATE_DIR / "randomization.yaml").is_file()
    assert (TEMPLATE_DIR / "experts" / "__init__.py").is_file()
    from policy.manipulation.skills._template.success import success

    with pytest.raises(NotImplementedError):
        success({})
    with pytest.raises(NotImplementedError):
        env_cfg.make_env_cfg()
    rand = yaml.safe_load((TEMPLATE_DIR / "randomization.yaml").read_text())
    assert set(rand["profiles"]) == {"off", "light", "full"}


def test_reject_missing_and_unknown_keys(tmp_path):
    base = yaml.safe_load((TEMPLATE_DIR / "skill.yaml").read_text())
    missing = dict(base)
    del missing["name"]
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "skill.yaml").write_text(yaml.safe_dump(missing))
    with pytest.raises(ValueError, match="missing keys.*name"):
        registry.load_skill(tmp_path / "a")

    unknown = dict(base)
    unknown["mystery_field"] = 1
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "skill.yaml").write_text(yaml.safe_dump(unknown))
    with pytest.raises(ValueError, match="unknown keys.*mystery_field"):
        registry.load_skill(tmp_path / "b")

    bad_yaml = tmp_path / "bad"
    bad_yaml.mkdir()
    (bad_yaml / "skill.yaml").write_text("name: [unclosed\n")
    with pytest.raises(ValueError, match="malformed YAML"):
        registry.load_skill(bad_yaml)


def test_reject_bad_types_experts_and_tasks(tmp_path):
    base = yaml.safe_load((TEMPLATE_DIR / "skill.yaml").read_text())

    bad_expert = dict(base, experts=["robot_magic"])
    with pytest.raises(ValueError, match="unknown expert names"):
        registry.validate_skill_dict(bad_expert)

    bad_ref = dict(base, success_predicate_ref="no_colon")
    with pytest.raises(ValueError, match="module:function"):
        registry.validate_skill_dict(bad_ref)

    bad_strict = dict(base, strict_success=["not", "a", "mapping"])
    with pytest.raises(ValueError, match="strict_success"):
        registry.validate_skill_dict(bad_strict)

    bad_tasks = dict(
        base, tasks={"drawer": {"env_task_id": "x", "extra": 1}}
    )
    with pytest.raises(ValueError, match="unknown keys.*extra"):
        registry.validate_skill_dict(bad_tasks)

    bad_mode = dict(base, tasks={"drawer": {"env_task_id": "x", "mode": "sideways"}})
    with pytest.raises(ValueError, match="mode must be"):
        registry.validate_skill_dict(bad_mode)


def test_register_get_no_silent_default_and_duplicate():
    specs = registry.discover_skills(SKILLS_ROOT)
    for spec in specs:
        registry.register_skill(spec)
    assert registry.available_skills() == ["articulated_open", "counter_pick", "floor_pick", "pick_place"]
    assert registry.get_skill("pick_place").name == "pick_place"
    with pytest.raises(ValueError, match="No skill selected"):
        registry.get_skill("")
    with pytest.raises(ValueError, match="Unknown skill.*pick_place"):
        registry.get_skill("does_not_exist")
    with pytest.raises(ValueError, match="already registered"):
        registry.register_skill(specs[0])


def test_registry_import_does_not_pull_heavy_libs():
    import subprocess

    root = Path(__file__).resolve().parents[4]
    code = (
        "import sys\n"
        "from policy.manipulation.skills import registry\n"
        "assert 'torch' not in sys.modules, 'torch pulled in'\n"
        "assert 'isaaclab' not in sys.modules, 'isaaclab pulled in'\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)
