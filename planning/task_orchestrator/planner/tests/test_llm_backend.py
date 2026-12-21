"""LLM backend tests with recorded outputs: prompt tool definitions, strict JSON parse, validation."""

from __future__ import annotations

import json

import pytest

from planning.task_orchestrator.planner.core.llm_backend import LLMPlanner
from planning.task_orchestrator.planner.core.prompt import (
    PromptError,
    load_prompt_template,
    render_prompt,
    render_tool_definitions,
)
from planning.task_orchestrator.planner.core.scene import (
    SceneGraphError,
    load_scene_graph,
)


class FixedClient:
    def __init__(self, raw):
        self.raw = raw
        self.calls = []

    def complete(self, prompt, *, temperature=0.0, max_tokens=None):
        self.calls.append({"prompt": prompt, "temperature": temperature, "max_tokens": max_tokens})
        return self.raw


def _planner(cfg, raw):
    client = FixedClient(raw)
    return LLMPlanner(client, cfg), client


def _steps_dict(result):
    return [{"skill": s.skill, "params": s.params} for s in result.steps]


def test_tool_definitions_render_full_registry(skills):
    tools = render_tool_definitions(skills)
    assert [t["name"] for t in tools] == list(skills.names())
    by_name = {t["name"]: t for t in tools}
    for name in skills.names():
        spec = skills[name]
        assert by_name[name]["parameters"] == spec.params
        assert by_name[name]["max_retries"] == spec.max_retries
        assert by_name[name]["postconditions"][0]["version"] == spec.postconditions[0].version
        assert by_name[name]["preconditions"] == [{"name": p.name, "params": p.params} for p in spec.preconditions]
    assert by_name["articulated_open"]["start_region"]["path"].endswith("skill_start_region_drawer.json")
    assert by_name["navigate"]["start_region"] is None


def test_prompt_template_placeholders_and_render(scene, skills):
    template = load_prompt_template()
    for token in ("{{TOOL_DEFINITIONS}}", "{{SCENE_GRAPH}}", "{{INSTRUCTION}}"):
        assert token in template
    prompt = render_prompt(template, "Pick up the cube.", scene, skills)
    assert "Pick up the cube." in prompt
    assert '"scene_id": "kitchen"' in prompt
    assert '"name": "articulated_open"' in prompt
    assert '"name": "navigate"' in prompt
    assert '"target_id"' in prompt
    assert "{{" not in prompt
    with pytest.raises(PromptError):
        render_prompt("no placeholders", "x", scene, skills)
    with pytest.raises(PromptError):
        load_prompt_template("missing/prompt.txt")


def test_temperature_must_be_zero(planner_cfg):
    with pytest.raises(ValueError):
        LLMPlanner(FixedClient("{}"), dict(planner_cfg, llm=dict(planner_cfg["llm"], temperature=0.5)))


def test_client_called_with_temperature_zero_and_tool_prompt(planner_cfg, scene, skills, entries):
    entry = next(e for e in entries if e["id"] == "A01")
    raw = json.dumps({"steps": entry["expected"]["steps"]})
    planner, client = _planner(planner_cfg, raw)
    result = planner.plan(entry["instruction"], scene, skills)
    assert not result.rejected and result.reasons == ()
    assert _steps_dict(result) == entry["expected"]["steps"]
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["temperature"] == 0.0
    assert call["max_tokens"] == planner_cfg["llm"]["max_tokens"]
    for name in skills.names():
        assert name in call["prompt"]
    assert entry["instruction"] in call["prompt"]
    assert "kitchen" in call["prompt"]


def test_recorded_outputs_fixture_six_cases(planner_cfg, scene, skills, entries, fixtures_dir):
    fixture_path = fixtures_dir / "llm" / "recorded_outputs.json"
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert data["schema"] == "cerberus.chain.llm_recorded_outputs/1"
    cases = data["cases"]
    assert len(cases) == 6
    malformed = 0
    unknown_skill = 0
    for case in cases:
        try:
            json.loads(case["raw_output"])
        except json.JSONDecodeError:
            malformed += 1
        if '"teleport"' in case["raw_output"]:
            unknown_skill += 1
    assert malformed == 2 and unknown_skill == 1

    by_id = {e["id"]: e for e in entries}
    outcomes = {}
    for case in cases:
        entry = by_id[case["instruction_id"]]
        assert case["instruction"] == entry["instruction"]
        planner, client = _planner(planner_cfg, case["raw_output"])
        result = planner.plan(entry["instruction"], scene, skills)
        assert client.calls, case["instruction_id"]
        outcomes[case["instruction_id"]] = result

    assert not outcomes["A01"].rejected and _steps_dict(outcomes["A01"]) == by_id["A01"]["expected"]["steps"]
    assert not outcomes["B01"].rejected and _steps_dict(outcomes["B01"]) == by_id["B01"]["expected"]["steps"]
    assert outcomes["R07"].rejected and any("place before pick" in r for r in outcomes["R07"].reasons)
    assert outcomes["A02"].rejected and any("invalid JSON" in r for r in outcomes["A02"].reasons)
    assert outcomes["B02"].rejected and any("invalid JSON" in r for r in outcomes["B02"].reasons)
    assert outcomes["A03"].rejected and any("unknown skill 'teleport'" in r for r in outcomes["A03"].reasons)


@pytest.mark.parametrize("raw,needle", [
    ("", "invalid JSON"),
    ("not json", "invalid JSON"),
    ("{\"steps\": []", "invalid JSON"),
    ("Here is the plan: {\"steps\": []}", "invalid JSON"),
    ("```json\n{\"steps\": []}\n```", "invalid JSON"),
    ("[]", "invalid plan JSON"),
    ("{}", "missing 'steps'"),
    ("{\"steps\": [], \"extra\": 1}", "unexpected top-level keys"),
    ("{\"steps\": \"nope\"}", "'steps' must be a list"),
    ("{\"steps\": [{\"skill\": \"navigate\"}]}", "missing"),
    ("{\"steps\": [{\"skill\": \"navigate\", \"params\": {}, \"extra\": 1}]}", "unknown"),
    ("{\"steps\": [{\"skill\": 3, \"params\": {}}]}", "skill must be"),
    ("{\"steps\": [{\"skill\": \"navigate\", \"params\": []}]}", "params must be an object"),
    ("{\"steps\": [{\"skill\": \"navigate\", \"params\": {\"target_id\": \"balcony\"}}]}", "unknown place id"),
    ("{\"steps\": [{\"skill\": \"navigate\", \"params\": {}}]}", "step 1 (navigate)"),
    ("{\"steps\": [{\"skill\": \"place\", \"params\": {\"object_id\": \"cube\", \"target_id\": \"plate\"}}]}",
     "place before pick"),
])
def test_strict_parse_and_validation_never_repaired(planner_cfg, scene, skills, raw, needle):
    planner, _client = _planner(planner_cfg, raw)
    result = planner.plan("Pick up the cube.", scene, skills)
    assert result.rejected
    assert any(needle in r for r in result.reasons), (needle, result.reasons)
    if needle in ("invalid JSON", "invalid plan JSON", "missing 'steps'", "unexpected top-level keys",
                  "'steps' must be a list", "missing", "unknown", "skill must be", "params must be an object"):
        assert result.steps == ()


def test_non_string_client_output_rejected(planner_cfg, scene, skills):
    result = LLMPlanner(FixedClient(None), planner_cfg).plan("Pick up the cube.", scene, skills)
    assert result.rejected and any("invalid JSON" in r for r in result.reasons)


def test_empty_instruction_does_not_call_client(planner_cfg, scene, skills):
    planner, client = _planner(planner_cfg, "{\"steps\": []}")
    result = planner.plan("   ", scene, skills)
    assert result.rejected and any("empty instruction" in r for r in result.reasons)
    assert client.calls == []


def test_non_sequence_scene_or_missing_llm_config(planner_cfg, scene, skills):
    with pytest.raises(ValueError):
        LLMPlanner(FixedClient("{}"), dict(planner_cfg, llm=None))
    with pytest.raises(SceneGraphError):
        load_scene_graph("planning/task_orchestrator/planner/tests/fixtures/scene_absent.json")
