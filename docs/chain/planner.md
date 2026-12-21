# Language planner (chain)

Plain-Python brainstorm-to-steps planner for the showcase chain: `instruction + SceneGraph + SkillRegistry -> StepList`.
The core (`planning/task_orchestrator/planner/core/`) imports no ROS or simulator; the ROS2 node
(`planning/task_orchestrator/planner/node.py`) is a thin `String instruction -> String plan` wrapper. Backend is
selected by name in `configs/planning/planner.yaml` (`language_planner: table | llm`), using the same lazy
`module:Class` registry pattern as the global planner (`core/registry.py`, `core/factory.py`).

## Protocol and SceneGraph

`LanguagePlanner.plan(instruction: str, scene: SceneGraph, skills: SkillRegistry) -> StepList`
(`core/types.py`). `StepList` holds executor `SkillStep`s and a `rejected` flag + `reasons` tuple.
`SceneGraph` (`core/scene.py`) is plain data loaded from JSON: `scene_id`, `objects` (`id`, `category`, `pose`,
optional `location`), `containers` (`openable`, `open`, `contains`) and `surfaces` (`place_surface`).
Fixture: `planning/task_orchestrator/planner/tests/fixtures/scene_kitchen.json` (cube on counter, plate on table,
drawer closed with sponge inside).

## Validator

`core/validator.py` (`StepListValidator`, `validate_steps`) consumes the shared skill registry
(`planning.task_orchestrator.core.skills`) and returns `ValidationResult(valid, reasons)`. It rejects:
unknown skills; invalid params against `SkillSpec.params`; unknown object ids and unknown/non-place place ids;
missing ordered preconditions — place before pick, placing while holding another object, picking while already
holding, and picking an object while its container (drawer) is closed unless opened first; and step lists longer
than `max_steps` in config (12 default). Reasons accumulate in step order; validation never mutates the scene.

## Backends

- **`table`** (`core/table_backend.py`, baseline): clause splitter + regular expressions for navigate / pick / place /
  articulated_open (open/close); ids resolved into params and run through the validator. MEASURED on CPU.
- **`llm`** (`core/llm_backend.py`): `ModelClient` protocol (`complete(prompt, *, temperature=0.0, max_tokens=None)`)
  plus prompt template `prompts/planner_prompt.txt`. The registry is rendered into the prompt as JSON tool
  definitions (`core/prompt.py`); temperature must be `0.0`. Output is parsed strictly as JSON-only: malformed JSON
  (including prose/fences around valid JSON), wrong shape, missing/extra step keys are **rejected with a reason and
  never repaired**. No live model route is configured or called: **llm live NOT RUN**. CPU tests and
  `score_planner --backend llm` replay recorded outputs from
  `planning/task_orchestrator/planner/tests/fixtures/llm/recorded_outputs.json` (6 recorded outputs: 3 valid JSON,
  2 malformed, 1 unknown skill `teleport`).

## Test set and scoring (CPU MEASURED)

30 instructions in `planning/task_orchestrator/planner/tests/fixtures/instructions.json`: 10 Chain A phrasings
(navigate counter -> pick cube -> navigate table -> place cube on plate), 10 Chain B phrasings (adds navigate drawer
-> open drawer), 10 must-reject instructions (unknown object/place, place before pick, pick from closed drawer).

```bash
pixi run pytest planning/task_orchestrator/planner/tests -q   # 77 passed (MEASURED CPU)
python3 scripts/score_planner.py --backend table              # 20/20 valid exact, 30/30 overall, validity 1.0, rejection precision/recall 1.0
python3 scripts/score_planner.py --backend llm \
  --fixtures planning/task_orchestrator/planner/tests/fixtures/llm/recorded_outputs.json
# recorded fixtures only (n=6): 2/5 valid exact, 3/6 overall, validity 3/6, rejection precision 0.25 (1/4), recall 1.0
```

Scoring metrics: `exact_match_valid` (exact step list on the 20 valid instructions; target >= 0.9, table = 1.0),
`exact_match_overall`, `validity_rate`, `rejection_precision` (expected-reject among flagged outputs) and
`rejection_recall`, plus n per case. The shared chain eval spec is in `docs/chain/chain_eval_spec.md`; no chain
episode has been run with this planner in simulation (NOT RUN / UNTESTED IN SIMULATOR).
