# Articulation audit runbook (CPU stage done; Box A GPU stage NOT RUN)

This track (T4, CPU stage) produced the CPU audit tooling and `docs/articulation_audit.md`. The GPU stage
("Box A": drive every joint to each limit, then pull at the handle with bounded force) is **prepared, NOT RUN**:
it needs the Isaac Sim 6.2.0 / Isaac Lab 3.0.0 GPU box and the assets in `/workspace/cerberus/data/...`; nothing
here was executed in a simulator. Every row in `docs/articulation_audit.md` is labelled
`CPU INFERRED`, `GPU MEASURED`, or `NOT RUN`.

## What was measured on CPU (do not mistake it for a sim result)

`usd-core` inspection of the 273 local GRScenes articulated model USDs (shared home/commercial model tree) found:
535 joints (289 revolute, 246 prismatic), all 535 with `physics:jointEnabled = False`; 45 models with no joint;
0 `DriveAPI`, 0 joint-friction attributes, 0 `MassAPI`, 0 `CollisionAPI`, 0 `RigidBodyAPI`; no prim name
matched the handle heuristic tokens (`handle`, `knob`, `pull`). So CPU verdicts are `not_openable` with reasons
`locked_limits`/`no_joint`/`unresolved_references`; there are **0 candidates from these models** until an overlay
layer enables joints and authors colliders/rigid bodies/mass/damping. The mass/damping overlay plan
(`assign_missing_physics.py`) is **plan-only** and does not add colliders, rigid bodies, enabled joints or
ArticulationRootAPI; that authoring is still a prerequisite for a meaningful Box A run.

## 1. CPU audit (works on the laptop)

```bash
PY=/home/kevin/Documents/Projects/cerberus-robotics/.pixi/envs/default/bin/python

# One model or one scene interaction USD (sibling interactive_obj_list.json selects scene mode)
$PY -m common.cerberus_worlds.compiler.articulation_audit.cli \
    --usd /home/kevin/Documents/Projects/cerberus-robotics/data/scenes/grscenes/home/models/layout/articulated/door/87ef49234b92052bc2231b3036d519d4/instance.usd \
    --out /tmp/door_audit.json --overlay-out /tmp/door_overlay_plan.json

$PY -m common.cerberus_worlds.compiler.articulation_audit.cli \
    --usd /home/kevin/Documents/Projects/cerberus-robotics/data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd/start_result_interaction.usd \
    --set-label "GRScenes interaction home" --out /tmp/home_audit.json
```

The CLI validates every written document against the JSON schema in
`common/cerberus_worlds/compiler/articulation_audit/schema.py`. Thresholds are in
`common/cerberus_worlds/compiler/articulation_audit/config.yaml`; the gripper opening is read from
`common/cerberus_description/go2_arx5_spec.py` (`GRIPPER_OPEN_M = 0.044` per finger -> 0.088 m, INFERRED geometry,
not measured in sim) with a config override key (`gripper.override_max_opening_m`).

Render tables / sanitized summary (no hashes or scene data in the committed output):

```bash
$PY -m common.cerberus_worlds.compiler.articulation_audit.cli \
    --audits <audit1.json> <audit2.json> \
    --render-md docs/articulation_audit.md --summary-out docs/articulation_audit_summary.json
```

## 2. Box A GPU stage (UNRUN — run only on a GPU pod)

Launch wrapper found in the repo (do not invent a new one):

- `docs/scene_compiler.md` §"The GPU validation run": `isaaclab.sh -p scripts/host/compiler_smoke.py ...`
- `scripts/host/launch_probe.py:58`: `$ISAACLAB_PATH/isaaclab.sh` with default `/workspace/isaaclab`
- optional guarded launch pattern: `scripts/host/launch_gate.py --max-consecutive-failures 10 --cap-minutes 15 -- "$ISAACLAB_PATH/isaaclab.sh" ...` (see its module docstring)

Exact commands for this stage:

```bash
# on the GPU pod (shell inside the container), from the repo root
export ISAACLAB_PATH=${ISAACLAB_PATH:-/workspace/isaaclab}

# 0. produce the CPU audit and overlay plan for the scene/models on the pod
$PY -m common.cerberus_worlds.compiler.articulation_audit.cli \
    --usd <scene>/start_result_interaction.usd --set-label "GRScenes interaction <home|restaurant>" \
    --out <audit.json> --overlay-out <overlay_plan.json>

# 1. drive every candidate joint to both limits, then pull at the handle with bounded force (Box A)
$ISAACLAB_PATH/isaaclab.sh -p scripts/host/articulation_gpu_audit.py \
    --usd <scene>/start_result_interaction.usd \
    --audit <audit.json> \
    --out-dir <gpu_results_dir> \
    --headless
```

What `gpu_stage.py` records per object JSON (`<gpu_results_dir>/*.json`): `drive.joints[]` with
`opened_fraction`/`reached_fraction`, `stall`, `max_penetration_m`; `contact` with `opened_fraction`, `stall`,
`max_penetration_m`, `force_n`; `error`. Box A parameters live in `config.yaml::gpu` (success fraction 0.33 from
OpenHEART, secondary 0.75, penetration tolerance, bounded pull force, drive/settle steps — the latter are
provisional UNRUN values to tune on the box).

Notes / honesty:
- The sim body of `gpu_stage.py` has only been checked for lazy imports and pure merge behavior on CPU; it has
  **never** been executed. `contact` in `_run_candidate_in_sim` currently records an honest zero until the
  bounded-force pull is implemented/validated on Box A; `drive` is the first measurement to run.
- GRScenes interaction scenes ship no colliders/rigid bodies/mass on articulated model USDs (measured above). A
  Box A run before the overlay authors those properties will report stalls/no opening; do not interpret that as
  "the object cannot open".

## 3. Merge GPU results and promote verdicts (pure, CPU-testable)

```bash
$PY -m common.cerberus_worlds.compiler.articulation_audit.cli \
    --audits <audit.json> --gpu-results <gpu_results_dir> \
    --out <merged_audit.json> --render-md docs/articulation_audit.md
```

`merge_gpu_results()` promotes only CPU `candidate_openable` objects:
`openable_by_drive` (drive pass) or `openable_by_contact` (contact pass); failures become
`not_openable(gpu_stall | gpu_penetration | gpu_insufficient_opening | gpu_error)` and stage becomes
`GPU MEASURED`. CPU rejections are never promoted; candidates with no GPU row stay `candidate_openable` with
`gpu_status: not_checked_on_gpu` and stage `CPU INFERRED`.

## 4. Scene-compiler filter hook (opt-in, default OFF)

`common/cerberus_worlds/compiler/stages/articulation_audit.py` is registered in `pipeline.STAGE_ORDER` and is
disabled by default in `configs/scene_profiles/go2_arx5_jeplo.yaml`:

```yaml
articulation_audit:
  enabled: false
  audit_json: null
  accept_verdicts: [openable_by_drive, openable_by_contact]
```

To use it, set `enabled: true`, point `audit_json` at the merged (or CPU) audit document, and compile a scene;
the stage writes `articulated_openable.yaml` in the package with `allowed` / `blocked` scene-listed articulated
paths and their reasons. Only audit-accepted objects stay in `allowed`; default acceptance requires a GPU-promoted
verdict, so CPU-only candidates are blocked. No scene data is compiled into git.

## 5. Randomization configs

- `common/cerberus_worlds/randomization/articulated_ranges.yaml`: DoorMan (arXiv 2512.01061) Table 3 key template;
  every value is `TODO_FROM_PAPER_TABLE_3` because the table values are not available here. Any future range set
  from our own analysis must use `source: ours-INFERRED` with `reasoning`.
- `common/cerberus_worlds/randomization/{off,light,full}.yaml`: profile stubs (`off` disables everything; `light`
  enables physics mass/friction/damping + PBR materials; `full` enables all, with numeric ranges left `null` /
  paper TODO until justified).
