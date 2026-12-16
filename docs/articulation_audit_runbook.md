# Articulation audit runbook (CPU stage done; Box A GPU stage NOT RUN)

This track (T4, CPU stage) produced the CPU audit tooling and `docs/articulation_audit.md`. The GPU stage
("Box A": drive every joint to each limit, then pull at the handle with bounded force) is **prepared, NOT RUN**:
it needs the Isaac Sim 6.2.0 / Isaac Lab 3.0.0 GPU box and the assets in `/workspace/cerberus/data/...`; nothing
here was executed in a simulator. Every row in `docs/articulation_audit.md` is labelled
`CPU INFERRED`, `GPU MEASURED`, or `NOT RUN`.

## What was measured on CPU (do not mistake it for a sim result)

**Composed interaction scenes (authoritative for runtime):** opening the local 38 GRScenes
`start_result_interaction.usd` files with `Usd.Stage.Open` (references resolved where local files exist) and
inspecting each listed articulated object's composed subtree found 1,109 listed paths -> **327 resolved**
(782 unresolved because referenced model assets are not local). On the resolved objects: **910 colliders**,
**640 rigid bodies**, **584 joints (320 revolute, 264 prismatic), all `physics:jointEnabled=True` (0 disabled)**;
**326/327** resolved objects have colliders, **290/327** have a rigid body. Composed verdicts: **273
`candidate_openable`** (41 home, 231 restaurant, 1 retail) and 54 resolved `not_openable` (53 no_joint, 1
zero_range) plus 782 unresolved. Still absent in composed scenes: 0 `DriveAPI`, 0 joint-friction attributes,
7 objects with `MassAPI`, 0 handle-name matches (`handle`/`knob`/`pull`). Physical openability remains unmeasured
until Box A runs on GPU.

**Model-only USDs (shared `models` tree, audited separately):** 470 `instance.usd` files, 921 joints (487
revolute, 434 prismatic), all 921 `physics:jointEnabled=False`; 0 colliders, 0 rigid bodies, 0 `MassAPI`,
0 drives/friction, 0 handle matches. Model-only verdicts are `not_openable` with
`collider_missing_in_model_file` (396), `no_joint` (72), `zero_range` (2); 398 objects carry `needs_enable=true`
(disabled joints with real ranges). `jointEnabled=false` is NOT `locked_limits`: disabled joints with real range
are `candidate_openable` + `needs_enable=true` when colliders come from the composed stage. Model-only missing
colliders are not counted against the composed interaction object.

The mass/damping overlay plan (`assign_missing_physics.py`) is **plan-only** and does not add colliders, rigid
bodies, enabled joints or ArticulationRootAPI; that authoring is still a prerequisite for a meaningful Box A run
on assets that lack composed physics.

## 1. CPU audit (works on the laptop)

```bash
# Run from the repo root. PY defaults to python3 on PATH; use any Python with pxr (usd-core),
# numpy and yaml (e.g. the repo pixi default env on the laptop), or set
# PY=/workspace/isaaclab/isaaclab.sh -p inside the GPU container.
PY=${PY:-python3}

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
    --audits <audit1.json> --audits <audit2.json> \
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
PY=${PY:-python3}

# 0. produce the CPU audit and overlay plan for the scene/models on the pod
$PY -m common.cerberus_worlds.compiler.articulation_audit.cli \
    --usd <scene>/start_result_interaction.usd --set-label "GRScenes interaction <home|restaurant>" \
    --out <audit.json> --overlay-out <overlay_plan.json>

# 1. drive every candidate joint to both limits, then pull at the handle with bounded force (Box A)
#    --usd is only an optional box-local override for the interaction scene of scene-composed audit
#    candidates; model-only candidates load their audit-record source_usd. Each candidate is loaded as
#    the AUDITED OBJECT ONLY (scene object_path referenced into an isolated stage, or its model USD),
#    never the whole interaction scene as one articulation.
$ISAACLAB_PATH/isaaclab.sh -p scripts/host/articulation_gpu_audit.py \
    --usd <scene>/start_result_interaction.usd \
    --audit <audit.json> \
    --out-dir <gpu_results_dir> \
    --headless
```

What `gpu_stage.py` records per object JSON (`<gpu_results_dir>/*.json`, schema version 2):
- load identity: `object_id`, `object_kind`, `object_path`, `source_usd`, `load_mode`
  (`isolated_scene_object` or `isolated_model`), `loaded_usd` (the isolated stage authored under
  `<gpu_results_dir>/_isolated/`), `isolated_load.enabled_joints` / `missing_enable_joints`.
- `drive`: `stall_fraction`; `drive.joints[]` with `prim_path`, `joint_name`, `joint_type`, `lower`, `upper`,
  `range`, `opening_direction` (from the audit), `start_pos`, per-limit `attempts.lower` / `attempts.upper`
  (`target`, `start_pos`, `end_pos`, `distance_to_target`, `motion_toward_target`,
  `motion_toward_target_fraction` = `opened_fraction`, `traversed_range_fraction`, `already_at_limit`, `stall`,
  `stall_reason`, `max_penetration_m`), plus joint summary `opened_fraction`/`reached_fraction`, `stall`,
  `max_penetration_m`.
- `contact` with `opened_fraction`, `stall`, `max_penetration_m`, `force_n`; `error`.

Stall semantics: each limit attempt resets to the recorded START pose, drives toward that limit, and measures
`opened_fraction` as motion toward the commanded limit relative to the START->limit distance. `stall` is true
ONLY when that motion is below `config.yaml::gpu.stall_fraction` (0.05 provisional UNRUN); a joint already at the
commanded limit is `already_at_limit=true` and never stalls. The old bug (fraction measured from the lower limit,
so commanding lower always stalled) is fixed and CPU-tested with a stub adapter.

Box A parameters live in `config.yaml::gpu` (success fraction 0.33 from OpenHEART, secondary 0.75, penetration
tolerance, bounded pull force, drive/settle steps, stall_fraction — provisional UNRUN values to tune on the box).

Opening direction: every movable joint in the audit JSON carries `opening_direction` (`lower` or `upper`, or null
if geometry is insufficient) inferred from the handle pull relative to the joint axis/anchor. The audit summary
(`--summary-out` JSON, rendered Markdown and CLI print) reports `openable_joints_opening_to_lower`. If that count
is > 0, the pre-registered articulated_open success predicate (unchanged here) may need a v1.1 measuring fraction
from the initial pose toward the farther limit.

Notes / honesty:
- Pure helpers (`evaluate_limit_attempt`, `evaluate_joint_attempts`, `run_candidate_with_adapter`,
  `resolve_object_load_plan`, `author_isolated_object_usd`, opening-direction inference/counting) are CPU-tested
  with a stub sim adapter and synthetic USD stages.
- The Isaac Lab adapter (`_IsaacLabAuditAdapter` / `_run_candidate_in_sim` / `run_gpu_stage`) is thin and
  **UNTESTED IN SIMULATOR**: it has never been executed in Isaac Sim/Lab. It loads the isolated object USD via
  `ArticulationCfg(spawn=UsdFileCfg(...))`, uses Lab 3.0's `write_joint_position_to_sim_index`,
  `write_joint_velocity_to_sim_index`, and `actuators.target_command.set_position_index`; `contact` still records
  an honest zero (`stall=true`) until the bounded-force pull is implemented/validated on Box A.
- Model-only GRScenes articulated USDs ship no colliders/rigid bodies/mass and have joints disabled (measured
  above), while the composed interaction scene variant supplies colliders/rigid bodies and enabled joints for the
  327 resolved objects. Run Box A against scene-composed audit candidates (interaction scene USD), not
  standalone model files; unresolved scene references (782 objects) need their model assets present first.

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
