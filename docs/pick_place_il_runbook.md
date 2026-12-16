# Box D runbook — pick_place scripted demos + IL grid

Status: **PLANNED / NOT RUN** on a GPU box (this branch was prepared CPU-only). What is MEASURED here is
CPU-only: the planner/resume/scoring/merge pure logic, unit tests, and the place-fix parameter values read from
`docs/place_box_c_runbook.md` section 3 and `docs/arena_spike/q4/evidence/box_results/committed_config.json`.
Nothing below has been executed in Isaac Sim. Labels are per COMMON.md.

## 0. What runs and in what order

```
Box C gate (strict place, grasp yaw 0)        -> place SOLVED / NOT SOLVED
   |  (only strict-successful episodes are collected; if place is NOT SOLVED, collection yields 0/N)
   v
collect_scripted_demos.py (resumable)         -> pick_place_scripted.hdf5 + manifest.yaml + collection_state.json
   |   (strict pick_place predicate; wrist rgb+depth + global rgb at 224 on successful episodes only)
   v
hdf5_to_lerobot.py (v3.0 converter)           -> $DATA/lerobot/pick_place_scripted/
   |   (Arena's v2.1 converter is NOT used: LeRobot 0.7.1 refuses v2.1; docs/arena_mimic_check.md)
   v
run_il_grid.py (dry-run plan, then execute)   -> $DATA/il_grid/results/<cell>.json + plan.json
   |   (bc, act, diffusion_policy x 25/50/100/200 demos; budget drop order; closed-loop eval via sim_runner)
   v
coordinator uploads $DATA (the drivers upload nothing)
```

Honesty: the scripted pick-and-place is an expert/data source, never a learned arm. Success is scored by the
pre-registered strict predicate in `policy/manipulation/skills/pick_place/skill.yaml`; contact data is required
and never fabricated (missing contact probe => the attempt is NOT SCORED and is not merged).

## 1. Preconditions (inside the container, cwd = /workspace/cerberus)

```bash
cd /workspace/cerberus
export PYTHONPATH=.
export DATA=/workspace/cerberus-data/s18_boxd
mkdir -p "$DATA"
git rev-parse HEAD | tee "$DATA/boxd_commit.txt"
```

- The checkout must contain the Box D files: `configs/pick_place_demos.yaml`,
  `configs/pick_place_il_grid.yaml`, `scripts/collect_scripted_demos.py`, `scripts/run_il_grid.py`,
  `policy/manipulation/eval/sim_runner.py`, `policy/manipulation/eval/support_matrix.yaml`,
  `docs/arena_spike/q4/q4_run.py`, `docs/arena_spike/q4/post/hdf5_to_lerobot.py`.
- Assets (same check as `docs/place_box_c_runbook.md` step 4.1): fused USD/URDF under
  `data/assets/go2_arx5/` and the Lightwheel kitchen ref used by q4 must exist. Do not start a box if prep fails.
- `lerobot-train` must be importable for the selected `act`/`diffusion_policy` cells; BC uses the Isaac Lab
  robomimic script in `third_party/IsaacLab-Arena/submodules/IsaacLab/scripts/imitation_learning/robomimic/train.py` (path in `configs/pick_place_il_grid.yaml`).
  If `lerobot` is absent (the CPU laptop, and the image noted in `docs/arena_mimic_check.md:564`), ACT/DP cells
  will fail at training: record them NOT RUN and do not fake results.

## 2. Gate: Box C result must exist first

Collection scores the strict pick_place predicate (`rests_on_plate` for 1 s after release with no contact).
If Box C (same observed grasp-yaw-0 acceptance gate, section 4 of `docs/place_box_c_runbook.md`) is NOT SOLVED
(`strict_success < 5/10`), the collection driver will merge **0** demos and exit 1 with status INCOMPLETE — that
is the honest pre-registered behaviour. Check the Box C evidence before spending on Box D:

```bash
# Recorder report schema: attempts are under .progress.attempts (not top-level), and the
# strict T2 predicate is scored from report.json + trace.jsonl by the collector's scorer:
/isaac-sim/python.sh scripts/collect_scripted_demos.py \
  --config configs/pick_place_demos.yaml \
  --score-shard "$DATA/place_c_yaw0" > "$DATA/place_c_yaw0/strict_score.json"
jq '{strict_success, attempts_reported, success_attempts}' "$DATA/place_c_yaw0/strict_score.json"
jq '{attempts: (.progress.attempts|length), statuses: .metrics.attempt_status_counts, passed, failure_reasons}' \
  "$DATA/place_c_yaw0/report.json"
```

If the count is < 5/10, stop Box D and report place NOT SOLVED (runbook section 7); do not weaken the predicate.
Only if Box C passed (>= 5/10) continue.

## 3. Collect strict scripted demos (resumable)

Dry-run first (prints the next shard's q4 spec/command; no Isaac launch):

```bash
/isaac-sim/python.sh scripts/collect_scripted_demos.py \
  --dry-run \
  --config configs/pick_place_demos.yaml \
  --target-demos 200 \
  --output-dir "$DATA/demos/pick_place_scripted"
```

Then collect 200 strict demos into one cumulative HDF5 (prefixes 25/50/100/200 are used by the IL grid):

```bash
/isaac-sim/python.sh scripts/collect_scripted_demos.py \
  --config configs/pick_place_demos.yaml \
  --target-demos 200 \
  --output-dir "$DATA/demos/pick_place_scripted" \
  --created-with "git:$(git rev-parse --short HEAD)" \
  --json | tee "$DATA/demos/pick_place_scripted/collection_summary.json"
```

What this does (implemented, CPU-tested; GPU path NOT RUN):
- each launch runs `docs/arena_spike/q4/q4_run.py` with the q4 accepted baseline
  (`asset=padboxes`, `pad_box_thickness_mm=5.0`, drive 1000/100/50, `hold=as_run`) and
  `grasp_yaw_deg=0.0` (runbook section 3), cameras enabled (`fixed`, 224), in a fresh shard directory
  `$DATA/demos/pick_place_scripted/shards/shard_NNN/`;
- launches go through `scripts/host/kit_retry.py` (startup retries for the 20-60% Kit launch crashes);
- each shard's `trace.jsonl` + `report.json` are scored by `pick_place_success` (strict); only strict-successful
  episodes with `camera_obs` (`wrist_cam_rgb`, `wrist_cam_depth`, `global_cam_rgb`, 224x224) are merged into
  `pick_place_scripted.hdf5`, with episode attrs `data_source="scripted"`, `success=True`,
  `strict_success=True`, `predicate_version="pick_place_strict_v1"`;
- `manifest.yaml` is written (`data_source=scripted`, camera keys, image_shape [224,224,3]).
- Global camera depth is intended in the camera spec (`global_cam_depth`) but the current Arena fixed-camera
  rig only provides global RGB (q5 MEASURED: wrist rgb+depth, global rgb). The collector verifies the three
  available keys and records `desired_keys_not_in_rig: [global_cam_depth]` in `--dry-run`/status.

Resume: if a launch crashes or the box stops, re-run exactly the same command. Already-merged shards are
tracked in `collection_state.json`; existing episodes are counted from the HDF5 and only the remaining demos
are collected. Check progress:

```bash
cat "$DATA/demos/pick_place_scripted/manifest.yaml"
jq '{n_episodes, target_demos, status, launches: (.launches|length)}' \
  "$DATA/demos/pick_place_scripted/collection_state.json"
```

If `status` is INCOMPLETE, rerun the same command (up to `launch.max_collection_launches` per invocation; the
state survives). Do not edit shards by hand. Raw shards stay under `shards/` for evidence.

## 4. Convert HDF5 -> LeRobot v3.0

Use the repo's v3.0 writer (pyarrow is on the image); Arena 0.4.0's converter writes v2.1 which LeRobot 0.7.1
refuses (version assumption: LeRobot 0.7.1 / v3.0 layout, from `docs/arena_mimic_check.md`; `lerobot-train` flags
in `policy/manipulation/algorithms/*/config.yaml` remain UNVERIFIED until the box run):

```bash
PYTHONPATH=.:docs/arena_spike/q4/post /isaac-sim/python.sh \
  docs/arena_spike/q4/post/hdf5_to_lerobot.py \
  --hdf5 "$DATA/demos/pick_place_scripted/pick_place_scripted.hdf5" \
  --out-dir "$DATA/lerobot" \
  --repo-id pick_place_scripted \
  --fps 20 \
  --backend auto \
  --clone "" \
  --report "$DATA/lerobot/conversion_report.json"
```

Dataset root is `$DATA/lerobot/pick_place_scripted` (v3 layout: `meta/info.json`, `data/chunk-*/file-*.parquet`,
`meta/episodes/...`). Check `jq '.status,.verify.ok,.demos' "$DATA/lerobot/conversion_report.json"` -> status
`done`, verify `true`.

## 5. Write the eval env facts file (needed by the closed-loop runner)

`policy/manipulation/eval/sim_runner.py` is UNTESTED IN SIMULATOR and needs the eval env facts in YAML
(no numbers are hardcoded in code). Put the real plate facts for the pick_place eval task in
`$DATA/il_grid/eval.yaml` (values are box-specific; fill from the chosen eval env/Box C report — the template
below shows the schema, the x/y/z MUST be measured/read from that env, not guessed):

```bash
mkdir -p "$DATA/il_grid"
cat > "$DATA/il_grid/eval.yaml" <<'YAML'
eval:
  task: Cerberus-Go2Arx5-Stack-Cube-IK-Rel-v0
  parallel_envs: 8
  episodes: 30
  min_episodes: 20
  max_episode_steps: 600
  plate_center: [0.0, 0.0, 0.0]      # REPLACE: plate top-centre [x, y, z_top]
  plate_half_extents: [0.05, 0.05]   # default plate 0.10 x 0.10 m
  object_height_m: 0.04
  dt: 0.05
YAML
```

If the eval env task differs, override it in `eval.yaml` (`eval.task`). `--plate-center X Y Z` and
`--plate-half-extents HX HY` also override from the command line.

## 6. Plan and run the IL grid

Dry-run plan (no files written; uses the default INFERRED cost model in `configs/pick_place_il_grid.yaml`
unless `--budget-hours` is omitted, in which case the full grid is planned):

```bash
BUDGET_HOURS=6

/isaac-sim/python.sh scripts/run_il_grid.py \
  --dry-run \
  --config configs/pick_place_il_grid.yaml \
  --converted-dataset-dir "$DATA/lerobot/pick_place_scripted" \
  --manifest-path "$DATA/demos/pick_place_scripted/manifest.yaml" \
  --eval-config "$DATA/il_grid/eval.yaml" \
  --output-dir "$DATA/il_grid" \
  --budget-hours "$BUDGET_HOURS"
```

The planner applies the handoff drop order only while the estimate exceeds the budget:
`demo_count:200` (drop the 200-demo column), then `algorithm:bc`, then reduce eval episodes in steps of 5 down
to the floor `min_episodes=20`; it never goes below 20. Override with
`--drop-order "demo_count:200,algorithm:bc,eval_episodes:reduce"`. Inspect `cells`, `dropped`,
`adjustments` in the dry-run JSON before spending.

Execute (writes one result JSON per cell, resumable; uploads nothing):

```bash
/isaac-sim/python.sh scripts/run_il_grid.py \
  --config configs/pick_place_il_grid.yaml \
  --converted-dataset-dir "$DATA/lerobot/pick_place_scripted" \
  --manifest-path "$DATA/demos/pick_place_scripted/manifest.yaml" \
  --eval-config "$DATA/il_grid/eval.yaml" \
  --output-dir "$DATA/il_grid" \
  --budget-hours "$BUDGET_HOURS"
```

Per cell: the driver writes/reuses the subset of the first N episodes
(`$DATA/il_grid/datasets/scripted_n25` etc.), builds the training command through
`policy/manipulation/algorithms` (BC/ACT/Diffusion Policy), trains only if the checkpoint is missing, then
evaluates closed-loop through `policy/manipulation/eval/harness.py` with `sim_runner.sim_runner`. Re-running
skips cells whose JSON already exists; use `--force` to rerun. `sim_runner` returns `{"label":"NOT RUN"}` if
the simulator/eval env facts are unavailable rather than inventing results.

Check results:

```bash
ls "$DATA/il_grid/results"
cat "$DATA/il_grid/results/plan.json"
for f in "$DATA/il_grid/results"/*__scripted__*.json; do
  jq -c '{algorithm,n_demos,n_eval_episodes,successes,success_rate,wilson_ci_95,label,config_hash}' "$f"
done
```

Every MEASURED cell JSON carries the harness Wilson 95% CI and `config_hash`; NOT RUN cells have `null`
successes. Report each cell with its label (MEASURED in simulator, closed-loop, learned policy) or NOT RUN.

## 7. Handoff

Upload nothing from the driver side: the coordinator copies `$DATA` (demos HDF5 + manifest + shards + LeRobot
dataset + `$DATA/il_grid`) and records the commit hash from `$DATA/boxd_commit.txt`. Use the standard caps /
80%-of-cap rule and no second box without Kevin. Do not print or commit credentials.

## 8. Local CPU verification of this branch (MEASURED)

```bash
PY=/home/kevin/Documents/Projects/cerberus-robotics/.pixi/envs/default/bin/python
$PY -m pytest policy/manipulation/datasets policy/manipulation/algorithms policy/manipulation/eval \
  policy/manipulation/demo_collection policy/manipulation/skills policy/manipulation/go2_arx5_stack \
  scripts/tests/test_collect_scripted_demos.py scripts/tests/test_run_il_grid.py -q
$PY scripts/gen_support_matrix.py
```

The tests cover: strict trace scoring, camera/shape gating, merge/stamp/manifest, resumability with fake
runners/HDF5 backend, budget drop order with a fake cost model, LeRobot subset planning, harness/sim_runner
wiring with injected hooks, and support-matrix contract flags/allowed combos. Real simulator launch, training
and evaluation remain **NOT RUN** until Box D executes the commands above.
