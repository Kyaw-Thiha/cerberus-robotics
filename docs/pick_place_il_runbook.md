# Box D runbook — pick_place scripted demos + IL grid

Status: **MEASURED on Box D** (2026-12-18). The scripts, configs and sim runner in this branch are the
box-tested versions: 200 strict scripted demos, 9 closed-loop evaluation cells, and the support-matrix /
harness / sim-runner CPU contracts. Labels are per COMMON.md (MEASURED = run in the simulator or CPU
tested; UNVERIFIED = not run here). The box report is `reports/boxd.md`.

## 0. What runs and in what order

```
Box C gate (strict place, grasp yaw 0)        -> place SOLVED / NOT SOLVED
   |  (only strict-successful episodes are collected; if place is NOT SOLVED, collection yields 0/N)
   v
collect_scripted_demos.py (resumable)         -> pick_place_scripted.hdf5 + manifest.yaml + collection_state.json
   |   (strict pick_place predicate; wrist rgb+depth + global rgb at 224 on successful episodes only)
   v
hdf5_to_lerobot.py (v3.0 converter)           -> $DATA/lerobot/pick_place_scripted/
   |   (LeRobot 0.7.1 refuses v2.1; duplicate observation.state into observation.environment_state)
   v
run_il_grid.py (dry-run plan, then execute)   -> $DATA/il_grid/results/<cell>.json + plan.json
   |   (act, diffusion_policy x 25/50/100/200 demos; reduced 20k schedule from train_overrides;
   |    closed-loop eval via sim_runner in the Lightwheel kitchen pick_place env)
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
  `data/assets/go2_arx5/` and the Lightwheel kitchen ref used by q4 must exist (the Lightwheel floorplan USD
  is cached under `~/.cache/lightwheel_sdk/floorplan/robocasa-robocasakitchen-1-1/scene.usd`; the eval runner
  also falls back to that cache when the floorplan API returns HTTP 504).
- **LeRobot 0.7.1 install**: install it into `$DATA/pydeps` (not the image interpreter) with the extra
  dependency groups its `pyproject.toml` names (training + dataset extras). Put `$DATA/pydeps` after the
  repo on `PYTHONPATH` so numpy stays from the image:
  ```bash
  export PYTHONPATH="$PWD:$DATA/pydeps"
  ```
  There is **no `lerobot-train` console script** in 0.7.1; the adapters run the module instead:
  `python -m lerobot.scripts.lerobot_train ...` (configured by `executable: python` + `module:
  lerobot.scripts.lerobot_train` in `policy/manipulation/algorithms/*/config.yaml`). Logging flags use
  `trackio.enable: false` (0.7.1 has no `wandb.enable`).
- If `lerobot` is absent (the CPU laptop, and the image noted in `docs/arena_mimic_check.md:564`), ACT/DP cells
  fail at training; the harness records those cells NOT RUN rather than faking results.

## 2. Gate: Box C result must exist first

Collection scores the strict pick_place predicate (`rests_on_plate` for 1 s after release with no contact).
If Box C is NOT SOLVED (`strict_success < 5/10`), the collection driver merges **0** demos and exits 1 with
status INCOMPLETE. Check the Box C evidence before spending on Box D:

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

If the count is < 5/10, stop Box D and report place NOT SOLVED; do not weaken the predicate.

## 3. Collect strict scripted demos (resumable)

The shipped config uses `recorder.attempts_per_demo: 1` (Box D measured 200 strict demos in 205 attempts)
and `launch.startup_window_s: 1500` (Cold Kit launches need the longer window).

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
CERBERUS_STRICT_PLACE_FLOW=1 /isaac-sim/python.sh scripts/collect_scripted_demos.py \
  --config configs/pick_place_demos.yaml \
  --target-demos 200 \
  --output-dir "$DATA/demos/pick_place_scripted" \
  --created-with "git:$(git rev-parse --short HEAD)" \
  --json | tee "$DATA/demos/pick_place_scripted/collection_summary.json"
```

What this does:
- each launch runs `docs/arena_spike/q4/q4_run.py` with the q4 accepted baseline
  (`asset=padboxes`, `pad_box_thickness_mm=5.0`, drive 1000/100/50, `hold=as_run`) and
  `grasp_yaw_deg=0.0`, cameras enabled (`fixed`, 224), in a fresh shard directory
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
refuses (v3.0 layout, `CODEBASE_VERSION="v3.0"`):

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
`done`, verify `true`, state_dim 49 (joint_pos, joint_vel, eef_pos, eef_quat, gripper_pos).

The policy observations in eval are `observation.state` **and** `observation.environment_state` (the same
49-d vector duplicated). The converter emits only `observation.state`, so point the grid at an env-state
variant (Box D used `$DATA/lerobot/pick_place_scripted_envstate`, created by duplicating the
`observation.state` column into `observation.environment_state` in the data parquet and adding the matching
feature/stats entries in `meta/info.json` and `meta/stats.json`).

## 5. Eval env facts (optional overrides)

`policy/manipulation/eval/sim_runner.py` builds the same Lightwheel kitchen `go2_arx5_kitchen_pick_place`
env the demos were recorded in (same `configs/pick_place_demos.yaml` place-fix physics, headless Kit launched
before any Isaac import). The plate pose is read live from each env (randomized per reset) and its top-centre
is `root_pos_z + plate_thickness_m / 2`; no hardcoded `plate_center` is needed. Footprint/step numbers come
from `configs/pick_place_il_grid.yaml` and can be overridden by a YAML file:

```bash
mkdir -p "$DATA/il_grid"
cat > "$DATA/il_grid/eval.yaml" <<'YAML'
eval:
  parallel_envs: 8
  episodes: 20
  min_episodes: 20
  max_episode_steps: 600
  plate_half_extents: [0.05, 0.05]
  plate_thickness_m: 0.01
  object_height_m: 0.04
  dt: 0.05
YAML
```

Each eval episode is driven for exactly 600 control steps (0.05 s) without early termination, 8 parallel
envs, stochastic policy sampling, and scored with `pick_place_success(...).strict_success`. Gripper closed is
the commanded action's 7th dim `< 0` (collection convention); pad/cube contact is read from one PhysX
`RigidContactView` per parallel env (pad links 7/8 vs `dex_cube`).

## 6. Plan and run the IL grid

`configs/pick_place_il_grid.yaml` carries the reduced schedule as a config option:

```yaml
train_overrides:
  act:
    flags: {steps: 20000}
  diffusion_policy:
    flags: {steps: 20000}
```

Remove or edit `train_overrides` to change the schedule (adapter defaults are 100000 steps).

Dry-run plan (no files written; uses the default INFERRED cost model unless `--budget-hours` is omitted, in
which case the full grid is planned):

```bash
BUDGET_HOURS=6

/isaac-sim/python.sh scripts/run_il_grid.py \
  --dry-run \
  --config configs/pick_place_il_grid.yaml \
  --converted-dataset-dir "$DATA/lerobot/pick_place_scripted_envstate" \
  --manifest-path "$DATA/demos/pick_place_scripted/manifest.yaml" \
  --eval-config "$DATA/il_grid/eval.yaml" \
  --output-dir "$DATA/il_grid" \
  --budget-hours "$BUDGET_HOURS"
```

The planner applies the handoff drop order only while the estimate exceeds the budget:
`demo_count:200`, then `algorithm:bc`, then reduce eval episodes in steps of 5 down to the floor
`min_episodes=20`; it never goes below 20. Inspect `cells`, `dropped`, `adjustments` before spending.

Execute (writes one result JSON per cell, resumable; uploads nothing):

```bash
/isaac-sim/python.sh scripts/run_il_grid.py \
  --config configs/pick_place_il_grid.yaml \
  --converted-dataset-dir "$DATA/lerobot/pick_place_scripted_envstate" \
  --manifest-path "$DATA/demos/pick_place_scripted/manifest.yaml" \
  --eval-config "$DATA/il_grid/eval.yaml" \
  --output-dir "$DATA/il_grid" \
  --budget-hours "$BUDGET_HOURS"
```

Per cell: the driver writes/reuses the subset of the first N episodes (`$DATA/il_grid/datasets/scripted_n25`
etc.), builds the training command through `policy/manipulation/algorithms` (`python -m
lerobot.scripts.lerobot_train` for ACT/DP with the checkpoint's `policy_preprocessor` /
`policy_postprocessor` loaded for eval), trains only if the checkpoint is missing, then evaluates
closed-loop through `policy/manipulation/eval/harness.py` with `sim_runner.sim_runner`. A cell runner
exception or missing simulator is recorded as a per-cell `NOT RUN` with an `error` field instead of aborting
the grid. Re-running skips cells whose JSON already exists; use `--force` to rerun.

Check results:

```bash
ls "$DATA/il_grid/results"
cat "$DATA/il_grid/results/plan.json"
for f in "$DATA/il_grid/results"/*__scripted__*.json; do
  jq -c '{algorithm,n_demos,n_eval_episodes,successes,success_rate,wilson_ci_95,label,config_hash,error}' "$f"
done
```

Every MEASURED cell JSON carries the harness Wilson 95% CI and `config_hash`; NOT RUN cells have `null`
successes and, when available, `error`.

## 7. Measured gotchas (Box D, 2026-12-18)

- **Cold RTX shader compile ~455 s is not a hang.** The first Kit launch after a clean cache spends about
  7-8 minutes compiling shaders before any cell output; do not kill it. `startup_window_s: 1500` covers it.
- **Run one Kit eval process at a time.** Concurrent Kit instances crash at startup with `carb.cudainterop`
  / `memorytracking` SIGSEGV (exit 139). Sequential single-instance runs went 9/9 cells reliably. The
  collection path has `kit_retry.py`; the eval path does not, so serialize evals.
- **Kit/AppLauncher must start before Isaac env imports** (`No module named 'omni.physics'` otherwise); the
  eval runner launches the app through the recorder path before composing the env.
- **LeRobot 0.7.1**: installed into `$DATA/pydeps` with named extra deps; no `lerobot-train` console script
  (use `python -m lerobot.scripts.lerobot_train`); `trackio.enable` replaces `wandb.enable`; normalization
  lives in the checkpoint's saved `policy_preprocessor`/`policy_postprocessor`.
- **Training step count** is 20000 for ACT/DP in the Box D grid (via `train_overrides`); the plain
  `act_chunk1_bcfallback` fallback used 10000 steps.
- **Offline Lightwheel cache**: the floorplan API returned HTTP 504; the eval runner falls back to
  `~/.cache/lightwheel_sdk/floorplan/robocasa-robocasakitchen-1-1/scene.usd`.
- **State-only policies**: the LeRobot v3.0 conversion carries no camera features, so Box D measured
  state-based ACT / Diffusion Policy in the kitchen env, not camera-conditioned behaviour.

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
wiring with injected hooks, LeRobot 0.7.1 processor wrapping, per-env contact-view bookkeeping, and
support-matrix contract flags/allowed combos.
