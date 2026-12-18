# Articulated-open RL teacher runbook (Box E teacher, Box F student)

Status: **CPU prep only / UNTESTED IN SIMULATOR.** No command below was executed on a GPU by
this track; all GPU training, rollout and distillation results are **NOT RUN** until a box run
writes them down. Every number below either comes from a committed config/skill file, or is
explicitly marked as something to record on the box. Do not call a teacher "validated" or a skill
"supported" from CPU tests.

## 0. Laptop preconditions (CPU, before paying for a box)

```bash
cd /home/kevin/Documents/Projects/cerberus-s18-pipe
PY=/home/kevin/Documents/Projects/cerberus-robotics/.pixi/envs/default/bin/python
$PY -m pytest policy/manipulation/skills/articulated_open/tests \
  policy/manipulation/demo_collection/sources/rl_teacher/tests -q
$PY -m ruff check policy/manipulation/skills/articulated_open \
  policy/manipulation/demo_collection/sources/rl_teacher
git rev-parse HEAD   # record this pin in the run note
```

The CPU tests cover the staged-reset buffer, stage transitions, meta/audit config parsing and the
registration strings. The Isaac Lab `ManagerBasedRLEnv` classes in
`policy/manipulation/skills/articulated_open/env_cfg.py` are **untested in simulator**.

Before training, check the first-pass reward wiring (retune on the box; values are NOT tuned):

- `policy/manipulation/skills/articulated_open/teacher.yaml`: stage `reward_weights` now hold
  numeric first-pass INFERRED values citing the Isaac Lab 3.0 `Isaac-Open-Drawer-Franka` cabinet
  `RewardsCfg` (approach 2.0/0.2, align 0.5, grasp 0.5/0.03, align-grasp 0.125, multi-stage 1.0,
  open bonus 7.5, action_rate_l2 -0.01, joint_vel_l2 -0.0001) with DoorMan stage gating, plus a
  top-level `penalties.action_rate_l2`. `env_cfg.py::RewardsCfg` maps every stage term to a
  stage-gated `StageGatedRewardTerm` (pays only while the env is in that stage; `success_hold` pays
  when the 33%-held-1s predicate holds) and wires `action_rate_l2` globally. A reverted
  `TODO_TUNE` placeholder raises at env construction; the script also refuses a zero active-reward
  weight run unless `--allow_zero_reward` (diagnostic only, never a training result).
- `staged_reset_buffer.capacity_per_stage` is `100` in `teacher.yaml` (DoorMan arXiv 2512.01061).
  Paper fact from the handoff: 100 snapshots/stage reached all stages in ~1,700 iterations; 10 took
  over 4,000; none failed. Keep 100 unless a documented reason changes it.
- Object list: `objects.articulation_audit.enabled` is `false` and `audit_json: null` by default.
  Only turn it on with an existed audited-openable JSON path (verdicts in `accept_verdicts`,
  selected by `policy/manipulation/skills/articulated_open/env_cfg.py::load_audited_objects`);
  if enabled with no allowed objects, env construction must fail rather than train on an
  unaudited object. Objects must be audited-openable; the art track owns the audit JSON.

## 1. Box provisioning

Use the existing wrappers from `docs/locomotion_v2_box_runbook.md` §1 (do not invent a new one):

```bash
python3 scripts/host/host_doctor.py --env-file .env --json doctor.json
scripts/host/bootstrap_host.sh --data-dir /workspace/cerberus-data --env-file .env
```

Container shape from that runbook (`scripts/host/vm_container.sh`, `scripts/host/kit_retry.sh`):

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab'
```

All commands below run inside that container. `$ISAACLAB_PATH/isaaclab.sh -p` is the repo's existing
Isaac Lab launcher pattern (see `docs/locomotion_v2_box_runbook.md` and `scripts/host/launch_probe.py`).
If the container's Lab path differs, set `ISAACLAB_PATH` to the installed checkout and record it.

---

## 2. Box E — RSL-RL PPO teacher with the staged-reset buffer

### E.1 Registration + smoke (small env count)

The task ids are registered by `policy/manipulation/skills/articulated_open/register.py`:
- `Cerberus-Go2Arx5-ArticulatedOpen-v0` -> `ArticulatedOpenDrawerEnvCfg`
- `Cerberus-Go2Arx5-ArticulatedOpen-Door-v0` -> `ArticulatedOpenDoorEnvCfg`

The registration reuses the stock Isaac Lab cabinet PPO agent config
(`isaaclab_tasks.core.cabinet.config.franka.agents.rsl_rl_ppo_cfg:CabinetPPORunnerCfg`); no new
PPO hyperparameters are invented here. `train.py` does not auto-import our package, so pass the
registration callback explicitly (`--rl_library rsl_rl` is required so dispatch does not look up
the task before the callback runs):

```bash
export PYTHONPATH=/workspace/cerberus
export HEADLESS=1  # Lab 3.0 launcher dropped --headless; it reads the HEADLESS env var (no --viz kit => headless)
ISAACLAB_PATH=/workspace/isaaclab
TRAIN=third_party/IsaacLab-Arena/submodules/IsaacLab/scripts/reinforcement_learning/train.py

$ISAACLAB_PATH/isaaclab.sh -p "$TRAIN" \
  --rl_library rsl_rl \
  --task Cerberus-Go2Arx5-ArticulatedOpen-v0 \
  --external_callback policy.manipulation.skills.articulated_open.register.register_all \
  --agent rsl_rl_cfg_entry_point \
  --num_envs 64 --max_iterations 3 --seed 42 \
  --experiment_name s18_articulated_open_teacher_smoke --run_name smoke
```

Verify the **artifact**, not just exit status (Kit can exit 0 after a loader crash):
a non-empty `model_*.pt` under `logs/rsl_rl/s18_articulated_open_teacher_smoke/<timestamp>_smoke/`
(find it with `find logs/rsl_rl/s18_articulated_open_teacher_smoke -name 'model_*.pt'`) and a log line showing the
environment step/iteration without `Traceback`/`assert`/`shape mismatch`.

Smoke invariants to print/confirm from the env summary:
- action terms: arm joint targets (6, resolved by name `joint1..joint6`, absolute via
  `use_default_offset=False`) + binary gripper (1), matching `policy/interfaces/structured_arm_rollpitch.py`
  for `action[0:7]`;
- base velocity command term `base_velocity` present, ranges read from
  `policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`, matching interface `action[7:10]`;
- success termination uses `skill.yaml` `open_threshold` and `hold_time_s` through
  `articulated_open_success` semantics;
- `env_cfg.py` is thin and **UNTESTED IN SIMULATOR**: the frozen arm-aware v2 leg-policy bridge
  (consuming `base_velocity` and driving the 12 Go2 leg joints) is not committed in this package;
  wire it in the box wrapper / action term before a real training run and record that change.
  Likewise the staged-reset hook below must be attached to the reset event on the box.

### E.1b Teacher training entry point (Box E script, replaces the thin wrapper)

Status: **CPU dry-run tested; GPU paths NOT RUN / UNTESTED IN SIMULATOR.** The skill `env_cfg.py`
stays thin; `policy/manipulation/skills/articulated_open/teacher_env.py` supplies the teacher box
wrapper (`ArticulatedOpenTeacherEnv`) and `scripts/train_articulated_open_teacher.py` is the single
entry point (10-D interface action = 6 arm joint targets + 1 binary gripper + 3 base velocity;
base velocity is written into the `base_velocity` command term and executed by the frozen
arm-aware v2 leg policy ONNX bridge; staged-reset buffer hook; per-stage/success metrics JSON;
RSL-RL PPO via Lab's `RslRlVecEnvWrapper` + `make_runner`; wandb off = tensorboard logger).

CPU preflight (laptop, no torch/Isaac Lab; writes `dry_run_plan.json` + synthetic `metrics.json`
with status `DRY_RUN` / label `NOT RUN`):

```bash
PY=${PY:-.pixi/envs/default/bin/python}
$PY scripts/train_articulated_open_teacher.py --dry_run --task drawer \
  --num_envs 2 --max_iterations 4 --epoch_iterations 2 --seed 42 \
  --out_dir /tmp/articulated_open_teacher_dry_run
```

The GPU path **refuses to train** if `teacher.yaml` reward weights are `TODO_TUNE` placeholders
or reduce to zero active weight after env construction, or when `--leg_models` / `JEPLO_V2_MODELS`
does not point at the frozen arm-aware v2 ONNX pair (`sensor_estimator.onnx` + `policy.onnx`).
`--allow_zero_reward` is a diagnostic escape hatch only and is never a training result. Drawer and
door stage rewards are wired (first-pass INFERRED weights); the smoke run below now gets non-zero
stage-gated rewards (CPU-tested reachability only; UNTESTED IN SIMULATOR).

Tiny GPU smoke (2 envs, 20 iterations; checkpoints + per-epoch result files every 10 iterations):

```bash
$ISAACLAB_PATH/isaaclab.sh -p scripts/train_articulated_open_teacher.py \
  --task drawer --num_envs 2 --max_iterations 20 --epoch_iterations 10 --seed 42 \
  --experiment_name s18_articulated_open_teacher_smoke --run_name smoke \
  --leg_models "$JEPLO_V2_MODELS" --out_dir outputs/s18_teacher_smoke
```

Full Box E run (4096 envs / 3000 iterations per `policy/manipulation/algorithms/ppo_teacher/config.yaml`;
per-epoch results every 100 iterations):

```bash
$ISAACLAB_PATH/isaaclab.sh -p scripts/train_articulated_open_teacher.py \
  --task drawer --num_envs 4096 --max_iterations 3000 --epoch_iterations 100 --seed 42 \
  --experiment_name s18_articulated_open_teacher --run_name drawer_boxE \
  --leg_models "$JEPLO_V2_MODELS" --out_dir outputs/s18_teacher
```

Per-epoch result files written atomically under the run directory
(`<out_dir>/<experiment_name>/<timestamp>_<run_name>/`): `results/epoch_<iteration>.json`,
`results/latest.json`, final `metrics.json`, `train_config.json`, and checkpoints `model_<iteration>.pt`.
Each result JSON carries per-stage reach rates, stage transition counts, success rate at 33% (held
1 s) and 75%, stage-reset buffer counts/default-reset fraction, wall clock and iterations/sec.
Rsync the small results first, then the checkpoints (atomic rename makes partial files `.tmp`):

```bash
RUN=outputs/s18_teacher/s18_articulated_open_teacher/<timestamp>_drawer_boxE
rsync -avz --include '*/' --include '*.json' --include 'model_*.pt' --exclude '*' "$RUN/" host:cerberus-runs/box_e/
```

Known GPU-only risks and remaining CPU gaps (record on the first pod run, do not assume): the
shipped ONNX leg policy has a static batch-1 contract, so `FrozenLegBridge` runs one ONNX call per
env per control step — fine for the 2-env smoke, expected to be too slow at 4096 envs without a
batched export; the stage-gated reward terms (`reward_terms.py`: shared torch `StageRewardState`
reading cabinet joint limits, EE/handle/finger frames and gripper joints; drawer target
`drawer_top_joint`, door `door_left_joint` with unlatch approximated by grasp) are CPU-tested as
pure math only and UNTESTED IN SIMULATOR — the first pod run must check per-stage reward magnitudes
and that `success_hold` fires only with the 33%-held-1s predicate; the staged-reset snapshot
application uses Lab 3.0 `*_to_sim_index` writes and is untested in simulator; the teacher usability
gate (§E.4, >=50% on training objects) still needs a recorded `N_eval` run.

### E.2 Staged-reset buffer hook (DoorMan style)

The pure buffer is
`policy/manipulation/skills/articulated_open/staged_reset_buffer.py`; stage transitions come from
`stages.py` + `teacher.yaml`:

```python
from policy.manipulation.skills.articulated_open.staged_reset_buffer import StagedResetBuffer
from policy.manipulation.skills.articulated_open.stages import load_stage_machine

machine = load_stage_machine("drawer")            # drawer | door
buf = StagedResetBuffer.from_teacher_yaml(task="drawer")  # capacity 100 from teacher.yaml

# In the env reset event, for each env:
#   state = {"ee_at_handle": ..., "grasp_acquired": ..., "joint_fraction": ...,
#            "open_threshold": 0.33-from-skill.yaml, "unlatched": ...}
#   idx = machine.stage_index(state, current_stage_idx)
#   snapshot = buf.sample(machine.stages[idx].name, rng)
#   if snapshot is None: use the default reset (empty-stage fallback)
# During an episode, when the env observes a stage snapshot (joint states, object states,
# root pose), call buf.add(stage_name, snapshot) so the FIFO keeps the last 100 per stage.
# buf.reset_distribution(stage_probs) sets the normalized stage reset probabilities.
```

The buffer tests (CPU) assert FIFO eviction, seed determinism, empty-stage default-reset fallback
and capacity read from `teacher.yaml`. The env reset event wiring is **NOT RUN in simulator**;
record the hook commit/diff in the run note.

### E.3 Training run

Start from the existing `ppo_teacher` flag shape (`policy/manipulation/algorithms/ppo_teacher/config.yaml`:
`seed: 42`, `max_iterations: 3000`, `logger: tensorboard`, `num_envs: 4096` are the config's
starting values; override as needed and record actual values). A full Box E command:

```bash
$ISAACLAB_PATH/isaaclab.sh -p "$TRAIN" \
  --rl_library rsl_rl \
  --task Cerberus-Go2Arx5-ArticulatedOpen-v0 \
  --external_callback policy.manipulation.skills.articulated_open.register.register_all \
  --agent rsl_rl_cfg_entry_point \
  --num_envs 4096 --max_iterations 3000 --seed 42 \
  --experiment_name s18_articulated_open_teacher --run_name drawer_boxE
```

Record: commit hash, container/image tag, seed, env count, reward weights from `teacher.yaml`,
audit JSON path/accept verdicts (or `audit disabled`), staged buffer capacity + hook status,
wall-clock/spend, and the checkpoint path. Paper expectations (handoff, not our results): with
100 snapshots/stage all stages were reached around 1,700 iterations; with 10 it took over 4,000;
with none it failed. Do not report the paper numbers as our measurement.

### E.4 Teacher usability gate (pre-registered)

Evaluate the trained teacher on the **training objects** with a fixed, recorded number of episodes
`N_eval` (state it in the run note; report successes and a Wilson 95% interval with the existing
`policy/manipulation/eval/harness.py::wilson_interval`). Use the pre-registered predicate:
the target joint reaches `>= 33%` of its range (`skill.yaml::strict_success.open_threshold`) and
stays there for `1.0 s` (`hold_time_s`), scored by
`policy/manipulation/skills/articulated_open/success.py::articulated_open_success` on the recorded
joint trajectory (`joint_pos`, `joint_lower`, `joint_upper`, `dt`, `task`).

**Usable threshold: >= 50% of episodes reach the 33% range on training objects** (and the
predicate's hold-time criterion is checked on the same trajectory).

- If `successes / N_eval >= 0.50`: label the teacher **USABLE** (this is a teacher gate only;
  the skill is still not validated in the support matrix until a MEASURED reference run + pinned
  config hash + contract test exist). Proceed to Box F.
- If `< 0.50` (or the run crashes/NaN): label **NOT SOLVED** and attach diagnostics, never a
  success claim. Required diagnostics:
  1. per-stage counts reached (`approach_handle`, `grasp_handle`, `pull_to_33pct`, `hold_1s`;
     door: `approach`, `grasp_handle`, `unlatch_turn`, `swing_to_33pct`, `hold_1s`) and the
     stage-transition histogram;
  2. distribution of max joint fraction per episode and the longest 33%-held time;
  3. grasp/contact rate at the handle (or hook engagement), and whether the failure is
     approach, grasp, pull/swing, or hold;
  4. staged-reset buffer fill per stage (`stage_counts()`), how often the default reset was used,
     and the actual snapshot capacity;
  5. whether `TODO_TUNE` reward weights were still placeholders or reward was zero;
  6. record checkpoint path, fixed rollout code/commit, seed, and 2-3 failure traces/videos.
  Do not change the pass threshold after seeing results; a retry needs one documented change.

Do not claim "not solved" as solved by lowering the 33%/50% gate.

---

## 3. Box F — Student distillation, 64x64 camera order, rl_teacher rollouts

### F.0 Config builder reuse (CPU)

Use the existing DAgger/student adapter and its RSL-RL `Distillation`/`StudentTeacher` config
builder; **do not rewrite** the builder:

```bash
PY=${PY:-/isaac-sim/python.sh}
$PY - <<'PY'
from policy.manipulation.algorithms.dagger_student.adapter import (
    DaggerStudentAlgorithm, build_distillation_cfg,
)
import json
print(json.dumps(build_distillation_cfg(), indent=2))
algo = DaggerStudentAlgorithm()
print(algo.describe())
PY
```

The returned dict contains `obs_groups`, `student`, `teacher`, `algorithm` (`Distillation`),
and `policy` (`StudentTeacher`), matching the installed Lab's
`isaaclab_rl.rsl_rl.distillation_cfg`. The flag set in
`policy/manipulation/algorithms/dagger_student/config.yaml` is **UNVERIFIED**: Isaac Lab 3.0's
unified `train.py` has no `--dataset` flag and `Distillation` requires `--checkpoint <teacher.pt>`
(see `policy/manipulation/algorithms/dagger_student/config.yaml` comments and Lab
`source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py:107`). On the box, keep
the builder's config values and record any CLI flag mismatch rather than editing the builder;
the student command from the adapter can be printed with `build_train_command(dataset_path,
out_dir, {"task": "Cerberus-Go2Arx5-ArticulatedOpen-v0", "manifest": manifest})` once a dataset
manifest exists.

### F.1 Teacher rollouts recorded as `data_source=rl_teacher`

Use the existing `rl_teacher` IL source (now lists `articulated_open` in its
`supported_skills`); its entrypoint is still a placeholder
(`TODO_teacher_rollout_recorder.py`, config status `NOT RUN`), which the box-side recorder must
fill while keeping the adapter contract. Required properties:

- rollout with the usable teacher checkpoint (`--checkpoint <teacher.pt>`) and record successful
  (33% + 1 s hold) episodes with the same `articulated_open_success` predicate;
- stamp every episode HDF5 with `data_source=rl_teacher` using the existing
  `stamp_episode_data_source(...)` path (or `RlTeacherSource.collect(...)` with the recorder
  runner) and write the dataset manifest via `write_dataset_manifest(...)`;
- the same dataset then feeds the existing IL adapters (`act`, `diffusion_policy`, `bc`,
  `dagger_student`, `groot`) through the common dataset manifest contract; watch that
  `policy/manipulation/demo_collection/sources/rl_teacher/adapter.py` refuses missing checkpoint
  and refuses unsupported skills.

Record the recorder command, number of episodes, success filter, predicate version, camera keys,
episode HDF5 path and manifest path. Status stays **NOT RUN** until this actually runs on a box.

### F.2 Cameras: 64x64 wrist first, then global

Use the existing camera rig config `common/cerberus_description/sensors/arm_camera_config.py`
(wrist mount on link5, camera mode `fixed`/`body`/`none`; resolution validated between 16 and
8192) and the existing `camera_recorder.yaml` keys (`wrist_cam_rgb`, `wrist_cam_depth`,
`global_cam_rgb`, `global_cam_depth`). The first student run is **wrist only, 64x64**:

```python
from common.cerberus_description.sensors.arm_camera_config import CameraRigSpec, wrist_camera_mount
rig = CameraRigSpec(camera_mode="none", camera_resolution=64)  # wrist only, 64x64
mount = wrist_camera_mount()
```

Only after the wrist-64 run has a recorded result, add the global camera (second run):
`CameraRigSpec(camera_mode="fixed", camera_resolution=64)` (or `body`; record which mode was
used). Keep both runs' manifests separate; do not mix camera keys or resolutions across a cell.
Camera observations on successful episodes remain **UNPROVEN / NOT RUN** until the GPU run.

### F.3 Student distillation run

1. Produce the `rl_teacher` dataset manifest (§F.1) and record its path.
2. Build the student config through `build_distillation_cfg()` (§F.0); use teacher checkpoint
   from Box E, `obs_groups` from the builder, and the task id
   `Cerberus-Go2Arx5-ArticulatedOpen-v0` (drawer first, then door only if the drawer cell is
   supportable; record what ran).
3. Launch with RSL-RL `Distillation` (`--checkpoint <teacher.pt>` is required by Lab
   `train_rsl_rl.py:107`; `--rl_library rsl_rl` + external registration callback as in §E.1).
   Until the box-side configclass entrypoint for the adapter dict is wired, record the exact
   wrapper/entrypoint used; do not silently swap in the PPO `rsl_rl_cfg_entry_point` and call it
   distillation.
4. Evaluate the student with the same pre-registered predicate and `N_eval` protocol as §E.4;
   report successes/N_eval, Wilson CI, camera condition (wrist-64 first, then +global) and
   status label (**NOT RUN** until measured; **NOT SOLVED** if below the gate). Update the
   support matrix only if the contract test + pinned config hash + MEASURED reference run all
   exist; CPU prep alone leaves the cell `NOT RUN`.

## 4. Handoff checklist (what a completed Box E/F run note must contain)

- [ ] commit hash, branch (`s18-pipe`), container/image, `ISAACLAB` path, seed(s)
- [ ] Box E smoke artifact path + training log, `num_envs`, iterations, wall-clock
- [ ] `teacher.yaml` reward weights actually used, buffer capacity/hook commit, audit config
      (enabled path/verdicts or disabled), leg-policy bridge commit/diff
- [ ] teacher evaluation: `N_eval`, successes, Wilson CI, pass (`>= 50%`) or **NOT SOLVED** with
      all six diagnostics from §E.4
- [ ] Box F rollout recorder command, dataset path/manifest, `data_source=rl_teacher` stamped,
      camera rig/resolution per run (wrist-64 first, then global), `build_distillation_cfg()`
      output/commit, student command, student evaluation numbers and labels
- [ ] No unmeasured number presented as MEASURED; no simulator-untested env claimed runnable
