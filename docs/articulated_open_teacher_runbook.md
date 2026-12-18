# Articulated-open RL teacher runbook (Box E teacher, Box F student)

Status: **Box E teacher run executed (2026-12-18) and NOT SOLVED.** The teacher usability gate
(>=50% deterministic, 33% held 1 s, training objects) was **not met**: deterministic evaluation is
**0 / 256 (0.0%)** on an **easier labelled curriculum**. The best stochastic training epoch reached
27.8% of training episodes — exploration noise, not a learned deterministic skill. Do not call a
teacher "validated", a skill "supported", or lower the 33%/50% gate. Every measured number below is
marked **MEASURED** (Box E, run report `reports/boxe.md`); CPU tests cover only pure helpers.

**Easier labelled curriculum warning.** The committed `teacher.yaml` `curriculum` block enables
`arm_only_fixed_base: true` (Go2 base pinned, arm-only teacher), `drawer_init_fraction: 0.25`
(drawer starts 25% pre-opened) and `push_or_hook_allowed: true` (pushing/hooking counts as
drawer grasp). Results produced under these options are an **EASIER LABELLED CURRICULUM**, not the
standard floating-base task. The active label is stamped into dry-run plans, epoch/metrics JSON,
eval JSON and `train_config.json` (`EASIER_LABELLED_CURRICULUM ...`). The standard task sets
`arm_only_fixed_base: false`, `drawer_init_fraction: 0.0`, `push_or_hook_allowed: false` and
`handle_distance_m: 0.10`.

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
- `curriculum` in `teacher.yaml`: config-driven easier-curriculum options (`arm_only_fixed_base`,
  `drawer_init_fraction`, `drawer_joint_range_m`, `handle_distance_m`, `push_or_hook_allowed`,
  `label`). `env_cfg.curriculum_config()` validates them; `drawer_init_fraction` must stay below
  the 33% `open_threshold` so the success predicate's start condition holds. Setting a curriculum
  option changes the task difficulty and must be reported with the label (see the warning above).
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

Status: **Box E ran this entry point (MEASURED, NOT SOLVED); CPU dry-run tested.** The skill
`env_cfg.py` stays thin; `policy/manipulation/skills/articulated_open/teacher_env.py` supplies the
teacher box wrapper (`ArticulatedOpenTeacherEnv`) and `scripts/train_articulated_open_teacher.py`
is the single entry point (10-D interface action = 6 arm joint targets + 1 binary gripper + 3 base
velocity; base velocity is written into the `base_velocity` command term and executed by the frozen
arm-aware v2 leg policy ONNX bridge; staged-reset buffer hook; per-stage/success metrics JSON;
RSL-RL PPO via Lab's `RslRlVecEnvWrapper` + `make_runner`; wandb off = tensorboard logger).

Box E ported fixes now in the repo (MEASURED on Box E; laptop tests are CPU-only):
- `scripts/train_articulated_open_teacher.py`: preflight before `AppLauncher` reads `teacher.yaml`
  directly (no `env_cfg`/`teacher_env` import) so pip `pxr`/USD modules are not loaded before Kit
  (fixed `libusd_*.so undefined symbol` / `make_fcontext` startup conflict).
- `env_cfg.py`: `hasattr(self.rewards, field)` instead of `hasattr(type(self.rewards), field)`
  (configclass strips class attrs); base pinning and drawer pre-open come from `curriculum.*`.
- `teacher_env.py`: plugin root `parents[4]` (was `parents[5]` -> `ModuleNotFoundError: deploy`);
  CUDA tensors converted with `.detach().cpu().numpy()`; batched leg policy front-end
  (vectorised ARX5 FK + geometric Jacobian matching `arm_kinematics`, batched spherical depth with
  sorted `reduceat`, dynamic-batch actor ONNX built in memory, threaded single-env sensor encoder,
  state/history/hidden resets, optional `TEACHER_PROFILE` timing); base-velocity command zeroed
  only when `curriculum.arm_only_fixed_base` is true.
- `leg_bridge.py`: `arm_occlusion=False` (skips per-env 1500-ray mask).
- `reward_terms.py` + `teacher_env.py`: drawer `grasp_acquired = ee_at_handle` only when
  `curriculum.push_or_hook_allowed` is true (mirrors the reward gate and env metrics).
- `teacher.yaml`: `stage_progress` weight 1.0 -> 5.0 (drawer + door pull/swing stage), plus the
  `curriculum` block.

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

Measured GPU findings (Box E, 1024 envs; throughput after the batched front-end: 256 envs
1509 env-steps/s, 512 2754, 1024 3737; full report `reports/boxe.md`):
- **Frozen v2 leg policy on the floating base topples/drifts under random arm motion even with zero
  base command**: root z 0.35 -> 0.167 and xy drift 0.28 m in 100 random steps, EE-to-handle
  distance 0.27 -> 0.99 m. Cause **not isolated**: suspects the leg-bridge observation mismatch vs
  the validated eval path; it is not v2 robustness, since the gate eval measured no-fall 0.979.
  This is why `curriculum.arm_only_fixed_base` pins the base (arm-only labelled curriculum). The
  base-drift finding is **NOT SOLVED**.
- **Teacher gate NOT SOLVED** on the easier labelled curriculum: best stochastic training epoch
  was 27.8% success33 (epochs 10..50: 27.78 / 27.64 / 27.25 / 25.79 / 23.44%), but deterministic
  evaluation of the best checkpoint (`model_9.pt`) was **0 / 256** at 33%-held-1s (Wilson 95%
  [0.0%, 1.48%]; approach 1.0, grasp 0.0, pull 0.0, hold_1s 0.0; mean max joint fraction 0.25 =
  the initial pre-open fraction; 600 steps x 256 envs). Suspect a deterministic-action /
  observation-normalisation mismatch or a policy relying on exploration noise (stochastic std
  0.91; the deterministic mean outputs near-default arm targets and never approaches the handle).
  Do not lower the 33%/50% gate.
- Staged-reset `hold_1s` snapshots start above the 33% predicate so `start_ok=False` for those
  resets; consider excluding `hold_1s` from the reset distribution and/or syncing snapshot
  reset-stage state (`StageRewardState` resets `stage_idx=0` while metrics starts from snapshot).
- Still GPU-only / UNTESTED: snapshot application via Lab 3.0 `*_to_sim_index` writes; per-stage
  reward magnitudes and that `success_hold` fires only with the 33%-held-1s predicate.

### E.1c Teacher eval + video scripts (repo scripts)

Deterministic eval (`scripts/eval_articulated_open_teacher.py`; preflight before `AppLauncher`,
writes status `MEASURED_EVAL`, Wilson 95% intervals, curriculum label):

```bash
$ISAACLAB_PATH/isaaclab.sh -p scripts/eval_articulated_open_teacher.py \
  --checkpoint outputs/s18_teacher/s18_articulated_open_teacher/<run>/model_9.pt \
  --task drawer --num_envs 256 --target_episodes 256 --seed 42 \
  --leg_models "$JEPLO_V2_MODELS" --out outputs/eval_final.json
```

Video (`scripts/record_articulated_open_video.py`; adds `VidCam`, captures frames, encodes H.264
with ffmpeg; `--untrained` records the random/stochastic policy):

```bash
$ISAACLAB_PATH/isaaclab.sh -p scripts/record_articulated_open_video.py \
  --checkpoint outputs/s18_teacher/s18_articulated_open_teacher/<run>/model_9.pt \
  --task drawer --steps 400 --seed 42 --leg_models "$JEPLO_V2_MODELS" \
  --out_dir outputs/videos/trained_seed42
```

Box E measured clips: `trained_seed42.mp4` (400 steps, final_dist 0.189, final_frac 0.250),
`trained_seed7.mp4` (300 steps, same no-motion drawer), `untrained.mp4` (stochastic, 240 steps,
final_dist 0.193, final_frac 0.250) — all three show no drawer motion; contrast is arm pose only.

### E.1d What to try next (from the NOT SOLVED result)

1. Diagnose the deterministic/stochastic gap first: compare deterministic mean actions against
   sampled actions and observation normalisation between training and `eval_articulated_open_teacher.py`
   (same wrapper/obs groups, policy `deterministic` path); consider evaluating with the same
   stochastic policy to separate mismatch from noise-dependent success, and train with mean-action
   regularisation or entropy annealing so the deterministic mean approaches the handle.
2. Do not claim the standard floating-base task until the base topple is diagnosed and fixed (check
   leg-bridge observation construction vs the validated eval path; re-run the 100-random-step probe).
3. Physical grasp/pull was never learned (thin handle at 0.03 m gate): reward gripper closing and
   pulling explicitly or tune weights before the standard `push_or_hook_allowed: false` gate.
4. Fix the staged-reset `hold_1s` snapshot/start-state sync (item above) and train longer than the
   ~50 iterations Box E fit after fixes.
5. Report every run with its `curriculum_label`; any result under the easier options is an easier
   labelled curriculum and cannot be reported as the standard task.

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
- [ ] curriculum options/label actually used (`arm_only_fixed_base`, `drawer_init_fraction`,
      `push_or_hook_allowed`, `handle_distance_m`)
- [ ] teacher evaluation: `N_eval`, successes, Wilson CI, pass (`>= 50%`) or **NOT SOLVED** with
      all six diagnostics from §E.4; deterministic vs stochastic clearly separated
- [ ] Box F rollout recorder command, dataset path/manifest, `data_source=rl_teacher` stamped,
      camera rig/resolution per run (wrist-64 first, then global), `build_distillation_cfg()`
      output/commit, student command, student evaluation numbers and labels
- [ ] No unmeasured number presented as MEASURED; no simulator-untested env claimed runnable
