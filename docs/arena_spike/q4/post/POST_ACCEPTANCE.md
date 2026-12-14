# Post-acceptance: seed demos -> annotate -> generate -> HDF5 -> LeRobot (PLAN Rung 4, second half)

Owner: `q4post`. Everything here is prepared and tested on CPU only. Nothing in this directory has run on a GPU, on
a box, or against Isaac Sim. The coordinator runs the box steps after the ladder writes
`ACCEPTANCE_PASS` + `committed_config.json` (at least 5 of 10 HELD through the real pipeline).

## 0. What runs, and in what order

```
ladder (q4_ladder_driver.py)  --ACCEPT_PASS-->  committed_config.json
      |
      v
seed demos (10 attempts, successes exported)          -> seed/demos.hdf5
      |                                                    |
      v                                                    |
annotate (in-process port of Lab annotate_demos.py)   -> annotated/demos.hdf5
      |                                                    |
      v                                                    |
generate (Lab generate_dataset.py, 20 successes)      -> generated/demos.hdf5   <- the Mimic HDF5
      |                                                    |
      v                                                    v
convert (our v3.0 writer)  -> lerobot/<repo_id>/  (+ version/lerobot_version.json)
      |
      v
upload every step to <PREFIX>/post/...
```

Each step reads the previous step's file and nothing else. A failed step stops the sequence, uploads what exists
and writes `POST_FAILED` (the failed step and the reason) instead of `POST_DONE`.

## 1. Preconditions (all measured before any launch)

1. `committed_config.json` exists and `passed` is true with `held >= 5` — the orchestrator refuses otherwise
   (`q4_post_run.load_committed`, `post/q4_post_run.py`).
2. The ladder's box is still alive and its session clock is the same one (the budget is shared: post counts from the
   same create epoch).
3. `data/assets/go2_arx5/{go2_arx5_patched.usd,go2_arx5.urdf}` are in the checkout inside the image.
4. The image has `torch` with CUDA, `h5py`, `numpy`, `pyarrow` (prep checks all of them; `lerobot` is expected to be
   **absent** on `kevinkyawthiha/cerberus-remote-v6:v6-ga`, `docs/arena_mimic_check.md:564`).
5. An Arena checkout containing `submodules/IsaacLab/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py`
   is found (prep prints `ARENA_ROOT <path>`; candidates include `third_party/IsaacLab-Arena`, `/workspace/arena`,
   `$ARENA_ROOT`). **NOT verified anywhere:** the image's Arena layout. If prep prints `ARENA_ROOT MISSING`, the
   generate step is NOT RUN by design; set `ARENA_ROOT` to the checkout.

## 2. Exact commands

On the host (the checkout is the box's checkout; `<CREATE_EPOCH>` is the Hyperstack create time of the same box the
ladder ran on):

```bash
bash docs/arena_spike/q4/post/q4_post_acceptance.sh \
    <R2_BUCKET> <R2_PREFIX> <CREATE_EPOCH> <CAP_H> <CAP_USD> \
    /workspace/cerberus-data/s17/q4/committed_config.json
```

Dry run (prints every docker command and runs none — verified by `tests/test_post_orchestrator.py`, which puts
marker `docker`/`python3` shims on `PATH` and asserts neither is executed):

```bash
bash docs/arena_spike/q4/post/q4_post_acceptance.sh <BUCKET> <PREFIX> <EPOCH> 2.5 2.7 \
    /tmp/committed_config.json --dry-run
```

One step at a time (inside the image, `cwd=/workspace/cerberus`, the same interpreter as the ladder):

```bash
PYTHONPATH=.:docs/arena_spike/q4:docs/arena_spike/q4/post \
  /isaac-sim/python.sh docs/arena_spike/q4/post/q4_post_run.py --step seed \
    --config /workspace/cerberus-data/s17/q4/committed_config.json \
    --data-dir /workspace/cerberus-data/s17/q4/post --attempts 10 \
    --session-start-epoch <CREATE_EPOCH> --cap-h <CAP_H> --cap-usd <CAP_USD>
# then --step annotate, --step generate (add --arena-root <checkout>), --step convert, --step version
```

## 3. Step / script / stack API / verified how

| step | script (this dir) | stack API it uses | verified how |
|---|---|---|---|
| prep | `q4_post_acceptance.sh::step_prep` | container entrypoint, `torch.cuda`, `pxr`, `h5py`/`pyarrow`; `q4_run`/`q4_post_run` importable | NOT RUN on the image; the same checks are q4_box_session.sh's prep plus five imports. Dry-run prints it. |
| gate | `step_gate` | `nvidia-smi -L`, `torch.cuda.is_available()` through the entrypoint | NOT RUN here (no GPU); identical construction to `q4_box_session.sh::step_gate`, which Q4's ladder used |
| version | `post/lerobot_version.py` | importable `lerobot.CODEBASE_VERSION` if present; otherwise the local clone's source constant | MEASURED on the laptop: clone `v0.4.1-3-gb464d9f8b`, `CODEBASE_VERSION = "v3.0"` (`src/lerobot/datasets/lerobot_dataset.py:79`) |
| seed | `post/q4_post_run.py --step seed` -> `docs/arena_spike/q4/q4_run.py --variant POST_SEED` | the real Arena record path: `_compose_env`, relative-IK hold modes, `ActionStateRecorderManagerCfg` with `EXPORT_SUCCEEDED_ONLY`; the committed physics overrides through `q4_physics.apply_physics_overrides`/`install_runtime_physics` | argv is produced by `q4_run._recorder_args` (imported, not copied — `test_post_mapping.py` pins it against a real `committed_config.json` from the fake driver). The record path itself ran on the box for E4/ACCEPT10; NOT RUN at this config. |
| annotate | `--step annotate` -> recorder `annotate --engine inprocess` | `HDF5DatasetFileHandler`, `env.reset_to`, `get_subtask_term_signals`, `action_to_target_eef_pose`, `RecorderManager.set_success_to_episodes/export_episodes` | API presence MEASURED in Lab v3.0.0 (see 4.2); end-to-end NOT RUN (the recorder docstring says annotate/generate are unverified on GA) |
| generate | `--step generate` -> recorder `generate` -> Lab `generate_dataset.py` | Lab Mimic via Arena's interop callback; `--external_environment_class_path` points at `post/q4_reset_env.py` | the reset blocker is MEASURED (4.3); the shim is unit-tested with fakes; the whole step is NOT RUN |
| convert | `--step convert` -> `post/hdf5_to_lerobot.py` | pyarrow writer for LeRobot v3.0 (or `LeRobotDataset` when importable) | MEASURED on CPU on the two real Arena fixtures **and** a synthetic ARX5-shaped file: `tests/test_post_lerobot.py` (venv), see 6 |
| upload | `sweep` | `rclone copy /data r2:<bucket>/<prefix>/post` with `--s3-no-check-bucket` | same call as `q4_box_session.sh::sweep`; not run here (no credentials, by design) |

Budget: `post/q4_budget.py::Budget` (shared with the ladder, price 1.086559 USD/h, counted from the box create
epoch). Before every step the orchestrator asks `can_start(estimate)` and stops with `POST_FAILED budget` if the step
does not fit; `q4_post_run.py` asks the same question again before the launch.

Estimates (INFERRED from `EST_H` in `q4_ladder_driver.py:49` — pipeline 0.07 h per 3-trial variant — and the W2a
numbers below; the first box run is the measurement):

| step | wall clock | artefact size |
|---|---|---|
| seed (10 attempts) | 12–20 min | `demos.hdf5` ≈ 0.5–2 MB |
| annotate (10 demos) | 10–20 min | `demos.hdf5` ≈ 0.5–2 MB |
| generate (20 successes) | 30–60 min | `demos.hdf5` ≈ 1–4 MB (W2a: 20 demos, 3.37 MB, `docs/arena_integration_log.md:336`) |
| convert | < 1 min | parquet+meta ≈ the HDF5's observation/action payload, a few MB |

## 4. What cannot run on the current stack as written, and the smallest change

### 4.1 `annotate` needs two runtime shims (implemented in `post/q4_post_run.py`)

* **Physics parity.** Annotation replays the recorded actions in a fresh env. The committed config may carry
  non-default physics (friction, drive scale, asset), and `annotate` has no CLI for them. `install_physics_hooks`
  patches `scripts/arena_mimic_go2_arx5.py::_compose_env` and `gym.make` with the same two calls `q4_run.py` makes
  (`apply_physics_overrides` before the build, `install_runtime_physics` after it), so replay runs in the physics the
  demos were recorded in. Nothing shared is edited.
* **The slice bug, again.** The in-process port calls `env.reset_to(..., None, is_relative=True)`
  (`scripts/arena_mimic_go2_arx5.py:1574`). Lab 3.0 normalises `None` to `slice(None)`
  (`isaaclab/envs/manager_based_env.py:463-493`) and `_reset_idx` hands the slice to the event manager
  (`manager_based_env.py:624-636`); Arena's `ResetBackgroundPhysics` does `torch.as_tensor(env_ids, ...)` on it
  (`isaaclab_arena/terms/events.py:191` in the local Arena checkout `311d0f0`; `docs/arena_integration_log.md:1199`
  records the same on the 0.4.0 GA pin) and raises `TypeError: 'slice' object cannot be interpreted as an integer`.
  `install_reset_to_shim` replaces the *instance's* `reset_to` with one that passes an explicit id tensor
  (`env_ids_for`), which is exactly what `common/cerberus_compat/reset.py::reset_all` does for `reset()`.

The smallest alternative (if a future Lab fixes the callback contract) is to delete the shim; nothing else changes.

### 4.2 Why `--engine lab` for annotate is still not the path

MEASURED against Lab v3.0.0 (`e3f7d9ff`): `annotate_demos.py` calls bare `env.reset()` at line 282 (raw file fetched
from the `v3.0.0` tag; the local sparse checkout does not carry `scripts/imitation_learning/`). So the Lab script hits
the same slice bug, and the in-process port (which uses `reset_all`) is the only route that works without patching
Arena. Note the W2a record blames `args_cli.headless`; at v3.0.0 that attribute is no longer read anywhere in
`annotate_demos.py` (`headless` has zero matches), so the headless claim is stale — the reset is the live blocker.

### 4.3 `generate` needs the reset-safe factory (implemented in `post/q4_reset_env.py`)

`generate_dataset.py:162` calls bare `env.reset()` before generation, so the same slice bug kills it on the kitchen
background. `q4_post_run.install_reset_safe_generate` replaces the `--external_environment_class_path` argument with
`docs.arena_spike.q4.post.q4_reset_env:PostResetSafeEnvironment` (Arena's own flag; no Lab/Arena file edited). That
factory subclasses the kitchen environment factory and swaps the embodiment's Mimic env class for a subclass whose
`reset()` goes through `reset_all`. Mimic's own per-env resets already pass tensors
(`isaaclab_mimic/datagen/generation.py:108`), so nothing else needs touching.

What is NOT resolved here and will only show on the box: whether Arena 0.4.0's env builder resolves
`embodiment.get_mimic_env()` after our swap (it does at the pin we read —
`isaaclab_arena/environments/arena_env_builder.py:449`, called from `get_entry_point`), and whether the Lab Mimic
generation loop is otherwise compatible with this env (never run on GA: `docs/arena_integration_log.md:1199-1203`).
If `generate` still fails after the shim, the next smallest step is Arena's own fix to
`isaaclab_arena/terms/events.py` (`if isinstance(env_ids, slice): env_ids = torch.arange(len(...))[env_ids]`), which
is an image-side patch and should be reviewed before it is used, not applied blind.

## 5. LeRobot version question: v2.1 vs the trainer's

MEASURED (2026-12-07):

* This repo does not provision a LeRobot trainer: `grep -rn lerobot pixi.toml pyproject.toml policy/` finds nothing.
* The local trainer checkout `/home/kevin/Documents/Projects/lerobot` is `v0.4.1-3-gb464d9f8b` and declares
  `CODEBASE_VERSION = "v3.0"` (`src/lerobot/datasets/lerobot_dataset.py:79`).
* The intended trainer recorded in the Q-work is LeRobot 0.7.1 (`docs/arena_mimic_check.md:25,394`), also
  `v3.0`, which refuses v2.1 outright (`check_version_compatibility` raises for a lower major,
  `src/lerobot/datasets/utils.py:398-410`).
* Arena 0.4.0's own converter writes **v2.1** (`docs/arena_mimic_check.md:394`). It is the wrong target.

On the box the probe is likely **advisory only**: the image has no `lerobot` and no clone
(`docs/arena_mimic_check.md:564`; the orchestrator passes `--lerobot-clone ''`), so it cannot confirm the version from
the machine that will train. The orchestrator logs the failure and continues; the conversion still targets v3.0 and its
output is structurally verified. Re-run `post/lerobot_version.py` wherever the trainer lives before training.

**Answer: write v3.0.** `post/lerobot_version.py` records both probes; if a box has a `lerobot` whose
`CODEBASE_VERSION` differs from `v3.0`, the version step fails and the conversion must be re-targeted before it runs
(`hdf5_to_lerobot.py --expect`/`--backend` are arguments, not constants).

Arena's converter also needs a per-embodiment `Gr00tDatasetConfig` that does not exist for Go2+ARX5
(`docs/arena_mimic_check.md:394`), so even for v2.1 it is not a drop-in. Our converter avoids both problems.

## 6. The converter (`post/hdf5_to_lerobot.py`)

Reads `data/demo_N/{actions, obs/<term>, ...}` (the Mimic layout; both real fixtures in
`~/cerberus-q-scratch/arena-min/isaaclab_arena/tests/test_data/*.hdf5` were read, and the ARX5-shaped one has
`actions (T, 7)` and the same flat obs terms our recorder writes). Writes LeRobot **v3.0**:

```
meta/info.json                                  codebase_version, features (DEFAULT_FEATURES + state + action), splits
meta/tasks.parquet                              index = task string, column task_index (write_tasks layout)
meta/stats.json                                 per-feature min/max/mean/std/count/q01..q99
meta/episodes/chunk-000/file-000.parquet        episode_index, tasks, length, data/{chunk,file}_index,
                                                dataset_from_index/to, stats/<feature>/<stat>
data/chunk-000/file-000.parquet                 index, episode_index, frame_index, timestamp, task_index,
                                                observation.state, action
```

Two backends: `lerobot` (the real `LeRobotDataset.create/add_frame/save_episode/finalize`; used when importable) and
`direct` (pyarrow only; default here and on the image, which has no lerobot). The direct writer is checked against
lerobot's own source constants (parsed from the clone, not remembered: `CODEBASE_VERSION`, `DEFAULT_DATA_PATH`,
`DEFAULT_CHUNK_SIZE`, directory names) and against the per-frame column contract of
`LeRobotDataset.create_episode_buffer`/`save_episode`.

State vector = `joint_pos, joint_vel, eef_pos, eef_quat, gripper_pos` in that fixed order (`--state-keys` to change;
`obs/actions` is never folded in). fps = 20, the env's control rate (SIM_DT 0.01 x DECIMATION 5,
`common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:135-136`).

NOT RUN: the `lerobot` backend and `--verify-load` (no `lerobot` install on this laptop; installing torch-class
dependencies is a multi-GB download the contract forbids). The recipe for the box, if a LeRobot venv is ever allowed:
`python -m venv /workspace/cerberus-data/s17/q/lrvenv && .../pip install lerobot`, then
`hdf5_to_lerobot.py --backend lerobot --verify-load`.

## 7. Artefacts and R2 layout

Uploaded under the ladder prefix plus `post/` (`Q4_R2_TARGET=r2:<bucket>/<prefix>/post`):

```
committed_config.json            copy of the ladder's accepted config (provenance: source_commit, held/trials)
version/lerobot_version.json     which codebase version the target needs, with file:line evidence
seed/demos.hdf5                  successful scripted demos (the recorder exports successes only)
seed/{trace.jsonl,report.json}   the recorder's own artefacts (physics, phases, attempt outcomes)
seed/{step.json,launch.json,run.log}
annotated/demos.hdf5             + report.json (per-episode replay/signal outcome)
generated/demos.hdf5             the Mimic output (the HDF5 PLAN Rung 4 says to save) + report.json
lerobot/<repo_id>/               the v3.0 dataset; convert/conversion.json has the verification document
session.log, POST_DONE | POST_FAILED
```

Every step is uploaded immediately after it finishes (a failed step uploads too). The HDF5 files stay small enough
to keep both the HDF5 and the converted dataset.

## 8. What only a box can verify (honest list)

* Whether annotate's in-process port gets past `reset_to` with the shim and exports 7-10 demos (CPU: APIs and
  signatures checked; nothing executed).
* Whether `generate_dataset.py` runs with the reset-safe factory, and the generation success rate at the accepted
  gripper config (W2a: 20 successes in 155 attempts).
* Whether the image has `pyarrow` (prep fails fast if not; the converter needs it) and where the Arena checkout is.
* Exact wall clock and file sizes; the numbers above are INFERRED.
* The conversion's real-reader load (`--verify-load`) — needs `lerobot`, which the image does not ship.
