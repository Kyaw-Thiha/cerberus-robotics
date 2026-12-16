# JEPLO CTS Lab 3.0 port — what to check first on the GPU box

**Updated after round 4 (items 13-16):** the port has been executed on **CPU torch 2.11.0+cpu / Python 3.12.16** in
the venv `data/ref/venv_cpu` (versions/sizes in `docs/jeplo_lab3_port/cpu_torch_env.md`): fake-VecEnv construction,
3-iteration `OnPolicyRunnerTeacherCTS.learn`, checkpoint save/load roundtrip, synthetic v1->arm-aware warm-start
expansion, ONNX export + onnxruntime equality, the acceptance-eval/capability-sweep pure logic, and the untrained
v2 export through the deploy-compat contract, and the real v1 checkpoint (`ckpt_model_16199.pt`) strict load +
1051/69-layout expansion + actor/critic equality within 1e-5 on old-layout inputs with new columns zero.

**Interpreter rule (same as `docs/jeplo_box_runbook.md`):** inside the GPU container, commands
that run with Isaac/Isaac Lab (the dependency probe, env/import checks, training) use
`/workspace/isaaclab/isaaclab.sh -p`, never bare `python`. CPU-only helper snippets below are
written with `$PYTHON`, which is that same `/workspace/isaaclab/isaaclab.sh -p` inside the
container and `VP` (the CPU-torch venv python) offline.

**Simulator-facing behaviour is still UNTESTED IN SIMULATOR**
(Isaac Sim 6.2 / Isaac Lab 3.0.0 / real tasks / CUDA / multi-GPU were not available). The checks below start from
the source analysis in `docs/jeplo_lab3_port/breakage_rl.md` and `docs/jeplo_lab3_port/observation_layout.md`; each
step is cheap and fails loud before the multi-minute Kit boot where possible.

## 0a. Already verified on CPU torch — do not repeat as "unknown"

```bash
# CPU torch venv (torch 2.11.0+cpu, Python 3.12.16, pytest 9.2.0):
VP=/home/kevin/Documents/Projects/cerberus-robotics/data/ref/venv_cpu/bin/python
$VP -m pytest policy/locomotion/jeplo_layout/tests policy/locomotion/plugins/jeplo_lab3/rl/tests policy/locomotion/plugins/jeplo_lab3/rl/eval/tests -q
# -> 62 passed, 0 skipped (laptop default env, no torch: 52 passed, 4 skipped)
```

Verified on CPU torch (see `test_cpu_torch_rl_smoke.py`, `test_torch_port_smoke.py`): `ActorCriticTeacherCTS` and
`JepaEstimatorSensorSS` construction/state-dict shapes/forward; one full `OnPolicyRunnerTeacherCTS.learn(3)` with
8 fake envs and the teacher/student partition 6/2 (TensorDict `policy`+`depth`, `extras["time_outs"]`); PPO and
estimator losses finite and parameters updated; checkpoint save + `runner.load` roundtrip via `checkpoint_io`;
synthetic JEPLO-style v1 checkpoint (845-D obs, JEPLO key names) expanded into the arm-aware v2 layout (1051-D)
via `load_or_warm_start_checkpoint`/`expand_first_layer` with actor output unchanged on old-layout inputs and
new arm columns zero; ONNX export (policy + sensor estimator, opset 20) matched by onnxruntime. `import lejepa`,
`torch.distributed.nn.ReduceOp`, `torch.distributed._functional_collectives.all_reduce` and `import rsl_rl`
5.5.1 all work on torch 2.11.0+cpu. Bugs/contract checks added on CPU: `runner.record_estimator_data` clones
live estimator buffers before they are mutated in the learn loop; ONNX export is ON by default
(`export_onnx_on_save: true`) and the train entry also calls `export_policy_onnx(<log_dir>/exported)` as an
explicit final step (`run_training_and_final_export`); payload failures are re-raised unless disabled/reproduction;
`empirical_normalization=true` is rejected with a clear error; warm-start counter reset and iteration semantics
(item 15) are CPU-tested. Also CPU-tested: `rl/eval/eval_jeplo_lab3.py` pure parts (12 tests),
`rl/eval/measure_capability.py` (7 tests), `rl/export_untrained_v2.py` (2 venv_cpu tests; untrained v2 checkpoint
+ ONNX pair with v2 620-D widths; deploy `LegPolicyRunner` compatibility exercised with a test-local monkeypatch
of the deploy v1 hardcoded widths — see REQUESTS in the status file).

`conftest.py` at the repo root is a guarded CPU-test harness: only when torch is installed and `isaaclab_tasks`
is absent it exposes `locomotion`/`policy.locomotion` directories without running `policy/locomotion/__init__.py`
(pytest 9 package collection); it is a no-op in the laptop default env and on the GPU box.

## 0. Box setup dependencies (verify before launching)

Required on the GPU box (Isaac Sim 6.2 / Isaac Lab 3.0.0 / Python 3.12 image):

- `rsl-rl-lib==5.5.1` (Lab 3.0's pinned version; `rsl_rl` must expose `rsl_rl.utils.resolve_optimizer`,
  `resolve_nn_activation`, `reduce_gradients_in_buckets`, `rsl_rl.utils.logger.Logger`,
  `rsl_rl.runners.OnPolicyRunner`).
- `tensordict>=0.7.0`, `onnx` and `onnxscript>=0.5.4` (rsl-rl-lib 5.5.1 METADATA requires onnxscript; only needed
  for ONNX export), `tensorboard` (default logger), `GitPython` (Logger code-state saving), `torch` (image has
  2.11 per task card; JEPLO was written against torch 2.7).
- `scipy` — **not** declared by lejepa but imported at `lejepa/univariate/moments.py:2` when
  `lejepa.univariate` is imported.
- `lejepa` from the local checkout (`third_party/jeplo/training/lejepa`, e.g. editable install without deps:
  `pip install --no-deps -e third_party/jeplo/training/lejepa`, plus `scipy`). It is pure Python and its
  `pyproject.toml:12` says `requires-python >=3.8`, so no copy/vendor is in our tree. Its `LICENSE` is
  **CC BY-NC 4.0** while `pyproject.toml:18` says MIT — legal status not checked, recorded in the breakage doc.

Quick dependency/import probe (safe, prints no secrets):

```bash
/workspace/isaaclab/isaaclab.sh -p - <<'PY'
import importlib.metadata as md
for pkg in ("rsl-rl-lib", "tensordict", "torch", "onnx", "onnxscript", "scipy", "tensorboard"):
    try:
        print(pkg, md.version(pkg))
    except Exception as e:
        print(pkg, "MISSING", type(e).__name__)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
for stmt, label in [
    ("from torch.distributed.nn import ReduceOp", "torch.distributed.nn.ReduceOp"),
    ("from torch.distributed._functional_collectives import all_reduce", "_functional_collectives"),
]:
    try:
        exec(stmt, {})
        print(label, "OK")
    except Exception as e:
        print(label, "FAIL", type(e).__name__, e)
try:
    import lejepa
    print("lejepa OK", lejepa.__file__)
except Exception as e:
    print("lejepa FAIL", type(e).__name__, e)
PY
```

- If `lejepa` import fails with missing `scipy`: install scipy (above).
- `torch.distributed.nn.ReduceOp` and `_functional_collectives.all_reduce` were verified importable on
  torch 2.11.0+cpu, and `import lejepa` works with scipy installed (CPU venv). If the GPU box still fails on
  these under torch 2.11 + CUDA: lejepa's `univariate/epps_pulley.py:5` and `multivariate/slicing.py:3` use those
  torch internals; the minimal useful pieces are only `EppsPulley` and `SlicingUnivariateTest` — do NOT copy them
  in silently; if the import cannot be fixed in the box env, vendor only those two minimal classes with a note in
  `docs/techniques.md`/status and keep the lejepa licence record. This port imports `lejepa` lazily inside
  `JepaEstimatorSensorSS.__init__`; importing any other plugin module does not require it.

Do not import `policy.locomotion` before `AppLauncher` (its `__init__` imports `isaaclab_tasks.utils`); our pure
modules (`jeplo_layout/*`, `rl/config.py`, `rl/checkpoint_io.py`) are importable standalone, and
`train_jeplo_lab3.py` keeps heavy imports inside `main`/`_run_after_launch`.

## 1. GPL/plugin isolation + pure checks (no simulator)

```bash
grep -rn "plugins.jeplo_lab3" common policy/locomotion/core policy/locomotion/tasks 2>/dev/null   # expect none
$PYTHON policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --help
```

Confirm the help lists `--task`, `--config`, `--resume-checkpoint`, `--max-minutes`, `--throughput-json`,
`--reproduction-mode` (aliases with underscores also accepted). Pure unit tests on the box (torch present will
unskip the smoke test):

```bash
$PYTHON -m pytest policy/locomotion/jeplo_layout/tests policy/locomotion/plugins/jeplo_lab3/rl/tests -q
```

## 2. Task ids and env layout (first likely break)

- Config task ids are placeholders until the env track lands `policy/locomotion/plugins/jeplo_lab3/env/register.py`:
  `tasks.arm_aware = Isaac-Go2-Arx5-JeploLab3-ArmAware-v2`,
  `tasks.reproduction = Isaac-Go2-Arx5-JeploLab3-v1`.
  Check the files:
  `/workspace/isaaclab/isaaclab.sh -p -c "import policy.locomotion.plugins.jeplo_lab3.env.register as r; print(getattr(r,'TASK_IDS',None))"` (after
  env track merges). Pass `--task <exact id>` if they differ.
- `train_jeplo_lab3.py` tries `env.register.register_all()` if present, then
  `common.cerberus_compat.cfg_registry.load_env_cfg(task_id)`. If `gym.spec(task_id)` fails with a task-not-found
  error, the env register module is missing/not called or the ids differ: pass `--task` / check env/register.py.
- **Observation layout mismatch** is detected in the runner with an explicit message:
  `Environment policy observation dim X != ObservationLayout.total_obs_dim Y`.
  Expected: arm-aware = **1051** (frame 62 = 45 base + 6 arm pos + 6 arm vel + 5 DCPC; history 620; height 300;
  priv 69 = 50 base + 17 arm + 2 arm-contact (`base_link`/`eef_link` in the privileged arm block); the 19
  JEPLO-order contact slots keep Head_upper/Head_lower zero-padded; critic proprio 62), reproduction/v1 = **845**
  (frame 45; history 450; height 300; priv 50;
  critic proprio 45). The env port must use `policy/locomotion/jeplo_layout/layout_spec.py` as the single source
  (offsets/history frame-major newest-first/per-frame arm slice order `[45:51] pos, [51:57] vel, [57:62] DCPC`).
  If the env exposes `obs_proprio_dim`/`arm_aware` attributes on env_cfg, the train entry validates them too; for
  reproduction mode pass `--reproduction-mode` (switches task, layout to v1 845 and disables arm payload events).
- **Depth observation**: Lab 3.0 `RslRlVecEnvWrapper.get_observations()/step()` return a `TensorDict`; the runner
  reads `obs["policy"]` and `obs["depth"]` (and also accepts JEPLO's old tuple form with
  `extras["observations"]["depth"]`). Expected depth shape per env is `(2, 25, 60)` (JEPLO raw `25x60`, 2 stack
  channels). Errors:
  - `RuntimeError: CTS training requires a depth observation...` -> env obs dict lacks the `depth` key / wrapper
    stripped it; check env returns `{"policy": obs_buf, "depth": depth_buf}` like `go2_loco_env.py:665-671`.
  - `ValueError: depth observation shape ... != estimator expected (2, 25, 60)` -> depth stack/channel mismatch;
    fix env depth buffer or estimator config (`estimator.num_depth_channels` is 2 in YAML; raw 25x60 is hardcoded
    by JEPLO `SmallViT` patch/grid, do not change without updating `checkpoint_io` shapes).
- **Arm payload events**: `env.arm_payload.enabled` is **false by default** in the config for the fused
  GO2_ARX5 env (the arm links already add ~1.62 kg on the base; the legs-only JEPLO payload event would
  double-count it; integrated env decision S3). If explicitly enabled, `train_jeplo_lab3.py` applies
  `policy/locomotion/core/arm_payload.py:apply_jeplo_payload_events` and **re-raises on failure** (no silent
  swallow; disabled or reproduction mode skips with a report). It needs `randomize_rigid_body_mass_base` and
  `randomize_com_positions`; when enabled check `params/env.yaml` has the extended mass range (`-1.0, 7.5`).
- **`common_step_counter`**: estimator runs every 5 policy steps when
  `env.unwrapped.common_step_counter % 5 == 0`; Lab 3.0 DirectRLEnv/ManagerBasedRLEnv have `common_step_counter`,
  if absent the runner falls back to an internal counter. Check estimator loss keys `jepa_*` appear after the
  first update; if they never appear, `common_step_counter` is not advancing or `estimator_storage.step == 0`.

## 3. Smoke run (16 envs, 2-3 iterations, no resume, tensorboard)

```bash
/workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py \
    --task <JeploLab3-ArmAware-v2 task id> \
    --num-envs 16 --max-iterations 3 --max-minutes 20 \
    --throughput-json outputs/jeplo_lab3/throughput_smoke.json --headless
```

Check, in order:

1. Runner construction prints `on policy runner CTS (Lab 3.0 port): num_obs=1051, depth_shape=(2, 25, 60)`
   and estimator parameter count/feature dim 512, then `CTS environment split: teacher envs 12, student envs 4`
   (16 x 0.75/0.25).
2. Lab 3.0 wrapper calls `env.reset()` in its constructor; the first `get_observations()` must return TensorDict
   with `policy`/`depth`. Any `KeyError: 'policy'` / `TypeError` on `.to_dict()` means an old JEPLO-style wrapper
   was used instead of Lab 3.0's `RslRlVecEnvWrapper`.
3. First rollout/update prints finite losses: `surrogate`, `value`, `entropy`, `student_encoder`,
   `student_encoder_history/height/privileged`, `student_rollout_ratio`, `student_surrogate_weight` and
   `jepa_*` (`latent_pred_loss`, `prop_latent_pred_loss`, `sigreg_loss`, `prop_sigreg_loss`, `total_loss`).
   NaN almost always means quaternion/obs-order/layout mismatch or uninitialised estimator buffers; check the
   saved checkpoint and obs spec.
4. `model_0.pt` written under `policy/locomotion/checkpoints/jeplo_lab3/<exp>/<timestamp>/`. Verify the key format
   (our JEPLO-compatible format, not stock rsl-rl 5 split):
   ```bash
   $PYTHON - <<'PY'
   import torch
   from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io
   ckpt = torch.load(".../model_0.pt", map_location="cpu", weights_only=False)
   print(checkpoint_io.classify_checkpoint(ckpt))  # expect jeplo_cts
   print(sorted(ckpt.keys()))
   print(len(ckpt["model_state_dict"]), len(ckpt["estimator_state_dict"]))
   PY
   ```
   Expected policy keys 57 (v1) / 57 (arm-aware shapes differ on 5 first-layer weights) and estimator keys
   matching `checkpoint_io.expected_jeplo_estimator_shapes`. Note: `common/cerberus_compat/rsl_rl_compat.check_checkpoint_format`
   rejects `model_state_dict` for stock 5.x runners — **do not feed our CTS checkpoint to stock `OnPolicyRunner` /
   `play.py`**; use the exported ONNX pair for deployment. Our own runner loads it.
5. `--max-minutes`: run with e.g. `--max-minutes 0.02` and confirm it stops before the next iteration with
   `[max_minutes] stopping gracefully ...` and still writes the final `model_<last>.pt`.
6. `--reproduction-mode`: same command with the flag; expect obs 845, task id from `tasks.reproduction`, no arm
   payload warning/application; this is the flat arm-stowed reproduction layout.
7. `--throughput-json`: for a real run >5 min, check the JSON appears with schema
   `cerberus.arm_aware_v2.throughput/1`, `num_envs`, `env_steps_per_second` (format identical to
   `arm_aware_v2/throughput_logging.py`; consumable by `arm_aware_v2/throughput_projection.py`). For a short smoke
   the window hasn't elapsed so no JSON is expected (the logger only writes after the window; finalize only runs
   if elapsed >= window).

## 4. Resume / v1 warm start checks

- **Already verified on CPU torch:** a *synthetic* JEPLO-style v1 checkpoint (JEPLO key names/split dict, 845-D
  obs / 450-D history, MHA dims) was warm-started into an arm-aware v2 runner through
  `train_jeplo_lab3.load_or_warm_start_checkpoint`; `expanded_policy_keys` were the 5 expected keys,
  `expanded_estimator_keys == ['prop_hist_encoder.0.weight']`, new arm columns were exactly zero, optimizers were
  fresh, the absolute iteration counter was kept and by default the env curriculum/schedule counters reset to 0,
  and the teacher actor output on old-layout inputs matched the v1 policy within 1e-5 (also with arbitrary nonzero
  new arm columns since their weights start at zero).
- **Real v1 checkpoint warm-start on CPU (venv_cpu, MEASURED):** `rl/tests/test_real_v1_warm_start.py` loads
  `ckpt_model_16199.pt` (`completed_iterations=16200`, `iter=16199`) strictly into the v1-layout models, expands
  for the NEW 1051/69 layout (19 JEPLO-order contact slots keep tags/positions; 2 arm-contact columns at priv
  67/68 are exactly zero), strict-loads into v2 models, and reproduces v1 actor/critic outputs on old-layout
  inputs with new columns zero within `atol=rtol=1e-5` (measured actor 3.3e-6, critic 4.1e-6, estimator feature
  6.7e-7). Weights are exact; torch outputs are float-tolerance (not bit-identical).
- v1 checkpoint locations are not committed; on the box/VM look for the s12b adapted checkpoint
  (`ckpt_model_16199.pt` / `model_16199.pt`, R2 `s12/b/jeplo/checkpoints/`) or the released
  `model_15000.pt`. Test loading on CPU first:
  ```bash
  $PYTHON - <<'PY'
  import torch
  from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io
  from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout, jeplo_v1_layout
  from policy.locomotion.jeplo_layout.weight_expansion import arm_aware_expansion_specs
  ckpt = torch.load("<path-to-v1.pt>", map_location="cpu", weights_only=False)
  print(checkpoint_io.classify_checkpoint(ckpt))                 # expect jeplo_cts
  sd = checkpoint_io.extract_policy_state_dict(ckpt)
  est = checkpoint_io.extract_estimator_state_dict(ckpt)
  print(len(sd), len(est))
  old, new = jeplo_v1_layout(), arm_aware_layout()
  spec = arm_aware_expansion_specs(old, new)
  print(sorted(k for k in spec if k in sd))    # 5 policy keys
  print(sorted(k for k in spec if k in est))   # ['prop_hist_encoder.0.weight']
  PY
  ```
  Then smoke warm start with 16 envs / 1-2 iterations and `--resume-checkpoint <v1.pt>`. Expected log:
  `[warm-start] ... expanded_policy_keys ... expanded_estimator_keys ['prop_hist_encoder.0.weight']`,
  `optimizer_state_loaded: False`, `iteration` (absolute logging/learning-rate-schedule counter) inherited from
  checkpoint (`completed_iterations`, else `iter+1`), fresh optimizers. By default
  `run.reset_iteration_counters_on_warm_start: true` resets the env curriculum/schedule counters
  (`common_step_counter` -> 0, checkpoint terrain progress not restored; `tot_timesteps` -> 0) for the NEW
  arm-aware phase; with the flag false the checkpoint curriculum state is restored instead. Verify expanded weights
  have zero columns for new arm inputs:
  `actor.0.weight[:, 45:62]` zeros (positions 45..61 are the new arm block of the current frame); history/writer
  otherwise behave as normal. This is an **INFERRED** trick (not proven on a GPU).
- Same-layout resume: `--resume-checkpoint <our model_*.pt>` should call `runner.load(...)` restoring
  optimizer/student-encoder optimiser/estimator optimiser/iteration/curriculum and print
  `[resume] same-layout checkpoint ...`. **Iteration target semantics (round-4 item 15):**
  `--iterations N` = N NEW iterations after the warm start/resume (no subtraction); the absolute JEPLO
  target option `--max-iterations`/`--max-total-iterations` means remaining = `max_total - completed`.
  The two are mutually exclusive. The train entry prints a loud `ITERATION PLAN` banner.
  **Real v1 checkpoint fact (MEASURED):** `ckpt_model_16199.pt` has `completed_iterations=16200`
  (`iter=16199`) and a `curriculum_state`; with the default absolute target 17000 the remaining count
  is only **800**, so pass `--iterations N` (e.g. `--iterations 17000`) for a full new arm-aware phase.
  **Warm-start counters:** `run.reset_iteration_counters_on_warm_start: true` (default) resets the
  env-facing schedule counters (`common_step_counter`, terrain progress) to 0 for the new arm-aware
  phase (reward schedules, gain curriculum from 5000, in-place-rotation threshold 1000 restart),
  while the absolute iteration/logging counter and the learning-rate schedule are kept; use
  `--no-reset-iteration-counters-on-warm-start` to restore the checkpoint's counters instead.
- If a checkpoint was saved on GPU and loaded on CPU (or vice versa), `runner.load` passes `map_location=device`;
  `torch.load(weights_only=False)` is required (checkpoint contains non-tensor curriculum/infos).

## 5. ONNX export / parity checks (verified on CPU torch; still check on the box)

`export_onnx_on_save` is **true** by default in the YAML (round-4 item 13); the runner exports on every save and
the train entry also calls `runner.export_policy_onnx(<log_dir>/exported)` as an explicit final step (even when 0
iterations run or the run stops early). `runner.export_policy_onnx("<dir>")` can still be called manually.

- **Already verified on CPU torch 2.11.0+cpu** (opset 20, `onnxscript==0.7.2`, `onnx==1.23.2`,
  `onnxruntime==1.32.0`): `policy.onnx` and `sensor_estimator.onnx` export, pass `onnx.checker`, and match torch
  outputs on random inputs (policy `actions`; estimator `feature`, `hidden_out`, `depth_latent`,
  `prop_hist_latent`) within 1e-4. The only export messages are torch.onnx deprecation warnings about
  `dynamic_axes={}` with dynamo=True; they are harmless (do not pass `dynamic_shapes` on older torch).
- Still check on the GPU box: GPU-trained checkpoint export, opset compatibility, onnxruntime availability, and
  real-arm v2 widths. Likely failures if the box environment differs from the CPU venv:
  - `ModuleNotFoundError: No module named 'onnxscript'` -> install `onnxscript>=0.5.4` (rsl-rl-lib 5.5.1 metadata).
  - `torch.onnx.export(..., opset_version=20)` unsupported -> set `training.onnx_opset: 18` (rsl-rl 5.5.1 itself
    exports opset 18; JEPLO used 20). Check exported graph input names: `policy.onnx` inputs `proprio_hist`,
    `high_feat`, output `actions`; `sensor_estimator.onnx` inputs `prop_hist`, `depth_stack`, `hidden_in`, outputs
    `feature`, `hidden_out`, `depth_latent`, `prop_hist_latent`. In arm-aware v2 widths are `proprio_hist=620`,
    `prop_hist=620`; in reproduction v1 widths 450/450.
- The JEPLO reference test-case recorder was not ported (minimum viable); for v1 reproduction-layout parity use the
  existing reference cases in `outputs/scratch/s12/b/jeplo/adapted_onnx/test_cases` (local/ignored) and compare
  against `policy.onnx`/`sensor_estimator.onnx` with onnxruntime, or use the repo's
  `scripts/verify_onnx_matches_checkpoint.py` style check. Arm-aware ONNX outputs are not comparable to v1 cases
  because the input layout/dims changed.
- Remember `export_policy_onnx` switches the live models to eval mode; the runner's `_save_checkpoint_and_export`
  restores `train_mode()` in a `finally`, but calling it manually should be followed by `runner.train_mode()`.

## 6. Logging / misc

- `Logger` from rsl-rl-lib 5.5.1 is constructed with `cfg["logger"]` (`tensorboard` default; string `wandb` is
  deprecated and maps to `WandbLogWriter` using `cfg.get("wandb_project")` which our `runner_config` does not set
  — if you need wandb, add `wandb_project` to the runner cfg / patch `runner.logger`, otherwise use tensorboard or
  set `WANDB_MODE=disabled`). `Logger.init_logging_writer` saves git diffs via `git_status_repos` (GitPython); if
  you invoke the runner outside the train script, call `runner.add_git_repo_to_log(__file__)`.
- `policy.locomotion` imports `isaaclab_tasks` and registers tasks; only import it after `AppLauncher`. Our pure
  modules are safe before launch.
- No keys/tokens are required for training; do not print or commit `.env`/credentials. Checkpoints and logs go to
  the gitignored `policy/locomotion/checkpoints/jeplo_lab3/` and `outputs/`; ONNX/checkpoint artefacts derived from
  JEPLO remain GPL-3.0 obligations.
- CPU torch 2.11.0+cpu / Python 3.12.16 tests are MEASURED (**62 passed, 0 skipped** in `venv_cpu`; **52 passed,
  4 skipped** in laptop default env; layout-only 11 passed both). All torch/simulator files in this port remain
  **UNTESTED IN SIMULATOR** (the real env path is additionally gated by reviewer B1-B3 in env/, fixed by the env
  track, do not touch env/**); if one of the checks above fails, fix the cheapest first (env layout/task
  id/dependency import) before attempting a long run. `empirical_normalization` must stay false
  (`training.empirical_normalization: true` is rejected with a clear error).
