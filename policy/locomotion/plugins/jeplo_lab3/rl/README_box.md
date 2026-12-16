# JEPLO CTS Lab 3.0 port — what to check first on the GPU box

Everything in this port was written/tested on the CPU-only laptop **without torch, rsl-rl-lib,
lejepa, or Isaac Sim**. Expected failure points below come from the source analysis in
`docs/jeplo_lab3_port/breakage_rl.md` and `docs/jeplo_lab3_port/observation_layout.md`. Check in this order; each
step is cheap and fails loud before the multi-minute Kit boot where possible.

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
python - <<'PY'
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
- If `torch.distributed.nn.ReduceOp` or `_functional_collectives` import fails under torch 2.11: lejepa's
  `univariate/epps_pulley.py:5` and `multivariate/slicing.py:3` use those torch internals; the minimal useful
  pieces are only `EppsPulley` and `SlicingUnivariateTest` — do NOT copy them in silently; if the import cannot be
  fixed in the box env, vendor only those two minimal classes with a note in `docs/techniques.md`/status and keep
  the lejepa licence record. This port imports `lejepa` lazily inside `JepaEstimatorSensorSS.__init__`; importing
  any other plugin module does not require it.

Do not import `policy.locomotion` before `AppLauncher` (its `__init__` imports `isaaclab_tasks.utils`); our pure
modules (`jeplo_layout/*`, `rl/config.py`, `rl/checkpoint_io.py`) are importable standalone, and
`train_jeplo_lab3.py` keeps heavy imports inside `main`/`_run_after_launch`.

## 1. GPL/plugin isolation + pure checks (no simulator)

```bash
grep -rn "plugins.jeplo_lab3" common policy/locomotion/core policy/locomotion/tasks 2>/dev/null   # expect none
python policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --help
```

Confirm the help lists `--task`, `--config`, `--resume-checkpoint`, `--max-minutes`, `--throughput-json`,
`--reproduction-mode` (aliases with underscores also accepted). Pure unit tests on the box (torch present will
unskip the smoke test):

```bash
$PY -m pytest policy/locomotion/jeplo_layout/tests policy/locomotion/plugins/jeplo_lab3/rl/tests -q
```

## 2. Task ids and env layout (first likely break)

- Config task ids are placeholders until the env track lands `policy/locomotion/plugins/jeplo_lab3/env/register.py`:
  `tasks.arm_aware = Isaac-Go2-Arx5-JeploLab3-ArmAware-v2`,
  `tasks.reproduction = Isaac-Go2-Arx5-JeploLab3-v1`.
  Check the files:
  `python -c "import policy.locomotion.plugins.jeplo_lab3.env.register as r; print(getattr(r,'TASK_IDS',None))"` (after
  env track merges). Pass `--task <exact id>` if they differ.
- `train_jeplo_lab3.py` tries `env.register.register_all()` if present, then
  `common.cerberus_compat.cfg_registry.load_env_cfg(task_id)`. If `gym.spec(task_id)` fails with a task-not-found
  error, the env register module is missing/not called or the ids differ: pass `--task` / check env/register.py.
- **Observation layout mismatch** is detected in the runner with an explicit message:
  `Environment policy observation dim X != ObservationLayout.total_obs_dim Y`.
  Expected: arm-aware = **1049** (frame 62 = 45 base + 6 arm pos + 6 arm vel + 5 DCPC; history 620; height 300;
  priv 67 = 50+17; critic proprio 62), reproduction/v1 = **845** (frame 45; history 450; height 300; priv 50;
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
- **Arm payload events**: `train_jeplo_lab3.py` calls `policy/locomotion/core/arm_payload.py:apply_jeplo_payload_events`
  (adapted recipe: payload 1.0-2.5 kg added to base-mass event extending authors' range, CoM range mass-weighted
  mount ±(3+3) cm). It requires the authors' event names `randomize_rigid_body_mass_base` and
  `randomize_com_positions` on `env_cfg.events`; if the env port renamed them it prints
  `[WARNING] arm payload events not applied: ...` and keeps going — fix env cfg or set
  `env.arm_payload.enabled: false` deliberately and log it. Check the dumped `params/env.yaml` has the extended
  mass range (`-1.0, 7.5`) and CoM range when enabled.
- **`common_step_counter`**: estimator runs every 5 policy steps when
  `env.unwrapped.common_step_counter % 5 == 0`; Lab 3.0 DirectRLEnv/ManagerBasedRLEnv have `common_step_counter`,
  if absent the runner falls back to an internal counter. Check estimator loss keys `jepa_*` appear after the
  first update; if they never appear, `common_step_counter` is not advancing or `estimator_storage.step == 0`.

## 3. Smoke run (16 envs, 2-3 iterations, no resume, tensorboard)

```bash
PY=<isaaclab python>   # inside the GPU container
python policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py \
    --task <JeploLab3-ArmAware-v2 task id> \
    --num-envs 16 --max-iterations 3 --max-minutes 20 \
    --throughput-json outputs/jeplo_lab3/throughput_smoke.json --headless
```

Check, in order:

1. Runner construction prints `on policy runner CTS (Lab 3.0 port): num_obs=1049, depth_shape=(2, 25, 60)`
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
   python - <<'PY'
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

- v1 checkpoint locations are not committed; on the box/VM look for the s12b adapted checkpoint
  (`ckpt_model_16199.pt` / `model_16199.pt`, R2 `s12/b/jeplo/checkpoints/`) or the released
  `model_15000.pt`. Test loading on CPU first:
  ```bash
  python - <<'PY'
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
  `optimizer_state_loaded: False`, `iteration` inherited from checkpoint (`completed_iterations`, else `iter+1`),
  fresh optimizers, iteration/curriculum/`common_step_counter` restored. Verify expanded weights have zero columns
  for new arm inputs:
  `actor.0.weight[:, 45:62]` zeros (positions 45..61 are the new arm block of the current frame); history/writer
  otherwise behave as normal. This is an **INFERRED** trick (not proven on a GPU).
- Same-layout resume: `--resume-checkpoint <our model_*.pt>` should call `runner.load(...)` restoring
  optimizer/student-encoder optimiser/estimator optimiser/iteration/curriculum and print
  `[resume] same-layout checkpoint ...`. JEPLO's resume semantics: `max_total_iterations` is a TOTAL target, so a
  checkpoint at `completed_iterations=16200` runs `17000-16200=800` more iterations.
- If a checkpoint was saved on GPU and loaded on CPU (or vice versa), `runner.load` passes `map_location=device`;
  `torch.load(weights_only=False)` is required (checkpoint contains non-tensor curriculum/infos).

## 5. ONNX export / parity checks (optional but likely failure point)

`export_onnx_on_save` is **false** by default in the YAML to keep training robust; enable it in the YAML or call
`runner.export_policy_onnx("<dir>")` after a smoke. Likely failures:

- `ModuleNotFoundError: No module named 'onnxscript'` -> install `onnxscript>=0.5.4` (rsl-rl-lib 5.5.1 metadata).
- `torch.onnx.export(..., opset_version=20)` unsupported / exporter API changes on torch 2.11 -> set
  `training.onnx_opset: 18` (rsl-rl 5.5.1 itself exports opset 18; JEPLO used 20). Check exported graph input
  names: `policy.onnx` inputs `proprio_hist`, `high_feat`, output `actions`; `sensor_estimator.onnx` inputs
  `prop_hist`, `depth_stack`, `hidden_in`, outputs `feature`, `hidden_out`, `depth_latent`, `prop_hist_latent`.
  In arm-aware v2 widths are `proprio_hist=620`, `prop_hist=620`; in reproduction v1 widths 450/450.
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
- All torch/simulator files in this port are **UNTESTED IN SIMULATOR**; if one of the checks above fails, fix the
  cheapest first (env layout/task id/dependency import) before attempting a long run.
