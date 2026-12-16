# JEPLO RL half — breakage list (rsl_rl 2.3.1 fork -> rsl-rl-lib 5.5.1 / Isaac Lab 3.0)

Status (updated after round 4): **source analysis + CPU execution under torch 2.11.0+cpu / Python 3.12.16**
(venv `data/ref/venv_cpu`, see `docs/jeplo_lab3_port/cpu_torch_env.md`). The port modules, fake-VecEnv runner
loop, checkpoint_io, synthetic v1->arm-aware warm start and ONNX export/onnxruntime parity are now MEASURED on
CPU torch; **everything simulator-facing is still UNTESTED IN SIMULATOR** (Isaac Sim 6.2 / Isaac Lab 3.0.0 /
real tasks / CUDA / multi-GPU were not available). Per-row status below says MEASURED (CPU torch) vs UNTESTED
IN SIMULATOR. Line citations are to the local read-only checkouts:

- JEPLO fork: `third_party/jeplo/training/rsl_rl/rsl_rl/` (local checkout, gitignored; version 2.3.1 per
  `third_party/jeplo/training/rsl_rl/pyproject.toml:9`, a fork of stock rsl_rl 2.3.1).
- Target library: `data/ref/rsl_rl_5.5.1/rsl_rl/` (rsl-rl-lib 5.5.1 wheel contents).
- Target Lab wrapper: `data/ref/IsaacLab-v3.0.0/source/isaaclab_rl/isaaclab_rl/rsl_rl/`.
- JEPLO env wrapper: `third_party/jeplo/training/go2_parkour/go2_parkour/rsl_rl_wrapper.py`.
- Old Lab wrapper: `data/ref/IsaacLab-v2.3.2/source/isaaclab_rl/isaaclab_rl/rsl_rl/`.

The stock rsl_rl 2.3.1 source is not present on this laptop; "JEPLO fork vs stock 2.3.1" below is derived from
the fork's own unmodified files (they still carry the 2.3.1-era `ActorCritic` / `StudentTeacher` / monolithic
`PPO(policy, ...)` API) and from `data/ref/IsaacLab-v2.3.2`'s deprecated config classes that targeted that API.
Every claim about 5.5.1 / Lab 3.0 cites the target source lines.

## Licences (recorded, not legal advice)

- **rsl-rl-lib 5.5.1**: BSD-3-Clause. `data/ref/rsl_rl_5.5.1/rsl_rl_lib-5.5.1.dist-info/METADATA:7`
  (`License-Expression: BSD-3-Clause`), `:15` (`License-File: LICENSE`),
  `data/ref/rsl_rl_5.5.1/rsl_rl_lib-5.5.1.dist-info/licenses/LICENSE:1-3`
  ("Copyright (c) 2026, ETH Zurich / NVIDIA CORPORATION & AFFILIATES / All rights reserved", 3-clause text).
  `Requires-Python: >=3.9` (`METADATA:11`); dependencies `torch>=2.6.0`, `tensordict>=0.7.0`, `numpy>=1.16.4`,
  `tensorboard`, `GitPython`, `onnx`, `onnxscript>=0.5.4` (`METADATA:34-40`).
- **rsl_rl fork inside JEPLO**: `third_party/jeplo/training/rsl_rl/LICENSE` is BSD-3-Clause (ETH Zurich /
  NVIDIA copyright), but the JEPLO-authored files in that fork carry a Qihao Yuan copyright header saying
  "subject to the terms and conditions outlined in the 'LICENSE' file, which is included as part of this source
  code package" (`actor_critic_teacher.py:1-15`, `teacher_cts.py:1-10`, `jepa_estimator_sensor_ss.py:1-10`), and
  the JEPLO repository top-level `third_party/jeplo/LICENSE` is **GPL-3.0**. The sub-directory LICENSE is
  ambiguous. Per COMMON2 GPL isolation, the ported code lives only under
  `policy/locomotion/plugins/jeplo_lab3/rl/` and is treated as GPL-3.0 derived.
- **lejepa** (`third_party/jeplo/training/lejepa`): the `LICENSE` file is **CC BY-NC 4.0**
  ("Attribution-NonCommercial 4.0 International", `lejepa/LICENSE:1-3`), while `lejepa/pyproject.toml:18`
  declares `license = "MIT"`. **Conflict recorded; legal status not checked.** The code is pure Python and
  declares `requires-python >=3.8` (`pyproject.toml:12`), dependencies `torch`, `numpy`, `loguru`, `pytest`
  (`pyproject.toml:8`). It also imports `scipy.stats.norm` in `lejepa/univariate/moments.py:2`, which is
  **not** in its dependency list, and imports two private/distributed torch APIs
  (`torch.distributed.nn.ReduceOp` in `univariate/epps_pulley.py:5`,
  `torch.distributed._functional_collectives` in `multivariate/slicing.py:3`). Python-3.12 syntax compatibility:
  no Python <3.12-only syntax found (UNCHECKED under 3.12 with torch absent). Decision in item 2: depend on
  `lejepa` in the box setup (plus `scipy`), do not copy it.

## Table: item, JEPLO file:line, 5.5.1 / Lab 3.0 file:line, fix, status

| # | item | JEPLO file:line | 5.5.1 / Lab 3.0 file:line | fix in our port | status |
|---|---|---|---|---|---|
| 1 | Observation container: env wrapper returns a tuple `(obs_tensor, extras)` | `go2_parkour/rsl_rl_wrapper.py:12-25` overrides Lab's wrapper to `super().get_observations().to_dict()`, return `observations["policy"], {"observations": observations}` | Lab 3.0 `vecenv_wrapper.py:146-153` `reset`/`get_observations` return `TensorDict(obs_dict, batch_size=[num_envs])`; `step` `:155-168` returns `TensorDict` + rewards + dones + extras | Runner adapts both: `obs["policy"]` and `obs["depth"]` if `TensorDict`/mapping, else old JEPLO `(obs, extras["observations"]["depth"])`. No custom wrapper needed. | ported; TensorDict `policy`/`depth` handling MEASURED on CPU torch (fake VecEnv); simulator UNTESTED IN SIMULATOR |
| 2 | Depth observation location | `rsl_rl_wrapper.py:21-25` puts ALL observation groups into `extras["observations"]`; runner reads `extras["observations"]["depth"]` (`on_policy_runner_teacher_cts.py:68-70,233,305`) | Lab 3.0 wrapper returns the env obs dict as the top-level `TensorDict`; `depth` is a sibling group key next to `policy` (`vecenv_wrapper.py:151-168`; env returns `{"policy": obs_buf, "depth": depth_buf}`, JEPLO `go2_loco_env.py:665-671`) | read `obs["depth"]`; runner helper accepts both locations | ported; depth read from TensorDict `depth` MEASURED on CPU torch (fake VecEnv); simulator UNTESTED IN SIMULATOR |
| 3 | `obs_groups` / TensorDict model inputs | no such concept; single 845-D vector sliced by ranges (`actor_critic_teacher.py:51-61`, `go2_loco_env_cfg.py:248-265`) | `resolve_obs_groups` validates/auto-fills sets (`rsl_rl/utils/utils.py:192-280`); PPO requires `cfg["obs_groups"]` and builds `MLPModel(obs, obs_groups, "actor"|"critic", ...)` (`algorithms/ppo.py:426-458`); `MLPModel` concatenates `obs[group]` and rejects non-2D groups (`models/mlp_model.py:82-118,179-189`); Lab cfg `RslRlBaseRunnerCfg.obs_groups` (`rl_cfg.py:265-285`) | Our custom CTS runner does NOT call `MLPModel`/`resolve_obs_groups`; it slices one flat observation tensor using `ObservationLayout` (`policy/locomotion/jeplo_layout/layout_spec.py`) and passes `depth` separately. If the stock runner is ever used, `obs_groups` must be `{"actor":["policy"],"critic":["policy"]}` and `depth` must not be listed (MLPModel rejects 4-D). | ported (our runner does not use `MLPModel`/`resolve_obs_groups`); layout slicing and runner construction MEASURED on CPU torch; simulator UNTESTED IN SIMULATOR |
| 4 | Policy module split | single `ActorCritic`/`ActorCriticTeacher`/`ActorCriticTeacherCTS` module (`modules/actor_critic.py:15-150`, `actor_critic_teacher.py:31-166`, `actor_critic_teacher_cts.py:95-193`) with `actor`, `critic`, encoders, `student_encoder`, `std` in one state dict (`actor_critic.py:50,62,71`; `actor_critic_teacher.py:84-109`; `actor_critic_teacher_cts.py:116-121`) | `rsl_rl.models` has separate `MLPModel`/`RNNModel`/`CNNModel` (`models/__init__.py:6-14`), each wraps `modules.MLP` as `self.mlp` and optional `distribution` (`models/mlp_model.py:19-80`); `modules/__init__.py:7-25` exports no `ActorCritic*`; `PPO` takes `actor` and `critic` separately (`algorithms/ppo.py:40-101`); config has `actor:`/`critic:` `RslRlMLPModelCfg` (`rl_cfg.py:22-96,340-364`) with `policy:` deprecated (`rl_cfg.py:358-363,372-403`); Lab migrates deprecated cfg in `utils.py:78-...` | Port keeps JEPLO-shaped `nn.Module` classes (attribute names and nn.Sequential indices identical, so state-dict keys stay JEPLO's: `actor.0.weight`, `critic.0.weight`, `proprio_hist_encoder.*`, `student_encoder.*`, `std`). The CTS policy is NOT an MLPModel (it has 4 observation sub-networks and a shared actor for teacher/student). We reuse `rsl_rl.utils.resolve_nn_activation` only. | ported; `ActorCriticTeacherCTS` construction/state-dict shape check/forward MEASURED on CPU torch, JEPLO v1 key names + synthetic v1 checkpoint validated; torch load of the real v1 checkpoint NOT RUN; simulator UNTESTED IN SIMULATOR |
| 5 | Noise std / distribution API | learnable `std` parameter on the ActorCritic (`actor_critic.py:69-75`); `update_distribution` builds `Normal(mean, std)` (`:108-119`); `action_std` property `:100-102` | 5.5.1 `GaussianDistribution` in `modules/distribution.py:105-235` with state key `distribution.std_param` (or `log_std_param`); `MLPModel.output_std`/`output_mean`/`output_entropy` (`models/mlp_model.py:132-160`); `PPO` stores `distribution_params` tuple (mean, std) rather than `mu`/`sigma` (`algorithms/ppo.py:129-135`) | Keep JEPLO's `std` parameter (`actor_critic.py` port) so v1 checkpoints load unchanged; `TeacherCTS` keeps JEPLO's `mu`/`sigma` in its storage. `checkpoint_io` maps `std` <-> `distribution.std_param` when reading a 5.5.1 split dict. | ported; policy state dict validated, v1->v2 first-layer expansion and checkpoint_io std<->distribution mapping CPU-tested; simulator UNTESTED IN SIMULATOR |
| 6 | Algorithm class/constructor | `PPO(policy, ...)` (`algorithms/ppo.py:19-...`), `Distillation(student, teacher, ...)`; custom `TeacherCTS(policy, storage, num_envs, ...)` (`algorithms/teacher_cts.py:22-108`) | 5.5.1 `PPO(actor, critic, storage, num_learning_epochs=..., optimizer=..., ...)` (`algorithms/ppo.py:40-122`); `Distillation(student, teacher, storage, ...)` (`algorithms/distillation.py:22-100`); algorithms exported in `algorithms/__init__.py:6-11` (`__all__ = ["PPO", "Distillation"]`, no TeacherCTS) | `TeacherCTS` ported as a standalone class (does not subclass `PPO`: PPO's `act` assumes one actor model on a TensorDict and stores `distribution_params`; CTS needs two env partitions and separate `teacher`/`student` action paths plus teacher-latent distillation). Uses 5.5.1 `resolve_optimizer` (`utils/utils.py:82-101`) and `reduce_gradients_in_buckets` (`utils/utils.py:336-384`). | ported standalone `TeacherCTS`; 3-iteration teacher/student learn MEASURED on CPU torch fake VecEnv; GPU/distributed/simulator UNTESTED IN SIMULATOR |
| 7 | Runner class names & cfg schema | `OnPolicyRunner` -> `OnPolicyRunnerTeacher` -> `OnPolicyRunnerTeacherCTS` (`runners/on_policy_runner.py:24`, `on_policy_runner_teacher.py:40`, `on_policy_runner_teacher_cts.py:43`); `train_cfg["policy"]` + `train_cfg["algorithm"]` with `class_name` popped (`on_policy_runner_teacher_cts.py:54-56,88,103`); `train.py:168-176` overrides `student_env_ratio`, `warmup_iters`, `student_encoder_learning_rate`, `student_encoder_loss_coef`, `onnx_test_samples` directly into the dict | 5.5.1 `OnPolicyRunner(env, train_cfg, log_dir, device)` (`runners/on_policy_runner.py:26-52`) resolves `cfg["algorithm"]["class_name"]` and calls `alg_class.construct_algorithm(obs, env, cfg, device)` (`:39-40`); `DistillationRunner(OnPolicyRunner)` only adds a teacher-loaded check (`distillation_runner.py:8-25`); config schema `actor`/`critic`/`algorithm`/`obs_groups`/`logger`/`torch_compile_mode` (`rl_cfg.py:235-364`); Lab 3.0 entrypoint hardcodes only `OnPolicyRunner`/`DistillationRunner` (`rsl_rl/utils.py:58-75`; `entrypoints/backends/train_rsl_rl.py:178`) | `OnPolicyRunnerTeacherCTS` ported in `rl/runner.py` with JEPLO's constructor signature `(env, train_cfg, log_dir=None, device="cpu", ...)`; does not subclass `OnPolicyRunner.__init__` (it would build a stock PPO). Keeps a 5.5.1 `Logger` object as `self.logger` so `runner.logger` exists for Lab tooling. `train_jeplo_lab3.py` builds the runner directly, not through Lab's `create_rsl_rl_runner` (whose allow-list rejects custom runner class names). | ported `OnPolicyRunnerTeacherCTS`; construction, 3-iteration learn, max/mini-batch/student split and checkpoint roundtrip MEASURED on CPU torch fake VecEnv; simulator UNTESTED IN SIMULATOR |
| 8 | `env.cfg` observation attributes | runner copies every `obs_*` config key onto itself by `env.cfg.to_dict()` (`on_policy_runner_teacher_cts.py:79-82`) and passes `env_cfg` to `ActorCriticTeacher` which reads `.obs_*_range`/`.obs_*_dim` (`actor_critic_teacher.py:51-61`; `actor_critic_teacher_cts.py:106-107`) | Lab 3.0 env cfg is a `@configclass`; 5.5.1/our code should not depend on env cfg carrying JEPLO-specific `obs_*` keys; `ObservationLayout` in our pure-numpy module defines all offsets/dims | Runner receives `layout` (default `jeplo_layout.layout_spec.ObservationLayout`); policy classes accept either `layout` or an `env_cfg` with the JEPLO attributes. No dependency on `env.cfg.to_dict()` for slicing. | ported; pure `ObservationLayout` tested (default env + CPU torch venv); simulator env-cfg attributes UNTESTED IN SIMULATOR |
| 9 | Storage API | custom `RolloutStorageTeacherCTS` with `Transition`, `add_transitions` (plural), `mini_batch_generator` yielding a 9-tuple (`storage/rollout_storage_teacher_cts.py:19-149`); `RolloutStorageJepaSS` with dict batches and one random env mini-batch per epoch (`rollout_storage_jepa_ss.py:22-107`); base `RolloutStorage` takes `[num_obs]` list (`rollout_storage.py:32-74`) | 5.5.1 `RolloutStorage(training_type, num_envs, num_transitions_per_env, obs: TensorDict, actions_shape, device)` allocates a TensorDict obs buffer (`storage/rollout_storage.py:125-171`); singular `add_transition` (`:173-205`); `mini_batch_generator` yields `RolloutStorage.Batch` with shuffled flat indices (`:225-258`); `Batch`/`Transition` lack `high_features`/`distribution_params` for CTS (`:24-123`) | Custom storages ported with JEPLO API (teacher/student split and `high_features` cannot be expressed by 5.5.1's uniform RolloutStorage). Added singular `add_transition = add_transitions` alias for 5.5.1 naming; storage `step`/`clear`/generators unchanged. | ported; storages exercised in 3-iteration CPU torch learn and synthetic v1 checkpoint shapes; simulator UNTESTED IN SIMULATOR |
| 10 | Algorithm `process_env_step`/`compute_returns` signatures | `process_env_step(rewards, dones, infos)` and `compute_returns(obs, high_features)` (`algorithms/teacher_cts.py:176-201`); timeouts read from `infos["time_outs"]` (`:182-187`) | 5.5.1 `PPO.process_env_step(obs, rewards, dones, extras)` and `compute_returns(obs: TensorDict)` (`algorithms/ppo.py:137-191`); Lab wrapper puts `extras["time_outs"] = truncated` for infinite-horizon tasks (`vecenv_wrapper.py:160-166`) | Runner calls `alg.process_env_step(rewards, dones, extras)` and `alg.compute_returns(obs, sensor_latent)`; timeout key `time_outs` already matches Lab 3.0 extras. | ported; `process_env_step` incl. `time_outs` and `compute_returns` exercised on CPU torch fake VecEnv; simulator UNTESTED IN SIMULATOR |
| 11 | Logging | `import wandb` at module top and `wandb.init` mandatory (`on_policy_runner_teacher_cts.py:31,148-149,218-230`); `from rsl_rl.utils import store_code_state` (`:40,371-378`) with `include_recent_history/launch_command/launch_cwd` kwargs; runner has its own `log()` (`:386-476`) | 5.5.1 logging is `rsl_rl.utils.logger.Logger` (`utils/logger.py:20-332`), configured by `cfg["logger"]` (string `"tensorboard"` or dict `{"class_name": "WandbLogWriter", ...}`; plain `"wandb"` deprecated `logger.py:95-111`); code-state saving moved to `Logger._store_code_state` (`logger.py:300-332`) and `store_code_state` is no longer exported (`utils/__init__.py:8-24`); Lab 3.0 entrypoint supports `logger` choices `tensorboard|wandb|neptune` (`cli_args_rsl_rl.py:64-66`) | Runner uses 5.5.1 `Logger` for tensorboard/wandb/neptune and iteration printing (`self.logger = Logger(...)`, `init_logging_writer`, `process_env_step`, `log`), with optional (lazy) wandb only if configured; keeps JEPLO's extra CTS loss keys in `loss_dict` (Logger logs every loss key). JEPLO's separate teacher/student reward deques are kept in our runner and logged to `logger.writer` when present. No `store_code_state` import. | ported; rsl-rl 5.5.1 `Logger` tensorboard backend exercised in CPU torch learn; wandb/neptune backends NOT RUN; simulator UNTESTED IN SIMULATOR |
| 12 | Checkpoint format | single `torch.save({...})` with `model_state_dict`, `optimizer_state_dict`, `student_encoder_optimizer_state_dict`, `estimator_state_dict`, `estimator_optimizer_state_dict`, `iter`, `completed_iterations`, `curriculum_state`, `tot_timesteps`, `infos` (`on_policy_runner_teacher_cts.py:559-584`); load detects CTS via keys and restores optimizers/curriculum (`:586-669`); loader uses `torch.load(..., weights_only=False)` | 5.5.1 `PPO.save` split keys `actor_state_dict`, `critic_state_dict`, `optimizer_state_dict` (`algorithms/ppo.py:374-384`), runner adds `iter`/`infos` (`on_policy_runner.py:136-143`); load via `load_cfg` actor/critic/optimizer/iteration/rnd (`ppo.py:386-409`; Lab 3.0 `cli_args_rsl_rl.py:21-40`); `common/cerberus_compat/rsl_rl_compat.py:260-303` rejects old monolithic `model_state_dict` for stock runners | Our runner saves JEPLO-compatible keys (= `model_state_dict` + `estimator_state_dict`). `rl/checkpoint_io.py` classifies JEPLO and 5.5.1 split checkpoints, converts key names both ways (`actor.*` <-> `mlp.*` in `actor_state_dict`, `std` <-> `distribution.std_param`), and validates expected shapes. Warm start expands the changed first layers (see `docs/jeplo_lab3_port/observation_layout.md`). | ported; save+load roundtrip through `checkpoint_io` and synthetic JEPLO v1-style checkpoint warm start MEASURED on CPU torch; torch load of the real v1 checkpoint NOT RUN; simulator UNTESTED IN SIMULATOR |
| 13 | Distillation API | `StudentTeacher` single module (`modules/student_teacher.py:15-152`); `rsl_rl_rl` stock `Distillation` in fork (`algorithms/distillation.py:1-183`) | 5.5.1 `Distillation` takes separate `student`/`teacher` `MLPModel`s and `RolloutStorage("distillation", ...)` (`algorithms/distillation.py:22-100`, `storage/rollout_storage.py:155-156,212-222`); `DistillationRunner` exists (`distillation_runner.py`); Lab config `RslRlDistillationRunnerCfg` (`distillation_cfg.py:33-133`) | Not used by the CTS port (JEPLO CTS trains student encoder + actor with PPO surrogate + teacher-latent MSE, not stock `Distillation`). Recorded for completeness; no port needed. | NOT RUN / not applicable (CTS port does not use stock Distillation) |
| 14 | `PPO` adaptive-KL LR update | JEPLO TeacherCTS reimplements KL from stored `old_mu/old_sigma` (`algorithms/teacher_cts.py:369-397`) | 5.5.1 PPO uses `actor.get_kl_divergence(batch.old_distribution_params, distribution_params)` (`algorithms/ppo.py:241-266`); distribution `GaussianDistribution.kl_divergence` (`modules/distribution.py:224-230`) | TeacherCTS port keeps JEPLO KL math on its `mu/sigma` storage (numerically identical to JEPLO); uses 5.5.1 `resolve_optimizer`; distributed reduce uses 5.5.1 `reduce_gradients_in_buckets`. | ported; adaptive-KL update exercised in CPU torch learn (single process); `reduce_gradients_in_buckets` distributed path NOT RUN |
| 15 | Multi-GPU config | `self.multi_gpu_cfg` dict built in `OnPolicyRunnerTeacher._configure_multi_gpu` (`on_policy_runner_teacher.py:543-585`) | 5.5.1 `OnPolicyRunner._configure_multi_gpu` writes `cfg["multi_gpu"]` (`on_policy_runner.py:207-249`); `PPO` expects `multi_gpu_cfg` dict (`algorithms/ppo.py:66,74-81`) | Runner builds `multi_gpu_cfg` itself (same env-var logic); not single GPU only in code, but multi-GPU untested. | ported; single-process CPU torch learn MEASURED; multi-GPU / CUDA NOT RUN |
| 16 | Python 3.12 / torch 2.11 compatibility of lejepa | `jepa_estimator_sensor_ss.py:22` `import lejepa`; uses `lejepa.univariate.EppsPulley()` (`:246`) and `lejepa.multivariate.SlicingUnivariateTest(..., num_slices=512)` (`:247`) | `lejepa/univariate/epps_pulley.py:5` imports `ReduceOp` from `torch.distributed.nn`; `lejepa/multivariate/slicing.py:3` imports `torch.distributed._functional_collectives.all_reduce`; `lejepa/univariate/__init__.py:6` imports `moments.py` which imports `scipy.stats.norm` (`moments.py:2`) not declared in `pyproject.toml:8`; `lejepa/pyproject.toml:12` `requires-python >=3.8` | Keep `import lejepa` (declared in box setup, plus `scipy`); do NOT copy lejepa. If `import lejepa` fails on torch 2.11 / missing scipy, see `rl/README_box.md` first checks; minimal fallback would be vendoring only `EppsPulley`+`SlicingUnivariateTest` (not done: dependency is pure Python and py3.8+ per its pyproject). | MEASURED on CPU torch 2.11.0+cpu / Python 3.12.16: `import lejepa`, `torch.distributed.nn.ReduceOp` and `torch.distributed._functional_collectives.all_reduce` all OK; estimator construction/update exercised; GPU/simulator UNTESTED IN SIMULATOR |
| 17 | ONNX export | `on_policy_runner_teacher_cts.py:932-1036` uses `torch.onnx.export(..., opset_version=20)` with dynamic_axes={} and explicit export wrapper classes (`_PolicyONNX`, `_SensorEstimatorONNX`); also exports 10 reference test cases per model (`:504-557,704-930`) | 5.5.1 `OnPolicyRunner.export_policy_to_onnx` uses `opset_version=18` (`runners/on_policy_runner.py:181-201`) and `MLPModel.as_onnx` (`models/mlp_model.py:166-256`); 5.5.1 metadata requires `onnxscript>=0.5.4`; Lab 3.0 play/export uses model methods | Port keeps JEPLO export wrapper (inputs/outputs names unchanged: `policy.onnx` `proprio_hist`+`high_feat` -> `actions`; `sensor_estimator.onnx` `prop_hist`+`depth_stack`+`hidden_in` -> `feature`,`hidden_out`,`depth_latent`,`prop_hist_latent`). ONNX reference test-case recorder is not ported (minimum viable; note in `rl/README_box.md`); existing v1 test cases in `outputs/scratch/s12/b/jeplo/adapted_onnx/test_cases` can be used to compare. | ported export (JEPLO names/shapes); `export_onnx_on_save: true` is now the default (round-4 item 13) and the train entry also calls `export_policy_onnx(<log_dir>/exported)` as an explicit final step (stub-runner test); `policy.onnx`+`sensor_estimator.onnx` opset-20 export/checker/onnxruntime CPU equality MEASURED on torch 2.11.0+cpu; GPU-box/real-checkpoint ONNX NOT RUN |
| 18 | `PPO`/`Distillation` normalizers | JEPLO runners force `empirical_normalization = False` and use `torch.nn.Identity` (`on_policy_runner_teacher_cts.py:129-138`) | 5.5.1 models carry `obs_normalizer` inside `MLPModel` when `obs_normalization=True` (`models/mlp_model.py:59-64,110-118`), updated in `PPO.update` (`algorithms/ppo.py:327-330`); `EmpiricalNormalization` moved `modules/normalizer.py` -> `modules/normalization.py` (`modules/__init__.py`) | Our runner keeps `empirical_normalization=false` from config and identity normalizer. No observation normalisation state exists in v1 checkpoints (real v1 checkpoint has no `obs_norm_state_dict` key — MEASURED by inspecting `outputs/scratch/s12/b/jeplo/ckpt_model_16199.pt` pickle key list). If enabled later, `checkpoint_io` reports it non-preservable across layout expansion. | ported; `empirical_normalization` default False and validation (config + runner) REJECTS true with a clear error (JEPLO forces false, no v1 normalizer state; round-4 nit 8); identity normalizer path exercised on CPU torch; `empirical_normalization=True` path intentionally NOT RUN; simulator UNTESTED IN SIMULATOR |
| 19 | `torch.load` device mapping | `torch.load(path, weights_only=False)` without `map_location` (`on_policy_runner_teacher_cts.py:587`) | 5.5.1 runner accepts `map_location` (`on_policy_runner.py:145-160`); Lab 3.0 passes `map_location=agent_cfg.device` (`train_rsl_rl.py:189-195`) | Our `load(..., map_location=None)` passes `map_location` to `torch.load` (defaults to `device`); avoids loading cuda-saved tensors onto the wrong device. | ported; `runner.load` map_location CPU roundtrip MEASURED; CUDA-saved/CPU-loaded checkpoint NOT RUN |
| 20 | Env step counter / estimator scheduling | runner checks `env.unwrapped.common_step_counter % 5 == 0` (`on_policy_runner_teacher_cts.py:282`) and estimator `temporal_steps=num_obs_hist=10`, `num_depth_channels=2`, `action_hist_dim=12*5=60` (`:151-163`); saves/restores `curriculum_state` via `env.get_curriculum_state/load_curriculum_state` (`:560-564,634-654`) | Lab 3.0 `DirectRLEnv`/`ManagerBasedRLEnv` still have `common_step_counter` (`direct_rl_env.py:215,421`; `manager_based_rl_env.py:72,229`), but the ported env may not expose `get_curriculum_state`; Lab 3.0 wrapper exposes `unwrapped` (`vecenv_wrapper.py:113-119`) | Runner uses `getattr(unwrapped, "common_step_counter", internal_step_counter)`; if env lacks `get_curriculum_state`, saves/restores `{"common_step_counter": ...}` directly (same fallback JEPLO already uses at `:563-564,653-654`). Estimator dims read from layout (`num_actions*5`, depth shape from obs). | ported; `common_step_counter` scheduling exercised on CPU torch fake VecEnv (incl. curriculum state save/restore); real env counter / curriculum methods UNTESTED IN SIMULATOR |
| 21 | `torch.distributed` reductions | JEPLO `TeacherCTS.reduce_parameters(parameters)` manually concatenates grads and `all_reduce` (`algorithms/teacher_cts.py:403-417`) | 5.5.1 `reduce_gradients_in_buckets(params, world_size, bucket_mb)` (`utils/utils.py:336-384`) | Port calls 5.5.1 helper for PPO and student-encoder parameter lists. | ported; single-process CPU torch path MEASURED; `reduce_gradients_in_buckets` / multi-GPU NOT RUN |
| 22 | `Normal.set_default_validate_args` | JEPLO sets `Normal.set_default_validate_args(False)` as a class attribute assignment (`modules/student_teacher.py:73` bug; `actor_critic.py:80` calls the method) | 5.5.1 `GaussianDistribution` calls the method (`modules/distribution.py:167`) | Port calls `Normal.set_default_validate_args(False)` correctly in the ActorCritic port. | ported; `Normal.set_default_validate_args` construction/act MEASURED on CPU torch; simulator UNTESTED IN SIMULATOR |

## How Isaac Lab 3.0's wrapper expects things (summary)

- `RslRlVecEnvWrapper` (`data/ref/IsaacLab-v3.0.0/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py`)
  constructs from a `ManagerBasedRLEnv` or `DirectRLEnv` (`:30-75`), calls `env.reset()` at construction
  (`:74`), exposes `.env`, `.unwrapped`, `.cfg`, `.num_envs`, `.num_actions`, `.device`, `.max_episode_length`
  (`:59-153`), and wraps every observation dict in `TensorDict(..., batch_size=[num_envs])` (`:149,153,168`).
  `step` converts gymnasium `terminated | truncated` to long dones and writes `extras["time_outs"] = truncated`
  for infinite-horizon tasks (`:160-166`). It is the same in Lab 2.3.2 except `get_observations` recomputed via
  `observation_manager.compute()` / `_get_observations()` (`2.3.2 vecenv_wrapper.py:143-149`) whereas Lab 3.0
  reads the cached `unwrapped.obs_buf` (`3.0 vecenv_wrapper.py:151-153`) — so the env must keep `obs_buf`
  updated on reset/step (Lab 3.0 `direct_rl_env.py:355-356,466-468` does for `DirectRLEnv`).
- For a stock 5.5.1 runner, the observation `TensorDict` must have groups matching `cfg["obs_groups"]`
  (`utils/utils.py:192-280`), and `MLPModel` accepts only 1-D-per-env groups (2-D tensors; `models/mlp_model.py:179-189`).
  Our CTS runner consumes the same wrapper but reads `obs["policy"]` and `obs["depth"]` itself.
- Lab 3.0 config classes (`rl_cfg.py`) contain only `RslRlMLPModelCfg` actor/critic and deprecated
  `RslRlPpoActorCriticCfg`/`policy`; a custom CTS runner is launched from our own thin script
  (`rl/train_jeplo_lab3.py`), not from Lab's `train_rsl_rl.py` backend (which calls only `create_rsl_rl_runner`
  for `OnPolicyRunner`/`DistillationRunner`, `rsl_rl/utils.py:58-75`).

## How JEPLO's `go2_parkour/rsl_rl_wrapper.py` differs

`third_party/jeplo/training/go2_parkour/go2_parkour/rsl_rl_wrapper.py:9-25` subclasses Isaac Lab's wrapper and
reverts its observation contract to the Isaac Lab 2.1 tuple form:

- `get_observations()` returns `(observations["policy"], {"observations": observations})` (`:12-14`)
- `reset()` returns `(observations["policy"], {"observations": observations})` (`:16-19`)
- `step()` returns `(observations["policy"], rewards, dones, extras)` with
  `extras["observations"] = observations` (`:21-25`)

Thus the JEPLO runner expects a raw tensor observation and finds `depth` under
`extras["observations"]["depth"]`, whereas Lab 3.0's wrapper returns `TensorDict` groups directly and has no
`extras["observations"]`. Our runner accepts both (helper `split_observation`), so it works with the stock Lab
3.0 wrapper and with a JEPLO-style compatibility wrapper if the env port chooses to provide one.

## Not covered / not checked

- Behavioural differences of stock rsl_rl 2.3.1 vs this fork outside the ported modules (the stock 2.3.1
  source is not on the laptop; the fork's unmodified `actor_critic.py`, `student_teacher.py`, `ppo.py`,
  `distillation.py`, `rollout_storage.py` were inspected for API shape only).
- Actual torch 2.11.0+cpu / Python 3.12.16 execution of the port modules: **MEASURED on CPU** in
  `data/ref/venv_cpu` (integration-fix final own suites: **62 passed, 0 skipped** in the CPU torch venv; **52 passed, 4 skipped**
  in the laptop default env where torch is absent). Simulator/Isaac Lab/CUDA execution: **still UNTESTED IN
  SIMULATOR**; real env task ids, arm payload events and multi-GPU were not run through the simulator. The
  independent reviewer also loaded the real v1 checkpoint into the v1 port modules and expanded it on CPU
  (`completed_iterations=16200`; strict load all keys matched; weights exact; torch outputs float-tolerance
  ~1e-5 actor/teacher, ~2e-4 student latent). See `docs/jeplo_lab3_port/cpu_torch_env.md`,
  `rl/README_box.md` and the round-3/round-4 status sections.

## CPU torch verification notes (item 7)

- Bug found and fixed: `runner.record_estimator_data` detached without cloning the live `est_proprio_hist` /
  `est_depth_stack` / `estimator_hidden` buffers that the learn loop mutates in place before flushing the
  pending estimator transition; stored estimator samples therefore held later-step values. Fixed with
  `.clone()` (also in `process_estimator_step`), regression test added.
- Test-order bug fixed: `test_pure_layout_modules_do_not_import_torch` now checks in a fresh subprocess
  instead of the shared pytest process (torch is imported during collection of the torch tests).
- `conftest.py` at repo root exposes package directories without executing `policy/locomotion/__init__.py`
  only in CPU-torch-without-Isaac-Lab environments (pytest 9 package setup); no-op in default laptop env and
  on the GPU box.

## Round-4 review-fix notes (items 13-16)

- **S4/export:** `training.export_onnx_on_save` now defaults true; train entry final step calls
  `runner.export_policy_onnx(<log_dir>/exported)` explicitly (even with 0 remaining iterations).
- **S7/payload:** `apply_arm_payload` re-raises failures unless `arm_payload.enabled` is false or
  reproduction mode; no silent no-op.
- **S8/warm-start iteration + counters:** `--iterations N` = NEW iterations after warm start/resume;
  `--max-iterations`/`--max-total-iterations` = ABSOLUTE total (remaining = total - completed); mutually
  exclusive; loud `ITERATION PLAN` banner. Real v1 checkpoint `completed_iterations=16200` -> 800 only under
  default absolute 17000. `run.reset_iteration_counters_on_warm_start: true` resets env schedule/curriculum
  counters (`common_step_counter`, terrain progress) to 0 for the NEW arm-aware phase while keeping the
  absolute iteration/logging/LR-schedule counter; implement/tested on CPU.
- **Labels/nit 8:** `observation_layout.md` now states precisely: weights exact (+ new columns exactly
  0.0), numpy ordered-accumulation bit-identical only, torch outputs float-tolerance (reviewer real-checkpoint
  max|diff| actor 4.8e-6, critic 3.3e-6, teacher latent 7.5e-6, student latent 1.75e-4; torch.equal False).
  `empirical_normalization=true` rejected with a clear error (config validation + runner guard).

## Integration-fix notes (env merge: v2 privileged 69 / total 1051)

- Merged `integration` after the env branch: arm-aware layout now has privileged 69 (50 base + 17 arm +
  2 arm-contact `base_link`/`eef_link`) and total observation 1051; the 19 JEPLO-order contact-force slots keep
  their tags/positions (Head_upper/Head_lower zero-padded on the fused USD). `rl` code/tests/docs updated
  (checkpoint_io shape plans, eval docstrings, export_untrained_v2, weight_expansion doc, README_box,
  observation_layout; payload default in env config is now false for the fused GO2_ARX5 env).
- `expand_first_layer` end-to-end with the real v1 checkpoint `ckpt_model_16199.pt` (`completed_iterations=16200`,
  `iter=16199`) is CPU-tested in `rl/tests/test_real_v1_warm_start.py` under venv_cpu: strict load into v1-layout
  models, expansion into 1051/69 v2 models (5 policy first layers + estimator prop_hist encoder; old columns
  bit-exact copies, new columns exactly 0.0, 19 contact slots retain positions, arm-contact priv cols 67/68 zero),
  strict load into v2 models, and actor/critic outputs on old-layout inputs with new columns zero match v1 within
  `atol=rtol=1e-5` (measured actor 3.3e-6, critic 4.1e-6, estimator feature 6.7e-7). Weights exact; torch outputs
  float-tolerance (not bit-identical).
- Full requested CPU suites (policy/locomotion/{jeplo_layout,plugins/jeplo_lab3,analysis} + scripts/tests):
  default env **656 passed, 19 skipped**; venv_cpu **639 passed, 23 skipped**.
