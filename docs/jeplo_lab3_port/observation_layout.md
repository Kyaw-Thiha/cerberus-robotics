# Observation layout, arm additions and first-layer expansion (JEPLO Lab 3.0 port)

Status: source analysis + pure-numpy CPU tests **MEASURED**; CPU-torch 2.11.0+cpu execution **MEASURED** in
`data/ref/venv_cpu` (synthetic warm start, plus the independent reviewer's real-v1-checkpoint CPU load/expansion);
**GPU / simulator / real training NOT RUN** (everything simulator-facing is UNTESTED IN SIMULATOR).
Citations are to `third_party/jeplo/training/go2_parkour/...` (local checkout), `third_party/jeplo/training/rsl_rl/...`
(local checkout), and our worktree files. Every number is traced to the source line that produces it.

Layout code: `policy/locomotion/jeplo_layout/layout_spec.py` (pure stdlib). Weight expansion:
`policy/locomotion/jeplo_layout/weight_expansion.py` (pure numpy). Neither is GPL-derived. The env port's
`plugins/jeplo_lab3/env/layout.py` is now an adapter over this module (it imports `layout_spec` and derives every
offset/dim/range from it, adding named terms/columns; integrated env branch). Round-4 integration updates the
arm-aware layout to **privileged 69 / total 1051**: 2-D arm-contact forces (`base_link`, `eef_link`,
scaled by `*0.01` like the 19-slot block; `layout_spec.ARM_PRIV_EXTRA_TERMS`) are appended to the
privileged arm block after the 17-D arm block, and the 19-slot contact-force block keeps JEPLO order —
**ASSUMED contact-slot order, verified only against the URDF body list** (base, Head_upper/Head_lower
zero-padded on the fused USD, hips, thighs, calves, feet).

## (a) What the privileged teacher and the JEPA student see in JEPLO (v1)

### Per-policy-step proprioception: 45 dims

`go2_loco_env.py:611-623` builds, in this exact order (raw values -> observation scale):

| slice | term | scale | dim |
|---|---|---|---|
| `[0:3]` | `root_com_ang_vel_b` | `*0.25` | 3 |
| `[3:6]` | `projected_gravity_b` | `*1.0` | 3 |
| `[6:8]` | `_cmd_lin_vel` (vx, vy) | `*2.0` | 2 |
| `[8:9]` | `_cmd_ang_vel` (wz) | `*0.25` | 1 |
| `[9:21]` | `joint_pos - default_joint_pos` (12 leg joints) | `*1.0` | 12 |
| `[21:33]` | `joint_vel` | `*0.05` | 12 |
| `[33:45]` | `_actions` (previous actions) | `*0.1` | 12 |

Uniform noise is added to the scaled vector each step (`go2_loco_env.py:624-635`): `±0.05` angular velocity and
projected gravity, `0` commands, `±0.01` joint pos/vel, `0` actions. This noisy frame is what history stores.
Cfg dims: `obs_proprio_dim = 45` (`go2_loco_env_cfg.py:252`).

### History: 10 frames, newest first, flattened frame-major

`go2_loco_env.py:637-640`: `obs_buffer = cat([noisy_now[:, None, :], obs_buffer[:, :-1, :]], dim=1)` and update the
same expression; `go2_loco_env_cfg.py:248` `num_obs_hist = 10`; `:253` `obs_proprio_hist_dim = 45 * 10 = 450`;
`go2_loco_env.py:645` flattens `obs_buffer.reshape(num_envs, -1)` -> **frame 0 (newest) 45 dims, then frame 1, ...,
frame 9** (frame-major). Range `obs_proprio_hist_range = (0, 450)` (`go2_loco_env_cfg.py:258`).

### Flat training observation returned as `{"policy": obs_buf, "depth": depth_buf}`

`go2_loco_env.py:642-663` concatenates:

| slice | content | source | dim |
|---|---|---|---|
| `[0:450]` | proprio history (10 x 45, newest-first) | `go2_loco_env.py:644-645`; cfg `:258` | 450 |
| `[450:750]` | height scan (computed `scan_hits_w[...,2] - root_z`, nan->2, clip (±2), `*0.5`) | `go2_loco_env.py:580-582,647`; cfg `:254` | 300 |
| `[750:800]` | privileged block | `go2_loco_env.py:648-658`; cfg `:255` | 50 |
| `[800:845]` | noise-free current proprio (`proprio_buf`, unscaled by noise) for the critic | `go2_loco_env.py:660`; cfg `:256` | 45 |

Privileged 50 dims order (`go2_loco_env.py:648-658`): base CoM linear velocity body frame (3), foot clearance (4),
feet contact (4), terrain-flat one-hot (2), contact forces `*0.01` (19; **ASSUMED contact-slot order,
verified only against the URDF body list**), applied torque `*0.01` (12), actuator
stiffness `*0.01` (1), damping `*0.25` (1), physics parameters (3), delta masses `*0.2` (1). Total observation space
`845` (`go2_loco_env_cfg.py:258-262`).

Depth is returned separately (`go2_loco_env.py:665-671`): a `2 x 25 x 60` stack (`num_depth_stack = 2`,
`num_depth_channels = 2`, cfg `:249`, raw LiDAR image `25 x 60`); updated every `depth_update_freq = 5` policy steps
(cfg `:251`, `go2_loco_env.py:594-598`).

### Teacher network inputs (`ActorCriticTeacher`)

`actor_critic_teacher.py:51-61` reads ranges/dims from the env cfg; `:64-66` sets three encoder output dims to 64.

- **Actor input = 237** (`actor_critic_teacher.py:68-82`): current proprio `45` + `proprio_hist_encoder(450)->64` +
  `height_map_encoder(300)->64` + `priv_encoder(50)->64` (`:122-136`). Encoders are `in->256->128->64` with ELU and
  Tanh output (`:84-109`). Actor MLP `237 -> 512 -> 256 -> 128 -> 12`, ELU (`actor_critic.py:41-50`,
  `go2_loco_ppo_cfg.py:32-39` actor_hidden_dims `[512,256,128]`).
- **Critic input = 845** (`actor_critic_teacher.py:73-76,154-166`): concatenation in order
  `proprio_history[0:450]`, `privileged[750:800]`, `critic_proprio[800:845]`, `height_scan[450:750]`; MLP
  `845 -> 512 -> 256 -> 128 -> 1`.
- **Teacher latent = 192** discovered by the student: `[proprio_hist_encoder(64), height_map_encoder(64),
  priv_encoder(64)]` (`actor_critic_teacher_cts.py:111-115,137-149`).

### Student network inputs (`ActorCriticTeacherCTS` / `StudentJepaEncoder`)

- **JEPA sensor latent = 512** from the estimator's GRU hidden (`jepa_estimator_sensor_ss.py:165,256-260`:
  `latent_pred_hidden_dim = 512`, `get_feature_dim()`).
- **Student encoder** (`actor_critic_teacher_cts.py:20-92`): inputs are
  `proprio_hist` 450 dims (first `student_proprio_dim = 45` of each of 10 frames, `:101,128-135`) and
  `high_feat` 512 dims. Branches: high-feature MLP `512->512->256->128` SiLU; proprio MLP `450->512->256->128`
  SiLU; fusion `256->512->256` SiLU; three heads `256->64` Tanh -> **192-D student latent** (`:21-25,41-57`).
- **Student actor input = 237**, the same width/layout as the teacher actor input: current proprio 45
  (`obs_proprio_range`) + student latent 192 (`actor_critic_teacher_cts.py:151-161`); the actor MLP is shared
  between teacher and student rollouts. `act_student` detaches the student latent for the actor distribution
  (`:166-168`); `evaluate_student` delegates to the shared critic on the full observation (`:176-177`).

### JEPA sensor estimator inputs/outputs and rate

`jepa_estimator_sensor_ss.py:159-296`:

- `prop_hist` = 450-dim proprio history (`prop_hist_dim = student_proprio_hist_dim`, runner `:151-163`);
- `depth_stack` = 2 channels x raw `25 x 60` depth (`raw_depth_shape (25,60)`, padded to `32 x 64` for the ViT,
  `:167-168,262-273`; SmallViT `:91-157`, patch `(4,8)`, embed 128, 6 blocks, 4 heads, out 64);
- `hidden` = 512-dim GRU hidden (`:165,223-226`);
- latents: `prop_hist_latent = 32` (`prop_hist_encoder 450->512->256->32`), `depth_latent = 64` (ViT head),
  `action_hist_latent = 32` (`action_hist_encoder`, input `12 actions x 5 steps = 60`, runner `:159`);
- predictor: `pred_gru(input 96, hidden 512)` -> `latent_predictor` (512+32 ->512->256->64) and
  `prop_latent_predictor` (->32) (`:223-243`);
- forward returns `(pred_hidden.detach(), pred_hidden.detach())` (`:275-296`) = the 512-D feature;
- training loss adds `latent_pred_loss + prop_latent_pred_loss + 0.1 * depth_sigreg + 0.1 * prop_sigreg`
  (`:345-382`), SIGReg from `lejepa.univariate.EppsPulley()` + `lejepa.multivariate.SlicingUnivariateTest(..., num_slices=512)`
  (`:245-247`); optimizer Adam lr `5e-4` (`:250-251`), grad clip 10 (`:178,386`).

Rate/schedule (`on_policy_runner_teacher_cts.py`): estimator runs when
`env.unwrapped.common_step_counter % 5 == 0` (`:282`, `_estimator_update_interval = 5` `:153`; this is 10 Hz at
50 Hz policy), records the pre-forward hidden (`:289-293`, storage comments `rollout_storage_jepa_ss.py:28,55`),
stores `action_hist` per estimator interval and trains with 2 mini-batches x 5 epochs per rollout (`:176-177,489-502`).
Estimator batch storage length `num_steps_per_env // 5 + 1` (`:165-174`).

## (b) Arm-aware v2 target layout: append arm info PER FRAME (62-D frames)

The arm layer appends, **inside each of the 10 proprio frames** (not once after the flattened history), the 17 dims:

- arm joint positions (6, indexed by name `joint1..joint6`, `ARX5_ARM_JOINTS`),
- arm joint velocities (6, same name order),
- DCPC 5-D message (`[ee_goal - ee_pos (3), ||ee_goal - ee_pos|| (1), Yoshikawa manipulability (1)]`,
  reuse `policy/locomotion/tasks/arm_aware_v2/dcpc.py`).

So each frame is **62 dims** `[JEPLO 45-D proprio, arm pos 6, arm vel 6, DCPC 5]`, and the flattened history is
`10 x 62 = 620` dims, **frame-major newest-first**:
`frame0[0:45,45:51,51:57,57:62]`, `frame1[62:107,...]`, ..., `frame9`. The old 45 base columns of frame `f` are at
new index `f*62 + j`; the 17 arm columns of frame `f` are at `f*62 + 45 .. f*62 + 61`.

The arm additions are also appended to the other observation blocks: per JEPLO, the privileged block gets the
17-D arm block (arm pos 6, arm vel 6, DCPC 5) appended at the end; the arm-aware env additionally appends the
2-D **arm-contact forces** (`base_link`, `eef_link` contact-force norms, **scaled by `*0.01`** like the
19-slot block; `layout_spec.ARM_PRIV_EXTRA_TERMS = (("arm_contact_forces", 2),)`) to the privileged arm block,
giving privileged **69**. The critic noise-free proprio block gets the same 17-D frame arm block (62). This is
our v2 layout definition in `layout_spec.py` (all dims/ranges below match `arm_aware_layout()` /
`jeplo_v1_layout()`):

| block | v1 dim | v2 dim | v2 range (flat obs vector) |
|---|---|---|---|
| proprio history (10 x 45 -> 10 x 62) | 450 | 620 | `[0:620]` |
| height scan | 300 | 300 (unchanged) | `[620:920]` |
| privileged (`50` base + `17` arm + `2` arm-contact) | 50 | 69 | `[920:989]` |
| critic noise-free current proprio (`45` base + `17` arm) | 45 | 62 | `[989:1051]` |
| **total policy observation** | **845** | **1051** | `observation_space = 1051` |

Derived network input widths in v2:

- Actor input **254** = current frame 62 + 192 latent (`layout.teacher_actor_input_dim` = `layout.student_actor_input_dim`).
- Critic input **1051** = history 620 + priv 69 + critic proprio 62 + height 300 in the critic order
  (`actor_critic_teacher.py:154-166`).
- `proprio_hist_encoder` 450 -> 620; `priv_encoder` 50 -> 69; `height_map_encoder` 300 -> 300 (unchanged);
  `student_encoder.proprio_encoder` 450 -> 620 (student sees arm obs too; `student_proprio_dim = frame_dim = 62`);
  estimator `prop_hist_encoder` 450 -> 620.
- Per-frame arm slices: `[45:51]` arm joint pos, `[51:57]` arm joint vel, `[57:62]` DCPC.
- Privileged block layout: `50` base terms (including the 19-slot JEPLO-order contact-force block at priv cols
  `[13:32]`) + `17` arm + `2` arm-contact at priv cols `[67:69]` (flat obs `[987:989]`).
- Critic input new columns relative to v1: 170 history-arm + 19 privileged (17 arm + 2 arm-contact) + 17
  critic-proprio arm = **206**.

`ObservationLayout` class (`policy/locomotion/jeplo_layout/layout_spec.py`) is the single source for these
offsets/dims; `jeplo_v1_layout()` (arm_aware=False, total 845) and `arm_aware_layout()` (arm_aware=True, total 1051)
return validated layouts; `from_env_cfg`/`from_dict` build from env cfg/config and check any JEPLO `obs_*`
attributes match.

## (c) `expand_first_layer(old_weight, old_layout, new_layout)` and warm-start mapping

`policy/locomotion/jeplo_layout/weight_expansion.py`:

- Every input column has a unique semantic tag in `ColumnLayout` (`layout_spec.py`). The v1 and v2 layouts share
  tags for old inputs (tagged with frame index for history/current/priv/critic blocks); arm columns get new tags
  (`frame_arm`, `current_arm`, `priv_arm`, `critic_proprio_arm`). The 19-slot JEPLO-order contact-force columns
  keep their v1 tags/positions (`("priv", "contact_forces", i)`, priv cols 13..31); the 2 new arm-contact
  columns are `("priv_arm", "arm_contact_forces", 0/1)` at priv cols 67/68 and are new tags with zero first-layer
  weights.
- `expand_first_layer(old_weight, old_layout, new_layout)`:
  - requires `old_weight.ndim == 2` and `old_weight.shape[1] == old_layout.dim`;
  - builds `new_weight = zeros((out_features, new_layout.dim), dtype=old_weight.dtype)`;
  - for each old column tag, finds its index in `new_layout` (must exist; missing raises) and copies the old column
    to that new index; every new-layout column whose tag has no old counterpart stays **exactly zero**.
  - Works for flattened history because each old frame's 45 base columns move from `f*45+j` to `f*62+j` and the 17
    arm columns per frame (`45..61` within each frame) stay zero.
- Same function handles actor, critic, encoders and estimator:
  `arm_aware_expansion_specs(old_layout, new_layout)` returns the weight keys and column-layout pair for:
  `actor.0.weight` (actor input layout 237->254; 17 new cols), `critic.0.weight` (critic layout 845->1051;
  206 new cols), `proprio_hist_encoder.0.weight` (450->620; 170 new), `priv_encoder.0.weight` (50->69; 19 new:
  17 arm + 2 arm-contact), `student_encoder.proprio_encoder.0.weight` (450->620; 170 new),
  `prop_hist_encoder.0.weight` (estimator 450->620; 170 new).
  `remap_state_dict_arrays(state_dict, specs)` applies it to a plain numpy state dict and leaves all other keys
  (biases, unchanged layers, buffers) as copies. The height encoder and student high-feature encoder inputs do not
  change, so they are not in the expansion list and load unchanged.
- Shape plans in `rl/checkpoint_io.py` (`expected_jeplo_policy_shapes`, `expected_jeplo_estimator_shapes`) encode
  the same v1/v2 widths and validate checkpoint state dicts before/after expansion (tested against synthetic JEPLO
  key names; key names were also checked against the real v1 checkpoint pickle strings).

## (d) CPU tests: exact weights, numpy ordered-accumulation bit-identical, torch float-tolerance

Tests in `policy/locomotion/jeplo_layout/tests/test_layout_and_expansion.py`:

- `test_numpy_mlp_forward_bit_identical_on_old_layout_inputs` builds a two-layer numpy MLP (float32) for four
  cases — actor (237->254), critic (845->1051), proprio history encoder (450->620), priv encoder (50->69) — with
  explicit left-to-right column accumulation (`_numpy_linear_ordered`). With the new arm columns exactly zero,
  IEEE-754 addition of the zero terms leaves the partial sums unchanged, so `np.array_equal` asserts
  **bit-identical** outputs **in this ordered numpy accumulation test only** (not a property of arbitrary
  GEMM/parallel reduction order). A perturbation self-check confirms the comparison detects a real change.
- **Weight expansion is exact:** old first-layer columns are copied bit-exact to their moved positions in the new
  layout and every genuinely new arm column is exactly `0.0` (asserted with equality in the tests and in
  `test_cpu_torch_rl_smoke.py` for torch weights).
- **Torch real weights are NOT bit-identical in forward outputs** (reduction order changes with the widened
  matrix). The independent reviewer MEASURED on the real v1 checkpoint (`ckpt_model_16199.pt`) expanded to
  arm-aware v2 with random garbage in every new input column: actor max|diff| `4.8e-6`, critic `3.3e-6`, teacher
  latent `7.5e-6`, student latent `1.75e-4`, `torch.equal` False for all four. So the accurate statement is:
  **weights exact; torch outputs equal to float tolerance (~1e-5 for actor/teacher/critic, ~2e-4 for the student
  latent on the real checkpoint).** The repo's torch smoke test `test_synthetic_v1_checkpoint_warm_start_preserves_actor_output`
  uses `allclose(atol=1e-5, rtol=1e-5)` for its random-init actor/estimator feature and tests both zero and
  arbitrary nonzero new arm input columns (`fill_new_arm=0.37`); for a real-checkpoint student-latent comparison
  use ~2e-4.
- **Real v1 checkpoint end-to-end test** (`rl/tests/test_real_v1_warm_start.py`, venv_cpu only, uses
  `cerberus-robotics/outputs/scratch/s12/b/jeplo/ckpt_model_16199.pt` or `JEPLO_V1_CHECKPOINT`): strict-loads the
  real v1 checkpoint into the v1-layout models (`completed_iterations=16200`, `iter=16199`), expands with the
  new 1051/69 layout (19 contact slots keep tags/positions; 2 arm-contact columns at priv cols 67,68
  (`[67:69]`) are exactly zero),
  strict-loads into v2 models, and checks old-layout inputs with new columns zero reproduce v1 actor/critic
  outputs under `atol=rtol=1e-5` (measured: actor max|diff| 3.3e-6, critic 4.1e-6, estimator feature 6.7e-7).
- `test_new_arm_columns_are_inert_at_init_but_wired_after_update`: nonzero arm values fed into the new input
  produce the same output while the new weight columns are exactly zero (inert at init, even with garbage in the
  new inputs), and modifying a new-column weight changes the output (columns are correctly wired).
- Other tests cover v1/v2 dims/ranges, frame tag movement (`f*45+j -> f*62+j`), critic/priv/history/height
  mappings, validation errors (non-2D, wrong column count, missing old tag, duplicate tags),
  `arm_aware_expansion_specs`/`remap_state_dict_arrays`, and that the pure modules never import torch.

Exact current results (integration-fix final): see the status file / test counts in `rl/README_box.md`; the layout
suite alone is **11 passed** in both the default env and `venv_cpu`; the full rl+layout+eval suites are
**52 passed, 4 skipped** (default env) and **62 passed, 0 skipped** (`venv_cpu`).

## (e) Does the architecture permit the warm start? What is NOT preservable?

**CPU torch: synthetic and real-checkpoint state-dict loading/expansion MEASURED; GPU/training result still
INFERRED.** The independent reviewer loaded the real v1 checkpoint (`ckpt_model_16199.pt`) into the v1
`ActorCriticTeacherCTS` + `JepaEstimatorSensorSS` with strict `load_state_dict` (`<All keys matched successfully>`)
and expanded it into arm-aware v2 (now 1051/69): shapes match, new columns are exactly zero, and the old-input
function is reproduced to float tolerance (numbers in (d)). This is still not a training result; COMMON labels the
trick INFERRED and we keep that label for GPU training.

Preserved by warm start (weights copied/expanded):
- all unchanged tensors (biases, later layers, height/high-feat encoders, fusion/heads, depth ViT, action-history
  encoder, GRU, predictors, SIGReg buffers) load identically;
- old weights of all expanded first layers are exact copies in the moved columns; new columns (arm block,
  arm-contact, history/critic arm) start at exactly zero. The 19 JEPLO-order contact slots keep their tags and
  weights; gradients w.r.t. the new weights are `grad_out * new_input` and are nonzero once training starts.

**NOT preservable / handled explicitly:**
1. **Optimizer state (Adam moments) for expanded first-layer weights**: shapes change (`actor.0.weight` 512x237 ->
   512x254, `critic.0` 512x845 -> 512x1051, encoder first layers, estimator `prop_hist_encoder.0`), so the old
   parameter index/shape cannot be loaded into the new optimizer. Decision (cheaper/more reversible): across a
   layout change warm start loads **weights only** and creates fresh Adam optimizers (PPO, student encoder,
   estimator) at the configured learning rates; same-layout resume (`--resume-checkpoint` shapes exact match) still
   restores optimizers/iteration/curriculum exactly as JEPLO's `load`.
2. **Observation normalization statistics**: the recipe has `empirical_normalization = false` (JEPLO runner forces
   it false, `on_policy_runner_teacher_cts.py:129-138`; real v1 checkpoint `ckpt_model_16199.pt` has no
   `obs_norm_state_dict` key — inspected from the pickle key list). So there is nothing to preserve for v1->v2. If a
   future config enables empirical normalization, old statistics cover only old observation dims and are not
   mapping-compatible with the widened layout; decision: do not attempt to map them — `empirical_normalization:
   true` is now rejected with a clear error by config validation and the runner (round-4 nit 8), and
   `checkpoint_io` flags `obs_normalizer.*` keys as unexpected under strict shape validation.
3. **Iteration/curriculum counters**: not part of the weights. JEPLO's checkpoint stores
   `curriculum_state` from `env.get_curriculum_state()` (`common_step_counter` + `terrain_levels`). The env reads
   `common_step_counter` for the iteration-based schedules: reward schedules `lin_vel_z_l2` (0..1500) and
   `base_height_l2` (0..5000) via `_update_reward_weights` (`common_step_counter // 24`), gain curriculum
   (starts at iteration 5000, `(it-5000)/5000`), in-place-rotation command resets (`>=1000`), plus the estimator
   and depth cadence (`% 5`). **Coordinator decision (round-4 item 15):** on a layout-expansion warm start the
   env-facing curriculum/schedule counters are RESET to 0 for the NEW arm-aware phase, implemented by
   `run.reset_iteration_counters_on_warm_start: true` (default; explicit flag/CLI
   `--reset-iteration-counters-on-warm-start/--no-...`): `common_step_counter` is set to 0 and the saved
   `terrain_levels` are not restored (fresh env terrain starts at 0), so the gain curriculum/reward schedules start
   from the beginning of the new phase. **Except the learning-rate schedule:** the absolute iteration/logging
   counter (`completed_iterations` -> `current_learning_iteration`) is kept (in this port the LR schedule is
   JEPLO's KL-adaptive schedule, not an iteration counter; on a layout change optimizers are fresh at the configured
   lr). Same-layout resume (`--resume-checkpoint` shapes match) is NOT a warm start and restores everything via
   `runner.load`. **Real v1 checkpoint fact (MEASURED):** `ckpt_model_16199.pt` has `completed_iterations=16200`,
   `iter=16199`, and a `curriculum_state`; with the default ABSOLUTE `max_total_iterations=17000` that leaves only
   800 iterations, so the train entry prints an `ITERATION PLAN` banner loudly and offers `--iterations N` = NEW
   iterations after the warm start (mutually exclusive with the absolute `--max-iterations`/`--max-total-iterations`).
4. **Behavioural caveat**: zero columns make the new inputs inert only at initialization; after training the policy
   can depend on arm inputs. The warm start therefore preserves the initial policy function on old-layout inputs
   (arm columns zero-weight) — it does not claim that the trained v1 policy's sensor estimator latent matches v2
   once the arm columns learn, nor that v1's deployed ONNX pair is replaced (the ONNX export is regenerated after
   training).
