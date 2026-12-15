# Locomotion v2 recipe: documented Phase 0 base + arm-aware extension decision

Status: **CPU prep only** (B0, track T1, session 18). Nothing here was trained, evaluated in a simulator, or
measured on a GPU by this task. Numbers are labelled MEASURED / INFERRED / NOT RUN per `outputs/s18_status/COMMON.md`.
Line references are to this worktree unless a file is gitignored (`third_party/`, run artifacts, `data/`); those are
noted as **local checkout** files.

## 1. What "the existing recipe" is (two different paths)

The repository contains two leg-policy paths, and they are not interchangeable:

- **Path A — adapted JEPLO** (`s12`): the authors' GPL-3.0 JEPLO CTS teacher/student stack
  (`third_party/jeplo/training`, local checkout; `docs/reports/jeplo_spike.md:4`), fine-tuned with the arm modelled
  as a randomised base payload. **This cannot run on the current image's Isaac Lab 3.0 stack** (evidence in §2.6).
- **Path B — Cerberus RSL-RL PPO velocity recipe** (`policy/locomotion`): Isaac Lab's stock Go2 velocity task
  extended with the Hwangbo push curriculum and the `go2` / `go2_arx5` platform registration. It runs on the current
  Isaac Sim 6.2 / Isaac Lab 3.0 image (MEASURED, `docs/reports/ga_retrain_and_gate_report.md:11-16,65-71`).

The task names "adapted-JEPLO" as the existing recipe to document, so §2 documents Path A item by item; §3 documents
Path B (the fallback recipe); §4 is the decision.

---

## 2. Path A — adapted-JEPLO training path

### 2.1 What it is and the command that runs it

- Environment stack: the image's Isaac Lab 3.0 (Python 3.12) does **not** accept the authors' out-of-package
  `Mid360RayCaster` subclass (`"Factory class Mid360RayCaster must be defined within the 'isaaclab' package"`) and
  `go2_parkour` excludes Python 3.12 (`requires-python <3.12`). The adapted run uses a separate persistent venv:
  Python 3.11, `isaaclab[isaacsim,all]==2.3.2.post1`, `torch==2.7.0` + `torchvision==0.22.0`, and the authors'
  `rsl_rl`, `lejepa`, `go2_parkour` installed editable — `scripts/host/s12b_jeplo_env.sh:2-8,40-61`; the same
  authors' stack is recorded in `docs/reports/jeplo_spike.md:8-12`.
- Environment setup command (runs inside the GPU container):
  `CERBERUS_GPUS=device=1 bash scripts/host/vm_container.sh 'bash scripts/host/s12b_jeplo_env.sh'` — from the usage
  comment at `scripts/host/s12b_jeplo_env.sh:11`.
- Training command (`s12b` continuation): `bash scripts/host/s12b_jeplo_train.sh`, which executes
  (`scripts/host/s12b_jeplo_train.sh:21-26`):

  ```bash
  "$VENV" /workspace/cerberus/scripts/host/jeplo_arm_payload_train.py \
      --payload-range 1.0 2.5 --run-name s12b_arm_payload \
      --num_envs 4096 --max-total-iterations 17000 \
      --student-env-ratio 0.25 --warmup-iters 0 0 --learning-rate 3e-4 \
      --resume-checkpoint /workspace/cerberus/third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/model_15000.pt
  ```

  (Defaults: `JEPLO_PAYLOAD_LO=1.0`, `JEPLO_PAYLOAD_HI=2.5`, `JEPLO_ITERS=2000`, `JEPLO_LR=3e-4`,
  `JEPLO_ENVS=4096`; `max-total-iterations = 15000 + ITERS` because `learn()` takes a total target —
  `scripts/host/s12b_jeplo_train.sh:3-10,12-26`.) Mid-run resume:
  `bash scripts/host/s12b_jeplo_resume.sh <checkpoint.pt> <max_total_iterations> [run_name]` —
  `scripts/host/s12b_jeplo_resume.sh:5-20`.
- Why a thin custom trainer: their `scripts/train.py` composes the cfg through Hydra before our code can touch it and
  importing their config module before `AppLauncher` fails, so `scripts/host/jeplo_arm_payload_train.py` instantiates
  `Go2LocoEnvCfg` directly, applies the payload events, and builds the same `OnPolicyRunnerTeacherCTS` —
  `scripts/host/jeplo_arm_payload_train.py:2-22,35,95-115,125-158`; their own task id is
  `Unitree-Go2-Locomotion` (`:35`).
- The **only** recipe change from the released JEPLO checkpoint is the arm payload on the authors' startup mass /
  CoM events (`scripts/host/s12b_jeplo_train.sh:4-6`; `policy/locomotion/core/arm_payload.py:179-257`):
  `apply_jeplo_payload_events` adds the sampled payload to the authors' base-mass event (`extend_authors_range=True`
  → author `(-2.0, +5.0)` becomes `(-2.0 + 1.0, 5.0 + 2.5) = (-1.0, +7.5)` kg) and sets the base CoM range to the
  mass-weighted mount shift plus `±(3 cm own + 3 cm author) = ±6 cm` jitter — pure arithmetic at
  `policy/locomotion/core/arm_payload.py:229-243`, called with payload `(1.0, 2.5)`, base mass `7.277 kg`, mount
  `(0, 0, 0.07) m` at `scripts/host/jeplo_arm_payload_train.py:57-63,101-108`. Everything else (env, reward, terrain,
  LiDAR, network, PPO) is the authors' (`scripts/host/s12b_jeplo_train.sh:4-6`;
  `scripts/host/jeplo_arm_payload_train.py:12-13`).
- Run evidence: the s12 Track B status records the adapted run resumed at `3e-4` from `model_15000.pt`, 4096 envs,
  their CTS schedule; the delivered export is adapted@16200 (`15000 + 700` iterations), with an earlier 15750
  checkpoint — `outputs/s12_status/b.md:52-70` (local/main-repo output file, harness-recorded). The ONNX pair is
  exported by the authors' own runner via `bash scripts/host/s12b_jeplo_export.sh <run> <ckpt>`
  (`scripts/host/s12b_jeplo_export.sh:19-25`), a drop-in for our adapter
  (`outputs/s12_status/b.md:90-93`; `plugins/jeplo/backend.py:9-19,75-96`).

### 2.2 Observation vector layout, action space, command space

**Per-step proprioception = 45 dims** (`third_party/jeplo/training/go2_parkour/go2_parkour/tasks/go2_loco_env.py`
**local checkout**, lines 611-623; also `docs/reports/jeplo_spike.md:13-15` and `plugins/jeplo/backend.py:15-17`):

| slice | term | raw → observation scale | dim |
|---|---|---|---|
| `[0:3]` | base angular velocity in body frame (`root_com_ang_vel_b`) | `* 0.25` | 3 |
| `[3:6]` | projected gravity (`projected_gravity_b`) | `* 1.0` | 3 |
| `[6:8]` | commanded linear velocity `vx, vy` | `* 2.0` | 2 |
| `[8:9]` | commanded yaw rate `wz` | `* 0.25` | 1 |
| `[9:21]` | joint positions minus default (`joint_pos - default_joint_pos`) | `* 1.0` | 12 |
| `[21:33]` | joint velocities | `* 0.05` | 12 |
| `[33:45]` | previous actions | `* 0.1` | 12 |

At training time uniform noise is added to the scaled buffer: `±0.05` on angular velocity and projected gravity,
`0` on commands, `±0.01` on joint pos/vel, `0` on actions (`go2_loco_env.py:624-635` **local checkout**).

**History and full observation** (`go2_loco_env.py:637-671` and `go2_loco_env_cfg.py:248-262` **local checkout**):
- `num_obs_hist = 10` frames, newest first (`obs_buffer = cat([noisy_now, obs_buffer[:, :-1, :]])`,
  `go2_loco_env.py:637-640`), flattened to **450 dims** `[0:450]` (`:645`; range at cfg `:258`).
- The training observation returned as `{"policy": obs_buf, "depth": depth_buf}` is **845 dims**:
  - `[0:450]` proprio history (10 × 45),
  - `[450:750]` 300-dim height scan / local ground heights (`go2_loco_env.py:647`; `obs_height_scan_dim = 300`,
    cfg `:254`),
  - `[750:800]` 50-dim privileged block: root CoM linear velocity (3), foot clearance (4), feet contact (4),
    terrain-flat one-hot (2), contact forces (19), applied torque (12), stiffness (1), damping (1), physics
    parameters (3), delta masses (1) (`go2_loco_env.py:648-658`; dims `obs_priv_dim = 50`, cfg `:255`),
  - `[800:845]` noise-free current 45-dim proprio for the critic (`go2_loco_env.py:660`;
    `obs_critic_proprio_dim = 45`, cfg `:256`; `observation_space` is the end of this range, cfg `:258-262`).
- Depth observation is returned separately: a `2 × 25 × 60` stack (`num_depth_stack = 2`, cfg `:249`; LiDAR
  `25 × 60`, 2 m range, 0.005 m noise, 5 % bottom dropout: `docs/reports/jeplo_spike.md:18-19`, `plugins/jeplo/backend.py:11-13`).
- **Deployed student actor inputs** (MEASURED shapes in our adapter contract, `plugins/jeplo/backend.py:11-13,90-95`):
  `policy.onnx`: `proprio_hist[1,450] + high_feat[1,512] -> actions[1,12]`;
  `sensor_estimator.onnx`: `prop_hist[1,450] + depth_stack[1,2,25,60] + hidden_in[1,512] -> feature[1,512],
  hidden_out[1,512], depth_latent[1,64], prop_hist_latent[1,32]`. `high_feat` (JEPA latent) is 512 dims
  (`jepa_estimator_sensor_ss.py:165,256-260` **local checkout**; `docs/reports/jeplo_spike.md:20-21`). The sensor
  estimator runs at 10 Hz (every 5 policy steps; `plugins/jeplo/backend.py:45,139`; `docs/reports/jeplo_spike.md:11-12`).

**Action space**: 12 leg joints, `JointPosition` targets:
`target = action * 0.25 + default_joint_pos + motor_zero_offset`, clipped to `(-100, 100)` —
`go2_loco_env.py:469-474` and cfg `:178-180` (**local checkout**; `plugins/jeplo/backend.py:43,157-160`). Joint
order is the 12-leg contract order (`go2_loco_env.py:62-75` **local checkout**; `plugins/jeplo/backend.py:33-37`).

**Command space** (training; `go2_loco_env.py:150-156,430-462,1047-1091` **local checkout**):
- Low `[0.5, 0.5, -2.0]`, high `[1.0, 1.0, 2.0]` for `(vx, vy, wz)`; nonzero sampling probabilities
  `[0.9, 0.75, 0.5]`; resampled every `4.0 s` (`cmd_resample_interval = (4.0, 4.0)`, cfg `:183`).
- Waypoint terrains: direction to goal in body frame × sampled speed, yaw rate clipped `±1.0 rad/s`
  (`:445-454`); stand still at the goal (`:456-459`); in-place rotation overrides linear velocity
  (`:461-462,517-535`).
- Capability envelope used by the planner for the adapted policy: `min_nonzero_speed 0.5 m/s`,
  `max_speed {vx 1.0, vy 0.0, wz 2.0}`, straight `[0.6, 0.9]`, tight `0.5`, drive yaw max `1.0`, in-place yaw max
  `2.0`, backward `[-1.0, -0.5]`, 50 Hz — `configs/capabilities/jeplo_adapted.yaml:4-13` (copied from the released
  policy; response `lag_s 0.1, gain_vx 0.9, gain_wz 0.85` are marked `source: assumed` at `:14-20`). Command rules
  (nonzero per-axis speed `>= 0.5 m/s`, hard-zero stop) are the JEPLO training-envelope rules from
  `outputs/s18_status/COMMON.md`.

### 2.3 Reward terms and weights (Path A, adapted JEPLO)

Authors' `RewardCfg` (`go2_loco_env_cfg.py:130-155` **local checkout**); per-step reward is
`sum(weight * rate * step_dt)` and two weights are linearly scheduled by `iteration = common_step_counter // 24`
(`go2_loco_env.py:694-780` **local checkout**):

| term | weight | note |
|---|---|---|
| `track_lin_vel_xy_exp` | `+2.0` | exp(-error/0.5²) on commanded xy velocity (`go2_loco_rewards.py:36-39`) |
| `track_ang_vel_z_exp` | `+1.0` | exp(-error/0.5²) on yaw rate (`go2_loco_rewards.py:42-44`) |
| `lin_vel_z_l2` | `-2.0 → 0.0` over iters 0→1500 | schedule (`go2_loco_env_cfg.py:136-139`) |
| `ang_vel_xy_l2` | `-0.05` | |
| `joint_acc_l2` | `-1.0e-7` | |
| `joint_power` | `-2.0e-5` | |
| `joint_torques_l2` | `-1.0e-4` | |
| `base_height_l2` | `-1.0 → -10.0` over iters 0→5000 | target height `0.38 m` (`:133,144-147`), masked on gap terrain (`go2_loco_env.py:719-720`) |
| `action_rate_l2` | `-0.01` | |
| `action_smoothness_l2` | `-0.01` | masked first two steps (`go2_loco_rewards.py:47-57`) |
| `undesired_contacts` | `-1.0` | force threshold `5.0 N` (`:150-151`; `go2_loco_rewards.py:80-82`) |
| `joint_pos_limits` | `-2.0` | soft-limit violation (`go2_loco_env.py:702-707,731`) |
| `feet_regulation` | `-0.05` | foot horizontal speed near ground (`go2_loco_rewards.py:85-101`) |
| `hip_pos_penalty_l1` | `-0.05` | deviation from default hip pose (`go2_loco_rewards.py:104-113`) |
| `joint_pos_penalty_l1` | `-0.01` | deviation from default thigh/calf pose (`go2_loco_rewards.py:116-129`) |

### 2.4 Network architecture and whether the first layer accepts extra input columns

- Teacher / critic actor-critic: `ActorCriticTeacher` (`actor_critic_teacher.py:31-109` **local checkout**)
  builds `ActorCritic` with actor input `45 + 64 + 64 + 64 = 237` and next layer `512`
  (`actor_critic_teacher.py:64-82`; `actor_critic.py:38-50`); the three encoders are `450→256→128→64`,
  `300→256→128→64`, `50→256→128→64`, ELU hidden with Tanh head (`actor_critic_teacher.py:84-109`).
  Actor and critic hidden dims are `[512, 256, 128]` with ELU (`go2_loco_ppo_cfg.py:36-38`).
- Student CTS encoder (`actor_critic_teacher_cts.py:20-92` **local checkout**): high-feature branch
  `512→512→256→128` (SiLU), proprio branch `450→512→256→128` (SiLU), fusion `128+128=256→512→256`,
  three `256→64` Tanh heads = 192-dim student latent. Deployed actor observation = current 45 proprio + 192 latent
  = 237 (`actor_critic_teacher_cts.py:151-161`); deployed `policy.onnx` wraps `student_encoder` +
  `actor` with inputs `proprio_hist[1,450]` and `high_feat[1,512]`, output 12 actions
  (`on_policy_runner_teacher_cts.py:944-975` **local checkout**).
- **Can the first layer accept extra input columns?** Structurally **yes, by replacing/widening the input layer**:
  the actor is a plain `nn.Sequential(nn.Linear(input_dim, 512), ELU, ...)` (`actor_critic.py:41-50` **local
  checkout**; dimensions come from `num_actor_obs` at `actor_critic_teacher.py:69`), and the student proprio
  encoder is a plain `_build_mlp(input_dim=450, ...)` (`actor_critic_teacher_cts.py:46-50,60-68`). Appending
  arm joint positions + velocities (6+6) and the 5-D DCPC message per frame would change the student proprio frame
  45→62 (history 620) and actor input 237→254; loading the adapted checkpoint into the widened layers and
  zero-initialising the new input columns is **INFERRED** (not run on a GPU) and would also require widening the
  sensor estimator's `prop_hist` input (`on_policy_runner_teacher_cts.py:151-163`). It is **not** a drop-in.

### 2.5 How the checkpoint is stored and loaded (Path A)

- Stored: `OnPolicyRunnerTeacherCTS.save` writes `model_<iter>.pt` via `torch.save` with keys
  `model_state_dict` (`alg.policy.state_dict()`), `optimizer_state_dict`,
  `student_encoder_optimizer_state_dict`, `estimator_state_dict`, `estimator_optimizer_state_dict`, `iter`
  (zero-based last completed), `completed_iterations`, `curriculum_state`, `tot_timesteps`, `infos`
  (`on_policy_runner_teacher_cts.py:559-584` **local checkout**). `_save_checkpoint_and_export` also writes
  `exported/policy.onnx`, `exported/sensor_estimator.onnx` and `exported/test_cases/`
  (`:504-557,932-1035` **local checkout**; `docs/reports/jeplo_spike.md:20-21`).
- Loaded: `OnPolicyRunnerTeacherCTS.load` uses `torch.load(path, weights_only=False)`, detects a CTS checkpoint
  from `student_encoder_optimizer_state_dict` or `student_encoder.*` keys, calls `load_state_dict`,
  restores optimizers/estimator/curriculum and `current_learning_iteration`
  (`on_policy_runner_teacher_cts.py:586-640` **local checkout**); `jeplo_arm_payload_train.py:144-158` calls
  `runner.load(...)` and then `runner.learn(remaining)`.
- Deployed form is the ONNX pair (`plugins/jeplo/backend.py:75-96`), loaded with onnxruntime; the adapted pair is
  copied from the run's `exported/` by `scripts/host/s12b_jeplo_export.sh:19-25`.

### 2.6 Does Path A run on the current image (Isaac Sim 6.2 / Isaac Lab 3.0)?

**No — not on the current stack.** Evidence (MEASURED, recorded in session 12):
- `docs/gpu_validation_s17.md:3-4` identifies the current image as Isaac Sim 6.2 / Isaac Lab 3.0
  (`kevinkyawthiha/cerberus-remote-v6:v6-ga`); `docs/reports/ga_retrain_and_gate_report.md:11` records the
  same stack (Sim 6.2.0, Lab `v3.0.0` `e3f7d9ff`, rsl-rl 5.5.1, Python 3.12.14).
- `scripts/host/s12b_jeplo_env.sh:2-8` records that the image's Isaac Lab 3.0 (Python 3.12) refuses the authors'
  out-of-package `Mid360RayCaster` and `go2_parkour` requires Python `<3.12`; the authors' stack needs a separate
  persistent Python 3.11 venv with `isaaclab[isaacsim,all]==2.3.2.post1` + `torch 2.7.0`
  (`scripts/host/s12b_jeplo_env.sh:7-8,40-61`; also `docs/reports/jeplo_spike.md:9-12`;
  `outputs/s12_status/b.md:101-104`).
- Therefore the adapted-JEPLO recipe is **NOT RUN** on the current Sim 6.2 / Lab 3.0 stack; it only ever ran in the
  separately provisioned 2.3.2.post1 venv (`scripts/host/s12b_jeplo_env.sh:8,13-16`). The fused 20-joint body is
  also rejected by the authors' env (their env asserts 12 leg joints), which is why the arm is modelled as a
  payload (`outputs/s12_status/b.md:101-104`; `docs/reports/arm_bringup.md:17-24`).

---

## 3. Path B — Cerberus RSL-RL PPO velocity recipe (the repo's Phase 0 fallback recipe)

This is the existing Isaac Lab 3.0 recipe the repo already runs; it is what the FALLBACK in §4 extends.

### 3.1 Training path and command

- Entry script: `policy/locomotion/train.py` (thin wrapper over Isaac Lab's canonical RSL-RL `train.py`, lines
  1-20; it registers `policy.locomotion` tasks at line 116, resolves `--platform/--terrain` at line 129, builds the
  runner at lines 201-216, dumps configs at lines 218-219 and trains at line 221).
- Platforms: `GO2` (`policy/locomotion/core/platforms/go2/platform.py:28-43`) and `GO2_ARX5`
  (`policy/locomotion/core/platforms/go2_arx5/platform.py:16-32`); task ids are
  `Isaac-Velocity-{Flat,Rough}-Unitree-Go2[-Arx5]-Cerberus[-Play]-v0` (`go2/platform.py:30-35`;
  `go2_arx5/platform.py:18-21`). Registration happens in `policy/locomotion/core/platforms/registry.py:63-88`;
  the `go2_arx5` env is `policy/locomotion/core/platforms/go2_arx5/env_cfg.py:110-145` and pins the 12 leg joints
  by name (`:41-44,53-61,72-83`) so the fused 20-DoF body keeps the same 12-D action / 235-D observation as v1
  (`docs/reports/arm_bringup.md:17-34`).
- GPU launch wrapper: `scripts/host/train_arm_retrain.sh` (starts the artifact-based relaunch loop, lines 47-73;
  invokes `kit_retry.sh -- <isaaclab.sh -p> policy/locomotion/train.py --platform <platform> --terrain rough
  --num_envs 4096 --max_iterations 1500 --seed 42 --logger tensorboard --headless --run_name <name>` at lines
  65-69). `scripts/host/s12b_ppo.sh:14-30` wraps it for the legs-only `go2` variant (`--platform go2
  --arm-payload 1.2 2.2`); the fused `go2_arx5` variant is the default `CERBERUS_PLATFORM=go2_arx5` at
  `train_arm_retrain.sh:19` and is also invoked directly in `scripts/host/s12b_b3_probe.sh:17`.
- Run evidence on the current stack (MEASURED): the GA retrain (`go2`, `Isaac-Velocity-Rough-Unitree-Go2-Cerberus-v0`,
  1500 iters, 4096 envs, seed 42) finished in 4009.2 s (66m54s) on Sim 6.2 / Lab 3.0 / rsl-rl 5.5.1 —
  `docs/reports/ga_retrain_and_gate_report.md:11-16,65-71`; the `go2_arx5` platform was retrained on the GA stack
  in 1500 iters / 4096 envs / seed 42 / 3109 s — `docs/reports/session2/session_state.md:11-12` and
  `docs/reports/arm_bringup.md:13-15` (old session-2 record; MEASURED then). Session 17's GPU validation confirms the
  same image `v6-ga` and the candidate checkpoint path `docs/gpu_validation_s17.md:3-4,165-167`.

### 3.2 Observation, action, commands (Path B, v1 — 235 D)

Source of truth: the GA retrain's dumped `params/env.yaml` (local run artifact, main repo:
`policy/locomotion/checkpoints/unitree_go2_rough/2026-11-07_07-29-40/params/env.yaml`, gitignored) and the contract
table in `docs/reports/phase0_ga_parity.md:36-43`.

- **Observation layout, order, dims (`history_length: null` = no history in v1)**:

| idx | term | func | dim | scale / noise / clip |
|---|---|---|---|---|
| `[0:3]` | `base_lin_vel` | `isaaclab.envs.mdp.observations:base_lin_vel` | 3 | scale null; uniform noise ±0.1 |
| `[3:6]` | `base_ang_vel` | `...:base_ang_vel` | 3 | scale null; noise ±0.2 |
| `[6:9]` | `projected_gravity` | `...:projected_gravity` | 3 | scale null; noise ±0.05 |
| `[9:12]` | `velocity_commands` | `...:generated_commands` (`base_velocity`) | 3 | no noise |
| `[12:24]` | `joint_pos` | `...:joint_pos_rel` | 12 | noise ±0.01 |
| `[24:36]` | `joint_vel` | `...:joint_vel_rel` | 12 | noise ±1.5 |
| `[36:48]` | `actions` | `...:last_action` | 12 | no noise |
| `[48:235]` | `height_scan` | `...:height_scan` | 187 | noise ±0.1, clip `[-1, 1]`; 17×11 grid (size 1.6×1.0 m / res 0.1 m), offset z=20 m, yaw-aligned |

  Total = 235 (matches `docs/reports/phase0_ga_parity.md:36-37` and the env.yaml `pattern_cfg` size/resolution
  `:388-399`, sensor offset `:379-383`). `joint_pos`/`joint_vel` are the 12 leg joints by name in contract order
  (`go2_arx5/env_cfg.py:41-44,53-61,72-83`; `docs/reports/phase0_ga_parity.md:35-41`).
- **Action space**: 12-D `JointPositionAction`, `scale: 0.25`, `offset: 0.0`, `use_default_offset: true`
  (env.yaml artifact `:844-853`; `docs/reports/phase0_ga_parity.md:38`). On `go2_arx5` the action joint names are
  pinned to the contract leg order and arm joints are excluded (`go2_arx5/env_cfg.py:41-44,72-74`).
- **Commands**: `UniformVelocityCommand`, resampling every `(10.0, 10.0) s`, ranges `lin_vel_x (-1, 1)`,
  `lin_vel_y (-1, 1)`, `ang_vel_z (-1, 1)`, `heading (-π, π)`, `heading_command: true`,
  `heading_control_stiffness: 0.5`, `rel_standing_envs: 0.02`, `rel_heading_envs: 1.0` (env.yaml artifact
  `:1337-1363`; `docs/reports/phase0_ga_parity.md:40`). Control rate: sim dt 0.005 s, decimation 4 → 0.02 s
  (50 Hz) (`docs/reports/phase0_ga_parity.md:41`).

### 3.3 Rewards (Path B, v1 — stock Lab 3.0 Go2 rough + Cerberus push)

From the GA retrain env.yaml artifact `:1181-1280` (local, gitignored; values are the Lab 3.0 defaults inherited
unchanged — `policy/locomotion/core/platforms/go2/env_cfg.py:1-6`):

| reward term | weight | params |
|---|---|---|
| `track_lin_vel_xy_exp` | `1.5` | `command_name: base_velocity`, `std: 0.5` |
| `track_ang_vel_z_exp` | `0.75` | `std: 0.5` |
| `lin_vel_z_l2` | `-2.0` | — |
| `ang_vel_xy_l2` | `-0.05` | — |
| `joint_torques_l2` (`dof_torques_l2`) | `-0.0002` | — |
| `joint_acc_l2` (`dof_acc_l2`) | `-2.5e-7` | — |
| `action_rate_l2` | `-0.005` | — |
| `feet_air_time` | `0.01` | `body_names: .*_foot`, `threshold: 0.5` |
| `flat_orientation_l2` | `0.0` | — |
| `joint_pos_limits` (`dof_pos_limits`) | `0.0` | — |
| `base_height_l2` | `-30.0` | `target_height: 0.4` |

Added by Cerberus on top of the stock task (`go2/env_cfg.py:27-38,79-90`):
- Push disturbance EventTerm `policy.locomotion.core.push_impulse_event:apply_push_impulse` + per-step clearer
  `clear_expired_push_impulses`, peak force `120.0 N`, peak torque `18.0 Nm` on body `base`
  (`go2/platform.py:38-40`, `go2_arx5/platform.py:26-30`; `push_disturbance_cfg.py:52-93`), impulse duration
  `0.2 s` (`push_disturbance_cfg.py:41-49`), sparse interval `(8.0, 12.0) s`, dense `(5.0, 7.0) s`, interval
  saturation `k_c = 0.5` (`push_disturbance_cfg.py:28-39`).
- Curriculum `push_disturbance_curriculum`: Hwangbo `k_{j+1}=k_j^{k_d}` with `K0=0.3`, `KD=0.997`, updated once
  per training iteration of `NUM_STEPS_PER_ENV=24` (`curriculum.py:16-23,70-99`); force/torque ranges symmetric
  `(-peak*k_c, +peak*k_c)` including z (`curriculum.py:76-86; REFERENCES.md:222-247`).
- Terrain curriculum `terrain_levels_vel` + diagnostic `terrain_level_max`, `terrain_level_frac_at_max`
  (`go2/env_cfg.py:110-120`; env.yaml artifact `:1315-1336`); stairs sub-terrain rescale `0.5×` to
  `(0.025, 0.115)` (`go2/env_cfg.py:103-108`, `go2/platform.py:41`, `REFERENCES.md:249-296`).

### 3.4 Network (Path B, v1) and first-layer width

- Actor and critic are both `MLPModel` with hidden dims `[512, 256, 128]`, activation `elu`, no observation
  normalization (`params/agent.yaml` artifact lines `24-42`; `docs/reports/phase0_ga_parity.md:43`;
  `docs/reports/ga_retrain_and_gate_report.md:93-97`: `235→512→256→128→12 ELU`). Distribution:
  `GaussianDistribution`, `init_std: 1.0`, scalar std (`agent.yaml` artifact lines `29-41`).
- **Extra input columns**: the first consumer is a plain linear layer (`235 → 512`), so structurally it can be
  widened to accept extra columns by replacing the first `nn.Linear(235, 512)` with `nn.Linear(235+17, 512)` and
  zero-initialising the new columns (INFERRED trick, not implemented or tested here). In this task's decision the
  v2 policy is built from scratch anyway (§4), and its observation is history-stacked, so no warm-start is claimed.
- PPO hyperparameters on Path B v1: `num_steps_per_env 24`, `max_iterations 1500`, `num_learning_epochs 5`,
  `num_mini_batches 4`, `learning_rate 0.001` (adaptive, `desired_kl 0.01`), `gamma 0.99`, `lam 0.95`,
  `clip_param 0.2`, `entropy_coef 0.01`, `max_grad_norm 1.0`, `value_loss_coef 1.0`
  (`params/agent.yaml` artifact / `ga_retrain_and_gate_report.md:67-71`). v2 changes these to QuadArm-VLA
  settings in `policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`.

### 3.5 Checkpoint storage and loading (Path B, v1)

- Training run dirs live under `policy/locomotion/checkpoints/<experiment_name>/<timestamp>[_<run_name>]/`
  (`policy/locomotion/core/script_utils.py:15-31`); periodic `model_<iter>.pt` (iterations are 0-based, 1500
  iterations end at `model_1499.pt`; `scripts/host/train_arm_retrain.sh:38-45`) plus `model_best_<easy|medium|hard>.pt`
  from `BestCheckpointOnPolicyRunner` (`policy/locomotion/core/best_checkpoint_runner.py:25-73`).
- rsl-rl 5.5.1 on the current image stores the **split format** (`actor_state_dict` + `critic_state_dict`, or
  `student_state_dict` + `teacher_state_dict`); legacy rsl-rl 3.x `model_state_dict` is rejected with
  `CheckpointFormatError` (`common/cerberus_compat/rsl_rl_compat.py:1-6,24-30,259-304`;
  `docs/reports/phase0_ga_parity.md:17-30`). `train.py:212-216` asserts `check_checkpoint_format(resume_path)`
  then `runner.load(resume_path)`; `play.py:168-184` does the same and exports `policy.pt`/`policy.onnx` into
  `<run>/exported/` via `rsl_rl_compat.export_policy` (`rsl_rl_compat.py:238-251`).
- Named candidates use a sidecar `.meta.json` built by `policy/locomotion/core/checkpoint_meta.py:29-43,167-200`
  (required fields `checkpoint, git_hash, task_id, physics_backend, iterations, seed, num_envs, config_hash,
  wall_clock_s, final_reward`), written by `scripts/finalize_ga_checkpoint.py:220-249` (copy `.pt`, export ONNX,
  write meta; refuses to overwrite). Deployed eval can also load the ONNX (fixed batch 1, no observation
  normaliser; `docs/reports/phase0_ga_parity.md:25-28`). `go2_arx5` checkpoints use the distinct task ids so an arm
  policy can never be confused with a legs-only one (`go2_arx5/platform.py:1-5`).

### 3.6 Does Path B run on the current image?

**Yes (MEASURED).** The GA retrain ran the exact same `policy/locomotion/train.py` + Go2 velocity recipe on
Sim 6.2 / Lab 3.0 / rsl-rl 5.5.1, 4096 envs × 1500 iters, in 4009.2 s, with a 64-env 8-iter smoke pass
(`docs/reports/ga_retrain_and_gate_report.md:11-16,65-71`), and the parity contract check passed
(`docs/reports/phase0_ga_parity.md:32-45`). The `go2_arx5` platform is registered and retrained on the same GA
stack (1500 iters, 4096 envs, seed 42, 3109 s; `docs/reports/session2/session_state.md:11-12`,
`docs/reports/arm_bringup.md:13-15`); host `v6-ga` is the image in `docs/gpu_validation_s17.md:3-4`. The remaining
open item for the fused retrain on this stack is the `CERBERUS_ARM_EVENTS` switch (the per-episode arm offset event
was a torch index bug; workaround `CERBERUS_ARM_EVENTS=0` trains at 4096 envs —
`outputs/s12_status/b.md:75-88`; `docs/reports/arm_bringup.md:49-53`; `go2_arx5/env_cfg.py:86-91`).

---

## 4. DECISION: FALLBACK (Isaac Lab RSL-RL PPO velocity recipe + QuadArm-VLA/HIT settings)

**Rule applied:** PRIMARY = extend the existing (adapted-JEPLO) recipe and warm-start from the adapted checkpoint;
FALLBACK only if the existing recipe cannot run on the current image (Isaac Sim 6.2 / Lab 3.0).

**Evidence:** §2.6. The adapted-JEPLO recipe cannot run on the current image's Lab 3.0 / Python 3.12 stack; it
requires a separate Python 3.11 / `isaaclab==2.3.2.post1` venv (MEASURED in s12, `scripts/host/s12b_jeplo_env.sh:2-8,40-61`;
`docs/reports/jeplo_spike.md:8-12`). Path B (the repo's own RSL-RL PPO velocity recipe) is MEASURED to run on the
current image (§3.6). The evidence is sufficient, so FALLBACK is chosen.

**What the fallback means (logged so later work cannot silently claim otherwise):**
1. v2 (arm-aware manipulation leg policy) is trained with the Isaac Lab RSL-RL PPO velocity recipe
   (`policy/locomotion` PPO path) + the QuadArm-VLA Appendix D hyperparameters and HIT arm-aware settings recorded
   in `policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`: **4096 envs, 24 steps/update, 3000 updates,
   lr `3e-4 → 1e-6`, 5-step history, MLP `512/256/128` ELU** (source: QuadArm-VLA App. D / COMMON.md) and the HIT
   constants `rho_critical 0.10, rho_soft 0.20, kappa 0.3, lambda 0.15`. **HIT penalty: FORM INFERRED, values
   HIT-published; confirm against the paper (arXiv 2612.16279) before training** — the exact functional form is
   not in the repo; `rewards.py` implements the simplest monotone graded smoothstep consistent with those values.
2. Observation = the existing 235-D v1 observation (same terms/order, §3.2) **with** per frame the appended
   17-D arm block: arm joint positions (6) + arm joint velocities (6) + 5-D DCPC message (EE-goal-minus-current-EE
   position (3), its norm (1), Yoshikawa manipulability of the arm Jacobian (1)), history 5 → planned total
   `252 × 5 = 1260` dims (documented in the config; **NOT RUN** in a simulator). The 5-D message and arm block
   are produced by `policy/locomotion/tasks/arm_aware_v2/{arm_kinematics,dcpc,rewards}.py` (CPU-tested only).
3. **Two leg policies, not one whole-stack policy.** Navigation (arm-stowed **v1** policy, 235-D observation,
   existing checkpoints) and manipulation (**v2** arm-aware policy) are **different leg policies**, switched at
   skill boundaries with **zero velocity** (hard stop). Never claim one learned whole-stack policy for both.
4. **No warm-start from the adapted-JEPLO checkpoint** (it is a different architecture/Obs stack and cannot be
   loaded into the Lab 3.0 PPO runner); the v2 PPO policy is initialised **from scratch**. A zero-init-column
   warm-start from that checkpoint remains an INFERRED trick that this fallback does not use.
5. **GPU smoke must check (before any long training, per COMMON.md / runbook):**
   - the v2 task/environment builds on Sim 6.2 / Lab 3.0 with `CERBERUS_ARM_EVENTS` handled (0 or the name-resolved
     fix), 12-D leg-only action, and the nominal 1260-D observation layout (histories newest-first, arm block
     slices match `arm_kinematics`/`dcpc` output shapes);
   - arm joint names resolve by name on the fused 20-DoF body (not by position) and the arm stays held by PD;
   - one 3-iteration smoke writes a checkpoint and a reward curve without NaN/assert;
   - throughput measurement (5 min) before Box B, so the 3000-update schedule is shortened to the runbook cap.
6. Fail branch: if the arm-aware v2 evaluation fails the gate, ship and label the **"arm-blind base"** (v1
   arm-stowed policy), not a v2 claim.

---

## 5. Honesty summary for this document

| claim | label | evidence |
|---|---|---|
| adapted-JEPLO recipe files/lines (§2.1-2.5) | MEASURED (source inspection) | local checkout / scripts cited above |
| adapted-JEPLO cannot run on Lab 3.0 / Python 3.12 | MEASURED (s12 log/doc) | `s12b_jeplo_env.sh:2-8`; `jeplo_spike.md:9-12` |
| adapted-JEPLO adapted checkpoint 15000→16200 | MEASURED (s12 run record) | `outputs/s12_status/b.md:52-70` |
| Path B runs on Sim 6.2 / Lab 3.0 | MEASURED | `ga_retrain_and_gate_report.md:11-16,65-71`; `phase0_ga_parity.md:32-45` |
| Path B rewards/obs values | MEASURED from dumped run env.yaml (main-repo local artifact) | `.../params/env.yaml` lines cited; parity table |
| zero-init new first-layer columns warm-start | INFERRED, NOT RUN | not implemented/run by this task |
| v2 training / evaluation / throughput | NOT RUN | CPU prep only; configs and runbook only |
