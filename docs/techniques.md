# Techniques and licences

Scope: one row per technique source listed in the S18 COMMON context, plus the glue that is ours.
Licence values are copied from COMMON.md where it states one; otherwise the cell says **not checked**
(not verified by this track). No third-party code was copied into the repo by this track.

## Technique sources

| component | source | how used | licence | status |
|---|---|---|---|---|
| Sim / env / PPO stack | Isaac Lab 3.0 (pinned with Isaac Sim 6.2.0, Arena 0.4.0) | dependency / pinned stack | BSD-3-Clause (Isaac Lab headers, per COMMON.md) | pinned; this track runs CPU tests only, GPU/sim **NOT RUN** |
| PPO training | RSL-RL, arXiv 2509.10771 | dependency (PPO teacher/student training) | not checked | NOT RUN (other track) |
| Arm-aware leg policy observations/rewards | HIT, arXiv 2612.16279 | design spec for the 5-D arm-to-base message (residual EE displacement 3, norm 1, manipulability 1) and graded manipulability reward (H=10, rho_critical 0.10, rho_soft 0.20, kappa 0.3, lambda 0.15) | not checked | NOT RUN (leg track) |
| Manipulation hyperparams / arm-motion sampling / reward table | QuadArm-VLA, arXiv 2611.40244 Appendix D | design reference for hyperparams, arm-motion sampling and reward weights; joint ranges are not copied blindly (check ARX5 limits) | not checked | reference; NOT RUN |
| Whole-body visual design reference | Visual Whole-Body Control, arXiv 2403.16967 / Ericonaldo/visual_wholebody | read-only design reference (Isaac Gym only, no code copied) | CC BY-NC 4.0 (per COMMON.md) | reference only; NOT RUN |
| Legged manipulation design reference | aCodeDog/legged-robots-manipulation | read-only design reference (no code copied) | BSD-3-Clause (per setup.py, per COMMON.md) | reference only; NOT RUN |
| Articulated-object RL teacher | Isaac Lab `Isaac-Open-Drawer-Franka-v0` cabinet env | design reference / task template; presence checked against the pinned 3.0 release not done by this track | BSD-3-Clause (Isaac Lab headers, per COMMON.md) | **MEASURED** on Box G (S19 C3 recipe = Lab cabinet recipe + ARX5 actuator velocity limit 0.3 rad/s): 184/256 deterministic (0.719, Wilson 0.661-0.770; >=33% held 1 s, closed start, model_98; base pinned, single Lab cabinet, single seed; stopped at 110 of Lab's 400 reference iterations); 29/50 camera harness (0.58, 0.442-0.706); **Box K S20** continued to 400 iterations (single seed): it200 256/256, **it300 256/256 = 1.0 (Wilson 0.985-1.0; >=0.90 target MET, pinned base, closed start, seed 42, one Lab cabinet)**, it400 1/256 = 0.004 (0.001-0.022; late collapse, mean reward 36 at it350, -284 at it399); pinned-trained teacher free base 3/256 = 0.012 (0.004-0.034; 0 falls/256; base-velocity dims held at 0) |
| Articulated-object rewards / resets / physical ranges | DoorMan, arXiv 2512.01061 | design reference: stage-conditioned rewards, staged-reset buffer rolling 100 snapshots/stage, physical ranges Table 3 | not checked | NOT RUN; Table 3 ranges **not known** to this track (art track fills `ranges: TODO_FROM_AUDIT`) |
| Hook + zero handle friction | ETH, arXiv 2409.04882 | design reference only; use only if audit shows the gripper cannot hold the handle | not checked | NOT RUN |
| Open-success threshold | OpenHEART, arXiv 2603.05830 | dependency on its openness definition: open success = target joint >= 33% of range (also 75% secondary metric) | not checked | pre-registered in `articulated_open/skill.yaml`; skill predicate tested on CPU synthetic trajectories (**MEASURED** CPU), real env run **NOT RUN** |
| Open-success threshold | Arena openness threshold | design reference for open-success semantics | not checked | reference; NOT RUN |
| Teacher -> student distillation | RSL-RL `Distillation` / `StudentTeacher` (`isaaclab_rl.rsl_rl.distillation_cfg`), DAgger-style BC | dependency / template for distillation config | RSL-RL licence not checked | NOT RUN (other track); **Box K S20** BC student from it300 teacher rollouts (200 eps): pinned 14/50 = 0.28 (0.175-0.417), free 19/50 = 0.38 (0.259-0.518); DAgger-style distillation next |
| Imitation-learning algorithms | LeRobot (ACT, Diffusion Policy, VQ-BeT, pi0, SmolVLA, LeRobotDataset), thin adapters over `lerobot-train` | dependency / adapter target; no homemade training loops | not checked | **MEASURED** (LeRobot 0.7.1, Box G, single seed): pick_place ACT vision 13/50 (0.26, 0.159-0.396), ACT privileged 22/50 (0.44, 0.312-0.577), drawer ACT vision 25/50 (0.50, 0.366-0.634); DP / VQ-BeT / pi0 / SmolVLA / GR00T **NOT RUN**; **Box K S20** drawer: S19 student free base + v2 legs 42/50 = 0.84 (0.715-0.917; no-fall 50/50), NEW it300-rollout student pinned 14/50 = 0.28 (0.175-0.417) / free 19/50 = 0.38 (0.259-0.518); pick-place D2 replay 20/20, D1 0/5 at 5k, D1b J2 3/5 at 20k, ACT temporal ensembling J2 0/50 |
| Vision imitation-learning training | LeRobot 0.7.1 (PyPI wheel `lerobot-0.7.1-py3-none-any.whl`; ACT / Diffusion Policy / LeRobotDataset) | dependency + config defaults source for the four S19 IL configs; thin eval wrapper in `policy/manipulation/eval/policy_loader.py`; no homemade training loop | not checked | **MEASURED**: CPU 2-step parity (ACT vision, ACT privileged, DP vision) plus GPU closed-loop evals on Box G — pick_place ACT vision 13/50 (0.26, 0.159-0.396) and ACT privileged 22/50 (0.44, 0.312-0.577), weak, scripted 100 demos, 100k steps, single seed, expert 20/20 on first 20 seeds; S20 diagnosis: learned eval path lacked the 10-step pre-settle hold (`outputs/s20_status/il/status.md`); drawer ACT vision 25/50 at 100k (0.50, 0.366-0.634; rl_teacher 200 demos, base pinned, single Lab cabinet, single seed); DP/GR00T/randomization **NOT RUN**; **Box K S20**: S19 student free 42/50 = 0.84 (0.715-0.917) no-fall 50/50; NEW student from it300 rollouts (200 eps, libx264) pinned 14/50 = 0.28 (0.175-0.417) / free 19/50 = 0.38 (0.259-0.518), high run-to-run variation, >=0.85 target NOT met; DAgger-style distillation next; ACT temporal ensembling J2 0/50 not adopted; D2 replay 20/20, D1 0/5 at 5k, D1b J2 3/5 at 20k |
| Video dataset encoding (LeRobot v3) | ffmpeg CLI (libsvtav1 default / libx264 / mpeg4) invoked by `policy/manipulation/datasets/vision_dataset.py`; LeRobot v3.0 layout (`meta/info.json`, `data/chunk-*/file-*.parquet`, `videos/<key>/chunk-*/file-*.mp4`) | direct pyarrow writer + streaming ffmpeg stdin pipes for wrist/global RGB video columns; host ffmpeg is the system tool on the box; falls back to the imageio-ffmpeg static binary when system ffmpeg is absent (container) | ffmpeg/FFmpeg licence not checked; LeRobot licence not checked | **MEASURED**: synthetic 3-episode HDF5 plus real 200-episode HDF5 -> LeRobot v3.0 conversion on Box G (`outputs/s19_status/il/conversion_report_privileged.json`, 48,138 frames); drawer camera rollouts converted (`outputs/s19_status/il/drawer_status.md`); **Box K S20**: drawer teacher rollouts (200 eps) converted with libx264 because the container ffmpeg lacks libsvtav1 (library default libsvtav1) |
| Plain BC fallback | Isaac Lab robomimic workflow (if present), else ACT chunk_size=1 (labelled) | dependency if present | not checked (Isaac Lab headers BSD-3-Clause per COMMON.md; robomimic licence not checked) | NOT RUN (robomimic); S18 state-only ACT chunk1 stand-in n100 0/20 is superseded |
| VLA fine-tuning | Isaac-GR00T branch n1.6-release (pin what Arena 0.4.0 documents); needs LeRobot v2 layout | dependency / pinned branch | NVIDIA licences not checked | NOT RUN (other track) |
| Scripted demo generation | Existing scripted pick (`scripts/scene_pick_place.py` + `policy/manipulation/go2_arx5_stack`) | in-repo expert/data source (scripted, never a learned arm) | project code | **MEASURED**: S19 pick_place scripted expert 20/20 on first 20 seeds after the pre-settle fix (4/50 before; 205/205 strict demos collected earlier); older 3/3 pick is history |
| Mimic demo generation | Isaac Lab Mimic | dependency / demo generation | BSD-3-Clause (Isaac Lab headers, per COMMON.md) | NOT RUN by this track; older-stack numbers (7/7 annotated, 20/20 generated) belong to an older stack |
| HDF5 -> LeRobot conversion | Arena `convert_hdf5_to_lerobot.py` | primary converter; thin wrapper owned by another track; own adapter only for gaps | not checked for the Arena code/converter; COMMON.md states Arena kitchens Apache-2.0 | NOT RUN (other track) |
| Physics / visual randomization | Isaac Lab events (physics) + Replicator (visual), profiles off/light/full | dependency / design for `common/cerberus_worlds/randomization/{off,light,full}.yaml` | Isaac Lab BSD-3-Clause (headers, per COMMON.md); Replicator licence not checked | NOT RUN; profile files owned by another track |

## What is ours (glue only)

The following items are integration glue defined by the S18 plan, not third-party techniques. In
each case the honest search statement is recorded; **no web or literature search was performed by
this track** for these items, so they say "not searched by the agent, planner decision".

### Skill spec + registry

`policy/manipulation/skills/registry.py` plus the `_template/`, `pick_place/` and
`articulated_open/` packages define a validated YAML skill spec, explicit name registration (no
silent default) and pre-registered pure-numpy predicates. What was searched / why nothing fit: not
searched by the agent, planner decision — the format is a small local wrapper needed to freeze
predicates before data; the registration style was copied from the existing local
`common/cerberus_policies/registry.py` pattern (not external code).

### Interface adapters

`policy/interfaces/ee_pose_base_vel.py` and `policy/interfaces/structured_arm_rollpitch.py` (with
shared `base.py`, `arx5_kinematics.py`, and `configs/interfaces/*.yaml`) translate the two controller
command shapes onto the existing Isaac Lab action layout and sanitize base velocities with the
existing capability configs. What was searched / why nothing fit: not searched by the agent,
planner decision — a thin local adapter is all that is needed between our command boundary and the
existing Lab action terms.

### Articulation audit

The compiled-Scene articulation audit (object joints, ranges, handle/hook geometry, friction
probes) is planned under `common/cerberus_worlds/compiler/articulation_audit/` on the art track.
What was searched / why nothing fit: not searched by the agent, planner decision — existing scene
compiler stages do not record articulation metadata as a task-ready audit, so a local compiler
stage is required.

### Support-matrix generator

`scripts/gen_support_matrix.py` + `policy/manipulation/eval/support_matrix.py` generate one table
of skills x algorithms x data sources from registry/config/results JSON. What was searched / why
nothing fit: not searched by the agent, planner decision — the matrix is project-specific evidence
bookkeeping (contract test + pinned config hash + MEASURED run), with no suitable third-party tool.

### Eval harness glue

`policy/manipulation/eval/harness.py` runs a resumable grid with an injected runner and Wilson
confidence intervals. What was searched / why nothing fit: not searched by the agent, planner
decision — the hard part is our cell bookkeeping (resumability, NOT RUN semantics), while the
statistics are standard.

### DCPC-from-FK rule (INFERRED)

`StructuredArmRollPitch.dcpc_goal_from_fk(q_arm)` computes the forward-kinematics TCP goal of the
commanded arm joints from the ARX5 chain, because the joint-target interface has no IK target
observation. What was searched / why nothing fit: not searched by the agent, planner decision; this
is marked **INFERRED** (kinematics only) until the GPU joint-target run passes.

### Place-fix logic

Joint6 margin analysis and optional place waypoints (`place_margin.py`,
`place_waypoints_v2.py`, place sweep) are planned on the place track to keep ARX5 joint6 clear of
its soft limit during the plate approach. What was searched / why nothing fit: not searched by the
agent, planner decision — existing `waypoints.py` already implements the scripted pick/place, and
only the place-phase joint-limit avoidance is new.

### Vision/privileged dataset writer and evaluation observation contract

`policy/manipulation/datasets/vision_dataset.py` + `scripts/convert_pick_place_vision.py` write the
LeRobot v3.0 dataset with video-encoded `observation.images.wrist` / `observation.images.global`
(vision) or `observation.environment_state` (privileged, cube+plate pose in robot base frame) from
the S18 recorder HDF5, and add `policy/manipulation/skills/pick_place/observation.yaml` as the
obs/action spec/config switch (`obs_variant: vision|privileged`).
`policy/manipulation/eval/{obs_builder,contract,rollout,baselines,policy_loader,videos}.py` +
`scripts/eval_pick_place_vision.py` add the eval-side observation builder, metadata contract
assertions, per-env action-queue batched rollout, scripted-expert/replay baselines, and
result/video outputs. What was searched / why nothing fit: no web search was performed by this
track; we read the installed LeRobot 0.7.1 wheel and the repo code. Arena's
`convert_hdf5_to_lerobot.py` was rejected as the primary path because it emits LeRobot v2.1
(refused by 0.7.1) and reads only actions + flat state terms, with no path for our `camera_obs`
keys; LeRobot's own writer does not run in the CPU image (no lerobot), so the direct v3 writer is
the minimum glue. `lerobot-train` has no per-env action-queue vector-env rollout for our Isaac
env, so the rollout controller is project-specific glue.

S19 measured results (Box G, single seed): pick_place ACT vision 13/50 (Wilson 0.159-0.396) and
ACT privileged 22/50 (0.312-0.577), **weak**, scripted 100 demos, 100k steps, expert 20/20 on first
20 seeds (`outputs/s19_status/il/evals/{j1_act_vision,j2_act_privileged}/results.csv`). S20
diagnosis (MEASURED, `outputs/s20_status/il/status.md`): failure is dominated by `no_grasp` (J1
36/50, J2 27/50), data spread is narrow but not collapsed (cube x std 1.12 cm, y std 1.72 cm; robot
start pose constant), and the primary suspect is the learned-policy eval pipeline, which did not
run the 10-step pre-settle hold. The S18 state-only ACT grid (4/6/9/9 of 20 at 25/50/100/200 demos)
is **superseded** and must not be quoted as current support. Deviations:

- Harness scripted-expert pre-settle: after reset the expert holds the recorder's
  `--pre_settle_steps` (default 10 zero pose-delta, gripper-open steps) before reading the reset
  observation and planning; why — lets the spawned cube settle onto the riser and refreshes the
  FrameTransformer eef sensor buffers (updated in `env.step`, not reset), since planning from the
  un-settled reset obs gave the wrong eef_quat/cube z and no_grasp (4/50 before the fix, 20/20
  after); default — plain reset-observation planning.
- Learned-policy eval pre-settle (open gap, S20): the recorder and scripted expert hold those 10
  steps, but `LeRobotEvalPolicy` has no pre-settle and starts predicting immediately from the
  un-settled reset observation; why — the fix was implemented only inside
  `ScriptedExpertPolicy`; default — plain reset-observation prediction. J1/J2 rates may therefore
  understate the policy until re-evaluated with the hold.
- ffmpeg fallback: `FfmpegVideoWriter` uses the `imageio-ffmpeg` static binary when system
  `ffmpeg` is absent (container images); why — the converter/contact sheet must run without host
  ffmpeg; default — host `ffmpeg` with default codec `libsvtav1` (`--video-codec libx264` supported;
  contact-sheet decode falls back from `-fps_mode passthrough` to `-vsync 0` on old ffmpeg).

### Training-config allowlist validator

`policy/manipulation/algorithms/training_configs.py` + `lerobot071_defaults.yaml` + the four
configs (`act/j1_vision.yaml`, `act/j2_privileged.yaml`, `diffusion_policy/dp_vision.yaml`,
`diffusion_policy/dp_privileged.yaml`) pin the LeRobot 0.7.1 defaults and reject any change outside
the card's allowlist (feature keys, chunk_size/n_action_steps = 40 steps = 2 s at 20 Hz, episode
list, steps). No third-party code was copied; defaults were read from the 0.7.1 wheel source and
documented in `outputs/s19_status/il/lerobot_defaults.md`.

### Lab-default articulated_open teacher recipe (S19 C3)

`policy/manipulation/skills/articulated_open/teacher.yaml` (`recipe` block) and `env_cfg.py` wire
Isaac Lab's registered `Isaac-Open-Drawer-Franka` cabinet recipe as the default teacher baseline:
Lab `cabinet_mdp`/`lab_mdp` reward functions with Lab Franka task weights (approach 2.0/0.2, align
0.5, approach_gripper 5.0/0.044 ARX5 travel, align_grasp 0.125, grasp 0.5/0.03, open_drawer_bonus
7.5/0.30, multi_stage_open_drawer 1.0, action_rate_l2 -0.05, joint_vel -5.0, joint_pos_limits
-10.0, joint_vel_limits -100.0), time-out-only terminations, Lab reset events and Lab
`CabinetPPORunnerCfg` unchanged except `max_iterations`/`num_envs` (training was stopped by the
chain driver at 110 logged iterations of Lab's reference `max_iterations = 400`; see below).
Allowed embodiment diffs:
pinned Go2 base (`fix_root_link=true`), ARX5 10-D action/observation layout, ARX5 EE/finger frame
mapping. Legacy DoorMan-style extras are independent switches all OFF in the baseline:
`success_termination`, `stage_gating`, `staged_reset_buffer`, `start_open_curriculum`,
`push_or_hook`. What was searched / why nothing fit: not searched by the agent, planner decision —
the installed Lab cabinet task is the reference and already ships these terms; no external library
was added. Deviations:

- Lab ARX5 actuator velocity limit 0.3: `recipe.arm_joint_velocity_limit: 0.3` (rad/s) is applied
  to each ARX5 arm actuator cfg (`arx5_joint1..6`) before scene construction, mirroring Lab's
  Franka override `panda_arm.joint_velocity_limit = 0.3`; why — without it the S19 box L0 run had
  `joint_vel` penalty -540 weighted swamping task reward (+1.7) and the teacher failed;
  default — S18 recipe had no velocity limit (USD/default soft limits).
- Teacher training stopped early (not convergence): the drawer-chain driver stopped at 110 logged
  iterations (108 distinct 0..107; 10,813,440 env-steps; 24.8 min wall) when `model_98.pt` first
  passed the deterministic usable gate (>=0.50); why — chain-driver usable-checkpoint stop rule,
  against Lab's reference `max_iterations = 400` (~27% of the Lab budget, INFERRED 110/400,
  `rsl_rl_ppo_cfg.py`); default — Lab `CabinetPPORunnerCfg` budget. Teacher rates are early-stopped,
  not converged
  (`outputs/s20_status/drawer/teacher_summary.md`).
- S20 config-only additions (configs + unit tests, **UNTESTED IN SIMULATOR**):
  `eval_free_base.yaml` lifts `pin_base` true -> false for the same Lab recipe with v2 legs and
  all bridge fixes ON; `teacher_randomized_drawer.yaml` adds cabinet jitter ±0.05 m / ±10 deg and
  base-start jitter ±0.05 m / ±10 deg relative to the drawer handle, with four GRScenes audited
  drawer assets as held-out targets (Lightwheel fixtures were not audited/local; handle heights
  are CPU-INFERRED).

Status: **MEASURED** on Box G — RL teacher usable: 184/256 deterministic (0.719, Wilson
0.661-0.770; >=33% held 1 s, closed start, model_98; single Lab cabinet, base pinned; **stopped at
110 of Lab's 400 reference iterations**) and 29/50 through the camera harness (0.58, 0.442-0.706);
CPU reward formulas and P1 probe also MEASURED positive at ideal grasp. Door/room door, GR00T,
randomization/held-out drawers and scripted drawer expert (**NOT SOLVED 0/11**) remain NOT RUN /
not solved. Box K S20 MEASURED: it300 256/256 = 1.0 (0.985-1.0; >=0.90 target MET, pinned base); it400 collapsed to 1/256 (0.004, 0.001-0.022); pinned-trained teacher free base 3/256 = 0.012 (0.004-0.034; 0 falls/256; base-velocity dims held at 0). Drawer teacher iteration-400 collapse: healthy to it350 (mean reward about 36), then collapsed at it400 (1/256 = 0.004, Wilson 0.001-0.022; mean reward -284 at 399); our additions OFF; it200 and it300 usable (256/256 each, pinned, selection seeds, selection-biased, fresh seeds NOT RUN); continuation reward/entropy curves are NOT RECORDED (outputs/s20_status/drawer/teacher_summary.md covers the S19 run only).

### Leg-policy bridge parity fixes (S19 C2)

`policy/manipulation/skills/articulated_open/leg_bridge.py` (wired in `teacher_env.py`) defaults to
training-parity behaviour for six independent flags; `legacy_bridge=True` (or
`CERBERUS_LEGACY_BRIDGE=1`) restores the old path (see `docs/leg_bridge_flags.md`). One line per
deviation (what / why / default):

- `fix_dcpc_order`: DCPC built as `dcpc_message(ee_goal_pos, ee_pos, jacobian)` / matches training
  `dcpc.py:29` (old bridge swapped goal and current, negating the delta) / default `True`.
- `dcpc_goal_commanded`: DCPC goal from FK of the commanded (rate-limited) arm joint targets /
  joint-target-interface rule (INFERRED) / default `True`.
- `leg_rate_50hz`: leg policy runs at 50 Hz (decimation 4, dt 1/200) inside the 20 Hz teacher
  outer step with arm targets and base command held (updates alternate 2,3,2,3...) / frozen leg
  policy training rate / default `True`.
- `arm_lidar_mask`: arm LiDAR occlusion mask (`dynamic_mask.py` ray-capsule geometry) applied
  before the JEPA sensor estimator / matches arm-aware v2 training (`arm_occlusion_mask=True`) /
  default `True`.
- `arm_target_rate_limit`: per-joint absolute arm joint-target delta clamped to the 99th
  percentile per-50 Hz-step change from the training-side sampler/DLS chain (INFERRED, limits in
  `leg_bridge.py`, derivation in `outputs/s19_status/bridge/rate_limit_stats.md`) / training-parity
  limits / default `True`.
- `depth_delay`: 2-frame stack of the oldest 2 of a 3-frame buffer (`depth_delay_frames=1` /
  `TrainingDepthBuffer`) on the 10 Hz publish / matches training delay / default `True`.
- Known remaining difference: teacher leg actuators are stock Go2 DCMotor (kp 25/kd 0.5, friction
  0.01) instead of JEPLO `UnitreeActuatorCfg_Go2HV` (torque-speed + friction + 0-4 step delay), see
  `outputs/s19_status/bridge/diff_table.md` row 7. S19 P3 probe (base free, 600 steps, 128
  episodes/condition, random arm std 1.0) **MEASURED**: legacy 0/128, arm zeroed 128/128, +50 Hz
  128/128, +DCPC order 0/128, +LiDAR mask 0/128, all fixes 93/128 (0.727, Wilson 0.644-0.796);
  the arm-target rate limiter is the effective fix and 27% falls remain.
S19 P2/P3/P4 leg-policy probes (MEASURED, `outputs/s19_status/probes/summary.md`; per-episode
records were not stored, so the P4 n=256 is **INFERRED** from the stored condition summaries): P2
v1 no-fall 0.9854 (1024, Wilson 0.976-0.991) vs v2 0.9790 (4096, 0.974-0.983) — no measurable
arm-awareness benefit (overlapping intervals, single seed). P3/P4: **joint-target interface under
skill motion about 0.72-0.74, NOT validated** — P3 all-fixes 0.727 (93/128, 0.644-0.796) with
random arm; P4 v2 under replayed demo arm trajectories 0.742 no force (190/256, 0.685-0.792) /
0.719 with 20 N for 2 s (184/256, 0.661-0.770), 600-step (12 s) horizon, below retrain thresholds
(0.90 / 0.80).

### Drawer camera IL + ACT eval (S19 dcam_B)

`policy/manipulation/skills/articulated_open/observation.yaml` (new) defines drawer vision-only
observations: 224x224 wrist/global RGB, 15-d arm+gripper+EE state, 7-d absolute arm joint targets +
binary gripper action, 20 Hz, 600 max steps; predicate metadata
`articulated_open_strict_v1` (>=33% held 1.0 s, 75% secondary). `scripts/convert_drawer_vision.py`
reuses the direct pyarrow/ffmpeg LeRobot v3 writer for drawer `rl_teacher` rollouts (nested lists
25/50/100/200/500, `--recompute-stats`). `policy/manipulation/algorithms/act/drawer_vision.yaml`
copies j1_vision structure (chunk_size/n_action_steps 40 = 2 s, 100k steps default, n_demos 500)
with the allowlist validator unchanged. `policy/manipulation/eval/{drawer_rollout,drawer_sim}.py`
+ `scripts/eval_drawer_il.py` add batched closed-loop drawer eval (per-env queues, parity guard,
predicate results + 75% secondary, wrist|global mp4, `--policy teacher` baseline). CPU-measured
synthetic conversion + LeRobot 0.7.1 parity; Box G MEASURED drawer ACT vision student 25/50 at
100k steps (0.50, Wilson 0.366-0.634; 75% secondary 6/50), 200 RL-teacher demos, base pinned,
single Lab cabinet, single seed; sim path was UNTESTED IN SIMULATOR before the Box G run. Box K S20 MEASURED: S19 student free base + v2 legs 42/50 = 0.84 (0.715-0.917; no-fall 50/50); new student from it300 rollouts (200 eps, libx264) pinned 14/50 = 0.28 (0.175-0.417), free 19/50 = 0.38 (0.259-0.518); >=0.85 target NOT met; DAgger-style distillation next.

### Scripted drawer expert fallback (S19 C4)

`policy/manipulation/skills/articulated_open/experts/drawer_expert.py` + `drawer_expert.yaml`:
handle-frame scripted expert (pre-grasp offset outward along drawer axis, approach, close, pull
until opening reaches 50% of range, release; EE z = -handle_x, EE x = -handle_y, EE y = handle_z,
outward axis = -handle_z in Lab cabinet frame) solving pure ARX5 IK and emitting the env's 10-D
absolute joint-target+gripper action. `scripts/record_drawer_expert_demos.py` records wrist RGB-D +
global RGB 224 px HDF5 demos in the pick_place layout (`data/demo_N/...`, `data_source=scripted`,
success-only strict predicate) in `--mode check` (10 episodes, >=8 strict) then `--mode record`
(>=100 strict). Status: **NOT SOLVED 0/11** strict in S19; simulator path otherwise UNTESTED IN
SIMULATOR from this unit.

### Arm-aware v2.1 sampler (S19 C6)

Arm-aware v2.1 is a sampler-only change to the arm-aware v2 leg-policy recipe (observations,
actions, rewards and PPO unchanged), configured in
`policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2_1.yaml` + pure module
`widened_sampler.py` (**32 sampler-related tests pass** after S20; **UNTESTED IN SIMULATOR**,
CPU-prep design). Current S20 mixture (exclusive per-episode modes, weights must sum to 1.0):
reachable-pose-set IK goals 0.35, replayed scripted pick-place demo arm joint-target trajectories
0.25, rate-limited joint-target jumps inside the v2 narrowed ranges 0.10, IK goals with random
end-effector pushes 0.10, and carry 0.20. Scripted demo replay reads HDF5 `data/demo_N/obs/joint_pos`,
takes arm columns `[8,13,14,15,16,17]` (`joint1..joint6` in the fused `RUNTIME_JOINT_ORDER`), holds
20 Hz demo frames over 50 Hz control, and passes them through `leg_bridge.ArmTargetRateLimiter`.
External pushes: random direction, uniform 0-20 N magnitude at `eef_link` in base frame, every
2-4 s, duration 0.10 s. Carry mode holds the arm at the median scripted-demo lift/carry pose
`[0.0, 1.94, 1.30, -0.95, 0.0, 0.28]` rad (gripper closed, eef z > 0.04 m above grasp; MEASURED
n=7,396 frames) with the object held and commands base speeds min / midpoint / max from
`configs/capabilities/jeplo_adapted.yaml` (0.5 / 0.75 / 1.0 m/s, S20 pre-registered carry test).
Joint-target jumps are bounded per 50 Hz step by `DEFAULT_ARM_STEP_LIMIT_RAD` (`0.1921, 0.1692,
0.2928, 0.2248, 0.1824, 0.2073` rad/step). Warm start for v2.1 is v2 iteration 18965
(`model_18965.pt`, not v1), recorded as config only; the training entry resumes it via the
existing JEPLO CTS `--resume-checkpoint` path. S20 source: `outputs/s20_status/bridge/status.md`. Box K S20 MEASURED: Play-v2 on replayed scripted joint targets 189/256 = 0.738 (0.681-0.788), random arm commands 0.582 (0.521-0.641), P4-IK 0.750 (0.694-0.799); carry test (`attached_cube`, base free, n=64/speed) no-fall 52/64 = 0.8125 (0.700-0.889) at 0.5 m/s, 11/64 = 0.172 (0.099-0.282) at 0.75 m/s, 6/64 = 0.094 (0.044-0.190) at 1.0 m/s (retention metric INVALID due to frame bug, since fixed); retrain rule fired, v2.1 warm-start training in progress (no final v2.1 eval yet).

### S20 Box K deviations (one line each: what / why / default)

- Video codec: use libx264 for dataset conversion / why — container ffmpeg lacks libsvtav1 / default — libsvtav1.
- LeRobot 0.7.1 pydeps: `scripts/box_k/install_lerobot.sh` installs it into `pydeps` with newer transformers/tokenizers/huggingface_hub / why — image lacks LeRobot / default — host venv only.
- Free-base eval base-velocity hold: base velocity command held at 0 / why — pinned-trained teacher base-velocity dims ungrounded (first run without hold walked away, 0/256) / default — policy base-velocity command.
- ACT temporal ensembling: coeff 0.01 (library default, `n_action_steps=1`) evaluated on J2, 0/50 vs 22/50 control, not adopted / why — worse / default — action-chunk queue.
- DART noise 0.005 recorder: `scripts/record_pick_place_dart.py` adds N(0, 0.005) to the 6 pose-delta dims, stores the clean expert action as the `actions` label, and expands layout by 0.03 m / why — broaden demo variation / default — unaugmented scripted recorder.
- v2.1 sampler widened (carry configuration): fifth carry mode (weight 0.20; carry pose `[0.0, 1.94, 1.30, -0.95, 0.0, 0.28]` rad; base speeds 0.5/0.75/1.0 m/s) + warm start from v2 it18965 (`model_18965.pt`) / why — retrain rule fired / default — fresh v2 recipe without carry mode or warm start.
- Drawer-teacher checkpoint selection: last stable fixed checkpoint `it300` from deterministic eval of fixed 200/300/400 (not cumulative-average best) / why — it400 collapsed to 1/256 / default — cumulative-average/best-metric checkpoint.

### Joint body recipe v2 (S23)

Configs `joint_body_v2*.yaml` are overlays (`extends`) on `joint_body_v1`; same task code. All numbers below: simulation, nearly flat ground, one training seed.

- Level body: `-2.5 * (roll^2 + pitch^2)`, off when standing with low or high targets. Weight and shape: QuadArm-VLA Table D.5 (2611.40244, paper only, no code used); the switch by target type is ours.
- Hand position and hand angle are separate rewards, each wide plus narrow. Idea: Isaac Lab Reach task (BSD-3-Clause), coarse plus fine terms; weights are ours.
- Low and high targets come from a pool made forwards from legal body and arm poses (`reachable_targets.py`), so every target can be reached. Ours. Before, only 26% of the low test targets could be reached with the right angle (MEASURED, n = 256, CPU kinematics).
- MEASURED (S22 checkpoint to v2, 3 h 54 min of training): normal targets reached 15.5% to 89.0% (n = 1,024), low 0.8% to 28.1% (n = 256), mean roll while walking -15.4 to -8.2 degrees (n = 1,024).
- Box lesson: Ubuntu's automatic updates restarted GPU services under running jobs; `provision.sh` now switches them off.

### Joint body recipe v3 (S24)

Config `joint_body_v3.yaml` is an overlay on v2; half of the robots train on stairs, boxes and obstacles. All numbers: simulation, one training seed.

- Hard ground uses JEPLO's own goals, curriculum and commands (GPL-3.0 plugin); the arm stays stowed there. On hard ground the roll penalty is measured against the local slope and pitch is free. Ours.
- Advantages are normalised separately for flat and hard robots, so neither half drowns the other. Ours.
- Level body weight -2.5 to -25 on flat ground, hand position weight x1.5, new target families for floor picks and for walking in the camera look pose.
- MEASURED (v2 to v3, 3 h 45 min of training): normal targets reached 89.0% to 96.5% (n = 1,024), low 28.1% to 93.4% (n = 256), walking roll -8.2 to -0.1 degrees (n = 1,024), 10 cm stairs up 0% to 96.1% (n = 256).
- Open: v3 crosses steps at about half the asked speed, so 15 cm stairs up score 40.6% inside the time limit (96.5% with 2.5 times the limit). 15 cm down: 0% (34.8% with more time). It does not fall.
- Arm camera: one RealSense D405 on link5, chosen by a geometry search and simulator pictures; the only camera any policy may use (`policy_camera.yaml`).
- Speed lesson: constant rotation matrices and a YAML file were rebuilt on every step; caching them made updates about 28% faster with identical numbers.
- Test lesson: a target inside the frame is not a visible target. In S23 the gripper hid the drawer handle; visibility is now decided by the depth image.

### Joint body recipe v4 (S25)

Config `joint_body_v4.yaml` is an overlay on v3; flat training is unchanged. All numbers: simulation, one training seed.

- Why v3 was slow on steps: on hard ground 4.48 of 5.06 net reward per second came from holding the arm still, so moving forward paid almost nothing (MEASURED on S24 logs).
- On hard ground the joint controller holds the arm, the hand rewards are off, and the leg actions alone decide the update. Ours.
- Extra speed reward on hard ground, `1.2 * exp(-error^2 / 0.25^2)`: a second, narrower bell next to the wide one, as in the Isaac Lab Reach task (BSD-3-Clause). Width and weight are ours.
- MEASURED (v3 to v4, 1 h 51 min of training, n = 256): 15 cm stairs up 40.6% to 100%, down 0% to 100%, 20 cm box 2.7% to 100%, at 0.46 to 0.52 m/s. Normal targets 96.5% to 98.1% (n = 1,024), floor 87.5% to 97.3%.
- Test lesson: the test loop cleared old commands and with them the arm lock. The same checkpoint then scored 50% on 15 cm up instead of 100%. Tests must keep every fixed part of the training setup.
- Arm gravity compensation (replay and random arms only): feed-forward torques from the URDF masses; the hand stays within 0.02 cm of low targets without load (MEASURED, simulator). The real ARX5 SDK has it on by default.
- Arm camera is now a Pi Camera 3 Wide on link 6 (RGB only): in real scripted grasps the object stays visible from the look pose to the lift.
- Precise controller rehearsal (QuadArm-VLA, paper only): 581 updates gave 0 to 25% reached, almost all of it a body 6 to 8 cm too low. The paper's squared height penalty is too weak at this scale.
- Two trainings on one L40: 339 plus 519 updates/h together, 494 for v4 alone.
