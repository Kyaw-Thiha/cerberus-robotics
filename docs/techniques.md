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
| Articulated-object RL teacher | Isaac Lab `Isaac-Open-Drawer-Franka-v0` cabinet env | design reference / task template; presence checked against the pinned 3.0 release not done by this track | BSD-3-Clause (Isaac Lab headers, per COMMON.md) | NOT RUN |
| Articulated-object rewards / resets / physical ranges | DoorMan, arXiv 2512.01061 | design reference: stage-conditioned rewards, staged-reset buffer rolling 100 snapshots/stage, physical ranges Table 3 | not checked | NOT RUN; Table 3 ranges **not known** to this track (art track fills `ranges: TODO_FROM_AUDIT`) |
| Hook + zero handle friction | ETH, arXiv 2409.04882 | design reference only; use only if audit shows the gripper cannot hold the handle | not checked | NOT RUN |
| Open-success threshold | OpenHEART, arXiv 2603.05830 | dependency on its openness definition: open success = target joint >= 33% of range (also 75% secondary metric) | not checked | pre-registered in `articulated_open/skill.yaml`; skill predicate tested on CPU synthetic trajectories (**MEASURED** CPU), real env run **NOT RUN** |
| Open-success threshold | Arena openness threshold | design reference for open-success semantics | not checked | reference; NOT RUN |
| Teacher -> student distillation | RSL-RL `Distillation` / `StudentTeacher` (`isaaclab_rl.rsl_rl.distillation_cfg`), DAgger-style BC | dependency / template for distillation config | RSL-RL licence not checked | NOT RUN (other track) |
| Imitation-learning algorithms | LeRobot (ACT, Diffusion Policy, VQ-BeT, pi0, SmolVLA, LeRobotDataset), thin adapters over `lerobot-train` | dependency / adapter target; no homemade training loops | not checked | NOT RUN (other track) |
| Plain BC fallback | Isaac Lab robomimic workflow (if present), else ACT chunk_size=1 (labelled) | dependency if present | not checked (Isaac Lab headers BSD-3-Clause per COMMON.md; robomimic licence not checked) | NOT RUN (other track) |
| VLA fine-tuning | Isaac-GR00T branch n1.6-release (pin what Arena 0.4.0 documents); needs LeRobot v2 layout | dependency / pinned branch | NVIDIA licences not checked | NOT RUN (other track) |
| Scripted demo generation | Existing scripted pick (`scripts/scene_pick_place.py` + `policy/manipulation/go2_arx5_stack`) | in-repo expert/data source (scripted, never a learned arm) | project code | **MEASURED** earlier: strict pick 3/3 at n=3 (older box session, not re-run by this track) |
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
