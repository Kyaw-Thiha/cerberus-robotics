# Few demo skills: detailed research design (for agents)

Version 5, 2026-12-24 (S24 results; arm locked on stairs; arm sag; new cost estimate). Version 4: S23 results, arm cameras only, stairs and boxes in the recipe. Version 3: S22 results, reasons for expecting a gain revised. Version 2: body repeats changed to 3 per condition. Owner: Kevin. Written by the planner.
Human summary: `claude/few_demo_research_plan.html`. If the two disagree, stop and ask the planner.

**What this doc is.** The design of the mini research project inside Cerberus. It is not a handoff: it launches nothing and authorises no spend. The current handoff is `claude/session25_handoff.md`: stairs, arm sag, camera check, and a rehearsal of the next stage (part of 2).

**What it replaces.** The leg plan in `claude/session21_handoff.md` section 4 (v2.2a, v2.2b, the trajectory bank with unchanged rewards). The standing rules, box runbook and reporting format are carried over in `claude/session24_handoff.md`.

**Labels.** MEASURED (we ran it), PAPER (reported by a cited paper), INFERRED (our estimate), NOT RUN. Design choices are DECIDED (Kevin agreed in discussion), PROPOSED (planner's choice, open to change) or OPEN.

---

## 1. Summary

| Item | Content |
|---|---|
| Question | With the same robot, interface, skill policy and number of demos, does pretraining legs and arm together reduce the demos needed for a new skill, compared with training them separately? |
| Hypothesis H1 | The joint body needs fewer demos on a skill that needs the body (floor pick) |
| H2 | The gain is small on a skill the arm can do almost alone (counter pick) |
| H3 | The gain adds to the gain from midtraining, and does not only replace it |
| H4 (headline) | The gain is still there when the skill policy is a VLA, which already saves demos |
| Method | Pretraining (RL, body) -> conversion to a precise controller -> midtraining (imitation, several skills) -> fine tuning on an unseen skill |
| Manipulated variable | How the body was pretrained: joint or separate. Second factor: midtraining or none |
| Second purpose | Validate the Cerberus arm pipeline. Even a negative result must leave working legs, a working arm and a working skill pipeline |
| Scope | Simulation only. Go2 + ARX5. Isaac Sim 6.2.0, Isaac Lab 3.0.0, Arena 0.4.0, LeRobot 0.7.1 |

Terms: **body controller** = low level policy, robot state and LiDAR in, motor targets out. **Skill policy** = cameras and robot state in, body controller commands out (ACT or a VLA). **Joint body / separate body** = the two pretraining conditions. **Demo** = one successful recorded episode of a task.

## 2. Why this question

- The practical problem is the cost of new skills. Our recipe is aimed at someone who has a pretrained body and a midtrained skill policy and wants one more skill from few demos.
- The usual way to save demos is to improve the skill policy (larger pretrained models, more data sources). We change the body underneath it.
- Mechanism we propose (INFERRED): if the body already coordinates, the demos and the commands the skill policy must predict are simpler and more consistent, and small prediction errors do not become missed reaches or, on harder ground, falls.
- Pretraining helps midtraining **through the command interface**, not through shared weights. Midtraining helps the new skill **through shared weights**. Do not describe the first as weight transfer.

## 3. Prior work and what it lets us claim

Read level: F = we read methods and results, P = partly read (extracts of the relevant pages). All are preprints or author versions on arXiv.

| Paper | Relevant finding (PAPER) | Use for us | Read |
|---|---|---|---|
| QuadArm-VLA [1] | Go2 + ARX X5, Isaac Lab. Training without simultaneous loco-manipulation raises hand error from 5.9 to 19.1 cm; without the two-head value function 15.5 cm. The joint policy is re-expressed as a decoupled controller (arm joint PD, learned base tracks arm-mount roll and pitch and base velocity), trained on rollouts of the joint policy: hand error down 34%, reachable workspace up 22% (4.7 to 3.1 cm, flat ground). Drawer progress goes from 40 to 78% with pi0.5 and 0 to 62% with GR00T N1.7 when the decoupled interface replaces hand poses. Midtraining on 2 tasks (400 and 500 demos): object transport 50 to 80% at 50 demos; box pushing 0 to 65% at 100 demos; final performance not improved, gains not monotonic. Controllers with near equal simulated error behaved very differently on the real robot | Template for pretraining, conversion and midtraining. It does **not** compare demo counts between joint and separate bodies | F |
| Li et al. [2] | A base policy that receives a 5-number message from the arm. Replacing only the base policy raises mean vision-based grasp success from 40.68 to 58.35% (17.68 percentage points) | Better base, better skill, at fixed skill method | P |
| LocoManiLab [3] | Humanoids. Two skill policies across five controllers, plus a study of demo scale (10, 30, 50 demos) | Closest prior. Controllers there also differ in interface and data, so the cause is not isolated | P |
| Tune to Learn [4] | Behaviour cloning works better with compliant, overdamped position gains; stiff and overdamped gains hurt sim to real transfer | The arm gains are a confounder: identical in both conditions | P |
| JEPLO [5] | LiDAR walking without a map, no arm. PPO, 4,096 envs (3,072 teacher, 1,024 student), 15,000 iterations in the benchmark, about 12 h on an RTX 6000 Pro. Stairs (0.2 m rise) 59.2%, against PIE 54.8 and WMP 57.8. 0.5 m box 100%, against 56.2 and 7.8 | Our base method. Code is GPLv3 | F |
| QLIMB [6] | Go2 + ARX X5, one end to end policy on complex terrain, separate modes for walking and manipulating, contact reward for standing still | Evidence that the joint policy is feasible, and a source for standing rewards | P |
| ACT [7] | Action chunking transformer | First skill policy | P |
| PolyMorphWBC [8] | Learned base coordinator with IK arm and frozen locomotion, 93.95% completion on held-out arms, 2.30 cm error | Shows that a separate design can be strong. The separate baseline must be good | P |
| ODYSSEY [9] | Go2 + arm, one 18-joint policy with a height map; long tasks 41 to 70% in simulation | Joint policies with terrain input exist; we do not claim that as new | P |
| TA-WBC [10] | B2 + Z1, terrain-aware whole-body policy with a hand target defined on the foot contact plane | Source for the hand target frame on terrain | P |
| Perceptive loco-manipulation [11] | ANYmal with arm, perceptive whole-body policy | Same as above | P |
| SLIM [12] | Go1 + WidowX, camera policy trained in simulation, nearly 80% real success | Reference level for pick and place | P |
| HumanoidArena [13] | Tests transfer of skills across low level trackers | Swapping controllers under a skill is fragile. Relevant to extra 8a | P |
| Cross-Terrain VLA [14] | Quadruped + arm VLA with terrain input, 53.2% on uneven terrain | Related, does not isolate body pretraining | P |
| VLA sample efficiency [15] | pi0.5 needs 2 to 5 times fewer demos than pi0. Within GR00T, N1.5 adapts better than N1.6 and N1.7 on 3 of 4 suites | VLA choice for experiment 7 | P |

**Allowed novelty statement:** "In a focused search we found no study that isolates joint against separate body pretraining and measures demos needed for a new skill." Never write "first" or "no prior work" without a full review.

**Not new, do not claim:** joint leg and arm RL, perceptive whole-body control, decoupled interfaces, midtraining for legged VLAs, LiDAR walking.

**Ours:** (a) JEPLO's LiDAR encoder and training scheme extended to an 18-joint body with a hand target; (b) body height added to the decoupled interface; (c) the controlled comparison.

## 4. Current state of Cerberus

MEASURED, one training seed, 95% intervals for v3. Source: S24 final report, 2026-12-24. `reached` = within 5 cm and 20 degrees for 1 second.

| Flat ground test | n | S23 (v2) | S24 (v3) | v2.1 |
|---|---|---|---|---|
| Normal targets, reached | 1,024 | 89.0% | 96.5% (95 to 97), 1.9 cm | 31.4% |
| Low targets, reached | 256 | 28.1% | 93.4% (90 to 96), 2.1 cm | 17.6% |
| Floor pick poses, reached | 256 | 25.0% | 87.5% (83 to 91), 2.2 cm | 21.5% |
| Demo path at 2.5x speed, median error | 256 | 3.9 cm | 1.5 cm | 6.5 cm |
| Average lean, walking, arm stowed / look pose | 1,024 / 256 | -8.2 / -10.4 deg | -0.1 / +1.6 deg | -0.4 / -1.5 deg |

| Stairs and boxes, n = 256 | v3 | v3, 2.5x time | v2.1 |
|---|---|---|---|
| 10 cm up / down | 96% / 1% | not run / 97% | 100% / 100% |
| 15 cm up / down | 41% / 0% | 97% / 35% | 100% / 100% |
| 20 cm box | 3% | 81% | 100% |
| 20 cm stairs, 30 and 40 cm boxes | 0 to 2% | not run | 94 to 100% |

No fall was at least 99% in every one of these cells. Checkpoint: `go2_arx5_joint_body_v3_partial`. All flat goals met, stairs goal missed: it crosses at about half the asked speed. INFERRED cause: the hand reward on stairs pays for a steady arm and the speed term forgives half speed. S25 locks the arm on hard ground, as QLIMB [6] does, and checks this.

**Checked in S24:** all low targets can be held; floor pick works 0.35 to 0.75 m in front, not at 0.80 m; all tests used the LiDAR student. **Camera:** one RealSense D405 on arm link 5, tilted 33 degrees down, one look pose; margins are thin and the crouched body was not tested. **S25:** changed to a Pi Camera 3 Wide on arm link 6 (no depth); in real scripted floor picks the can stays in view from start to lift.

**Open: arm sag.** About 13 cm at the hand on low targets. The joint policy corrects for it. The precise controller drives the arm joints directly and may not. Plan: gravity compensation, one switch, the same for both bodies.

**What changed in our reasoning:**

1. **The old falls came mostly from the ground.** v2.1 replay: 76.6% on parkour ground, 99.2% on flat ground, same script. On flat floors falling is not the main difference between bodies. Expect any demo saving to come from **reach, accuracy and coordination**. Falls may matter again on rough ground or when carrying while walking (v2 earlier: 0.81 / 0.17 / 0.09 no fall at 0.5 / 0.75 / 1.0 m/s, n = 64 each; ground type to be checked).
2. **v2.1 is not the separate body.** It has another arm controller, so part of the accuracy gap may have nothing to do with joint training. Use v2.1 only as a progress check.
3. **Counter pick may show no gap at all** once both bodies use the same precise arm controller. That supports H2 and makes the floor pick the key test.
4. **"Success" in S22 test and video names meant "did not fall".** From S23: `no_fall` and `reached` are separate. `reached` = within 5 cm and 20 degrees for 1 s.

**Skills:** the drawer student (42/50) and pick and place (13/50) used a camera fixed in the room. They do not count for gate 4 and must be retrained with the arm camera. Also open: the drawer student scored 25/50 with the base pinned, unexplained; the drawer teacher's 256/256 is on selection seeds; how many steps ACT executes before predicting again.

## 5. System layers and interface

| Layer | Input | Output | Status |
|---|---|---|---|
| Planner | instruction, scene state | skill order | exists, not part of this study |
| Skill policy | **arm-mounted camera only** (DECIDED, Kevin 2026-12-24), proprioception (and language for a VLA) | interface commands, as chunks | ACT first, then VLA |
| Body controller | interface commands, LiDAR, proprioception | 12 leg targets + arm joint PD | this study |

**Shared command interface (same for both bodies, non-negotiable):** 6 arm joint targets, gripper, base velocity (vx, vy, yaw rate), body roll and pitch, body height. Based on [1]; body height is our addition so that the skill policy can ask for a crouch. PROPOSED: exact ranges and rates, to be fixed in the handoff.

Index joints by name. The robot, arm, sensor encoder and skill policy stay swappable through configs, as in `project_structure.md` rules 6 and 8.

## 6. Pretraining

### 6.1 Joint body

Start from the JEPLO training code. Change:

| Part | JEPLO | Joint body | Label |
|---|---|---|---|
| Actions | 12 leg joints | 18 joints during discovery | DECIDED |
| Observations | proprioception, LiDAR latent, velocity command | plus arm joint state, hand target pose, gripper payload randomised but not observed | PROPOSED |
| LiDAR encoder, concurrent teacher and student | yes | keep | DECIDED |
| Critic | one | two value heads, one for locomotion and one for manipulation, as in [1] | PROPOSED |
| Velocity command | \|v\| in 0.5 to 1.0 m/s when nonzero, true standing is rare | standing in a large share of episodes (start at 40%), slow walking 0 to 0.5 m/s, then up to 1.0 | PROPOSED |
| Body height | penalty towards 0.38 m, growing to weight 10 | loosen or make it depend on the height command, otherwise the robot is punished for crouching | DECIDED in principle, weight PROPOSED |
| Rewards | velocity tracking, regularisation | add hand position and hand angle tracking as separate terms, planted feet when the velocity command is zero, no self collision, torque penalty | PROPOSED |
| Level body | nothing asks for it | flat body penalty from [1], off when standing with low or high targets (the switch is ours) | DECIDED, Kevin 2026-12-23 |
| Target area | none | in front of the robot only; it can turn around | DECIDED, Kevin 2026-12-23 |
| Hand targets | none | reachable poses from floor to high shelf, sampled together with velocity commands | DECIDED |
| Disturbance | pushes, base mass | plus payload 0 to 0.6 kg and force pulses up to 30 N at the hand | PROPOSED, from S21 |
| Terrain | full curriculum | half of the robots on JEPLO's terrain with the arm stowed, half on nearly flat ground using the arm, as in QLIMB [6]. On hard terrain the arm is locked, there is no hand goal or hand reward, and only roll is penalised. Skills are tested on flat floors | DECIDED, Kevin 2026-12-24 |

**Arm camera.** One camera on the wrist by default; mount, lens and a "look" pose per skill are chosen in S24 by visibility of target and fingertips. UMI on Legs [16] uses only a wrist camera on the same robot. SLIM [12] uses one wrist camera and rewards a pose with a good view; without that reward its full task success fell from 78 to 5%. Very wide wrist views may need more demos [17], so take the narrowest lens that sees enough. Same camera for both bodies. Risk: VLAs are often trained with more than one view.

No cameras, demos or objects in this stage. Occlusion of the LiDAR by the arm must be simulated or masked; check it before training.

**Debugging order if it does not learn:** (1) flat ground, standing only, hand target only; (2) add slow walking; (3) add low targets; (4) add terrain. A version without LiDAR is a debugging tool only, not an experiment (DECIDED).

### 6.2 Conversion to a precise controller

Roll out the joint policy, record arm joints, body roll, pitch, height and velocity. Train a leg policy to track these body commands while joint PD moves the arm along the recorded motion. Train on the full transitions, not only the end poses: [1] found the shortcut looked fine in simulation and failed on the robot. Output: the frozen joint body.

### 6.3 Separate body (control condition)

It must be a good controller, or the comparison means nothing.

- **Same:** code, network size, LiDAR encoder, observations available at deployment, command interface, arm PD gains, terrain, disturbances, total environment steps including conversion, and tuning effort. Log the tuning runs of both sides.
- **Same:** the legs train with a moving arm and see the arm joint state.
- **Different, the only intended difference:** it never receives or is rewarded for the hand target. Its arm motions and its roll, pitch and height commands are sampled independently, so it can crouch when told to but has not learned which posture helps which reach.
- Must pass the same no fall gate (at least 95%).

This is a deliberately strong baseline. A separate body that cannot crouch at all would make the floor pick impossible and the result trivial.

### 6.4 Body tests (experiments 2 and 3)

| Test | n | Gate |
|---|---|---|
| Hand target reaching while standing, by height band (floor, table, shelf) | 1,024 | no fall at least 0.95; report position and orientation error and workspace |
| Replay of recorded skill motions, held-out | 256 | no fall at least 0.95 |
| Carry at 0.5 and 0.75 m/s | 256 each | at least 0.95 and at least 0.90 |
| Walking with arm stowed | 1,024 | at least 0.98 |
| Reach to floor targets | 256 | joint body: at least 0.90 within 3 cm (PROPOSED) |

The joint body must also beat v2.1 on replay. The separate body needs the no fall gates; its reach numbers are reported, not gated. If the no fall rates of the two differ by more than 3 points, say so in every later result.

## 7. Demos

DECIDED: all from simulation, no human teleoperation.

| Skill | Source | Used in |
|---|---|---|
| Open drawer | existing RL teacher, with action noise and varied starts | midtraining, pilot |
| Pick from counter, place | scripted expert with state feedback and noise | midtraining |
| Floor pick | scripted hand path | new skill (main test) |
| Counter pick, new object | scripted expert | new skill (main test) |
| Cabinet door | new RL teacher | extra |

Rules: demos are recorded **on the body they will train for**; only successful episodes without a fall count; `success.py` is written before data collection; the object layouts are the same seeds for both bodies; demos for 25, 50, 100 and 200 are nested subsets of one shuffled set; provenance is recorded as in `project_structure.md` rule 10.

**Posture source for the floor pick (DECIDED).** The joint policy chooses the crouch by itself. The separate body needs someone to choose it. A whole-body IK solver picks roll, pitch and height for the separate body from the same hand path. This gives it a fair and competent demo source. Tune it until its demo success rate is close to the joint side.

**Trap: cleaner data is not easier learning.** For both bodies report the expert's success rate, attempts needed per kept demo, episode length, action smoothness and open-loop replay success. If the joint side has clearly better demos, the claim becomes "the recipe needs fewer demos", not "the body makes learning easier". Cheap check (PROPOSED): on the counter pick, where both bodies can follow the same hand path, compare with matched demos.

## 8. Midtraining and fine tuning

| | Midtraining | Fine tuning |
|---|---|---|
| Data | about 200 to 300 demos per skill, drawer, pick, place (PROPOSED; [1] used 400 and 500) | 25, 50, 100, 200 demos of one unseen skill |
| Policy | one multi-skill ACT per body, with a skill id | the same weights, or random weights in the "no midtraining" cells |
| Body | frozen | frozen |
| Steps | set in the pilot, then fixed | same number of steps in every cell, set in the pilot |

The test skills must not appear in midtraining: no floor picks and not the new counter object. Same image augmentation, chunk length, executed steps and gains in every cell.

## 9. Experiments

| # | Experiment | Gate or decision | Status |
|---|---|---|---|
| 1 | Find the cause of the falls | Mostly parkour ground, section 4 | DONE (S22) |
| 2 | Joint body: train, convert, test alone | Section 6.4 plus hand angle and `reached`. **Decision point:** if it does not beat v2.1, fix it before anything else | IN PROGRESS: v1 (S22), v2 (S23), v3 (S24, all flat goals met), v4 (S25, all flat and stair goals met, n = 256 to 1,024, one seed). Conversion: rehearsed in S25, 0 to 25% reached because the body stands 6 to 8 cm too low; real one NOT RUN |
| 3 | Separate body: train, test alone | Section 6.4 no fall gates | NOT RUN |
| 4 | Drawer skill, base free, arm camera | At least 0.85, n = 100. Then tag a frozen version | NOT RUN |
| 5 | Pilot: drawer, ACT, one body of each kind, 25 and 100 demos | Pipeline runs end to end, training steps fixed. Not used to judge the hypothesis | NOT RUN |
| 5b | Train bodies 2 and 3 of each condition with frozen settings | Each passes the section 6.4 no fall gates | NOT RUN |
| 6a | Main test, first step: floor pick, 25 and 100 demos, cells A to D | 24 runs. **Decision point** below | NOT RUN |
| 6b | Main test, rest: 50 and 200 demos, and the counter pick | 72 more runs, 96 in total | NOT RUN |
| 7 | Headline: same VLA on joint and separate body, floor pick, 25 to 200 demos | Only after a gap in 6 | NOT RUN |
| 8 | Extras: (a) an old skill on an upgraded body, (b) depth camera encoder in place of LiDAR, (c) cabinet door, (d) full chain with a spoken instruction | Only if time and money allow; cabinet door is dropped first | NOT RUN |

**Cells.**

| | No midtraining | Midtraining |
|---|---|---|
| Separate body | A | B |
| Joint body | C | D |

Effects: joint training = C minus A and D minus B. Midtraining = B minus A and D minus C. Interaction (H3) = (D minus B) minus (C minus A).

**Run count check:** 2 bodies x 2 midtraining x 2 skills x 4 demo counts x 3 bodies = 96. First step: 2 x 2 x 1 x 2 x 3 = 24.

**VLA (experiment 7).** The comparison is VLA + joint against VLA + separate. It is not VLA against ACT. By default the method does not contain a VLA (DECIDED). First candidate GR00T N1.7 because our stack has a path for it; N1.5 may adapt from fewer demos [15] and pi0.5 did better than GR00T on this robot in [1] but needs more GPU memory. Whether a 48 GB L40S is enough is NOT RUN. Check licences and memory before planning cost.

## 10. Measurement

- **Primary metric:** task success with `success.py`, 100 episodes per trained policy, same evaluation seeds in every cell, base free, a fall counts as failure.
- **Demos to target:** smallest demo count whose mean success reaches the target, interpolated on a log scale. Fix the target before 6a from the pilot (PROPOSED: 0.7). If a curve never reaches it, write "more than 200".
- **Secondary:** falls, hand tracking error during the skill, time to finish, failure stage (approach, grasp, lift, place).
- **Uncertainty:** 100 episodes give at worst about plus or minus 10 points, 50 give about 14. Pooling 3 repeats gives a difference of two cells about plus or minus 8 points from episodes alone; body and seed spread add to this. The trained body is the unit of replication: show every body as a dot and give the mean and standard deviation over bodies. Do not treat 300 episodes as 300 independent samples.
- **Decision rule after 6a (PROPOSED):** continue if C minus A or D minus B is at least 10 points at 25 or 100 demos, with all three joint bodies above the mean of the separate bodies. Between 5 and 10 points: ask Kevin about adding 2 bodies per condition. Below 5: stop, check demo quality and body metrics, report, do not start 7.
- **Body repeats (DECIDED, Kevin, 2026-12-23).** Three skill runs on one body only measure the spread of skill training. So experiment 6 uses **3 separately trained bodies per condition, with one skill run on each** (a different skill seed per body). The run count does not change. The spread now contains body luck and skill luck together. Report mean, standard deviation and all three points; with n = 3 the standard deviation is rough, so never show it alone. Each body has its own conversion, demos and midtraining. Bodies 2 and 3 of each condition are trained only after the pilot (5) works with the first pair. Training recipe and settings are frozen before that; no body is replaced because its result is bad unless it fails the body gates, and every failure is reported.
- Fix targets, cells and rules in a committed file before 6a. Changes after that are listed as deviations.

## 11. Other threats to the result

| Threat | Handling |
|---|---|
| Separate body simply falls more | Same no fall gate; report success among episodes without falls as a secondary number |
| Joint side had more tuning | Equal compute and logged tuning on both sides |
| Interface differs | One interface file imported by both |
| Arm gains or gravity compensation differ [4] | One robot config for both, checked by an assertion at start |
| Midtraining data differ in quality between bodies | Same rules and report as in section 7 |
| Code changes in the middle | Freeze and tag after experiment 4. If a bug affects results, rerun both sides |
| Good simulated tracking, poor behaviour | Judge bodies by skills, not only by tracking error [1] |
| Scripted demos are cleaner than human demos | Stated as a limitation in every write-up |

## 12. What the results would mean

| Result | Allowed conclusion |
|---|---|
| Gap on floor pick, little on counter pick | Joint pretraining saves demos when the task needs the body |
| Gap on both | Joint pretraining makes skills easier to learn on this robot, provided the demo quality check passes |
| No gap | No demo saving found in our setting. Report the interval. Not proof of no effect |
| Gap without midtraining only | Midtraining covers the same need |
| Gap with ACT, none with the VLA | A strong pretrained policy already makes up for the body |
| Separate body better | Report it. Check conversion quality first |

Never claim: works on real robots, works for any sensor ("sensor can be swapped" is allowed once 8b runs), human demo savings.

## 13. Cost (INFERRED)

At 1.087 USD per hour for one L40S (`n3-L40x1-bigroot`).

| Item | GPU hours | USD |
|---|---|---|
| 6a, 24 ACT runs | S25 timing: 50 h at 100,000 steps, 15 h at 30,000 | about 62 or 24, with demos and tests |
| 6 in full, 96 ACT runs | about 70 to 230 | about 75 to 250 |
| Body training, one run | S22: about 3,500 updates at 625 per hour, so 5.6 h. JEPLO reports 12 h on a faster card | see next row |
| Final bodies, one clean run each (S24 estimate) | 6,500 updates at 465 per hour, about 14 h per body | about 15 per body, 91 for six. S25: 494 updates per hour alone, 339 next to a second training, so about 63 for six with two per GPU (INFERRED) |
| Evaluation, demo recording, midtraining, VLA | not estimated | not estimated |

Kevin approved the first step (6a) in outline on 2026-12-23. Kevin topped up on 2026-12-24; the amount is unknown to the planner. Measure one ACT run in the pilot and update this table before 6a. Agents never extend caps.

## 14. Code layout (PROPOSED, Kevin agreed in outline)

- Same repo, no fork. Study code may import Cerberus; Cerberus never imports study code.
- Reusable parts go in their normal folders: joint body under `policy/locomotion/`, interface under `policy/interfaces/`, skills under `policy/manipulation/skills/`, skill policies under `policy/manipulation/algorithms/`.
- Study-only parts (cell configs, run lists, analysis, plots) go in `experiments/few_demo_skills/`. This is a small exception to `project_structure.md` rule 2, to be added there.
- JEPLO code stays in its isolated GPLv3 plugin. A body trained by extending that code lives there too.
- At paper time the study folder can move to its own repo, pinned to a Cerberus release.

## 15. Open decisions

| # | Decision | Planner's proposal | Who |
|---|---|---|---|
| 1 | Account balance | Needed before 5b and 6a | Kevin |
| 2 | Posture source for floor pick on the separate body | Whole-body IK. Kevin agreed 2026-12-23 | closed |
| 3 | Repeats of the bodies | 3 per condition. Kevin agreed 2026-12-23 | closed |
| 4 | Success target for "demos needed" | 0.7, fixed after the pilot | planner |
| 5 | VLA model | GR00T first, check memory | planner |
| 6 | How much terrain in pretraining | Half of the robots. Kevin agreed 2026-12-24 to include it now | closed |
| 7 | Schedule for the final bodies | One clean run from `joint_body_v1_init`, about 6,500 updates (S24 estimate). Final proposal in the S25 freeze package | planner, then Kevin |

## 16. Rules for agents using this doc

- Follow section 8 of `claude/session24_handoff.md`, still valid in S25 (no worktrees, only the coordinator commits, secrets, R2, boxes, honest labels).
- Bodies trained while the recipe is still changing (v1 to v4) are never used in the comparison. Final joint and separate bodies start from the same weights (`joint_body_v1_init`) with a frozen recipe and equal updates.
- Do not start an experiment before its gate is passed, and do not add experiments.
- Reuse published code and recipes first; record each in `docs/techniques.md` with its licence.
- Report every number with n, seeds, interval and label. Report negative results.
- Update the status column in both research docs when an experiment ends.

## 17. References

1. Xu et al. 2026. QuadArm-VLA: Shaping Vision-Language-Action Systems for General Quadrupedal Whole-Body Loco-Manipulation. [2611.40244](https://www.alphaxiv.org/abs/2611.40244?utm_source=alphaxiv-mcp&utm_medium=mcp)
2. Li et al. 2026. Informing the Base Policy with Manipulator State for Coordinated Quadrupedal Loco-Manipulation. [2612.16279](https://www.alphaxiv.org/abs/2612.16279?utm_source=alphaxiv-mcp&utm_medium=mcp)
3. Wang et al. 2026. LocoManiLab: A Unified Testbed for Data, Policies, Controllers, and Deployment in Humanoid Loco-Manipulation. [2610.30876](https://www.alphaxiv.org/abs/2610.30876?utm_source=alphaxiv-mcp&utm_medium=mcp)
4. Bronars, Park, Agrawal 2026. Tune to Learn: How Controller Gains Shape Robot Policy Learning. [2604.02523](https://www.alphaxiv.org/abs/2604.02523?utm_source=alphaxiv-mcp&utm_medium=mcp)
5. Yuan et al. 2026. JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion. [2609.15770](https://www.alphaxiv.org/abs/2609.15770?utm_source=alphaxiv-mcp&utm_medium=mcp), [code](https://github.com/ASIG-X/JEPLO)
6. Qian et al. 2026. QLIMB: End-to-End Whole-Body Control for Quadruped Loco-Manipulation and Balance on Complex Terrains. [2612.04860](https://www.alphaxiv.org/abs/2612.04860?utm_source=alphaxiv-mcp&utm_medium=mcp)
7. Zhao et al. 2023. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT). [2304.13705](https://www.alphaxiv.org/abs/2304.13705?utm_source=alphaxiv-mcp&utm_medium=mcp)
8. Li et al. 2026. PolyMorphWBC: Whole-Body Control from End-Effector Trajectories for Quadrupedal Mobile Manipulation across Arm Morphologies with Extended Reach. [2611.15117](https://www.alphaxiv.org/abs/2611.15117?utm_source=alphaxiv-mcp&utm_medium=mcp)
9. Wang et al. 2025. ODYSSEY: Open-World Quadrupeds Exploration and Manipulation for Long-Horizon Tasks. [2508.08240](https://www.alphaxiv.org/abs/2508.08240?utm_source=alphaxiv-mcp&utm_medium=mcp)
10. Guo et al. 2026. Learning Terrain-Aware Whole-Body Control for Perceptive Legged Loco-Manipulation (TA-WBC). [2605.31343](https://www.alphaxiv.org/abs/2605.31343?utm_source=alphaxiv-mcp&utm_medium=mcp)
11. Elanjimattathil Vijayan et al. 2026. Perceptive whole-body loco-manipulation in the wild. [2612.00607](https://www.alphaxiv.org/abs/2612.00607?utm_source=alphaxiv-mcp&utm_medium=mcp)
12. Zhang et al. 2025. Learning Multi-Stage Pick-and-Place with a Legged Mobile Manipulator (SLIM). [2509.03859](https://www.alphaxiv.org/abs/2509.03859?utm_source=alphaxiv-mcp&utm_medium=mcp)
13. Wang et al. 2026. HumanoidArena: Benchmarking Egocentric Hierarchical Whole-body Learning. [2606.17833](https://www.alphaxiv.org/abs/2606.17833?utm_source=alphaxiv-mcp&utm_medium=mcp)
14. Wang et al. 2026. Cross-Terrain VLA: Vision-Language-Action Learning for Coordinated Quadrupedal Mobile Manipulation across Terrains. [2612.21441](https://www.alphaxiv.org/abs/2612.21441?utm_source=alphaxiv-mcp&utm_medium=mcp)
15. Chand, Villa Floran 2026. How Many Demonstrations Does a VLA Need? On the Sample Efficiency of VLA Finetuning. [2611.09964](https://www.alphaxiv.org/abs/2611.09964?utm_source=alphaxiv-mcp&utm_medium=mcp)
16. Ha et al. 2024. UMI on Legs: Making Manipulation Policies Mobile with Manipulation-Centric Whole-body Controllers. [2407.10353](https://www.alphaxiv.org/abs/2407.10353?utm_source=alphaxiv-mcp&utm_medium=mcp)
17. Duan et al. 2026. Assessing the Marginal Utility of Exocentric Head Views in UMI-Style Large-FoV Wrist-Camera Manipulation. [2610.14075](https://www.alphaxiv.org/abs/2610.14075?utm_source=alphaxiv-mcp&utm_medium=mcp)
