# Few demo skills: detailed research design (for agents)

Version 7, 2026-12-28 (S26 results; slow walking and grip fixes; small ACT trial before the final bodies; new cost). Version 6: S25 results (**route change**: the skill policy commands the hand directly and the joint body is used as trained; the separate body gets a live IK; unknown object weight; demo variety; bodies bought in steps). Version 5: S24 results, arm locked on stairs, arm sag, new cost estimate. Version 4: S23 results, arm cameras only, stairs and boxes in the recipe. Version 3: S22 results, reasons for expecting a gain revised. Version 2: body repeats changed to 3 per condition. Owner: Kevin. Written by the planner.
Human summary: `claude/few_demo_research_plan.html`. If the two disagree, stop and ask the planner.

**What this doc is.** The design of the mini research project inside Cerberus. It is not a handoff: it launches nothing and authorises no spend. The current handoff is `claude/session27_handoff.md`: finger shape and a lasting grip, slow walking for both bodies, scripts tested in small steps.

**What it replaces.** The leg plan in `claude/session21_handoff.md` section 4 (v2.2a, v2.2b, the trajectory bank with unchanged rewards). The standing rules, box runbook and reporting format are carried over in `claude/session27_handoff.md`.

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
| Method | Pretraining (RL, body) -> midtraining (imitation, several skills) -> fine tuning on an unseen skill |
| Manipulated variable | How the body was pretrained: joint or separate. Second factor: midtraining or none |
| Second purpose | Validate the Cerberus arm pipeline. Even a negative result must leave working legs, a working arm and a working skill pipeline |
| Scope | Simulation only. Go2 + ARX5. Isaac Sim 6.2.0, Isaac Lab 3.0.0, Arena 0.4.0, LeRobot 0.7.1 |

Terms: **body controller** = low level policy, robot state and LiDAR in, motor targets out. **Skill policy** = cameras and robot state in, body controller commands out (ACT or a VLA). It is the same network type on both sides, trained separately for each body. None has been trained for this study yet. **Joint body / separate body** = the two pretraining conditions. **Demo** = one successful recorded episode of a task.

## 2. Why this question

- The practical problem is the cost of new skills. Our recipe is aimed at someone who has a pretrained body and a midtrained skill policy and wants one more skill from few demos.
- The usual way to save demos is to improve the skill policy (larger pretrained models, more data sources). We change the body underneath it.
- Mechanism we propose (INFERRED): if the body already coordinates, the demos and the commands the skill policy must predict are simpler and more consistent, and small prediction errors do not become missed reaches or, on harder ground, falls.
- Pretraining helps midtraining **through the command interface**, not through shared weights. Midtraining helps the new skill **through shared weights**. Do not describe the first as weight transfer.

## 3. Prior work and what it lets us claim

Read level: F = we read methods and results, P = partly read (extracts of the relevant pages). All are preprints or author versions on arXiv.

| Paper | Relevant finding (PAPER) | Use for us | Read |
|---|---|---|---|
| QuadArm-VLA [1] | Go2 + ARX X5, Isaac Lab. Training without simultaneous loco-manipulation raises hand error from 5.9 to 19.1 cm; without the two-head value function 15.5 cm. The joint policy is re-expressed as a decoupled controller (arm joint PD, learned base tracks arm-mount roll and pitch and base velocity), trained on rollouts of the joint policy: hand error down 34%, reachable workspace up 22% (4.7 to 3.1 cm, flat ground). Drawer progress goes from 40 to 78% with pi0.5 and 0 to 62% with GR00T N1.7 when the decoupled interface replaces hand poses. Midtraining on 2 tasks (400 and 500 demos): object transport 50 to 80% at 50 demos; box pushing 0 to 65% at 100 demos; final performance not improved, gains not monotonic. Controllers with near equal simulated error behaved very differently on the real robot | Template for pretraining and midtraining; its conversion step is our backup. It does **not** compare demo counts between joint and separate bodies | F |
| Li et al. [2] | A base policy that receives a 5-number message from the arm. Replacing only the base policy raises mean vision-based grasp success from 40.68 to 58.35% (17.68 percentage points) | Better base, better skill, at fixed skill method | P |
| LocoManiLab [3] | Humanoids. Two skill policies across five controllers, plus a study of demo scale (10, 30, 50 demos) | Closest prior. Controllers there also differ in interface and data, so the cause is not isolated | P |
| Tune to Learn [4] | Behaviour cloning works better with compliant, overdamped position gains; stiff and overdamped gains hurt sim to real transfer | The arm gains are a confounder: identical in both conditions | P |
| JEPLO [5] | LiDAR walking without a map, no arm. PPO, 4,096 envs (3,072 teacher, 1,024 student), 15,000 iterations in the benchmark, about 12 h on an RTX 6000 Pro. Stairs (0.2 m rise) 59.2%, against PIE 54.8 and WMP 57.8. 0.5 m box 100%, against 56.2 and 7.8 | Our base method. Code is GPLv3 | F |
| QLIMB [6] | Go2 + ARX X5, one end to end policy on complex terrain, separate modes for walking and manipulating, contact reward for standing still | Evidence that the joint policy is feasible, and a source for standing rewards | P |
| ACT [7] | Action chunking transformer | First skill policy | P |
| PolyMorphWBC [8] | Learned base coordinator with IK arm and frozen locomotion, 93.95% completion on held-out arms, 2.30 cm error | Shows that a separate design can be strong. The separate baseline must be good | P |
| ODYSSEY [9] | Go2 + arm, one 18-joint policy with a height map; long tasks 41 to 70% in simulation | Joint policies with terrain input exist; we do not claim that as new | P |
| TA-WBC [10] | B2 + Z1, terrain-aware whole-body policy with a hand target defined on the foot contact plane. Hand error 2.5 cm against 7.6 cm for blind legs + IK on simple ground; 4.2 against 15.5 cm for perceptive legs + IK on complex terrain | A joint body is not imprecise by nature. Also a warning: IK on top of separate legs can be weak, so ours must be made strong | P |
| Perceptive loco-manipulation [11] | ANYmal with arm, perceptive whole-body policy. Mean hand error 1.58 cm and 0.91 degrees on the real robot | Joint control can be precise | P |
| SLIM [12] | Go1 + WidowX, camera policy trained in simulation, nearly 80% real success | Reference level for pick and place | P |
| HumanoidArena [13] | Tests transfer of skills across low level trackers | Swapping controllers under a skill is fragile. Relevant to extra 8a | P |
| Cross-Terrain VLA [14] | Quadruped + arm VLA with terrain input, 53.2% on uneven terrain | Related, does not isolate body pretraining | P |
| VLA sample efficiency [15] | pi0.5 needs 2 to 5 times fewer demos than pi0. Within GR00T, N1.5 adapts better than N1.6 and N1.7 on 3 of 4 suites | VLA choice for experiment 7 | P |

**Allowed novelty statement:** "In a focused search we found no study that isolates joint against separate body pretraining and measures demos needed for a new skill." Never write "first" or "no prior work" without a full review.

**Not new, do not claim:** joint leg and arm RL, perceptive whole-body control, decoupled interfaces, midtraining for legged VLAs, LiDAR walking.

**Ours:** (a) JEPLO's LiDAR encoder and training scheme extended to an 18-joint body with a hand target; (b) the controlled comparison.

## 4. Current state of Cerberus

MEASURED, one training seed. Sources: S24 and S25 final reports. `reached` = within 5 cm and 20 degrees for 1 second.

| Test | S23 (v2) | S24 (v3) | S25 (v4) | v2.1 |
|---|---|---|---|---|
| Normal targets, reached | 89.0% | 96.5% | 98.1% | 31.4% |
| Low targets, reached | 28.1% | 93.4% | 98.8% | 17.6% |
| Floor pick poses, reached | 25.0% | 87.5% | 97.3% | 21.5% |
| Reaching while walking | 79.3% | 88.3% | 94.5% | 18.8% |
| Stairs 10 cm up / down | 0 / 99.6% | 96 / 1% | 100 / 100% | 100 / 100% |
| Stairs 15 cm up / down | 0 / 60% | 41 / 0% | 100 / 100% | 100 / 100% |
| 20 cm box | 0% | 3% | 100% | 100% |

v4 crosses at 0.46 to 0.52 m/s for a 0.5 m/s command, leans less than 2 degrees, and never fell in these four flat tests. Beyond the goals: 20 cm stairs up 61%, 30 cm box 74%. Worse than v3: 11% falls (v3 6.5%) in the old test with partly unreachable targets. The arm must be held still on stairs (`arm_mode: lock`); with a loose arm, 15 cm up was 50%.

**Settled in S25:** gravity help brings the hand to within 0.02 cm without load (it was 13 cm) at 69% of motor strength; so far only on the separate body. **Camera:** Pi Camera 3 Wide on the last arm link, no depth. **GPU:** two trainings on one card slow v4 by 31%.

**S26 (v5 = v4 + gravity help; practice separate body, 1,000 updates, with live IK), MEASURED, one training seed:**

| Test | Joint v5 | Separate |
|---|---|---|
| Normal / low / floor targets, reached | 98.6 / 99.6 / 99.2% | 97.9 / 98.8 / 99.6% |
| Reaching while walking, normal / stricter rule | 96.9 / 78.5% | 98.0 / 98.0% |
| Hand drop with 0.6 kg, estimator off / on | 0.2 to 0.5 cm / about the same | 2.7 to 5.3 / 0.6 to 2.7 cm |
| Hand delay | 0.06 s | 0.08 s |
| Asked for 0.20 m/s | 0.06 m/s | 0.02 m/s |
| Scripts of 50: floor pick (not clean) / counter pick / pick and place / drawer | 39 / 37 / 43 / 35 | 26 / 47 / not run / 42 |

Small corrections of 1 to 2 cm arrive on both bodies, so the conversion of section 6.2 stays parked. 56 of 81 script failures are lost grips, 9 are the body, 0 are falls. Scripts are not learned skills: these numbers do not test the hypothesis.

**Warning for the hypothesis:** the separate body with live IK reaches as well as the joint body. The joint body is clearly better only at holding weight and letting go. The gap in demos may be small. That is why a small ACT trial on the practice bodies comes before the final bodies are bought.

**Open after S26:** finger collider probably too rough, shallow holds, slow walking, LiDAR does not see the cabinet, drawer handle out of view at the start in 11 to 21% of tries.

**What changed in our reasoning:**

1. **The old falls came mostly from the ground.** v2.1 replay: 76.6% on parkour ground, 99.2% on flat ground, same script. On flat floors falling is not the main difference between bodies. Expect any demo saving to come from **reach, accuracy and coordination**. Falls may matter again on rough ground or when carrying while walking (v2 earlier: 0.81 / 0.17 / 0.09 no fall at 0.5 / 0.75 / 1.0 m/s, n = 64 each; ground type to be checked).
2. **v2.1 is not the separate body.** It has another arm controller, so part of the accuracy gap may have nothing to do with joint training. Use v2.1 only as a progress check.
3. **Counter pick may show no gap at all** once both bodies hold the hand well. That supports H2 and makes the floor pick the key test.
4. **"Success" in S22 test and video names meant "did not fall".** From S23: `no_fall` and `reached` are separate. `reached` = within 5 cm and 20 degrees for 1 s.

**Skills:** the drawer student (42/50) and pick and place (13/50) used a camera fixed in the room. They do not count for gate 4 and must be retrained with the arm camera. Also open: the drawer student scored 25/50 with the base pinned, unexplained; the drawer teacher's 256/256 is on selection seeds; how many steps ACT executes before predicting again.

## 5. System layers and interface

| Layer | Input | Output | Status |
|---|---|---|---|
| Planner | instruction, scene state | skill order | exists, not part of this study |
| Skill policy | **arm-mounted camera only** (DECIDED, Kevin 2026-12-24), proprioception (and language for a VLA) | interface commands, as chunks | ACT first, then VLA |
| Body controller | interface commands, LiDAR, proprioception | 18 joint targets. Joint: one policy. Separate: leg policy + live IK | this study |

**Shared command interface (same for both bodies, non-negotiable; DECIDED, Kevin 2026-12-26):** hand position and angle in the frame v4 uses, gripper, base velocity (vx, vy, yaw rate), `arm_mode` (reach or lock). A command guard limits hand speed and pulls unreachable targets back to the edge of the reachable area. Versions up to 5 used arm joints plus roll, pitch and height, as in [1].

**Why the change.** v4 already reaches 97 to 99% of standing targets, and the conversion added a step that does not work yet. Using the body as trained also keeps its live coordination, which is the thing we study. **Risk:** in [1] a VLA made less progress with direct hand commands (drawer 40 against 78% with pi0.5, 0 against 62% with GR00T). Their reasons: left-over hand error (4.7 cm, ours is about 2 cm or better) and late response, which a policy that plays out a series of actions cannot correct. TA-WBC [10] finds a joint body more accurate than legs + IK. S26 measures our delay and small corrections. Let ACT look again more often.

**When to go back to the conversion:** small corrections of 1 to 2 cm do not arrive, delay is over 0.3 s, or ACT on the joint body fails and the logs show the body as the cause. Planner and Kevin decide, not agents.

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
| Velocity command | \|v\| in 0.5 to 1.0 m/s when nonzero, true standing is rare | standing in a large share of episodes (start at 40%), slow walking 0 to 0.5 m/s, then up to 1.0. From v6: 30% of walking robots at 0.05 to 0.30 m/s, half of them without turning, and the narrow speed reward also on flat ground | PROPOSED |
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

### 6.2 Conversion to a precise controller (PARKED BACKUP since 2026-12-26)

Idea: record rollouts of the joint body (arm joints, roll, pitch, height, velocity), then train a leg policy to track the body part while joint PD moves the arm, on full transitions as in [1]. Code and tests exist. Do not work on it unless the conditions in section 5 are met.

### 6.2b Arm help and unknown weight (same for both bodies)

- **Gravity help** cancels the arm's own weight. The joint body gets it through a short extra training (v5, S26); the final recipe includes it from the start.
- **Object weight is never given to the robot** (Kevin, 2026-12-25). Two answers: hidden payload of 0 to 0.6 kg on half of the robots in training, and a weight estimator that compares motor torque with the torque for the arm alone, only while the gripper holds something, and adds a limited, slowly changing force. No integral on joint position error, since the joint body aims off target on purpose.

### 6.3 Separate body (control condition)

It must be a good controller, or the comparison means nothing.

- **Same:** code, network size, LiDAR encoder, command interface, arm PD gains, gravity help, weight estimator, command guard, terrain, disturbances, total environment steps, and tuning effort. Log the tuning runs of both sides.
- **Same:** the legs train with a moving arm and see the arm joint state.
- **IK at runtime** turns the shared hand command into arm joints, roll, pitch and height. It uses the **measured** body pose, so the arm corrects for errors of the body, and it prefers a level body at normal height.
- **Different, the intended difference:** joint = coordination learned in training; separate = legs that never receive or are rewarded for the hand target, coordinated by a planner (IK). Its arm motions and its roll, pitch and height commands are sampled independently, so it can crouch when told to but has not learned which posture helps which reach.
- Must pass the same no fall gate (at least 95%).

This is a deliberately strong baseline. A separate body that cannot crouch at all would make the floor pick impossible and the result trivial. **What changed with the new route:** arm control now differs too (policy against IK), not only leg training. Write the claim as "learned coordination against separate legs with whole-body IK", which is also the usual way to build such robots.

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

**Same scripts for both bodies.** Both follow the same hand path. The joint body chooses the crouch by itself; the separate body gets it from the live IK. One grasp chooser for all skills; scripts are changed for both or for none.

**Variety (Kevin asked, 2026-12-25).** Failed tries are thrown away, so hard positions can go missing. Draw scenes cell by cell from a grid; fill every cell; report success per cell; under 70% in a cell, fix the script or shrink the area for demos and tests on both bodies. Vary object position, angle, weight and friction, robot start, light and table colour. A third of the episodes contain a small mistake that the script corrects. Even the 25-demo subset covers the area. Keep a scene only if both bodies solved it, and report each body's own success rate. **Kept demos need a deep, still grip** (from S27: hold check before lifting), because ACT copies what it sees.

**Trap: cleaner data is not easier learning.** For both bodies report the expert's success rate, attempts needed per kept demo, episode length, action smoothness and open-loop replay success. If the joint side has clearly better demos, the claim becomes "the recipe needs fewer demos", not "the body makes learning easier". The matched scenes and equal hand paths above make this easier to check on both skills.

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
| 2 | Joint body: train, test alone | Section 6.4 plus hand angle and `reached`. **Decision point:** if it does not beat v2.1, fix it before anything else | IN PROGRESS: v1 (S22), v2 (S23), v3 (S24, all flat goals met), v4 (S25, stairs goals met), v5 with gravity help (S26, all goals met), v6 with slow walking (S27) |
| 3 | Separate body with live IK: train, test alone | Section 6.4 no fall gates | Practice version passes the gates (S26), slow walking in S27, final NOT RUN |
| 4 | Drawer skill, base free, arm camera | At least 0.85, n = 100. Then tag a frozen version | NOT RUN |
| 5 | Pilot: **floor pick** (was drawer), ACT, the two **practice** bodies, 25 and 100 demos, no midtraining, 4 runs (PROPOSED 2026-12-28) | Pipeline runs end to end, training steps fixed. An early hint only, never a study result | After S27 |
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
- **Body repeats (DECIDED, Kevin, 2026-12-23).** Three skill runs on one body only measure the spread of skill training. So experiment 6 uses **3 separately trained bodies per condition, with one skill run on each** (a different skill seed per body). The run count does not change. The spread now contains body luck and skill luck together. Report mean, standard deviation and all three points; with n = 3 the standard deviation is rough, so never show it alone. Each body has its own demos and midtraining. Bodies 2 and 3 of each condition are trained only after the pilot (5) works with the first pair. Training recipe and settings are frozen before that; no body is replaced because its result is bad unless it fails the body gates, and every failure is reported.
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
| Separate body better | Report it. Check delay and hand error of the joint body first |

Never claim: works on real robots, works for any sensor ("sensor can be swapped" is allowed once 8b runs), human demo savings.

## 13. Cost (INFERRED)

**After S26:** first pair of final bodies 28 to 31 USD over four boxes, or 25 to 28 on one long box. Six bodies about 68 to 94 USD (S25 estimate, probably low). First 24 ACT runs about 62 USD. **Order:** S27, then the small ACT trial on the practice bodies, then one joint and one separate final body, then the other four. Balance after S26: 8.14 USD.

At 1.087 USD per hour for one L40S (`n3-L40x1-bigroot`).

| Item | GPU hours | USD |
|---|---|---|
| 6a, 24 ACT runs | about 17 to 58 | about 20 to 65 |
| 6 in full, 96 ACT runs | about 70 to 230 | about 75 to 250 |
| Body training, one run | S22: about 3,500 updates at 625 per hour, so 5.6 h. JEPLO reports 12 h on a faster card | see next row |
| Final bodies, one clean run each (S24 estimate) | 6,500 updates at 465 per hour, about 14 h per body | about 15 per body, 91 for six. Two per GPU may cut this; measured in S25 |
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
| 7 | Schedule for the final bodies | One clean run from `joint_body_v1_init`, 6,500 updates, planner agrees with the S25 report; Kevin confirms when he tops up | Kevin |
| 8 | Skill commands | Hand pose and base velocity on both bodies, joint body used directly. Kevin agreed 2026-12-26 | closed |
| 9 | Gravity help on the joint body too | Yes, Kevin agreed 2026-12-26 | closed |

## 16. Rules for agents using this doc

- Follow section 8 of `claude/session27_handoff.md` (no worktrees, only the coordinator commits, secrets, R2, boxes, honest labels).
- Bodies trained while the recipe is still changing (v1 to v6, and the practice separate bodies) are never used in the comparison. Final joint and separate bodies start from the same weights (`joint_body_v1_init`) with a frozen recipe and equal updates.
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
