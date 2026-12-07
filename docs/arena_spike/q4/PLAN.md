# GRASP FIX PLAN (Q4): ISOLATE THE BUG BY REMOVING LAYERS

(Kevin's plan, verbatim, as received by the coordinator on 2026-12-07. Coordinator additions live in CONTRACT.md and
the briefs, never in this file.)

Audience: the coordinator, and the agent Q3 (runs unattended, never asks questions). Kevin owns decisions and budget. Where this plan leaves a choice open, take the cheaper, more reversible option and log it. Never print, echo, commit or repeat any key, token or .env value. Merge nothing.

## 0. GOAL AND "DONE"

Goal: a scripted ARX5 pick that works on the CURRENT stack (Sim 6.2, Lab 3.0, Arena 0.4.0), so demos can be collected and the imitation-learning work can start. The manipulation research is the point; this is plumbing and it has taken too long.

DONE means: at least 5 of 10 attempts HELD (tag from the Q3 handoff: cube rises 8 cm or more and stays within 1 cm of the pad midpoint for 1 s), through the REAL pipeline (Lab relative-IK action, the pick script, the normal Arena cube), with the config committed. After that: annotate, generate demos, convert to LeRobot, as W2a did.

The W2a revival (old stack) is a FALLBACK, not the first move. Do not start it unless a stop rule below sends you there.

## 1. WHAT WE KNOW (from Q3's reports, not re-run by the planner)

- Pads start within 2.0 to 2.4 mm of the cube centre; during the close the hand rises 21 to 26 mm (E4 repeated: 23.7, 26.0, 21.3 mm), pads end 2.4 to 2.7 cm above the cube centre, the cube moves under 3 mm, nothing is held.
- With NO cube (E0) the rise is only 1.4 to 2.4 mm. So the rise needs contact with the cube.
- Rise grows with gripper drive (reported: +0.8 cm at 3e2, +2.4 cm at 1e3, +4.4 cm at 5e3). 5e3 expels the cube, 3e2 cannot close.
- The arm uses Lab's relative IK. A "hold" during the close is a zero command (`env.step(hold)`), and each command re-anchors on the CURRENT pose (the embodiment code says so). So a push from contact is not restored. This is the leading suspect, and it is a bug in OUR hold logic, not the stack. It is INFERRED, not tested. Check it against the Lab 3.0 source.
- The finger collider is a convex hull of the whole finger STL: a wedge, about 27 to 31 degrees. W2a used the same hull and picked with a 4.0 cm cube. Second suspect.
- Gripper gains are provisional and untuned (stiffness 1e3 N/m, damping 100, effort limit 50 N, "not from a datasheet"). Third suspect.
- The Franka control (0 of 10) and Lab's own lift (1 of 10) are NOT clean evidence about the stack: it is not recorded whether they used our pick script and hold logic. Check which script each used.
- Not tested: friction (pads have no physics material), solver iterations, CCD, contact and rest offsets, tunnelling.

## 2. METHOD: A LADDER THAT REMOVES ONE LAYER PER RUNG

Each rung removes a layer of our stack and asks one yes or no question. The driver runs the rungs automatically and branches by the rules below. Do not improvise beyond two extra variants per rung, and log each one.

Rung 1 removes the arm controller and the planner. Rung 2 puts the controller back. Rung 3 puts the real pose and timing back. Rung 4 is acceptance. Rung R is a reference check on the stack, used only if Rung 1 fails everywhere.

## 3. CPU PREP (free; do ALL of it before any box exists)

C1. Closed-loop hold. In the pick script and the Q3 driver, during close, hold and lift: each env step command delta = clip(target_pose - current_eef_pose) to the action scale, with the target fixed at the planned grasp pose (during lift the target z rises at a set speed). Zero-delta holds are forbidden in those phases. Unit-test on a fake env: apply a constant push; the servo restores the pose within tolerance, a zero-delta hold drifts.

C2. Rigid-arm mode for Rung 1. A harness mode that bypasses IK: set the arm joint position targets directly (absolute), at the pre-grasp joint configuration, with arm stiffness and damping raised (x10, log the values and verify them with the read-back gate). For the lift, solve the vertical 10 cm once with the same DLS IK and replay the joint targets as an absolute trajectory.

C3. Read and report, with values: ARX5_ACTUATOR_GAINS (all arm joints), the IK action scale, env dt and decimation, the gripper close command (0.0 target) and open command, the finger joint travel, the cube size and mass and friction, the pad material (none). Compare the arm gains with Lab's own Franka high-PD config from the Lab source, and say whether the ARX5 arm is far softer. Quote the Lab source file and line for the Franka values. Do not use memory.

C4. Check how the Franka control (q5) and "Lab's own lift" were run: which script, which action mode, which hold. Report. If they used our pick script and hold, say that they are not independent evidence about the stack.

C5. Fix the E5B bug (the substitute 4.0 cm box has no contact reporter). Make the 4.0 cm cube work or drop it, and say which.

C6. Read the raw contact normals in ~/cerberus-results/q3_e/ (E4 and E0). Report normal direction relative to the finger axis, force over time, and when contact starts versus when the hand starts to rise. Produce a side-view animation and a plot of pad and cube positions from the logged traces. Label it a plot from traces, not a simulation render.

C7. Build the driver with the rungs and rules below, with CPU tests for every branch. Run it end to end on CPU against a fake environment that exercises the REAL result writers, verdict logic and upload function. Preflight attribute chains with scripts/host/preflight_ga_api.py. Run the box-side steps in a dry-run mode. A mock that skips the writers does not count.

C8. Capture stills (3 per attempt: pregrasp, end of close, top of lift) and per-step traces for every attempt. Video is a separate launch at the very end (section 7).

## 4. THE LADDER (GPU, ONE BOX, in-process resets, 3 trials each unless stated)

Common settings: fixed base, normal cube, commanded offset 0, gripper drive 1e3, wedge hulls unless the variant says otherwise. For every trial log: end-effector rise during the close (mm), arm joint tracking error, finger separation, cube displacement, raw PhysX contact normals pad-to-cube, the HELD tag. Write and upload each variant's result as soon as it finishes.

### Rung 1: gripper physics only (rigid arm mode, no IK)
Cube teleported to the pad midpoint, aligned. Close. Then lift 10 cm on the absolute joint trajectory.
- G0: current settings (wedge hulls, no pad material, drive 1e3).
- G1: slow close ramp over 2 s.
- G2: pad boxes (flat, 5 mm or more thick) replacing the hulls.
- G3: friction 2.0 on pads and cube, combine mode max (verify with the read-back gate that it was applied).
- G4: gripper stiffness and effort x3.
- G5: solver iterations position 64, velocity 16.
- G6: finger contact offset 0.01, rest offset 0.
- G7: CCD on and physics dt halved (or 2x substeps).
- G8: G1+G2+G3+G4+G5+G6+G7 together (kitchen sink).

Branches after Rung 1:
- G0 HELD in 2 of 3: gripper physics is fine. The bug is in the controller, the pose or the timing. Go to Rung 2.
- G0 not HELD but some variant HELD: that variant is a physics fix. If only G8 holds, run leave-one-out on G8 (7 variants) and keep the smallest set. Adopt it as the default and go to Rung 2 with it applied.
- Nothing HELD, including G8: look at the tags. PENETRATION, EXPELLED, BLOCKED, or contact present with the cube slipping each point to a different next step: PENETRATION -> check collision approximation on the cube and the pad shapes and rerun G2 with 10 mm thick boxes; EXPELLED -> log the contact normal direction and rerun G2 and G3; BLOCKED but slipping -> extend G3 and G4 to x10 and test a half-speed lift. If none of these explain it, go to Rung R.

### Rung 2: put the controller back (real pick script, relative IK)
Use the physics settings Rung 1 selected (G0 if it held). Variants:
- K0: zero-delta hold (the current behaviour). This is the control; it must reproduce the 21 to 26 mm rise.
- K1: closed-loop hold (C1).
- K2: closed-loop hold plus arm gains x3 and damping x3.
- K3: zero-delta hold plus arm gains x3 (what E3 was meant to be).

Branches:
- K1 or K2 rise under 5 mm and HELD in 2 of 3: the hold was the bug. Adopt it. Go to Rung 4.
- K0 does not reproduce the rise (under 10 mm): stop. The failure is not stable. Report the spread and what differed.
- K1 and K2 still rise 15 mm or more but Rung 1 G0 held: the controller is still pushed. Log the arm joint error over the close and the IK action magnitude. Try absolute-mode IK if the action config supports it (one extra variant). Report.
- Rise gone but not HELD: go to Rung 3.

### Rung 3: real pose and timing (only if the rise is gone but nothing is held)
- Geometry: cube centre within 8 mm of the pad midpoint along the closing axis at the moment of the close; log the offset vector.
- Run offsets 0, -0.012 and -0.019 (the counter limits the lowest reachable offset; log which limit binds).
- Timing: settle delay of 0.3 s before the lift, lift at half speed.
- Mount z: if the planner or the grasp targets assume the arm base at z 0.0, test z 0.0 against 0.07.
Pick the best, go to Rung 4.

### Rung 4: acceptance
10 attempts at the committed config through the real pipeline. Gate: at least 5 of 10 HELD. If it passes: annotate, generate demos as W2a did, save the HDF5, check the LeRobot version question (v2.1 against the trainer's lerobot), upload, STOP and report.

### Rung R: reference check on the stack (only if Rung 1 fails every variant)
Run Lab's own Franka cube lift (or stack) reference with ITS OWN controller and config, UNMODIFIED, 10 attempts. This answers one question: can this stack grasp a cube when nothing of ours is involved?
- 5 of 10 or more: the stack is fine and our asset, collider or gripper setup is wrong. Continue Rung 1 deeper (collider geometry, per-pad contact normals) and report.
- Under 5 of 10: the stack is the problem. Stop the ladder and go to the W2a revival (Track B item 4).

## 5. STOP RULES AND BUDGET

- Cap for the ladder session: 2.5 h and 2.7 USD (my estimate for the full ladder is 1.5 to 2.5 h). Kevin approves raising the track cap to 7.5 USD / 6.9 h by sending this plan. Enforce the cap yourself from ledger timestamps. At 80% of either number, skip to Rung 4 with the best known config or write the report.
- If a rung produces a result that no rule here covers, stop and report. Do not improvise a new plan.
- If the GPU gate fails or a Kit launch crashes, use the retry rules in section 7. Do not create a second box without checking the cap.

## 6. PARALLEL TRACKS (CPU only, no GPU spend; start now, separate agents)

Track B: W2a reserve. (1) Why did Q2's attempt to bring up the W2a-pinned stack never reach a pick? Find the logs and the exact failing line. (2) Can each W2a pin be fetched today (Sim 6.1.0-rc.26, Lab bb0c8e1b9, Arena 311d0f0f)? Metadata or HEAD requests only; no multi-GB downloads to the laptop. Also report which stack versions the Oct 25 container image contains. (3) Locate every W2a artifact: the 10 seed demos, annotated and 20 generated demos (HDF5), any videos, the scripts or bytecode. List paths and sizes. (4) Only if a stop rule sends you here: the W2a revival box, with the asset recipe (UrdfConverter convex_hull on the patched X5A URDF, assembler fuse, mount z 0.0), a 4.0 cm cube, W2a's own seed pick, 10 attempts, then dump physics settings on BOTH stacks and diff them.

Track C: IL pipeline. If Track B item 3 finds any W2a demos, convert them to LeRobot, check the version question, write a loader and a training smoke test (a few steps of one behaviour-cloning architecture), keep it modular so more architectures slot in. Report what loads, what breaks, the data size. If no demos are recoverable, say so and stop.

## 7. BOX RULES (binding)

- Exactly one box at a time, created through the checked recipe with --key-name s17q-key. No subagent creates a box.
- Every Kit launch gets the startup-crash retry (exit 139, up to 3 tries) and OPENBLAS/OMP/MKL_NUM_THREADS=1.
- GPU gate before each launch (nvidia-smi -L through the container entrypoint). If a variant dies in under 5 s with "No CUDA GPUs are available", relaunch it once.
- Do not start the video launch while any earlier Kit process is alive. Video comes last, in its own launch, only after all data is uploaded and only if at least 0.15 h of the cap remains. Record one attempt of K0 (the failing control) and one of the best variant, close side view plus a wider view, 640x360, slowed to 0.25x. On an out-of-memory failure retry once at lower resolution with one camera; then stop and rely on stills and the trace animation.
- Do not delete the box until the ladder finishes or the cap is reached. Do not set your own caps.
- The box gets only the R2 credentials in a scoped rclone config. No repo .env, no other keys. SSH only from Kevin's current /32. Box-side poweroff timer at cap plus 10 minutes. Delete the box and its firewall rule at the end. Sleep inhibitor on only while a box runs.
- Kevin pushes s17-q3 from his own terminal. Commit Q3's report locally and give Kevin the exact command. Do not ask for credentials.

## 8. REPORT

1. CPU findings first, before any spend: C3 gains table with the Lab Franka comparison, C4 control provenance, C6 contact-normal analysis, and the trace animation.
2. The ladder results table: per variant, per trial, rise in mm, HELD, tags. The rung and branch taken, and why.
3. The committed config, and the acceptance result (n of 10).
4. The updated hypothesis table (MEASURED / INFERRED / NOT RUN, with evidence paths).
5. If it did not work: the ranked open hypotheses, each with the cheapest next test, its cost in hours and USD, and the single question it answers. Only ARX5 experiments.
6. Spend from ledger timestamps, measured, against the caps.
7. Unreviewed changes to shared code, one line each.
8. Say once if you saw anything that looked like a key value, without repeating it.
