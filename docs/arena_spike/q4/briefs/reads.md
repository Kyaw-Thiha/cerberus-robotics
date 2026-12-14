# Brief — q4reads (plan items C3, C4, C6, plus audit item 0)

You are `q4reads`. Read `PLAN.md` (sections 1, 3, 8) and `CONTRACT.md` first. You write findings, tables, plots; you do not
change code that other agents own. Everything here is read-only analysis of files that already exist on this laptop.
Output directory: `docs/arena_spike/q4/cpu_findings/` (you own it) and scripts under `docs/arena_spike/q4/analysis/`.
Copy the final figures to `~/cerberus-results/q4/cpu_findings/` as well (create the directory).

Deliver in this order. Commit after each item; the coordinator reads item 0 first because `q4ctrl` is waiting for it.

## Item 0 — hold audit (do this first, aim for under 30 minutes)

`CONTRACT.md` section 5 records an observation that the plan's "the close hold is a zero command" may be wrong for the real
pipeline. Settle it with file and line evidence in `cpu_findings/c0_hold_audit.md`:

1. Trace what action the Arena recorder (`scripts/arena_mimic_go2_arx5.py`, `run_attempt`, around lines 1150-1300) sends in
   every phase of an attempt: above_pick, descend_pick, close, lift. Quote the lines. Where is `hold` (zeros) used, and for
   which steps? Is it used at all between the start of the close and the end of the lift?
2. Quote `policy/manipulation/go2_arx5_stack/waypoints.py::ScriptedPickPlace.step` and `relative_ik_action`: what is the
   position and rotation action in the CLOSE phase (target = grasp pose, `hold_steps = close_pause_steps`)? What is
   the gripper component? What is `ik_scale` in the Arena embodiment (find the real value in
   `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py` or `docs/arena_spike/go2_arx5_arena_embodiment.py` and say
   which of the two the Q3 runs used)? Then the effective commanded delta per step is `ik_scale * action`; state it as a
   number for a 24 mm error.
3. Quote Lab 3.0's relative-mode behaviour in `/home/kevin/cerberus-q-scratch/lab/source`: the lines in
   `isaaclab/.../differential_ik.py` where `ee_pos_des = ee_pos + command` re-anchors on the current pose (the
   coordinator saw it at about line 156; confirm) and the action term's `process_actions`/`apply_actions` that feed it
   the CURRENT pose and CURRENT joint positions. Say what a zero command does and what a constant command does.
4. From the E4 trace (`~/cerberus-results/q3_e/E4/trace.jsonl`) and the recorder code, state whether E4's close was a
   servo against `target - eef` or a zero-command hold. Use the logged `eef_z` and `pick_z` (the planned target is the
   grasp pose: find how `pick_center_dz` and `grasp_z_offset` set the grasp z) to show the sign and size of
   `target - eef` during the close, and what the command direction therefore was.
5. Conclusion, in one paragraph labelled MEASURED / INFERRED: is the plan's "zero-delta hold" the as-run behaviour? If
   not, name the real as-run behaviour, give its effective restoring stiffness in the relative-IK sense (for a constant
   disturbance the equilibrium error is about `F / (gain * K)`; write your own derivation clearly and label it INFERRED),
   and say which of K0/K1/K2/K3 in PLAN section 4 would differ from the as-run behaviour. Do not edit the plan.

## Item C3 — gains and configuration table (`cpu_findings/c3_gains.md` and `c3_gains.json`)

Every value with its source file and line, and a MEASURED tag when it comes from a box artefact (for example
`~/cerberus-results/q3_e/E4/physics_dump.json`) or a SOURCE tag when it comes from code. Report:
`ARX5_ACTUATOR_GAINS` for every arm joint (stiffness, damping, effort and velocity limits if present); the IK action scale
and the IK controller parameters (method, DLS lambda); env dt, decimation and control dt; the gripper open command and the
close command (the 0.0 target) and the action term type; the finger joint travel/limits and drive gains and effort limit;
the cube size, mass and friction (the built values from the dump, not the cfg); the pad material (none: cite the audit
JSON). Then the comparison with Lab's Franka: find `FRANKA_PANDA_HIGH_PD_CFG` (and the plain Franka config) in
`/home/kevin/cerberus-q-scratch/lab/source/isaaclab_assets` and quote the file, line and values for the arm joints and
fingers. Say whether the ARX5 arm gains are far softer, as a per-joint ratio table, and give the effort limits side by side
(a gain ratio alone is misleading when the arms differ in size; say what extra number you would need to compare them and
whether it is available, e.g. link masses from the URDF; do not guess it). No value from memory.

## Item C4 — provenance of the Franka control and Lab's own lift (`cpu_findings/c4_provenance.md`)

PLAN item C4. The "Franka control (q5)" and "Lab's own lift": find which script ran each (start from
`docs/arena_spike/control_a_franka.py`, `lab_lift_check.py`, `control_plan.md`, `outputs/s17_status/q.md`,
`docs/arena_spike/q8_hold_ab.py`, `q10_contact_ab.sh`, `q11_w2a_runs.sh`..`q14_final.sh`, and the result directories under
`~/cerberus-results/`). For each: script path, task id, the action config (relative IK? joint position?), the hold or
close logic used, how many attempts, the result and where the artefact lives. Then answer plainly: did it use OUR pick
script (`ScriptedPickPlace`) and OUR hold logic, or Lab's own controller/policy? If it used ours, say it is NOT
independent evidence about the stack. If you cannot find which script produced a result, say NOT FOUND and list what you
searched.

## Item C6 — contact analysis from the logged traces (`cpu_findings/c6_contacts.md`, figures in `cpu_findings/figs/`)

1. State first, with the evidence (file sizes), that `contact_normals.jsonl` in `~/cerberus-results/q3_e/E4` and `E0` is 0
   bytes and that the traces carry `pad_cube_contacts.available=false` (prim lookup failed), so raw PhysX normals do NOT
   EXIST for these runs: NOT RUN, not zero. Search every other result and evidence directory for any non-empty contact
   data (`grep -rl` for `normals`, `contact`, in `docs/arena_spike/q3/evidence`, `~/cerberus-results`) and report what
   you find, including Stage A and Q2 box artefacts.
2. Derive what the traces DO support, per attempt of E4 and of E0, each labelled MEASURED from trace fields (name them):
   time of close start (first `phase=close` row); the finger separation and the finger velocity over time; the finger
   applied effort over time (`finger_applied_effort_nm`, a joint-effort proxy for grip force, NOT a contact force; say
   so); when the fingers stop closing (velocity near zero) and what separation they stop at relative to the cube edge
   0.048 m; the time the hand begins to rise (define it: first row where `eef_z` exceeds its close-start value by 1 mm,
   and by 3 mm); the cube displacement over time; the rise at close end. Put the contact-start proxy next to the rise-start
   time and say which came first, with the numbers. Do this for E0 as well to show the no-cube contrast.
3. The direction of the contact normal relative to the finger axis cannot be measured from these runs. State that, then
   give the INFERRED geometric estimate: the wedge hull angle (about 27-31 degrees, cite `artifact_audit_*.json` and
   `report.md` section 9a) implies a normal tilted by that angle from the finger closing axis; show the resulting ratio of
   vertical to horizontal force component for that angle and compare it with the observed vertical rise force implied by
   the arm tracking error (be explicit that this is an estimate and show your arithmetic). Label it INFERRED.
4. Figures (matplotlib is installed; pxr is available; there is no torch or h5py): (a) a plot of eef_z, finger separation,
   finger effort and cube z against time for E4 attempt 0, 1, 2 and E0, with the close start and rise start marked;
   (b) a side-view animation (GIF or MP4, `ffmpeg` is at /usr/bin/ffmpeg) of one E4 attempt in the plane containing the
   vertical axis and the finger closing axis, drawn from `pad_w`, `pad_q_xyzw`, `eef_z`, `pick_xy`/`pick_z` and the cube
   edge 0.048 m: pad rectangles (use the measured 15 x 5 x 18.328 mm pad box size from `report.md` 9a, or the hull
   outline, say which) and the cube square; mark the close start. Put in the figure title and in the file name:
   "PLOT FROM TRACES, NOT A SIMULATION RENDER". Mind the quaternion order: the trace fields named `*_xyzw` are Lab's
   xyzw (see `docs/arena_spike/q3/quat_audit.md`). Copy the figures to `~/cerberus-results/q4/cpu_findings/`.

## Finish

Write `cpu_findings/SUMMARY.md` (one page: the four headline findings, each with its label, and what each means for the
ladder), update `docs/arena_spike/q4/status/reads.md`, commit, and give your final message (deliverables, commit hashes,
what is NOT RUN). If you notice a likely defect in someone else's code while reading, write it in your status file under
"Needs from others"; do not fix it.
