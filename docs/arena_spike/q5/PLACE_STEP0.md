# Task 4 step 0 (CPU): material numbers, descend_place read, and a re-read of the Q5 place traces

All data below is from the Q5 box traces already on this laptop (~/cerberus-results/q5_cam/place_*/trace.jsonl,
arm_error.jsonl, physics_dump.json). Labelled MEASURED (read from those files) or INFERRED.

## (a) Cube / pad physics numbers
- Cube: Arena `dex_cube`, Nucleus DexCube, scale 0.8 (object_library.py:542). Mass: NOT KNOWN on CPU: the USD is on
  Nucleus and physics_dump.json reads `mass: None`. Cube edge from finger width at hold: 0.0277 + 0.0249 = 0.0526 m
  (MEASURED, trace step 206), i.e. ~0.05 m, not the 0.04 m `cube_size` default (the script passes
  opts.object_height_m; value not re-read). If the DexCube is the stock 0.06 m cube x 0.8 = 0.048 m.
- Friction / combine mode: pad_material and cube_material both `requested: None` in readback.json (MEASURED): no
  material authored by us on either; the effective friction is whatever the USD / PhysX default gives. Not read back.
  q4_physics.py already supports pad_material / cube_material specs with `combine` (lines ~234, ~326, ~522), so arm (a)
  needs no new physics code, only specs.
- Gripper drive: stiffness 1000, damping 100, effort_limit 50 (MEASURED, physics_dump.json).
- MEASURED squeeze: applied finger effort at hold = -25.6 / -26.6 (close), -25.2 / -27.1 (start of descend_place), so
  ~26 N per finger. That equals stiffness x finger error (1000 x ~0.026 m), i.e. the 50 N effort limit is NOT the
  binding limit. Arm (b) "effort 50 -> 100" would change nothing (INFERRED from the arithmetic above); to raise the
  squeeze you must raise stiffness (or the position target below 0 is not possible). Replace arm (b) with
  stiffness 1000 -> 2000 with effort limit 100.
- Wrist joint effort limits: joint4 7, joint5 5, joint6 5 Nm, stiffness 30/30/20 (MEASURED). These are weak and are the
  place for an orientation tracking problem (below).

## (b) What changes at the start of descend_place (policy/manipulation/go2_arx5_stack/waypoints.py)
- ABOVE_PLACE -> DESCEND_PLACE: only the z target changes (hover 0.10 m above release -> release height). Gripper
  command stays GRIPPER_ACTION_CLOSE (re-sent every step, -1.0 in the log). Orientation target is the same q_des all
  episode. Position tolerance changes from hover_pos_tol 0.015 to fine_pos_tol 0.006, plus rot_tol 0.08 rad in both.
- The commanded per-step delta cap is the same (0.015 m). No re-anchoring of the IK target is done by the state machine.
  Arrival needs |pos err| <= 6 mm AND |rot err| <= 0.08 rad; failure is a 300-step phase timeout.

## (c) What the baseline trace actually shows (MEASURED, place_baseline, attempt 0)
The "drop" is not a drop.
- Phase starts: close step 114, lift 154, above_place 169, descend_place 194 (trace rows).
- At descend_place start cube z 0.4187, TCP z 0.4213, fingers 0.0253 / 0.0267 m, finger effort ~ -25 / -27.
- By row 206 (12 steps later) cube z 0.3368, TCP z 0.3359, fingers 0.0277 / 0.0249. For the remaining ~290 rows cube z
  tracks TCP z within 1 mm and finger positions stay ~0.0275 / 0.0250 (cube still between the pads, squeezed ~26 N).
  The cube follows the gripper down 8 cm: the check's `drop_m = -0.083` is the descent itself.
- The phase never ends: target_pose (1.825, -2.686, 0.335) vs cube xy (1.802, -2.678): the TCP stops ~2.3 cm short in
  x while the command_delta keeps asking +0.011 m/step (blocked / saturated). arm_action_rot jumps to its 0.08 cap right
  at descend_place (0.004 -> 0.080 at row ~200), and stays ~0.07-0.08 for 300 rows. Joint tracking error stays small
  (max 0.03 rad), so the arm is not torque-starved at the joints; it is at the edge of its reach / orientation.
- place_fwd (pick and place both moved 6.36 cm back toward the base): the arm reaches the place pose in ~20 steps and
  runs open/retreat to DONE. The grasp missed (fingers closed to ~0, cube never lifted), but it proves a place target
  6.4 cm closer to the base is reachable.
- INFERRED: place failure is reach / orientation at the plate target (x ~ 1.825), not grip. The Q4 "drops at the start of
  descend_place" reading was probably the same metric artefact (cube z falling with the gripper). This invalidates the
  friction / pad-geometry framing: a squeeze of ~26 N per finger held the cube through lift, transport and the whole
  descent in this run (one attempt).

## Revised hypotheses for the box (ranked)
1. Place target at the reach limit (xy ~2.3 cm unreachable, orientation error saturating): shift ONLY the place target
   toward the base (new --place_forward_offset_m, leaving the pick unchanged) and sweep 0.02-0.06 m.
2. Orientation target unreachable at the place pose (wrist joints 5 Nm): relax rot_tol / hold wrist yaw, or compute the
   place orientation at the pose it is reached.
3. Cube bottom vs plate: release z built from cube_size 0.04 while the cube measures ~0.05 (check at run 1: cube z vs plate top).
4. Grip slip (the original hypotheses): only if the held-through-descent score (not drop_m) drops once arrival works.
Scoring must change: replace drop_m with cube-to-pad offset change and "cube still between the pads and within 1 cm of
TCP at the end of descend_place".
