# Q5 place-phase debug session (2026-12-14): results

One L40 box (cerberus-s17-q5-place, id 1215054), 19:37:16Z to 20:57:17Z = 1.33 h, ledger delta 71.28 -> 72.73 USD
(1.45 USD; ledger hours 64.01 -> 65.35). Cap was 1.5 h / 1.7 USD; the 80% rule (1.2 h) stopped new launches.
Box and firewall: `list-vms` = {"instances": []}, GET /core/firewalls = count 0, GET VM 1215054 = 404 (MEASURED).
All numbers MEASURED on the box (scripted picks, not human demos; 3 attempts per arm, same seed, deterministic
repeats: run1 and armR attempts have identical xy errors). Raw data: R2 s17/q5/place_20261214 (rclone check: 200 files,
0 differences) and ~/cerberus-results/q5_place.

## Where does it fail
Not a drop. In every attempt the cube stays between the pads for the whole of descend_place:
- cube_to_tcp 1.7-2.4 mm, cube_in_eef constant to 1.5 mm (strict held_at_end_of_descend_place = true in 8/9 attempts;
  the 9th never reached descend_place) and fingers 0.0253/0.0267 m (cube ~0.052 m).
- Normal force per pad (contact sensor, now working): 25.0-25.6 N at lift, transport and descend. The commanded
  squeeze (stiffness 1000 x ~0.026 m) is ~26 N, so the cube is squeezed at about the commanded force, far above the
  1 N weight scale. Friction (PhysX default material, both cube and pads 0.5/0.5, combine default) and force are NOT the limit.
- slip_step = none in every attempt.
- The failure is arrival at the place waypoint: ARX5 joint6 reaches its soft limit as the arm swings to the plate.
  joint_limit_margin goes from +0.42 (above_place) to -0.10 .. -0.157 rad at descend_place start (pinned), rot_err
  0.07-0.28 rad, and xy stays ~1.8-2.2 cm short; 300-step phase timeout -> script_failed.
- The old `drop_m` metric (cube z end - start) is just the 8 cm descent; the earlier "drops at the start of descend_place"
  reading (Q4, Q5 cam session) was this artefact (INFERRED for Q4, MEASURED for Q5).

## Arms (3 attempts each)
| arm | held through descend | reached place waypoint | place xy err at end |
|---|---|---|---|
| run1 baseline (cameras on) | 3/3 | 0/3 | 18-22 mm |
| armP place offset 0.06 m | 2/3 (1 timed out earlier, in above_place) | 0/3 | 5, 7, 22 mm |
| armR place-only rot_tol 0.3 | 3/3 | 0/3 | 18-22 mm (rotation no longer the blocker; position still short) |
Strict pick acceptance (held through lift, transport and descent): 3/3 on run1 (n=3). The old 10/10 measured only the
lift; the 10-attempt strict re-run was NOT RUN (time). Arms friction (A), effort/stiffness (B), grasp sweep (C), gentler
descent (D), release/open check: NOT RUN (the data above says they would not address the failure). armP 0.04/0.02: started,
killed (not scored).
Best lead: armP 0.06 got to 5-7 mm xy error in 2 of 3 attempts, and only rot_err (0.10-0.28 rad) remained. The untested
next run is the combination place_forward_offset 0.04-0.06 + place_rot_tol 0.3 (both flags exist; session3 had it removed
for time). Then release / open (the state machine already does open + retreat).

## Other measurements
- Cube: USD edge 0.048 m (scale 0.8) while object_height_m = 0.04 is used for the release height; cube mass NOT read
  (PhysX getter failed: float() of a list; the instrumentation bug is filed, not fixed).
- ARX5 wrist joint effort limits: 7/5/5 Nm (joints 4-6).
- Videos (overlay: step, phase, cube z, per-pad contact N), 247 frames at 10 fps, 452x224:
  ~/cerberus-results/q5_place/videos/{run1_baseline,armP_p0p06,armR_rot0p3}_attempt{0,1,2}.mp4.
  Overlay works. NOT delivered: the before/at/after event stills and the slowed-down drop window (there is no drop; the
  event hook never fired), the close-up debug camera (the first launch with a 512x512 close-up + two 224 cameras hit RTX
  out of memory and hung; the 256x256 close-up run was never reached), score.json files (a permission error on the
  box, fixed in the script; the scorer was run locally from the traces).
- Time lost (about 0.35 h): the first launch ran with the 512 close-up camera and hung; a zombie Kit process from it
  then held the GPU during the relaunch. The session script now chowns the results dir before scoring; zombie cleanup
  was by hand (kill -9 the container pids).
