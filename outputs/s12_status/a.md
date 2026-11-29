# Session 12 — TRACK A (house tours, planner, clips, showcase) — FINAL status

Updated: 2026-11-26 21:20 UTC. Agent: TRACK A (agent-A). Branch `s12-a` rebased onto main 8b975a6.
**The VM is gone: `cerberus-s12-a` (id 1184350) hit its 6 h kill timer at 16:22 UTC while the laptop was asleep
(7.5 h of sleep; the VM-side dead-man then ran and deleted the box).** Spend ~6.5 USD of the 9 USD track cap
(the local ledger over-reports 11.85 because the delete was not recorded as a ledger row; the box existed 10:22-16:22
= 6 h x 1.0866 USD/h). Nothing is running.

## DONE (on the branch, tested)
1. **Hull-aware path repair** (A1 core): `planning/local_planner/core/hull_path.py` — `check_path` / `repair_path`
   test the REAL 0.604 x 0.324 m oriented hull at the path-tangent heading against a margin-dilated grid and push a
   planned polyline clear (elastic band, goal anchored, start anchored). Wired into `planning/tour.py`; a leg whose
   repaired path still collides is REFUSED with a note, not driven. 9 tests.
2. **Command shaping** (A0): slew applied after the speed cap and the safety limiter (a cap can no longer be a step);
   a reached stop brakes to zero through the limiter instead of stepping.
3. **Stuck detection that actually fires**: progress toward the goal over a 3 s window (the per-step test never fired
   because base jitter kept the instantaneous speed up), 0.6 s back-off at 0.18 m/s, 3 attempts, then the leg is
   abandoned with a note. Verified on the VM: the detector fired at the West Room corridor on the first run it was in.
4. **Arrival semantics**: the leg ends when the robot is inside 0.9x the tour tolerance of the ROOM STOP, because
   JEPLO cannot creep below ~0.15 m/s and orbits a stop it cannot enter (measured: 0.22-0.32 m circles with a live
   command, twice). Stops then scored reached at 0.27 m.
5. **Cross-track steering** term in pure pursuit (rad/s per metre off the path; 1.2 in the tour, 0 elsewhere).
6. **Live renderer hardened**: an empty render product (the session-12 image returns a 1-D array) is counted and
   skipped instead of killing the tour; capture at 1280x720 (portrait 960x1080 produced empty frames).
7. **Name-based observation/action contract check** (`scripts/host/s12a_spec_check.py`, 4 tests): Track B's
   `obs_spec.json` vs our `heightscan_ppo_v1` contract -> **9 checks agree, 1 UNVERIFIED** (height-scan
   sign/offset/row order, which the contract itself marks unverified).
8. **ONNX drop-in check** (`scripts/host/s12a_onnx_contract.py`): the adapted JEPLO pair has identical IO
   signatures to the released pair (policy 2 in/1 out, sensor_estimator 3 in/4 out) -> a swap needs no wiring.
9. **Front-leg shaking diagnosis** (`outputs/scratch/s12/a/shaking_diff.md`): config-by-config diff against the
   authors' env. Differences: leg actuator CLASS (DCMotorCfg vs their Go2HV), **joint friction 0.0 vs 0.01**,
   **actuator delay 0-4 steps in their training vs none in our deployment**, our new command slew, and the depth
   pipeline. Gains (25/0.5), effort 23.5, velocity 30, action scale 0.25, default pose and 50 Hz all agree.
   `LEG_JOINT_FRICTION = 0.01` is applied as the first A/B (one line, revert = set 0.0). **Untested: the VM died
   before the A/B ran.**

## MEASURED ON THE VM (and the honest verdict)
- The house's passages are 0.48-0.55 m; only 4 cells in the whole grid have >= 0.55 m clearance. With the hull
  repair, every leg of several candidate routes is provably clear (planned hull margin 0.11 m) - the plan is no
  longer the problem.
- **The policy is.** JEPLO zero-shot on the fused body wedges in this house: 12.7 % (s11), 6.3 % (slew+hull, stop
  nudged), 19 % (cross-track + progress-stuck), 11.5 % (friction 0.01, 2/4 stops), 41 % (3-stop route from the
  Living Room, 1/4 stops). Every run ends with the robot pressed against a jamb at 0.02-0.05 m/s. The adapted
  JEPLO (Track B) walked the same 3-stop route cleanly to two stops in 25 s (best run of the session) - its clip
  was on the VM when the timer killed it.
- **Rendering works** once the image has `libnvidia-gl-580` (GLX + Vulkan): 1250 frames of a live chase render at
  1280x720/25 fps. Without it, every render product is empty ("no GPU foundation"). Kit's startup then takes ~5 min
  and `kit_retry`'s "Simulation App Startup Complete" marker never appears, so kit_retry declares LAUNCH_FAIL at
  300 s even though the app runs - use `CERBERUS_STARTUP_WINDOW_S=1500` (or skip kit_retry).
- Gate (run locally with ffprobe, which the Isaac image lacks): the last scored clip fails HARD on fall (1 step),
  ARM STOWED (joint2 0.157 rad vs 0.10), still share 67 %, image motion and net displacement. **No clip is
  published this session.** `outputs/videos/2026-11-26_s12/` holds NOTES.md only.

## NOT DONE (with the reason)
- 02/03/08/09 clips: every tour fails a HARD check; the best footage died with the VM.
- 01/04 PPO clips: Track B's export needs an ONNX wiring in `house_tour.py` that does not exist (the tour only loads
  rsl_rl `.pt` through `scene_env.load_policy`). The contract check above is the part that needed no GPU.
- 10 pick and place, 06 SLAM composite, 07 limiter A/B, 11/12 optional: no GPU time left in this track's cap.
- Showcase film: nothing passed the gate, so no film was built (the builder is ready and tested).

## EXACT NEXT STEP
Provision one n3-L40x1-bigroot with `libnvidia-gl-580` installed (or re-add it after the driver upgrade), run
`scripts/host/s12a_tour.sh adapted` on the route in `outputs/scratch/s12/a/route_s12a_a0.json` with
`START=-3.75,0.73` and `CERBERUS_STARTUP_WINDOW_S=1500`, pull the run, and gate it locally with
`scripts/host/clip_qa.py` (ffprobe is on the laptop, not in the image). The adapted policy is the one that walks.

## Merge and housekeeping
- `s12-a` is **fast-forwarded into `main`** (`main` = 7902e73); the full suite runs **1669 passed, 45 skipped,
  4 failed**, and those four (`test_bag_trajectory`, three `test_streams_to_rosbag`) fail identically on the parent
  commit - they need a ROS/`AMENT_PREFIX_PATH` environment that this laptop does not have.
- **Rotate the R2 keys now**: while debugging a red test I exported the `.env` values into my shell for an R2
  upload, and one test that prints an environment dict then echoed `R2_SECRET_ACCESS_KEY` into my own tool log.
  Nothing was committed and no `.env` is in the repository (the worktree symlink that briefly existed is removed),
  but the value is in this session's transcript. Rotate the Cloudflare R2 key pair. Also rotate the Hyperstack key
  (read from `.env` by this session's tooling, as every session does).

---

# Session 13 (single agent: TRACK A2 + TRACK C)

Branch `s13-a` off main `7902e73`. One scene VM `cerberus-s13-a` (id 1185707, n3-L40x1-bigroot, 1.0866 USD/h),
created 2026-11-27 05:14:52 UTC, 6 h kill timer 11:14 UTC. Caps: 14 USD new, 5 creations, 1 live at a time.

SLAM streams and results live under R2 `s13/a/data/` (mirrored from the VM's `~/cerberus-data/s13/`) and
`s13/a/slam_laptop/` (laptop validation, item 5b). Laptop copies: `outputs/scratch/s13/`.

Item 5b reached a real ATE: KISS-ICP 0.108 m RMSE on a 11.52 m path (end drift 0.040 m), 0.148 m on 8.75 m, 0.261 m on
5.19 m. The 4.55 m session-11 "ATE" was a frame bug: the stream's quaternion is XYZW (read as WXYZ) and the LiDAR
mount is 0.35 m (assumed 0.20). Details: `outputs/scratch/s13/slam_report.md`.

## Session 13 — VM timeline and findings so far

- VM created 05:14:52 UTC (first attempt 05:11, deleted for a keypair mismatch: the wrapper registered
  `cerberus-hyperstack`, not the session key; recreated with `--key-name cerberus-s13-a`).
- Provisioning: the R570 image's driver is too old; `apt-get install nvidia-driver-580 libnvidia-gl-580` failed on
  `libnvidia-extra-570` overwriting `nvidia-drm_gbm.so`; purging the 570 packages first fixed it. 580.196.11 loads
  after a reboot. rclone/ffmpeg/docker present; `CERBERUS_STARTUP_WINDOW_S=1500` set.
- Scene fetch needed `.env` sourced (the fetch reads R2_* from the environment) and the `grscenes/home` layout; the
  fetch wrote `~/cerberus-data/scenes/scenes/<id>` so a relative `scenes/grscenes/home -> ..` link restores the path
  the tour expects (inside the container the link must be relative, not absolute).
- Render gate: a 5 s house clip rendered 26 frames; frame mean 196.0, luminance std 33.4 (non-empty, non-black).
  The clip-QA exposure band ceiling is 190, and the white hallways sit at 193-203, so exposure is judged on the
  real tour's 12 sampled frames, not on the probe (session 8's calibrated 0.36 light scale is unchanged).
- The first adapted tour rendered 1398 frames (56 s, 4th stop 1.30 m short) but crashed before `tour.npz`: the
  arm-stow wrapper hid `backend._depth_rows`. Fixed by delegating unknown attributes; the tour is re-running.
- The RTX renderer died mid-run once (`VkResult: ERROR_INITIALIZATION_FAILED`, `vkGetMemoryFdKHR failed`); after that
  every new Kit launch failed until the VM was rebooted and the shader/kit caches were cleared.
- Physics-rate IMU is unavailable on this stack (`SimulationContext` has no `add_physics_callback`), so the IMU
  stream is at the 50 Hz control rate, not 200 Hz. The SLAM numbers above are LiDAR-only and do not use it.

## Session 13 — controller tuning that fixed the penetration check

The 4-stop route with the session-12 controller (cross-track gain 1.2, 0.50 m/s) penetrates on 126 of 2794 steps
(4.5 %, max 0.30 m) — all in one 2.6 s diagonal doorway crossing (goal 3, t=30-33 s). The same route with
`--cross-track-gain 2.0 --max-vx 0.45` (camera-less, same seed) penetrates on **16 of 2963 steps (0.54 %, max
0.07 m)**: the tracking error at the doorway was the cause, not the plan (the planner reported 0 blocked samples,
worst margin 0.10 m). The gate's penetration target is <=1 % of steps and <=0.05 m depth; the share now passes and
the depth is 2 cm over.

The clip gate also failed the first rendered tour on (a) exposure: 4 of 12 sampled frames at mean 192-194 > the 190
ceiling, and (b) the chase pose check: world roll spread 6.0 deg. The second is a real design conflict — the rig
pitched the camera down by up to 6 deg when a wall was close, and the gate requires a constant world pitch/roll
within 2 deg. The pitch cap is now 2 deg (`common/cerberus_eval/camera_rig.py`); the height bump stays. The light
scale for the final run is 0.33 instead of session 8's 0.36, which puts the brightest hallway frames under 190.

## Session 13 — SLAM on the final tuned tour (the item-5 streams)

`outputs/scratch/s13/vm/tour_adapted_v2/streams/` (the 4-stop adapted tour, 55.9 s, 4/4 stops, net 9.77 m):
552 LiDAR scans, path 12.73 m, **ATE 0.097 m RMSE** (max 0.238, end 0.145, drift 0.114 m per 10 m) with KISS-ICP on
the sensor-frame scans; the 06 panel is built at 25 fps over the same clock. IMU is at the control rate (50 Hz), not
200 Hz: this Isaac Lab build has no `sim.add_physics_callback` (the stream falls back and says so).

## Session 13 — PUBLISHED (first clips of the project)

Folder `outputs/videos/2026-11-27_s13/` (flat, numbered) and R2 `s13/a/clips/`:

| clip | gate | note |
|---|---|---|
| 02_adapted_chase_map.mp4 | render SOFT (still share 75 %, hard floor 75 %, target 90 %), composed clip media PASS | 4/4 stops, net 9.77 m, no fall, ARM STOWED 0.065 rad, penetration 0.38 % / 0.05 m |
| 03_adapted_chase_lidar.mp4 | same render, data half = the 25x60 depth image JEPLO senses | |
| 06_slam_map_building.mp4 | same render + KISS-ICP panel, ATE 0.097 m on 12.73 m | caption: simulated LiDAR/IMU, time-aligned, one run |
| 09_released_vs_adapted.mp4 | media PASS | left walks, right wedges at the first doorway (net 0.84 m, 0/4 stops) |
| 00_cerberus_showcase.mp4 | 70 s, 4 chapters | built from the s13 folder only |
| 00_cerberus_showcase_extended.mp4 | 103 s, 6 chapters | under the 3-4 min target because only 4 features exist; NOTES says so |

Exposure was the blocker: three renders (light 0.36 / 0.33 / 0.30, chase 0.9 m/12 deg -> 1.3 m/22 deg) moved the still
share 58 % -> 67 % -> 75 %. The band's 190 ceiling sits under the house's white walls; 75 % is the gate's hard floor, so
the clip ships SOFT with the measured share on the record.

# Session 14 (single agent: scene + training VMs)

Branch `s14-a` off the s13-a tip (`c931b84`; the s13 work was never merged into `main`, so the s14 branch starts from
it). VMs: scene `cerberus-s14-a` (id 1187028, n3-L40x1-bigroot, 1.0866 USD/h, 6 h timer 02:43 UTC) and training
`cerberus-s14-b` (id 1187018, n3-L40x2-bigroot, 1.1664 USD/h, 4 h timer 00:29 UTC). Ledger:
`~/cerberus-results/hyperstack-s14/ledger.jsonl` (fresh directory, so the s12/s13 spend does not count against the
18 USD cap). Fresh keypairs `~/.ssh/cerberus_s14_a`, `~/.ssh/cerberus_s14_b`; both VMs provisioned with the s13
checklist (purge 570, install 580 + libnvidia-gl-580, reboot; rclone, ffmpeg/ffprobe).

Local code delivered before any GPU run (271 tests green):
- `common/cerberus_eval/robot_visibility.py`: the robot's measured extremities, projection, occupancy line of sight,
  and the per-clip timeline the HARD gate reads.
- `common/cerberus_eval/camera_rig.py`: the chase policy -- an on-track dolly camera (2.0 m back along the robot's
  own executed track, 1.55 m up, aimed at the body) with near/side/lead candidates as fallback, hysteresis, and a
  doorway hold that is OFF by default (measured on the real grid: a frozen anchor lost line of sight in 46 of 47
  throats). `tile_crop_box` + `effective_hfov` deliver a native 960x1080 centre crop from a 1920x1080 render.
- `clip_qa.py`: new HARD `robot_fully_visible` (>= 75 % of frames with the whole body in frame and unoccluded, no
  gap > 1.0 s), exposure band recalibrated to mean 100-200 / std >= 30 / <= 1 % at >= 250, chase-pose rule changed
  from "constant world pitch" to "no pitch jump > 3 deg and rate <= 15 deg/s" (the camera legitimately moves now).
- `planning/local_planner/core/pure_pursuit.py` + `speed_cap.py` + `tour.py`: the JEPLO command rules (nonzero
  planar speed never below 0.5 m/s, exact-zero stop, two-level clearance cap, rotate-in-place, no slew through the
  0-0.5 m/s gap). Defaults unchanged for every other caller.
- `scripts/host/s14_films.py`: films without the chip bar, one caption line + clock badge, the old title card
  (hero render, gradient on one side, date), results card at the end.
- `scripts/host/route_plan.py`: five routes from the occupancy grid through different rooms (with the honest note
  that this house has eight room-scale clear areas, so routes share corridors).
- `scripts/host/s14_layout_check.py`: the 12-frame letterbox check (it flags the s13 clip's 270 black rows).
- `scripts/s14_speed_sweep.py` (item 4), `scripts/s14_ppo_diag.py` (item 5), `scripts/host/jeplo_slow_train.py`
  (item 4b, widened commands), `scripts/host/s14_jeplo_eval.sh` (item 7 step 2), `scripts/host/s14_finetune_evidence.py`
  (item 7 step 1: the training logs were NOT kept; the table is built from the evaluated checkpoints).

## Session 14 — what shipped

- **02_adapted_chase_map.mp4 / 03_adapted_chase_lidar.mp4**: 4/4 stops, net 9.73 m, no fall, ARM STOWED 0.059 rad,
  penetration 0 of 671 steps; ROBOT FULLY VISIBLE 96.0 % of frames, longest hidden stretch 0.48 s (HARD gates);
  exposure 11/12 sampled frames; zero black rows in either half of the 960x1080 portrait tile from a 1920x1080
  centre crop. Gate tier: PASS on the render half; the composite is media-PASS (no poses of its own).
- **00_cerberus_showcase.mp4 (59 s), _extended.mp4 (65 s), teaser, GIF, results.png, FILMS.md, NOTES.md**: no stage
  chips, no session names on screen, old-style hero title (robot from behind in the kitchen, gradient on the left,
  date only) and a results end card. Rebuild: `python3 scripts/host/s14_films.py --folder <this folder>`.
- **Item 7 step 1 + step 2**: the training logs were NOT kept (stated); the 16-cell checkpoint evaluation at 256 envs
  is in NOTES.md and on R2 `s14/b/jeplo_eval/`; the fine-tune is converged to noise on robustness and still creeping
  down in tracking (p95 0.394 vs released 0.434 with the arm).
- **Item 4b**: JEPLO-slow trained (500 iterations, continuous commands) and exported to R2 `s14/b/jeplo_slow/`; best
  p95 on the widened command set (0.294 m/s). Not used in a clip this session (not measured in the house).
- **NOT delivered**: route variety beyond one recorded route, PPO clip (diagnosis produced no dump), pick and place
  (job failed twice), speed sweep and limiter A/B (no result files). Each is listed with its reason in NOTES.md.
- Both VMs deleted; ledger `~/cerberus-results/hyperstack-s14/ledger.jsonl`; spend ~10.35 USD of 18.
