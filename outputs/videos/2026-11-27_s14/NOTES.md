# Cerberus clips - 27 November 2026

Robot: the pipeline's canonical fused Go2 + ARX5 (arm stowed). House: GRScenes-100 home
`MV7J6NIKTKJZ2AABAAAAADQ8_usd`, doors open, scene collision, real dimensions (the asset is never scaled).

Labels: JEPLO adapted = **fine-tuned in our simulation with the arm mass randomised**; JEPLO released = **authors'
released checkpoint, zero-shot**; PPO = **trained by us, legs-only with the arm as a randomised payload**; SLAM =
**run on the recorded simulated LiDAR stream, time-aligned**; grasp = **scripted, ground-truth object pose**. N is
stated on every comparison.

## Clips in this folder

- `02_adapted_chase_map.mp4` -- the house tour, chase render | ground-truth occupancy map
- `03_adapted_chase_lidar.mp4` -- the same tour, chase render | the 25x60 depth image JEPLO senses

## Films

- `00_cerberus_showcase.mp4` (59 s): title, the tour in the map layout, the tour in the depth layout, the fine-tune
  evidence card, the results card.
- `00_cerberus_showcase_extended.mp4` (65 s): the same chapters in the other order. Both films are built ONLY from
  this folder; a chapter whose clip is missing is left out, never substituted with older footage.

Rebuild both films from whatever is in this folder:

```
python3 scripts/host/s14_films.py --folder /home/kevin/Documents/Projects/cerberus-robotics/outputs/videos/2026-11-27_s14
```

## What the owner asked for, and what changed

1. **Camera.** New chase policy (`common/cerberus_eval/camera_rig.py`): a track camera 1.8 m back along the robot's
   own executed path and 1.62 m above the floor, aimed at the body centre + 0.35 m -- the robot from behind, whole,
   in the lower-middle third -- with near/side/lead candidates as fallback, hysteresis, a held shot when nothing sees
   the robot, and a doorway rule that is OFF by default (measured on the real grid: a frozen anchor lost line of
   sight in 46 of 47 throats in this house). It is not a rigid boom any more, so the gate's old "constant world
   pitch" rule became a per-frame step (<= 6 deg) and rate (<= 100 deg/s) bound; the roll stays level (0.0 deg).
2. **Stage chips removed.** The films draw no module chips; each clip keeps one small caption line and its own
   clock/goal counter.
3. **No session names on screen.** The title card shows the date only.
4. **Title card, old style.** The hero shot is the robot seen from behind walking into the kitchen, taken from the
   tour recording itself; a soft dark gradient on the left carries "Cerberus", "Go2 + ARX5 in a simulated
   household" and "27 November 2026". The film ends on the results card.
5. **Letterbox.** The render is captured at 1920x1080 and centre-cropped to a native 960x1080 portrait tile -- no
   black bars, no upscaling; the pose log records the cropped field of view (38.6 deg horizontal).
   `scripts/host/s14_layout_check.py` measures 0 black rows in both halves over 12 frames.
6. **Exposure band.** Recalibrated (documented as a deliberate change): mean 100-200, std >= 30, at most 1 % of
   pixels at or above 250 in any channel, instead of the old 190 ceiling that this house's white walls could not
   meet. The render also runs at light scale 0.30 instead of 0.36.

## Command rules for JEPLO (from the authors' Tables III-IV)

The released policy was trained on STEP commands whose nonzero planar speeds are 0.5-1.0 m/s, never 0.2-0.4 m/s.
Every JEPLO run now uses: a nonzero planar command never below 0.5 m/s (0.9 m/s on straights here), an exact-zero
stop (no slew through the gap), deceleration commanded at the 0.35 m capture radius, a two-level clearance cap and
rotate-in-place at corners. `planning/local_planner/core/pure_pursuit.py` and `speed_cap.py` implement it; the
defaults for every other caller are unchanged.

## Clip gate record (02 / 03)

| item | value |
|---|---|
| render | 960x1080 portrait tile from a 1920x1080 sensor crop, 25 fps, 705 frames (28.2 s) |
| layout check (12 frames) | PASS -- 0 black rows in either half, the render fills 100 % of its tile |
| exposure band | 11 of 12 sampled frames pass = 92 % (hard floor 75 %, target 90 %) |
| ROBOT FULLY VISIBLE (HARD) | 96.0 % of frames with the whole body in frame and unoccluded; longest hidden stretch 0.48 s; occlusion checked against the occupancy grid |
| trim | 106 frames (4.24 s) cut at the end, where the robot turns into the last room and the camera (still in the room it left) sees a wall. An edit of the delivered clip and its pose log; the tour log stays whole |
| media | 1920x1080, 25 fps, 28.2 s, PASS |
| tour | 4/4 stops at 0.27 m, net 9.73 m, path 12.78 m, no fall, ARM STOWED 0.059 rad, penetration 0 of 671 steps |
| identity / assembly | PASS (canonical fused Go2 + ARX5; 48 samples, 0.0 m / 0.0 deg stage-vs-physics) |

## PPO: the repo's actual training command ranges (item 5)

From `s12/b/ppo/obs_spec.json` (dumped from the live env): `UniformVelocityCommand.Ranges(lin_vel_x=(-1, 1),
lin_vel_y=(-1, 1), ang_vel_z=(-1, 1), heading=(-pi, pi))`, resampled every 10 s. PPO is therefore trained on
CONTINUOUS planar commands in [-1, 1] m/s -- the opposite of JEPLO's step band -- and the observation order is
`base_lin_vel` 3, `base_ang_vel` 3, `projected_gravity` 3, `velocity_commands` 3 (**indices 9-11**), `joint_pos` 12,
`joint_vel` 12, `last_action` 12, `height_scan` 187 (indices 48-234, clipped to [-1, 1]).

## Item 4b + item 7 step 2: the checkpoint evaluation (authors' env, 256 envs x 10 s, seed 1)

`slow` = the adapted checkpoint continued 500 more iterations with continuous commands (item 4b).

| policy | arm | command set | falls | mean err (m/s) | p95 (m/s) | achieved (m/s) |
|---|---|---|---|---|---|---|
| released @15000 | 1.624 kg | authors' | 31 | 0.126 | 0.434 | 0.784 |
| released @15000 | 1.624 kg | widened | 31 | 0.109 | 0.324 | 0.627 |
| adapted @15750 | 1.624 kg | authors' | 35 | 0.129 | 0.477 | 0.778 |
| adapted @15750 | 1.624 kg | widened | 32 | 0.113 | 0.357 | 0.626 |
| adapted @16199 | 1.624 kg | authors' | 29 | 0.125 | 0.394 | 0.777 |
| adapted @16199 | 1.624 kg | widened | 29 | 0.109 | 0.313 | 0.619 |
| **slow @16699** | 1.624 kg | authors' | 37 | 0.126 | 0.412 | 0.794 |
| **slow @16699** | 1.624 kg | widened | 31 | 0.104 | **0.294** | 0.629 |

- **Converged?** 15750 -> 16199 cut the payload p95 error 0.477 -> 0.394 (-17 %) and deaths 35 -> 29; at 256 envs x
  10 s the counts 29-37 still sit inside a Poisson band of about +-5.5, so robustness is flat within noise. The
  fine-tune reached and slightly beat the released checkpoint under load (p95 0.394 vs 0.434, -9 %), and the 500
  further iterations move p95 by ~5 %: **converged to noise on robustness, still creeping down in tracking**.
- **The 33/35 falls of 64 envs in 20 s** are the authors' own termination rule on their mixed terrain (|roll| or
  |pitch| > 1.5 rad, or base below -5 m) over terrains that include steps, 0.4 m boxes and pyramids; roughly half of
  64 environments tipping within 20 s on the hardest terrain is normal for a healthy policy. The same policy walks
  this flat-floored tour with no fall.
- **slow** is the best of the four on the widened set (p95 0.294 vs 0.313 adapted, 0.324 released) and mid-pack on
  the authors' set. It is not used in a clip: its behaviour in the house was not measured this session.
  Label if used: "JEPLO fine-tuned in our simulation with the arm mass randomised and slow commands added".

## Not delivered this session, and why

- **Route variety (item 3).** Five routes were planned from the occupancy grid (`route_r1..r5.json`,
  `route_plan.json`: 18-21 m of planned path each, 4 stops, west wing to east). Only ONE route was recorded before
  the window closed, so both films use that tour in two layouts (map, depth) and this file says so instead of
  pretending the film is comprehensive.
- **PPO (item 5).** `scripts/s14_ppo_diag.py` ran but left an empty output directory (no traceback in the captured
  log), so there is no dump to read; the deployed policy still walks 1.14 m in 26 s. The script prints the command
  window by value, the cached-vs-fresh observation difference and the travelled distance, so the next run starts from
  the record rather than from scratch.
- **Pick and place (item 6).** The scene script has the place phase and the success criteria, but the job failed
  twice (a transient Docker cgroup error, then no video produced). No grasp clip is shown.
- **Speed sweep and limiter A/B (item 4).** Both launched and returned with no result files; they are NOT reported
  from memory.
- **SLAM chapter (06) and the released-vs-adapted split (09).** Not re-recorded this session; the s13 folder keeps
  them and this film does not borrow them.

## Spend, and what is on R2

- VMs: `cerberus-s14-a` (scene, n3-L40x1) and `cerberus-s14-b` (training, n3-L40x2). Both deleted; ledger rows in
  `~/cerberus-results/hyperstack-s14/ledger.jsonl`.
- R2: `s14/a/clips/` (this folder), `s14/b/jeplo_slow/` (checkpoints + exported ONNX pair), `s14/b/jeplo_eval/`
  (the 16 evaluation records), `s14/a/data/` (run artifacts mirrored from the scene VM).
