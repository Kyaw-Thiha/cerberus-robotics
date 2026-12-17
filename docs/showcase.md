# Showcase clips (2026-11-24)

> Superseded: ray directions were wrong in Lab 3.0 (quaternion order); not comparable to current runs; re-run pending.


Everything the owner watches is in one flat folder, `outputs/videos/2026-11-24/`, mirrored to R2 under
`showcase/2026-11-24/`. `00_cerberus_showcase.mp4` (79 s, 1920x1080, H.264, silent) is the film; the teaser and GIF
are 60 s / 10 s cuts.

## How the films are built

The film pipeline is a package: **`scripts/showcase/`** (see `scripts/showcase/README.md`). `engine/` is the film engine
(cards, beats, strip, ffmpeg assembly, QA checks) and knows nothing about Cerberus; `cerberus/readers.py` turns the
footage plan, the recorded renders and the tour logs into one bundle, and holds the copy, style and claims configs.

```bash
PYTHONPATH=scripts python3 -m showcase.cli build --plan configs/films/film_plan_s17b.yaml \
    --data <recordings> --out outputs/videos/<date>_s17_recutN
PYTHONPATH=scripts python3 -m showcase.cli check --out outputs/videos/<date>_s17_recutN
```

The session-17 build scripts (`scripts/host/s17b_*.py`) and the session 14-17 film scripts
(`scripts/host/s14_films.py` ... `s17_films.py`) are kept as the record of how each cut was made; new work goes through
the package. The per-cut delivery reports are the `FILMS.md` next to each film folder.

## What is real, ground truth, sensed or scripted

- **Render** — an RTX frame of the GRScenes home in Isaac Sim.
- **Ground truth** — simulator state (occupancy grid, A* path, pose). Not perception.
- **Sensed** — what the robot's own simulated sensor provides (onboard RGB, 25x60 LiDAR depth).
- **Scripted** — a scripted arm motion or open-loop path, not a learned policy.

## Clips

| file | content | policy | labels / gate |
|---|---|---|---|
| 00_cerberus_showcase.mp4 | film: in the scene, exploration map, JEPLO LiDAR, PPO baseline, results | mixed, captioned per chapter | media checks + 6 frames inspected |
| 02_chase_render.mp4 | chase render of the Go2 + ARX5, scripted arm demo (14 s) | scripted | PASS gate v2 (hue 4-6, robot visible 5/5, yaw-only pose rule) |
| 01_exploration_map.mp4 | occupancy grid, A* path, trail, goal, clock | JEPLO run | data-half PASS; ground truth |
| 03_jeplo_lidar.mp4 | the 25x60 depth image as JEPLO sees it (turbo, metres) + BEV hits | JEPLO + our sensor sim | data-half PASS; sensed |
| 04_ppo_map_falls.mp4 | same seed/goal with the PPO height-scan policy: falls at 5.3 s | PPO Go2 | data-half PASS; honest failure |
| 99_results.png/.mp4 | success, falls, path efficiency | JEPLO N=5, PPO N=1, kinematic N=1 | N in the subtitle |

## Results (same seed 0, goal (7.55,-1.92), planner and controller)

| policy | reached | net | path efficiency | falls |
|---|---|---|---|---|
| JEPLO (released ONNX + our sensor sim) | yes, 0.30 m | 11.33 m in 25.8 s | 0.955 | 0 |
| PPO Go2 height-scan | no | 3.67 m in 5.3 s | — | 1 |
| Kinematic bound | yes | 11.28 m in 42.4 s | ~0.98 | 0 |

Seeded navigation eval (5 start-goal pairs, seed 0, 25 s cap): JEPLO **5/5, no falls, SPL 1.0**. The PPO N=5 run
could not be completed (Kit crashed at startup on repeated attempts); the N=1 tour above is the PPO evidence.

## What could not be published

- **JEPLO CHASE/EGO half-split**: the chase render exists but some sampled frames are occluded by furniture and
  others are white walls with <3 hue bins. The EGO camera, once moved out of the base-link frame, produced upright
  frames that pass the gate, but the Replicator annotator returned intermittent black frames between the gate's
  samples, so that half was not published. The film uses the gated single-view chase render instead.
- **T5 grasp mission**: `scene_arm_grasp.py` exits at Kit startup on this image (the camera/RTX extension path that
  `scene_clip.py` uses works, the grasp script does not); no mission numbers or clip this session.
- **PPO N=5** as above.

## Credits

GRScenes-100: CC BY-NC-SA 4.0, non-commercial. Isaac Sim / Isaac Lab (NVIDIA). JEPLO: the authors' released
checkpoint (Yuan et al.), used with our adapter and sensor simulation; `plugins/jeplo/` is GPL-3.0.

## Session 6 house tours (2026-11-25)

Two chase-camera tours, same route (Centre -> East room -> Far east), same seed 0, start (-3.75, 0.73), legs-only
Go2, recorded once and rendered by replay (`--replay-start-s/--replay-end-s`).

| file | policy | tour result | gate |
|---|---|---|---|
| 01_house_tour_ppo.mp4 | PPO height-scan (floor-only proxy) | net 11.28 m, 12.32 m path, 34.1 s, 3/3 stops at 0.30 m, no fall | **FAIL** (see below) |
| 02_house_tour_jeplo.mp4 | JEPLO ONNX pair | net 11.30 m, 12.25 m path, 23.0 s, 3/3 stops at 0.30 m, no fall | **FAIL** (see below) |

What changed for PPO: the 187-cell height scanner used to target `scan_proxy.usd`, which keeps walls and furniture
tops, while the frozen policy trained on FLAT ground (a constant floor-height scan). It now targets a new
floor-only proxy (`height_floor.usd`: 983,352 of 20,754,612 triangles, horizontal and at floor level). LiDAR keeps
the full scan proxy. No retraining. With that fix PPO walks all three legs; before it, PPO fell on the earlier
west route (net 3.77 m).

Gate reality (measured, not hidden). Files are cut from the tour's furnished middle (8.0 s to 19.5 s) so the
sampled frames avoid the white corridor and the over-exposed Far-east room; the matching logs are trimmed the same
way, so motion is measured on exactly the shown segment.

| check | 01 PPO | 02 JEPLO | needs |
|---|---|---|---|
| MOTION net / moving | 6.94 m / 97% | 6.37 m / 97% | >=6 m / >=60% PASS |
| JITTER position | 0.017 m | 0.014 m | <=0.02 m PASS |
| pose markers on free cells | 99.3% | 99.3% | >=99% PASS |
| black frames | 0 | 0 | PASS |
| robot visible (5 samples) | 5/5 | 5/5 | PASS |
| still colour/std (5 samples) | 5/5 | 4/5 (last frame hue 2) | FAIL for 02 |
| image motion (2 s pairs) | 0.7 px/s | 0.7 px/s | >=1.0 FAIL for both |
| drawn path on free cells | 94.74% | 95.65% | >=95% FAIL for 01 |

**Neither clip is a Gate v3 pass.** The two remaining blockers are the textureless white walls (no optical flow;
one over-exposed final frame) and, for 01, 0.26 percentage points of anti-aliased path edge on a neighbouring blocked
cell. They are published as labelled FAILED artifacts because the owner asked for the files; the `.qa.json` beside
each clip holds the full verdict. Renders of the whole tour and of the tour's first 8 s fail more checks (white
corridor stills).

## Session 7 (2026-11-25): why the robot was static, and the new robot-in-world gate

The session-6 clips moved the camera but not the robot because replay wrote the root pose only to the articulation
buffer. Measured in one debug frame: the physics root matched the log (`[-3.686, 0.729, 0.38]`) while the USD base
prim stayed at the spawn pose (`[0, 0, 0.4]`); the renderer shows the stale prim. `scene.write_data_to_sim` +
one physics step + `scene.update` does not refresh it, and `use_fabric=False` alone does not either.

The fix that works: `scripts/scene_clip.py --replay-author-usd` writes all 19 body-link WORLD poses onto their USD
prims every replay frame (with Fabric disabled so Hydra reads the stage). Two 10 s chase clips were rendered this
way from the same route/seed logs (PPO [8,18] s, JEPLO [6,16] s): the robot is visibly in the living room, then the
corridor, its legs change phase, and the camera ends with it. Contact sheets: `outputs/scratch/s7/sheet_01_ppo.png`
and `sheet_02_jeplo.png`.

Both clips **FAIL Gate v3**, so neither entered `outputs/videos/2026-11-25_s7/` (removed; the files stay in
`outputs/scratch/s7/renders/` as labelled failures):

| check | 01 PPO | 02 JEPLO |
|---|---|---|
| motion net / moving | 6.12 m / 97% PASS | 6.02 m / 100% PASS |
| jitter position | 0.012 m PASS | 0.013 m PASS |
| path drawn (new per-cell stroke) | 98.5% PASS | 98.7% PASS |
| pose markers | 99.2% PASS | 100% PASS |
| black frames / image flow | 0 / PASS | 0 / PASS |
| still colour rule | FAIL at 75% (white wall) | FAIL at 100% (white wall) |
| robot-in-world | FAIL: no mask | FAIL: no mask |

The mask blocker: instance segmentation labels the scene meshes but skips the robot's 10 visual prims (no stable
ID), so the mask is empty even though the robot is rendered. Applying `class:robot` semantics at runtime invalidates
the PhysX tensor view and kills the next root-pose write, so that route is closed; the semantic layer must be
authored before the app starts (or a separate mask pass used). The new gate itself is implemented and tested
(`scripts/host/clip_qa.py`, synthetic standing-robot clip FAILS, moving clip PASSES).

Doors: `scripts/host/open_doors.py` deactivated the two door groups (`/Scene/Meshes/BaseAnimation/door`,
`/Scene/Meshes/Furnitures/door`) in a stronger layer before the grid and proxies were rebuilt; A* routes all three
tour legs on the new grid and the renders show open passages. The physical doorway stop test was not run.

Not done: fresh 4-6-stop tours (the session-6 logs were replayed, same route/seed), half-splits 03-08, SLAM, N=10
evals, showcase/teasers, R2 mirror.

### Session 7 window analysis (why the 6 m rule and the furnished rule collide on this route)
PPO's best furnished window is [5.5,15.8] s at 5.95 m net; its only >=6 m window ([8,18]) ends in the white corridor.
JEPLO's [5.5,15.8] reaches 6.02 m and ends 0.2 s before the white frame. A passing clip needs a new route that spends
longer in furnished rooms, not another render of this one.

## House tours (2026-11-25, folder `outputs/videos/2026-11-25_s8/`)

Robot: **Go2 + ARX5 (embodiment config 72ef0a3)** — the fused 20-DoF body, instantiated through `GO2_ARX5_CFG`
(no per-run overrides), arm stowed while walking: 27 bodies, 20 joints, 20.096 kg at runtime. Every run json carries
the identity block; the gate refuses a clip without it or with a different robot.

What changed, and why the earlier replay renders could not be reused:

- **Assembly.** The clips are rendered LIVE: the RTX chase camera draws the articulation PhysX is simulating in the
  same process, so a link cannot be left behind by a transform-authoring step. The new ASSEMBLY gate check reads the
  articulation at 48 sampled moments and requires adjacent link origins to keep their rest-pose distance (<=5 mm),
  the arm base to sit on its mount (<=5 mm) and all ten arm links to be present. A synthetic clip with one detached
  link fails (test). The stage-vs-physics comparison remains required for USD-authored replays.
- **Exposure.** Auto exposure/tonemapping was not the lever (a measured no-effect change). All 137 scene lights are
  scaled by one factor (0.36) in the scene override at prep time, identically for every camera; robot materials and
  textures are untouched. Calibration sheet: three frames of the final clip at 27 s / 50 s / 36 s measure mean 130 /
  180 / 188, std 59 / 40 / 42, clipping <=0.01 %. The gate band (80-190, std >=30) passes; two bright furnished
  rooms sit slightly above the handoff's stricter calibration target of 170 and are recorded, not hidden. The sheet
  is `outputs/videos/2026-11-25_s8/02_house_tour_jeplo.contact.png` (12-frame contact sheet) and, as a 3-panel,
  `outputs/scratch/s8/exposure_sheet.png` before the scratch folder is cleared at wrap-up.
- **Duration.** One continuous 76.2 s tour, whole tour on the chase camera (not a window).

| file | content | policy | gate |
|---|---|---|---|
| 02_house_tour_jeplo.mp4 | live chase, 76.2 s, 1280x720, 20 fps, 6 named stops | JEPLO ONNX pair | PASS (long mode): still share 92 %, net 9.89 m, moving 90 %, path 100 %, assembly 48/48 |
| 03_chase_map.mp4 | same tour beside the planner map (path, trail, stops); chase letterboxed into the left half | JEPLO | PASS: render half PASS, data half PASS, halves frame-matched |
| 05_chase_lidar_jeplo.mp4 | same tour beside the 25x60 depth image JEPLO sees | JEPLO | PASS: render half PASS, data half PASS, halves frame-matched |
| 00_cerberus_showcase.mp4 | 99.5 s film, new clips only, a different tour segment per chapter | JEPLO | visual check (14 frames) |
| 00_cerberus_teaser.mp4 / .gif | 30 s / 10 s, GIF 7.1 MB | JEPLO | visual check |

Tour result (seed 0, deterministic): Living Room -> West Room -> Kitchen -> Far East Room -> Dining Room ->
Corridor -> East Hall, all 6 stops reached within 0.30 m, net displacement 9.89 m over a 34.5 m planned path, no
falls, 76.2 s. JEPLO walks with the arm stowed on the fused body; the extra 3.45 kg of arm did not visibly change
the gait at the commanded 0.6-0.8 m/s (34.5 m in 76 s, stops included).

Not delivered, with reasons:

- **01_house_tour_ppo**: the only PPO checkpoint trained for this fused body
  (`go2_arx5_locomotion_ga_v1_candidate.pt`) does not translate in the scene: net 0.76 m in a 14 s run, all six
  stops missed (an earlier measurement that still holds). A legs-only Go2 was NOT substituted in a main clip; the failed run
  stays in `outputs/scratch/s8/` and no clip is claimed.
- **04_ppo_vs_jeplo**: impossible honestly for the same reason (one side would be a standing robot).
- **06_chase_ego**: skipped to keep one RTX camera in memory (the chase alone used 13.8 GB).
- **SLAM / N=10 evals**: not attempted; the tour data (IMU, dense LiDAR 10 Hz, 25x60 depth) is archived on R2 for a later run.

## Session 10 (2026-11-25): gate tiers, and the stowed arm as a hard check

Session 9's tour passed identity, assembly, motion, path and jitter and was still refused as a whole: 15 fps, an
83 % still share and a 57 % stationary share. The gate now reports a **tier** rather than a single pass/fail, so a
watchable clip is not scratched for a quality note, and a real defect still is.

| tier | checks | consequence |
|---|---|---|
| HARD | identity, assembly, ARM STOWED, exposure band, black frames, fall, path through obstacles, native fps >= 15, the 12-frame visual check (penetration steps <= 1 %, depth <= 0.05 m) | FAIL: not delivered |
| SOFT | native fps >= 20, still share >= 90 %, moving share >= 60 %, stationary share <= 50 %, jitter | delivered, listed as a "soft-gate note" |
| PASS | no failures at either tier | delivered |

Below a hard floor (fps < 15, still share < 75 %) the tier is FAIL: that is the band itself failing, not a quality
note. Every clip's `.qa.json` carries `tier`; `clip_qa.py` exits 0 for PASS and SOFT, 1 for FAIL. The `--json` file
is the results-card source: `problems` (hard), `soft_problems` (soft), `gate_v3` (per-check numbers).

**ARM STOWED (new, hard).** The tour log's `joint_pos` is matched to the contract stowed pose
(`common/cerberus_description/go2_arx5_spec.py`) **by joint name**: within 0.10 rad and moving no more than 0.10 rad
peak to peak over the tour. Both numbers come from measurement, not taste: on session 9's tour the arm holds to
0.0714 rad -- its own gravity droop at kp 50 N*m/rad -- while the defect the check exists for is a 1.45 rad swing.
The tolerance is 0.10 rad rather than the handoff's 0.05 because 0.05 is below the actuator's own steady-state
error; 0.10 keeps a 14x margin on the defect.

Why the name matching matters: the runtime joint order of the fused body is four hips, four thighs, `joint1`, four
calves, `joint2`..`joint6`, fingers. Session 9's checker assumed "12 legs, then joint1..6" and read
`RL_calf_joint` -- a walking leg -- as `joint1`, which is where "joint1 is 1.80 rad off and swings 1.45 rad" came
from. The arm was stowed all along. A log that does not name its joints is refused by the check rather than guessed
at; the tour log now records `joint_names` for exactly this reason.

## House tour JEPLO (SOFT) - `outputs/videos/2026-11-25_s10/02_house_tour_jeplo.mp4`

The session-9 live chase tour (West Room -> Living Room -> Kitchen, 3/3 stops at 0.30 m, net 6.43 m, 50.6 s, no
fall), re-gated under the session-10 tiers and published: 960x1080, no black bars, interpolated 15 -> 24 fps for
delivery. Caption: **authors' released checkpoint, zero-shot, our LiDAR simulation** (JEPLO, fused Go2 + ARX5, arm
stowed).

| check | result | tier |
|---|---|---|
| identity | canonical Go2 + ARX5, 20.096 kg, usd sha256 d679b97b... | HARD pass |
| assembly | 48/48 samples, position/angle/link/mount error 0.0 | HARD pass |
| ARM STOWED | worst joint2 0.0714 rad, peak to peak 0.0714 rad (tol 0.10) | HARD pass |
| fall | none (2533 steps) | HARD pass |
| path / pose markers | 100 % / 100 % on free cells | HARD pass |
| black frames | 0 | HARD pass |
| exposure still share | 83 % (target 90 %, hard floor 75 %) | SOFT note |
| stationary share | 57 % (target <= 50 %) | SOFT note |
| fps | 15 native, delivered 24 by interpolation | SOFT note |
| image motion | 17 moving 2 s pairs, 94 % with >= 1 px/s (median 3.4 px/s) | HARD pass |
| jitter | 0.0058 m position, 0.0 deg yaw | pass |
| 12-frame visual check | robot assembled and walking, arm folded and attached, nothing inside a wall; two frames are bright white wardrobes | pass |

The 12 frames are `outputs/scratch/s10/frames_s9/`, the contact sheet `outputs/scratch/s10/sheet_s9_12.png`.
Provenance: recorded in session 9 with the same run's `tour.json`, pose log and assembly sidecar; the tour npz is
that log plus the `joint_names` array its own identity block recorded (the log predates the field). Nothing in the
earlier video folder was modified.

One gate repair came out of this clip: the image-motion rule counted a pair as "the log says it moved" above
0.5 m per 2 s, which a 0.2-0.3 m/s tour almost never reaches -- on this clip **1 pair of 25** qualified, so a single
pair's optical flow decided a 50 s verdict and it flipped between 15 and 24 fps. The threshold is now 0.25 m
(0.125 m/s), still far above the 0 mm a render that never applies the root pose produces; the same clip now judges
17 pairs and passes at 94 %, and the frozen-render case still fails (test).

What the soft notes cost: the clip is the short 3-stop route at 0.3 m/s, so it spends 57 % of its 3 s windows inside
a 0.5 m radius -- a creeping tour, not a stalled one. Session 10's tour changes (60 cm speed-cap window, 0.35 m/s
floor, 1 s dwell, doorway centring, `--max-vx 0.6`) exist to fix that in the next render, and
`scripts/host/standing_audit.py` names which cause dominates instead of guessing.

## Session 10, colliders and the A/B card

The wall colliders are rebuilt as static cuboids instead of the session-9 triangle fence (which made PhysX eject the
robot at 315 m/s at one open-floor point). `scripts/host/build_wall_cuboids.py` merges the non-inflated grid's
blocked cells into maximal rectangles -- **372 boxes for 22,987 cells**, every blocked cell covered exactly once and
no free cell touched -- and writes one invisible `UsdGeom.Cube` per rectangle with `CollisionAPI`, no rigid body,
height 2.0 m, bottom 3 cm above the floor and a 2 cm contact offset. A 0.10 m minimum thickness widens a one-cell
wall by at most 2.5 cm per side (0.90 m doorway -> 0.85 m). `--check` re-reads the layer and fails a cube that is
missing collision, carries a rigid body, or sits off the floor. The physical stop test (session-8 corner, six more
corners, three doorways, 0.3 m/s) runs on the VM against `scene_cuboids.usd`.

The limiter A/B is one command (`scripts/host/s10_tour.sh ab`): N=10 seeds on the corner-heavy route with and
without the limiter, camera-less and resumable, then `scripts/host/limiter_ab_summary.py` reduces the runs to the
results-card line -- falls per mode and wall penetration per mode, with any unaudited run named rather than counted
as clean.

## Session 11 (2026-11-26): two VMs, cuboid walls, and what actually blocked PPO

Session 11 ran two Hyperstack VMs side by side for the first time: `cerberus-s11-train` (n3-L40x2-bigroot,
1.166 USD/h) for training and `cerberus-s11-scene` (n3-L40x1-bigroot, 1.087 USD/h) for the house, renders and
physics tests. Each had its own freshly generated keypair verified through the API by fingerprint, its own kill timer,
its own dead-man with a 60 min stale window, and the laptop heartbeat refreshed both SSH rules. The H100x1 the
handoff preferred was refused by the provider ("Not Enough Stock of H100-80G-PCIe", one creation attempt, nothing
billed), and the A100x1 ships a 100 GB disk that cannot hold the 53 GB image plus the 35 GB asset pull, so the two-L40
box was chosen: two GPUs, a 1.65 TB disk and the lowest price per GPU of anything in stock.

The wrapper refused a second live VM by design. It now has `HYPERSTACK_MAX_LIVE` (default 1, so every earlier
behaviour is unchanged) plus a check that a live VM this run did not create still blocks creation -- an owner VM is
never adopted.

**A real bug found and fixed.** `train.py --platform go2_arx5 --terrain flat` could not build its environment at all:
the arm-embodiment hook set `scene.height_scanner.prim_path` unconditionally, and the flat variants have no height
scanner, so task parsing died with `'NoneType' object has no attribute 'prim_path'`. The rule now lives in
`common/cerberus_compat/scene_overrides.point_height_scanner` (import-free, three tests).

**Why the PPO baseline is still not walking.** After that fix the flat task parses and builds its action term
(the 12 leg joints resolve by name, `joint_ids` `[1,0,3,2,...]`), but `--terrain rough` dies with
`CUDA error: device-side assert triggered` inside `omni.physx.tensors GpuRigidBodyView` at 256, 1024 and 4096
environments, and the flat run at 64 environments was killed before an iteration printed. The play test in the
training environment builds the env and runs the loop but prints no episode statistics headless, so "walks in its
training environment" could not be established either way. `01_house_tour_ppo` and `04_ppo_vs_jeplo` are therefore
**BLOCKED with the cause**, not silently missing.

**SLAM without KISS-ICP.** KISS-ICP and KISS-SLAM could not be installed on the owner's machine: the pixi environment
has no pip, and both PyPI sdists need a CMake submodule they do not ship (`add_subdirectory` fails at
CMakeLists.txt:48; no wheels are published). The fallback is `scripts/host/icp_odometry_npz.py`: numpy
point-to-point ICP odometry over the recorded scans plus ATE/drift scoring (five tests). Anything it produces is
labelled "LiDAR odometry and mapping (our ICP)" and never "KISS-ICP" or "loop closure".

**What the fallback actually measured.** On the recorded three-stop tour (200 scans, 5.96 m of ground-truth path) the
numpy ICP odometry gives ATE RMSE 4.55 m, drift 8.0 m per 10 m; with the floor/ceiling band filter (150 scans) it is
still 3.83 m on a 4.33 m path. It does not track this simulated LiDAR, so **the SLAM chapter is BLOCKED**, and no
ATE, drift or loop-closure claim is made anywhere. The scans, IMU and camera frames are archived under
`outputs/scratch/s11/pull/` for the next attempt.
