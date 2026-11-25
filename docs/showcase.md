# Showcase clips (2026-11-24)

Everything the owner watches is in one flat folder, `outputs/videos/2026-11-24/`, mirrored to R2 under
`showcase/2026-11-24/`. `00_cerberus_showcase.mp4` (79 s, 1920x1080, H.264, silent) is the film; the teaser and GIF
are 60 s / 10 s cuts.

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
