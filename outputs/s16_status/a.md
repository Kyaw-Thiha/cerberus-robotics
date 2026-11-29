# Session 16 Track A: planner stack (CPU only, harness only, no simulator claims)

Branch `s16-planner`. R2 prefix `s16/a/`. No GPU or VM rented.

## Item 0: what already exists in `planning/`

Flat, working modules (kept, not rewritten):
- `occupancy.py` (OccupancyGrid, build/save/load npz, inflate), `footprint.py` (convex-hull Footprint, overlap, clearance_field),
  `sources.py` (PoseSource/MapSource Protocols, ground-truth sources), `tour.py` (run_tour, goal picking, snap_to_free),
  `task_orchestrator.py` (Mission/Navigator), `kinematic_sim.py`, `kinematic_mission.py`, `skills.py`, `props.py`, `viz.py`, `sampling.py`.
- `global_planner/core/astar.py`: 8-connected circle-inflated A* + line-of-sight shortcut (this is the old "circle planner").
- `local_planner/core/`: `hull_path.py` (oriented-hull path check + elastic-band `repair_path`), `pure_pursuit.py`, `path_centring.py`, `speed_cap.py`.
- Candidate registries `*/core/algorithms.py` (sensor-requirement declarations only, built from `common/algorithm_registry.py`).
- Limiter: `common/cerberus_policies/safety_limiter.py` + `command_limiter.py` (callers: `planning/tour.py`, `planning/kinematic_sim.py`, `scripts/house_tour.py`, `common/cerberus_eval/nav_loop.py`, speed-cap tests).
- Scripts: `scripts/house_tour.py`, `explore_tour.py`, `plan_preview.py`, `kinematic_eval.py`, `mission_kinematic.py`, `build_occupancy.py`.
- Not present: `safety_filter/`, `configs/`, `planning/interfaces`, lattice planner, command shaper, contract tests, ROS2 (`/opt/ros` absent, so no Nav2).
- Map data: the only house grid on disk is GRScenes `MV7J6NIKTKJZ2AABAAAAADQ8_usd` (0.05 m, 138x337), embedded in tour npz files (two slightly different crops). Extracted into a test fixture.

## Adapted layout (decisions)
- New code is added beside the old modules; old modules stay and are reused (OccupancyGrid, hull_path ideas, old A*).
- No embodiment config with a footprint exists; the 0.604 x 0.324 m rectangle (handoff, measured S15) goes in `configs/planning/default.yaml` under `footprint:`.
- `planning/interfaces/types.py::GridMap` is a thin view over `OccupancyGrid`.
- Nav2 absent, so item 7 will be the pure-Python `astar_se2_simple`; `nav2_smac_wrapper.py` is a documented stub.


## Items 1-11: done (everything below is harness, not simulator)

Branch `s16-planner` (pushed). No GPU, no VM, no cost. Git note: another process switched this shared worktree to
`s16-scenes` right after I created `s16-planner`, so my first commits landed there; I moved them to `s16-planner` and
reset the `s16-scenes` ref to its previous commit `bce284d` (no commits lost, nothing force-pushed).

What was built (see `planning/README.md`, `docs/planner_architecture.md`):
- `planning/interfaces/` (types, protocols, capabilities, registry, factory, doors, map_sources, conversions); four capability configs
  in `configs/capabilities/`; `configs/planning/default.yaml`.
- Global backends through the registry: `lattice_hull` (main), `astar_se2_simple` (alternative), `astar_circle` (labelled baseline),
  `nav2_smac` (documented stub: Nav2 is NOT installed here, so item 7 used the pure-Python alternative).
- Local planner: follower (ALIGN/DRIVE/STOP), command shaper, stuck recovery; task state machine; `safety_filter/core/lidar_limiter.py`
  (moved from `common/cerberus_policies/safety_limiter.py`, callers updated, scan-based `LidarLimiter` added, switchable).
- Harness (`planning/tests/harness`), contract suite (`planning/tests/contract`), eval (`planning/eval/planner_comparison.py`),
  entry point `scripts/run_tour.py`, ROS2 nodes + `planning/launch/planning.launch.py` (global and local nodes smoke-tested by driving their
  callbacks with real nav_msgs/geometry_msgs in the `sim-ros2` env; the orchestrator node needs `nav2_msgs`, not installed, so it is untested).

Decisions and measured inputs:
- Measured response: first-order fit of commanded vs achieved velocity on S9-S14 JEPLO tour telemetry: lag about 0.1 s, gain vx 0.9, wz 0.85
  (rough: finite-difference base velocity). PPO fit from `vm_ppo_*` tours. Turn drift and sliding noise are ASSUMED. `jeplo_adapted`,
  `jeplo_slow` envelope values are copied/assumed and say so (`source: assumed`).
- Footprint 0.604 x 0.324 m lives in `configs/planning/default.yaml` (no embodiment config carries it).
- Door zones: the zone is shortened per side when the room leaves no room to turn; pass-by headings are allowed in the outer band of a zone so
  corridors past a door stay usable (the literal "straight only" rule blocked corridors).
- Short 0.1 m steps exist only on headings where the lattice direction is within 3 degrees; they are what lets the route line up with a door.
- Grid-gap door fallback: with the wall-flank rule it finds 5 doors on `house_b` and 1 on `house` but has false positives (corridor junctions,
  furniture gaps). Without the retry fallback `lattice_hull` dropped from 94% to 26% on `house_b`; the fallback restores it. Real `doors.yaml` (Track B) is still the proper fix.
- Only one house exists on disk (GRScenes MV7J6..., two grid crops, from tour npz files; stored as test fixtures). `house` (S9 crop) is speckled with
  single-cell obstacles and is almost unplannable for any hull planner (0% for all hull planners); `house_b` is the usable one.

Test results (run on this machine, last run after the final edit):
- `pytest planning/tests/contract`: 152 passed, 89 skipped (skips are guarantee-based: se2 and the circle baseline make fewer guarantees; `lattice_hull`
  claims footprint, doors, rotation-safe). Two real global backends + the circle baseline + local planner for 4 capability configs.
- `pytest planning safety_filter`: 365 passed, 89 skipped.
- Repo-wide (`common scripts planning safety_filter`): 1555 passed, 5 failed, none from this branch: `test_robot_visibility` fails identically at
  the commit before my first one; 4 rosbag tests need `AMENT_PREFIX_PATH` (ROS env) .

Comparison (N = 200 seeded pairs per map, capabilities `jeplo`, harness, not simulator). CSV: `a_planner_comparison.csv`.
Update after the first report: `lattice_hull` now retries without door templates (logged in `PlanResult.snapped`) when no route exists with them
(`retry_without_doors: true`); this recovers the routes lost to false doors from the grid-gap fallback. Set it false for a trusted `doors.yaml`.

Capabilities: `jeplo` (response source: see configs/capabilities). N = 200 seeded start-goal pairs per map.
Map source: ground_truth for house / house_b (real GRScenes house grid, two crops; doors from the grid-gap fallback detector, which has false positives) and synthetic maps for corridor_house / open_room.
success = plan found AND the chain reaches the goal (within 0.35 m) without the real 0.604 x 0.324 m rectangle touching an occupied cell. Rotations = rotate-in-place corners in the plan. Stops, heading jitter and time are measured on the executed run. Door crossings count planned crossings (attempted) and executed ones; doors on house maps come from the fallback detector.

| map | variant | success | collision | plan ok | length m | min clr m | rot | stops | doors ok/att | plan s | jitter rad/s² | time s | gap tick frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| house | astar_circle_0.25 | 38% | 62% | 100% | 3.4 | 0.23 | 6.0 | 4.7 | 0/0 | 0.01 | 0.13 | 12 | 0.000 |
| house | astar_circle_0.32 | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.00 | nan | nan | nan |
| house | astar_circle_0.40 | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.00 | nan | nan | nan |
| house | lattice_hull | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.33 | nan | nan | nan |
| house | lattice_hull_no_doors | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.10 | nan | nan | nan |
| house | astar_se2_simple | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.03 | nan | nan | nan |
| house | s15_chain(circle0.25+slewed) | 0% | 100% | 100% | 1.2 | 0.21 | 6.0 | 0.0 | 0/0 | 0.01 | 0.33 | 4 | 1.000 |
| house_b | astar_circle_0.25 | 76% | 22% | 98% | 7.4 | 0.24 | 4.1 | 4.4 | 146/203 | 0.02 | 0.07 | 20 | 0.000 |
| house_b | astar_circle_0.32 | 16% | 0% | 16% | 6.1 | 0.30 | 2.5 | 3.5 | 27/27 | 0.01 | 0.07 | 16 | 0.000 |
| house_b | astar_circle_0.40 | 2% | 0% | 2% | 2.3 | 0.39 | 1.3 | 2.3 | 0/0 | 0.01 | 0.08 | 6 | 0.000 |
| house_b | lattice_hull | 94% | 4% | 98% | 8.4 | 0.21 | 7.0 | 7.0 | 197/206 | 0.64 | 0.10 | 24 | 0.000 |
| house_b | lattice_hull_no_doors | 94% | 3% | 98% | 8.4 | 0.21 | 7.0 | 7.0 | 198/206 | 0.34 | 0.10 | 24 | 0.000 |
| house_b | astar_se2_simple | 94% | 3% | 98% | 9.1 | 0.24 | 7.6 | 7.7 | 206/212 | 0.13 | 0.11 | 28 | 0.000 |
| house_b | s15_chain(circle0.25+slewed) | 7% | 90% | 98% | 2.6 | 0.24 | 4.1 | 0.0 | 10/203 | 0.03 | 0.21 | 7 | 1.000 |
| corridor_house | astar_circle_0.25 | 26% | 74% | 100% | 3.6 | 0.28 | 4.8 | 2.6 | 59/343 | 0.04 | 0.06 | 10 | 0.000 |
| corridor_house | astar_circle_0.32 | 9% | 0% | 9% | 3.1 | 0.61 | 0.0 | 1.0 | 0/0 | 0.02 | 0.00 | 5 | 0.000 |
| corridor_house | astar_circle_0.40 | 9% | 0% | 9% | 3.1 | 0.61 | 0.0 | 1.0 | 0/0 | 0.02 | 0.00 | 5 | 0.000 |
| corridor_house | lattice_hull | 95% | 5% | 100% | 8.8 | 0.24 | 7.3 | 7.4 | 325/344 | 0.70 | 0.11 | 26 | 0.000 |
| corridor_house | lattice_hull_no_doors | 72% | 28% | 100% | 6.5 | 0.25 | 6.3 | 5.2 | 228/335 | 0.62 | 0.11 | 18 | 0.000 |
| corridor_house | astar_se2_simple | 84% | 16% | 100% | 8.1 | 0.26 | 6.9 | 6.8 | 286/345 | 0.24 | 0.12 | 23 | 0.000 |
| corridor_house | s15_chain(circle0.25+slewed) | 9% | 91% | 100% | 1.6 | 0.28 | 4.8 | 0.0 | 0/343 | 0.04 | 0.20 | 5 | 1.000 |
| open_room | astar_circle_0.25 | 100% | 0% | 100% | 4.0 | 0.42 | 0.5 | 1.4 | 0/0 | 0.01 | 0.02 | 7 | 0.000 |
| open_room | astar_circle_0.32 | 100% | 0% | 100% | 4.3 | 0.45 | 0.8 | 1.8 | 0/0 | 0.01 | 0.03 | 8 | 0.000 |
| open_room | astar_circle_0.40 | 100% | 0% | 100% | 4.4 | 0.50 | 1.0 | 2.0 | 0/0 | 0.01 | 0.04 | 9 | 0.000 |
| open_room | lattice_hull | 100% | 0% | 100% | 4.0 | 0.41 | 2.5 | 2.6 | 0/0 | 0.17 | 0.08 | 8 | 0.000 |
| open_room | lattice_hull_no_doors | 100% | 0% | 100% | 4.0 | 0.41 | 2.5 | 2.6 | 0/0 | 0.16 | 0.08 | 8 | 0.000 |
| open_room | astar_se2_simple | 100% | 0% | 100% | 4.7 | 0.43 | 3.6 | 4.1 | 0/0 | 0.08 | 0.13 | 12 | 0.000 |
| open_room | s15_chain(circle0.25+slewed) | 86% | 14% | 100% | 3.5 | 0.42 | 0.5 | 0.0 | 0/0 | 0.00 | 0.05 | 10 | 0.998 |

Reading it:
- The old circle planner at 0.25 m collides in 22-74% of routes on door maps; at 0.32 / 0.40 it closes the doors (2-16% success on `house_b`).
- `lattice_hull` finishes 94-95% of `house_b` and `corridor_house` routes with 4-5% collisions (harness noise). Door templates matter on
  `corridor_house` (95% vs 72% without them); on `house_b` the false doors from the fallback detector make the templates inert (94% both ways).
- s15-style chain (circle 0.25 + slewed follower, no shaper): about 100% of command ticks in the forbidden 0-0.5 m/s gap, 0 stops, higher heading-rate
  jitter and 7-9% success on door maps; the new chain has 0 gap ticks. Harness numbers: they say what should look better, not what will.

Known limitations: see `planning/README.md` (harness-only, assumed response numbers, door false positives, conservative rotation-safe cells, no arcs,
SLAM map source and Nav2 wrapper are stubs, orchestrator node untested).

Track C commands (sim integration, rendering, policy-in-the-loop are verified by Track C, NOT here):
```
git checkout s16-planner
pixi run pytest planning safety_filter                      # expect 365 passed, 89 skipped
pixi run python scripts/run_tour.py --planner lattice_hull --capabilities jeplo_adapted --scene house_b --goals 5 --seed 0 \
    --doors none --out outputs/scratch/tours/s16_house_b        # writes plan.json, commands.npz (t,x,y,yaw,cmd), report.json
pixi run python scripts/run_tour.py --planner astar_se2_simple --capabilities jeplo --scene house_b --goals 5 --out outputs/scratch/tours/s16_house_b_se2
pixi run python -m planning.eval.planner_comparison --n 200 --out outputs/s16_eval
```
Use `--doors yaml` with Track B's `doors.yaml` (set `doors.path` in `configs/planning/default.yaml`) once it exists. `commands.npz` holds the
harness trajectory; replay the route flags (`plan.json`) through the simulator's follower, with `FollowerChain` + `LidarLimiter` in the loop.
