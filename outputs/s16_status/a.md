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
