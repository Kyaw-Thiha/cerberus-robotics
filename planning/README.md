# planning/

Three-level planning stack. Everything here was verified on the sim-free kinematic harness (`tests/harness/`),
**not** on the simulator. Simulator integration is verified by Track C.

```
interfaces/        types, protocols, capabilities, registry, factory, doors, map_sources, conversions   (plain Python)
global_planner/    core/{lattice_hull, primitives, footprints, door_templates, astar_circle, astar_se2_simple}, node.py
local_planner/     core/{follower, command_shaper, stuck_recovery, chain}, node.py
task_orchestrator/ core/state_machine.py (+ core/mission.py, the S2 pick/place mission), node.py
eval/              planner_comparison.py
tests/             contract/ (every backend), harness/ (kinematic simulator), unit tests
```

Older flat modules (`occupancy.py`, `footprint.py`, `tour.py`, `hull_path.py`, the circle `astar.py`, ...) are kept; the
new stack sits beside them. `safety_filter/core/lidar_limiter.py` (moved out of the planner chain) is the last stage before
the robot and is switchable.

## Rules

`core/` is plain Python (numpy, plus OpenCV or scipy for raster ops) and never imports ROS2 or Isaac. `node.py` only
converts messages. No robot numbers in planner code: footprint comes from `configs/planning/default.yaml`, speeds and
turn limits from `configs/capabilities/*.yaml`. Each capability file carries `response.source: measured|assumed`.

## Levels

1. **Task orchestrator** (`state_machine.py`): ordered list of plain-data steps; runs one, calls the level below,
   retries up to `task.max_retries` (with a replan/back-up hook between tries), then skips or stops (`task.on_failure`).
2. **Global planner**, backend chosen by `global_planner:` in the config: `lattice_hull` (main), `astar_se2_simple`
   (alternative, 8 headings, no door templates), `astar_circle` (labelled baseline, radii 0.25 / 0.32 / 0.40),
   `nav2_smac` (documented stub: Nav2 is not installed here).
3. **Local planner**: follower (ALIGN above 30 deg error until below 10 deg; DRIVE with pure pursuit at capability
   speeds; STOP is a hard zero) -> stuck recovery (stop, back up, rotate a little, request replan, report failure after K)
   -> command shaper (no nonzero planar command in the forbidden gap, hysteresis + dwell, never ramps through it).

## `lattice_hull`: what is adapted, what is new

- **Adapted** from Hybrid A* / state lattices: search over (x, y, heading bin) with motion primitives and a
  heading-free 2D Dijkstra heuristic.
- **Adapted** from SCAN-Planner: yaw-aware whole-body collision checking, the oriented footprint rasterised once per
  heading so a pose check is a lookup.
- **New here**: rotation-safe cells (turn in place only where clearance >= circumscribed radius + margin); door templates
  (no rotation near a door line, only the two headings along the door normal across it, zone shortened per side where
  the room leaves no space to turn); primitives derived from the capability config (no primitive implies a speed in the
  forbidden gap); explicit corner routes (`rotate_here`, `stop_here`, `door_segment`, no smoothing); logged start/goal
  snapping.

## Add a backend in three steps

1. Write a class with `name`, `guarantees` (subset of `footprint`, `doors`, `rotation_safe`) and
   `plan(grid, start, goal, doors) -> PlanResult`, constructed as `Cls(footprint, capabilities, params)`.
2. Register it in `interfaces/registry.py` (`"my_planner": "planning.global_planner.core.my_planner:MyPlanner"`) and add
   its parameters under `global:` in `configs/planning/default.yaml`.
3. Run `pytest planning/tests/contract`: the suite picks it up from the registry. Select it with `global_planner: my_planner`.

## Commands

```
pixi run pytest planning safety_filter                                   # unit + contract suites
pixi run python -m planning.eval.planner_comparison --n 200 --out outputs/s16_eval
pixi run python scripts/run_tour.py --planner lattice_hull --capabilities jeplo --scene house_b --goals 5
ros2 launch planning/launch/planning.launch.py capabilities:=jeplo       # needs ROS2; orchestrator also needs nav2_msgs
```

## Limitations

- Harness only. The harness is first-order lag + noise on a 0.05 m grid, not legs or the policy. Lag/gain numbers are a
  rough fit of S9-S14 JEPLO tour telemetry; turn-drift and sliding noise are assumptions (labelled in the configs).
- Capability configs for `jeplo_adapted`, `jeplo_slow` and `ppo` partly copy JEPLO values (`source: assumed`).
- Door detection from grid gaps (fallback) has false positives (furniture gaps, corridor stubs). `lattice_hull` therefore
  retries without door templates (logged) when no route exists with them (`retry_without_doors`); with the fallback detector on
  `house_b` the templates are effectively inert.
  Real `doors.yaml` from Track B is the intended source.
- Rotation-safe cells and door zones are conservative: narrow corridors (< about 0.8 m) cannot be turned in.
- Lattice positions are cell-aligned; lateral alignment to a door needs short steps (0.1 m primitives exist only on the
  8 exact headings). No gentle arcs. In-place rotation is required (`inplace_rotation_allowed`).
- The map is ground truth by default (`map_source: ground_truth`). `SlamMapSource` is a stub.
- `nav2_smac_wrapper.py` is a stub; the Nav2 `NavigateToPose` action client needs `nav2_msgs` (not in the pixi envs).
- The `house` grid (S9 grid builder) is speckled with single-cell obstacles and is nearly unplannable for any hull planner.
