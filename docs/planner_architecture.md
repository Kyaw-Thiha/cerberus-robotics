# Planner architecture (Session 16)

Three planning levels with plain-Python cores, thin ROS2 nodes, and backends chosen by name in config.
Everything below was verified on the sim-free kinematic harness only (harness, not simulator).

```
task_orchestrator  ordered steps (plain data) -> retry / replan / skip
      | navigate-to-pose action
global_planner     GridMap + doors + start/goal -> Route (corner poses with rotate/stop/door flags)
      | nav_msgs/Path (flags in position.z)
local_planner      follower (ALIGN / DRIVE / STOP) + stuck recovery -> command shaper -> Twist
      | geometry_msgs/Twist
safety_filter      lidar_limiter (switchable) -> robot
```

- Config: `configs/planning/default.yaml` (backend per level, parameters, footprint) and
  `configs/capabilities/<policy>.yaml` (what the locomotion policy can do: minimum nonzero speed, yaw limits, lag).
  Swapping policy or backend changes a config line, not planner code.
- Registry: `planning/interfaces/registry.py` (lazy `module:Class`, same pattern as `WorldBackend`).
- Why a command shaper: JEPLO was never trained on planar speeds in (0, 0.5) m/s. The shaper is a separate stage that
  enforces that (and the yaw and backward ranges) after any controller, including Nav2's.
- Why `lattice_hull`: the circle planner cannot represent the 0.604 x 0.324 m hull. Radii that clear doorways let the
  body clip walls; radii that do not clip close the doorways.

Details, what is adapted vs new, limitations and how to add a backend: `planning/README.md`.
