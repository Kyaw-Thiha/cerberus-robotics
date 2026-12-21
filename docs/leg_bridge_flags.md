# Leg-bridge parity flags (`articulated_open` teacher)

Bridge fixes are on by default; `legacy_bridge=True` flips all of them off and restores the
pre-session behaviour. Sources: `policy/manipulation/skills/articulated_open/leg_bridge.py`
(`BridgeFlags`, `resolve_bridge_flags`), wired in `teacher_env.py` (`ArticulatedOpenTeacherEnv.__init__`,
`step`, `_leg_targets`). Simulator behaviour is **UNTESTED IN SIMULATOR**; pure helpers are CPU-tested in
`tests/test_leg_bridge_fixes.py`.

## Flags

| Flag | Default | What it fixes | Legacy behaviour |
|------|---------|---------------|------------------|
| `fix_dcpc_order` | `True` | DCPC built as `dcpc_message(ee_goal_pos, ee_pos, jacobian)` matching training `dcpc.py:29` (delta = goal - cur) | Pre-fix swapped order `(cur, goal, jac)` (delta negated) |
| `dcpc_goal_commanded` | `True` | DCPC goal = FK of the commanded (rate-limited) arm joint targets; documented joint-target-interface rule (INFERRED) | Uses the raw un-rate-limited arm action |
| `leg_rate_50hz` | `True` | Leg policy runs at 50 Hz (0.02 s period) inside the 20 Hz teacher outer step (0.05 s): 2,3,2,3,... updates per step with arm targets and base command held; leg history/estimator advance per tick | One leg update per outer step (20 Hz) |
| `arm_lidar_mask` | `True` | Arm LiDAR occlusion mask applied to depth (same `dynamic_mask.py` ray-capsule geometry as training v2) before the JEPA sensor estimator, in both per-env runner and batched path | Mask off (occluded pixels keep raw depth) |
| `arm_target_rate_limit` | `True` | Per-joint absolute arm joint-target delta clamped to the 99th percentile per-50Hz-step change from the training arm sampler (`outputs/s19_status/bridge/rate_limit_stats.md`); applied to the arm action sent to the robot and to the DCPC goal | Raw absolute joint-target action, unbounded per-step jumps |
| `depth_delay` | `True` | Training depth stack/delay: 2-frame stack of the oldest 2 of a 3-frame buffer (delay = 1), pushed on the 10 Hz publish (every 5 leg ticks) | Deploy default `depth_delay_frames=0` (previous + current) |

The leg actuator model (training `UnitreeActuatorCfg_Go2HV` with 0-4 step delay vs teacher stock
`DCMotor` kp 25/kd 0.5) is **not** a flag here; it is a robot-cfg difference documented in
`outputs/s19_status/bridge/diff_table.md` row 7 (not changed in this unit).

## How to set them

- Constructor kwargs on `ArticulatedOpenTeacherEnv`: `legacy_bridge=True` (all off) and/or
  `bridge_flags={"fix_dcpc_order": False, ...}` (explicit per-flag overrides win over `legacy_bridge`).
- Environment variable: `CERBERUS_LEGACY_BRIDGE=1` (also `true`/`yes`/`on`) forces `legacy_bridge=True`
  for runs that cannot pass constructor kwargs (e.g. the existing teacher training entry script).
- `FrozenLegBridge(..., legacy_bridge=True | flags=BridgeFlags(...))` accepts the same flags directly.
- Unknown flag names raise `ValueError` in `resolve_bridge_flags`.

## Related pure API (`leg_bridge.py`)

- `bridge_dcpc`, `arm_dcpc` — DCPC with order/goal-source handling.
- `ArmTargetRateLimiter` — per-joint clamp (single or batched envs), `reset` for episode resets.
- `LegRateScheduler` — 50 Hz fractional phase scheduler (`updates_for_step()`).
- `TrainingDepthBuffer` — training delay/stack buffer (`push` on publish, `stack()` -> oldest `num_stack`).
- `arm_occlusion_mask`, `apply_arm_occlusion_mask` — dynamic mask + no-hit (`1.0`) overwrite.
- `proprio_frame`, `arm_aware_observation` — pure 62-D frame / 1051-D obs matching the training layout.
