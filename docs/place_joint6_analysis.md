# Place-phase ARX5 joint6 margin analysis (CPU, kinematics only)

All numbers below are labelled **MEASURED** (observed in a box trace/source file), **INFERRED**
(derived by CPU arithmetic/kinematics, not run in Isaac Sim) or **NOT RUN**.

## 1. Exact place flow (what the failed q5 run executed)

The failed place run is the **Arena/Lightwheel stack recorder** (`scripts/arena_mimic_go2_arx5.py record`,
driven by `docs/arena_spike/q4/q4_run.py` in the q5 session; raw data in
`~/cerberus-results/q5_place/`, report `docs/arena_spike/q5/PLACE_REPORT.md:18-20`).
`scripts/scene_pick_place.py` named in the task is a *different* script (GRScenes house, joint-position
`planning.skills.differential_ik` 3-DoF position model); its flags/defaults are listed in
`docs/place_box_c_runbook.md`. It did not produce the q5 joint6 failure and is not used for the baseline.

**Scene / frame (MEASURED from the q5 report + trace, and `go2_arx5_embodiment.py`):**
- Fixed-base Go2 + ARX5 (X5A), root orientation identity yaw, root world position
  `layout.ROBOT_BASE_POS` xy default `DEFAULT_ROBOT_XY = (1.5, -2.6)` and z `ROBOT_BASE_Z = 0.335 m`
  (`layout.py:35-36`, `go2_arx5_embodiment.py:171,388`). The kinematic chain frame (Go2 `base` body) has
  its origin at that root; TCP = `eef_link` 0.1502 m past link6 (`go2_arx5_spec.py:142`).
- Pick object `dex_cube`; a procedural kinematic plate `go2_arx5_plate` on a 0.30 m riser.

**Place-target computation (`scripts/arena_mimic_go2_arx5.py`):**
1. `pick = env.scene[pick_name].root_pos_w` (env/world position; `arena_mimic_go2_arx5.py:1649,2183-2187`).
2. `plate = env.scene[PLATE_NAME].root_pos_w` (`:2186`).
3. `place_pos = emb.place_reference_pos(plate, plate_thickness_m, object_height_m)`
   (`:2188`, `go2_arx5_embodiment.py:435-447`):
   `place_pos.xy = plate.xy`, `place_pos.z = plate.z + plate_thickness_m/2 - object_height_m/2`.
   For the q5 baseline attempt 0: plate world `(1.82537, -2.68610, 0.306)`, thickness 0.01,
   object_height 0.04 -> `place_target_m = (1.82537, -2.68610, 0.291)` (**MEASURED**, report.json).
4. Optional `offset_targets_forward` shifts pick/place along the base->object xy unit vector
   (`arena_mimic_go2_arx5.py:299-326`); defaults are 0 (`--grasp_forward_offset_m 0`,
   `--place_forward_offset_m 0`).
5. `ScriptedPickPlace.reset(pick_pos, place_pos)` (`waypoints.py:241-283`) builds the plan:
   `grasp = pick_pos + grasp_z_offset`; `release = place_pos + cube_size + grasp_z_offset + place_margin`
   (`waypoints.py:248`; `cube_size = opts.object_height_m = 0.04`, `place_margin = 0.004` ->
   release z = 0.291 + 0.044 = **0.335 m**, matching the q5 trace `target_pose` z).
   Phases: `above_pick -> descend_pick -> close -> lift -> above_place -> descend_place -> open -> retreat`
   (`waypoints.py:251-282`); `above_place` is release + `hover_height` 0.10 m.
6. The machine commands relative IK actions `relative_ik_action(err_pos, err_rot, cfg)` (`waypoints.py:186-197`):
   `pos_action = clip(err_pos, max_command_step_m/ik_scale)`, `rot_action = clip(err_rot, max_command_rot_rad/ik_scale)`;
   per-step commanded TCP delta is `ik_scale * action` (max 0.015 m / 0.04 rad;
   `PickPlaceConfig` `waypoints.py:85-161`). Arrival needs `|pos_err| <= pos_tol` (0.015 hover / 0.006 fine)
   and `|rot_err| <= rot_tol` (0.08) or `place_rot_tol` in place phases; 300-step timeout (`waypoints.py:394-406`).

**IK action term / method (`policy/manipulation/go2_arx5_stack/env_cfg.py:397-406`,
`common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:111-126`):**
- `DifferentialInverseKinematicsActionCfg(joint_names=joint1..joint6, body_name=eef_link,
  controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
  scale=layout.IK_ACTION_SCALE=0.5)`. No `ik_params`, so Lab's default
  `lambda_val = 0.01` (`differential_ik_cfg.py:98-105`).
- Relative mode (`differential_ik.py:157-165` + `apply_delta_pose` in
  `isaaclab/utils/math.py:969-1006`): `ee_pos_des = ee_pos_cur + scale*action_pos`,
  `ee_quat_des = quat_from_angle_axis(scale*action_rot) * ee_quat_cur`.
- DLS step (`differential_ik.py:268-277`):
  `delta_q = J^T (J J^T + lambda^2 I)^-1 [pos_err, axis_angle(q_des * q_cur^-1)]`, `q_target = q_cur + delta_q`.
  The controller does **not** clamp to joint limits. The pinned Lab 3.0 tree additionally has an optional
  null-space joint-limit avoidance (`joint_limit_avoidance_gain` default `0.0`,
  `joint_limit_avoidance_margin` default `0.3`, `differential_ik_cfg.py:75-89`,
  `differential_ik.py:213,333+`), default off and not enabled in our cfg.
- Grasp yaw convention (`arena_mimic_go2_arx5.py:2184-2199,1107-1109`):
  `pick_yaw = yaw_from_quat(object root quat)`, `grasp_yaw = pick_yaw + radians(--grasp_yaw_deg)`,
  `q_yaw = quat_from_angle_axis(grasp_yaw, world +Z)`,
  `q_pitch = quat_from_angle_axis(--grasp_pitch_deg (default 90 deg = layout.GRASP_PITCH_RAD), world +Y)`,
  `q_des = q_yaw * q_pitch * eef_quat_observed_at_attempt_start`. `q_des` is fixed for the whole
  episode. In q5 baseline: object yaw = **-17.1888 deg** (MEASURED report.json), flag 90 deg ->
  world grasp yaw **72.811 deg**; this matches the trace `descend_place` quaternion to ~1e-3.

## 2. ARX5 joint limits and the Lab soft-limit factor

**MEASURED** from `common/cerberus_description/go2_arx5_spec.py:59-66` (from SDK X5.urdf, patched
into the fused URDF by `common/cerberus_description/urdf_patch.py:109,220`):

| joint | lower (rad) | upper (rad) |
|---|---|---|
| joint1 | -10.0 | 10.0 |
| joint2 | 0.0 | 3.14 |
| joint3 | 0.0 | 3.14 |
| joint4 | -1.57079632679 | 1.57079632679 |
| joint5 | -1.67 | 1.67 |
| joint6 | -1.57 | 1.57 |

Soft-limit factor: `make_go2_arx5_cfg` says "Stock soft_joint_pos_limit_factor is kept (not overridden)"
(`common/cerberus_description/go2_arx5_cfg.py:85`). The stock Unitree Go2 cfg in the pinned Lab tree
sets `soft_joint_pos_limit_factor = 0.9`:
`third_party/IsaacLab-Arena/submodules/IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/unitree.py:170`
(UNITREE_GO2_CFG; `articulation_cfg.py:62` documents the field default 1.0 if unset).
Soft limits are computed as `mid -/+ factor*(range/2)`
(`base_articulation_data.py:520-536`). Therefore **joint6 soft limits = [-1.413, +1.413] rad**;
a position at the hard limit -1.57 has margin `-1.57 - (-1.413) = -0.157 rad`, which is exactly the
worst measured q5 margin (**MEASURED** `PLACE_REPORT.md:19`, trace `joint_limit_margin_rad`).
`arena_mimic_go2_arx5.py:342-363` computes the reported margin against these soft limits.

## 3. Why this is a joint6-margin problem (INFERRED kinematics preview)

Solving the relative-DLS IK for the q5 baseline place pose with the measured `q_des` from the trace
gives `q6 = -1.533 rad` with an exact pose solution (position error ~2e-5 m) — i.e. the workspace target
is reachable only outside the joint6 soft limit (margin ~**-0.120 rad**). The baseline q5 trace stalls at
almost that configuration: `q6` margin -0.099 at `descend_place` start to -0.115 at the end, 20.7 mm
xy short and rot_err 0.068 rad at step 494 (**MEASURED**, trace/report). The model's -0.120 is close to
the measured -0.10..-0.157; the sweep below tests it systematically.

## 4. Model used for the sweep (INFERRED; script approximation documented)

`policy/manipulation/go2_arx5_stack/place_margin.py` is pure numpy (no scipy/torch) and implements:

- URDF FK + geometric Jacobian for `joint1..joint6` from `eef_link` (same chain as `q4_kin.py`;
  URDF resolved from `CERBERUS_GO2_ARX5_URDF`, the repo `data/assets/go2_arx5/urdf/go2_arx5.urdf`,
  or a sibling checkout's asset — no absolute path in code).
- Lab's DLS formula with `lambda = 0.01`, and Lab's relative-pose target composition
  (`position error = scale*action_pos`, `orientation error = scale*action_rot` axis-angle).
- The real `waypoints.ScriptedPickPlace` state machine imported from `waypoints.py` (no constants copied);
  only the plant is replaced by a kinematic integrator: `q <- clamp(q + scale*DLS(...), hard_limits)`.
  **Approximation / INFERRED**: no PD actuator lag, inertia, friction, contact/collision, or soft-limit
  pushing; the real arm's PD lag and joint-limit contact are not modelled. The model reproduces the
  baseline's negative joint6 margin and its IK configuration, not the exact step timing.
- Soft limits computed with factor 0.9 from the hard limits; joint6 margin is
  `min(q6 - soft_lo6, soft_hi6 - q6)` (negative = outside soft limit).

## 5. Sweep and ranking (INFERRED, CPU run 2026-12-15)

Command (run from the worktree root; CSV written to the ignored `outputs/` dir):

```
python scripts/place_margin_sweep.py --config configs/place_margin_sweep.yaml \
    --out-csv outputs/place_margin_sweep.csv --out-md outputs/place_margin_ranking.md --top 10
```

Config (`configs/place_margin_sweep.yaml`): grasp yaw offset `[0, 90)` step 5 deg; plate world xy
x 1.82..1.86 step 0.02, y -2.72..-2.68 step 0.02 (the real `PLATE_X_RANGE`/`PLATE_Y_RANGE` around
robot_xy 1.5,-2.6; real q5 attempts are at x 1.825-1.850, y -2.720..-2.686); robot start standoff offset
-0.04/0/+0.04 m and heading offset -10/0/+10 deg around the failed-run pose; 1459 combinations total,
all ran in 39.4 s. Each combination is simulated with the real `waypoints.ScriptedPickPlace` and the
relative-DLS kinematic plant in `place_margin.py` (section 4).

**Baseline reproduction (MEASURED target vs INFERRED model):** the failed q5 run1 attempt 0 geometry
with `grasp_yaw_deg=90`, baseline robot pose and baseline plate gives **min joint6 plate margin
`-0.1202 rad`** (all-joint plate minimum also -0.1202, joint6; final q6 = -1.5332 rad, completed in the
ideal plant, 143 steps). That lies inside the MEASURED q5 range **-0.10..-0.157 rad**
(`PLACE_REPORT.md:19`, baseline trace -0.099..-0.115) and matches the measured final q6 configuration;
the model is treated as reliable for the joint6 margin ranking. The baseline row is also the first row
(combo_id 0, `is_baseline=True`) of `outputs/place_margin_sweep.csv`.

**Top 10 combinations (ranked by min joint6 margin over the plate approach; descending):**

| rank | grasp yaw offset deg | plate world x,y (m) | plate rel base x,y (m) | standoff off m | heading off deg | min joint6 plate margin (rad) | min all-joint plate (rad) | completed |
|---|---|---|---|---|---|---|---|---|
| 1 | 15.0 | 1.860,-2.680 | 0.4083,-0.0196 | +0.04 | -10.0 | 1.1813 | 0.2446 | True |
| 2 | 15.0 | 1.860,-2.680 | 0.3987,-0.0902 | +0.04 | +0.0 | 1.1813 | 0.2446 | True |
| 3 | 15.0 | 1.860,-2.680 | 0.3769,-0.1581 | +0.04 | +10.0 | 1.1813 | 0.2446 | True |
| 4 | 15.0 | 1.840,-2.680 | 0.3886,-0.0231 | +0.04 | -10.0 | 1.1804 | 0.2832 | True |
| 5 | 15.0 | 1.840,-2.680 | 0.3787,-0.0902 | +0.04 | +0.0 | 1.1804 | 0.2832 | True |
| 6 | 15.0 | 1.840,-2.680 | 0.3572,-0.1546 | +0.04 | +10.0 | 1.1804 | 0.2832 | True |
| 7 | 15.0 | 1.820,-2.680 | 0.3689,-0.0266 | +0.04 | -10.0 | 1.1792 | 0.3168 | True |
| 8 | 15.0 | 1.820,-2.680 | 0.3587,-0.0902 | +0.04 | +0.0 | 1.1792 | 0.3168 | True |
| 9 | 15.0 | 1.820,-2.680 | 0.3376,-0.1511 | +0.04 | +10.0 | 1.1792 | 0.3168 | True |
| 10 | 15.0 | 1.860,-2.700 | 0.4118,-0.0393 | +0.04 | -10.0 | 1.1678 | 0.2365 | True |

**Baseline row (failed run): grasp yaw offset 90 deg, plate world 1.8254,-2.6861, plate rel
0.3254,-0.0861, standoff 0, heading 0 -> min joint6 plate margin -0.1202 rad (NEGATIVE; matches
MEASURED -0.10..-0.157).**

**Practical (face-aligned) recommendation:** the cube is 90-deg symmetric, so rotating the top-down
gripper by 90 deg about world Z (`--grasp_yaw_deg` 90 -> 0) is the same physical face grasp but flips
the wrist configuration. On the **unchanged baseline robot pose and plate**, offset 0 gives a minimum
joint6 plate margin of **+0.8687 rad** (INFERRED; +0.807 to +0.921 across the whole swept plate/robot
grid, 81 combinations, all > 0.2). Offsets 0..65 deg all exceed 0.2 in the grid; offsets 70-85 deg drop
towards/through negative as they approach the failed 90 deg wrist branch. The top overall rows use
offset 15 deg (a rotated/corner grasp, not face-aligned) and a +0.04 m standoff shift (not a flag of the
stack recorder); they are reported for the ranking, not recommended over the simple offset-0 change.
Only joint6 is the pre-registered hard requirement; the all-joint plate margin in the top rows is
0.24-0.37 rad (other joints, not joint6), and at offset 0 it is 0.364 rad (minimum is another joint, not
joint6).

## 6. Step-4 check (intermediate waypoints / joint-limit avoidance)

Checked the pinned Lab source: `DifferentialIKControllerCfg` **does** expose optional null-space joint-limit
avoidance (`joint_limit_avoidance_gain=0.0` default, `joint_limit_avoidance_margin=0.3`,
`differential_ik_cfg.py:75-89`; implemented in `differential_ik.py:213,333+`; the action term injects
soft limits at `task_space_actions.py:209-212`). Since the current cfg leaves it 0.0, it is inactive.

**Result of the sweep: the best margin is +1.1813 rad (and the simple face-aligned offset-0 combination
on the unchanged baseline geometry is +0.8687 rad), both >= 0.2 rad.** The step-4 condition
("if the best margin < 0.2 rad") is therefore **NOT MET**; no `place_waypoints_v2.py` mode is added and
`waypoints.py` default behaviour is untouched. No tolerance workarounds (wider joint limit /
`--place_rot_tol`) are proposed; those are last-resort WORKAROUNDS and are unnecessary here.
