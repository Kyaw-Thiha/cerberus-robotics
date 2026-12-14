# C3 — ARX5 grip/arm configuration, every value with its source, and the Lab Franka comparison

Generated/verified by `docs/arena_spike/q4/analysis/c3_gains.py` → `cpu_findings/c3_gains.json` (the JSON is the
machine-readable copy; this file is the same data plus the reasoning). Labels: **MEASURED** = read back from the
built env on box 1204088 (`~/cerberus-results/q3_e/E4/{readback,physics_dump}.json`) or a static USD audit;
**SOURCE** = read from repo / Lab code at the cited line.

## 1. Arm gains — `ARX5_ACTUATOR_GAINS`, all six joints

SOURCE: `common/cerberus_description/go2_arx5_spec.py:153-160`. Applied by
`common/cerberus_description/go2_arx5_cfg.py:37-47` (one `ImplicitActuatorCfg` per arm joint).
MEASURED agreement: `~/cerberus-results/q3_e/E4/physics_dump.json` `actuators.arx5_jointN` — stiffness,
damping and effort_limit all match the source exactly.

| joint | stiffness (N·m/rad) | damping (N·m·s/rad) | armature (kg·m²) | effort limit (N·m) | in-env read-back |
|---|---|---|---|---|---|
| joint1 | 50.0 | 3.0 | 0.01 | 20.0 | 50 / 3 / 20 |
| joint2 | 50.0 | 2.0 | 0.01 | 20.0 | 50 / 2 / 20 |
| joint3 | 80.0 | 3.0 | 0.01 | 20.0 | 80 / 3 / 20 |
| joint4 | 30.0 | 3.0 | 0.01 | 7.0 | 30 / 3 / 7 |
| joint5 | 30.0 | 2.5 | 0.01 | 5.0 | 30 / 2.5 / 5 |
| joint6 | 20.0 | 1.0 | 0.01 | 5.0 | 20 / 1 / 5 |

Joint limits (SOURCE `go2_arx5_spec.py:59-66`), rad: j1 ±10, j2 [0, 3.14], j3 [0, 3.14], j4 ±1.5708, j5 ±1.67,
j6 ±1.57.

**Velocity limit: 10.0 rad/s for all six, and it is NOT applied.** `ARX5_JOINT_VELOCITY_LIMIT_RAD_S`
(`go2_arx5_spec.py:69`) is never passed to the actuator cfg — `_actuator_kwargs` (`go2_arx5_cfg.py:25-29`) takes
stiffness, damping, effort and armature only. The value is commentary, not a drive setting. SOURCE.

`GO2_ARX5_MOUNT_XYZ = (0.0, 0.0, 0.07)` (`go2_arx5_spec.py:179`) — the arm base sits 0.07 m above the Go2 base
(`layout.py:37` puts that at z = 0.335 + 0.07 = 0.405 m). This matters for Rung 3's `mount_z_m` variant.

## 2. IK action scale and controller

| item | value | source |
|---|---|---|
| action scale | **0.5** | `policy/manipulation/go2_arx5_stack/layout.py:108` (`IK_ACTION_SCALE`) |
| action term | `DifferentialInverseKinematicsActionCfg` | `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py:102-117`, built `:522-534` |
| command type / mode | `pose`, `use_relative_mode=True` | `go2_arx5_embodiment.py:112-116` |
| IK method | `dls` | same lines |
| DLS damping λ | **0.01** (Isaac Lab default, not overridden) | `isaaclab/isaaclab/controllers/differential_ik_cfg.py:102` |
| body | `eef_link` (`TCP_BODY_NAME`) | `go2_arx5_spec.py:54` |
| body offset | `(0, 0, 0)` — *applied as zero*, physical TCP→pad-mid is 0.0636 m | `go2_arx5_spec.py:187-198` |
| commanded-step clip | 0.015 m / 0.04 rad per control step | `policy/manipulation/go2_arx5_stack/waypoints.py:90-91` |

The offset line is worth flagging for the ladder: the measured TCP→pad-mid distance is 0.0636 m
(`go2_arx5_spec.py:187-189`, MEASURED with `usd_checks.grasp_geometry`), but the IK body offset is deliberately
left at zero because applying it "left the controller 6.1 cm short of every target" (`:194-197`). So the
controller servos `eef_link`, which is 6.4 cm beyond the pad mid-point along +X — a systematic 6.4 cm pitch-frame
error that `pick_center_dz` was introduced to tune out. SOURCE (the value) + INFERRED (that it is on the grasp
path; the `descend_pick` stall in the 2026-12-02 run is the evidence cited in the comment).

## 3. Timing

| item | value | label / source |
|---|---|---|
| physics dt | 0.01 s | **MEASURED** `physics_dump.json:dt` |
| decimation | 5 | **MEASURED** `physics_dump.json:decimation` |
| control dt | 0.05 s (20 Hz) | **MEASURED** `physics_dump.json:control_dt` |
| cfg constants | `SIM_DT = 0.01`, `DECIMATION = 5` | SOURCE `go2_arx5_embodiment.py:135-136` |
| close pause | 40 control steps = 2.0 s | SOURCE `waypoints.py:97`; E4 passed 40 (`q3_arena_run.py:502`) |

So the arm gets **one** new joint-position target per 5 physics steps, i.e. the 0.5-per-step IK gain is a 20 Hz
outer loop and the joint PD runs at 100 Hz.

## 4. Gripper

| item | value | label / source |
|---|---|---|
| action term | `BinaryJointPositionActionCfg` | SOURCE `go2_arx5_embodiment.py:118-123, 537-540` |
| joints | `joint7`, `joint8` (independent, no `<mimic>`) | SOURCE `go2_arx5_spec.py:36-40` |
| open command | **+0.044 m per finger** (`GRIPPER_OPEN_M`) | SOURCE `go2_arx5_spec.py:39` |
| close command | **0.0 m per finger** (`GRIPPER_CLOSED_M`) | SOURCE `go2_arx5_spec.py:40` |
| travel | 0.000 → 0.044 m per finger; 88 mm jaw at open | SOURCE `go2_arx5_spec.py:89-92` |
| drive stiffness | **1000 N/m** | SOURCE `go2_arx5_spec.py:172-174` marked *PROVISIONAL, not from a datasheet* |
| drive damping | **100 N·s/m** | same |
| drive effort limit | **50 N** | same |
| in-env read-back | stiffness [1000, 1000], damping [100, 100], effort [50, 50] | **MEASURED** `physics_dump.json actuators.arx5_gripper` |
| finger mass | 0.0648 kg each | SOURCE `go2_arx5_spec.py:90-91, 104-105` |
| finger effort/velocity in URDF | 50 N / 1.0 m/s — **placeholders** ("X5A.urdf has effort 100 / velocity 1000 placeholders") | SOURCE `go2_arx5_spec.py:81-84` |

Against the 0.048 m cube: 88 mm of jaw travel for a 48 mm object leaves 40 mm of slack, i.e. each pad must move
20 mm before it touches. E4's fingers moved 10.2–13.6 mm of joint travel during the close
(`summary.json trials_detail[*].close.finger_travel_m`), so **the drive was never near its 0.044 m limit** — the
close stalled on a contact, not on the joint limit. (MEASURED from the summary; the trace's
`finger_m` confirms: 0.044 → ~0.027 per finger.)

## 5. Cube (built values, not cfg)

MEASURED, `~/cerberus-results/q3_e/E4/readback.json observed.cube`:

* collider: one `Cube` prim, approximation `null` (a true box, not a hull), local scale `(0.06, 0.06, 0.06)`
* **edge_m = 0.0480** — this is the **z** extent of the world AABB, and it is the true edge: the pick pose is
  yaw-only, so `observe_stage` takes `edge[2]` and never `max(extents)`
  (`docs/arena_spike/q3/q3_readback.py:334-336`). The reported `extents_m = (0.06004, 0.06004, 0.04800)` is a
  48 mm cube seen at a ~21° yaw (`0.048*(cos 21° + sin 21°) = 0.0601`), **not** a rectangular box. So the cube is
  48 mm on every side, and 0.06 × the 0.8 USD scale (`physics_dump.json objects.dex_cube.scale`) = 0.048
  agrees twice over.
* **mass_kg = 0.2160** (0.216 kg / 0.048³ m³ → 1953 kg/m³, a plausible plastic/wood density)
* contact_offset 0.0010 m, rest_offset 0.0 m
* **material: null** → no physicsMaterial bound; PhysX defaults apply
* **friction: NOT MEASURED.** No Q3 artefact samples it: `physics_dump.json` has no friction key and
  `readback.json` reports `material: null`. There is therefore no built friction number to quote *or* to gate
  G3 against. INFERRED: PhysX default friction applies (~0.5 combined average), never confirmed in-sim.

## 6. Pad collider / material

MEASURED, `docs/arena_spike/q3/artifact_audit_patched.json` (static USD audit of `go2_arx5_patched.usd`):

* `collider.link7.material` = `[null, null]`, status **FAIL** — *"a pad with no material takes the PhysX default
  and the pair combine rule"*; identical row for `collider.link8.material`.
* `readback.json observed.pads.link7.colliders[*].material` = `null` — the built env agrees.
* Collider type `Mesh`, approximation `convexHull`, two collider prims per finger, contact/rest offset `null`
  (i.e. USD/PhysX defaults, not the 0.01/0 figures Rung 1's G6 asks for).
* **No pad material anywhere** — H5's static half is confirmed MEASURED; the in-sim friction test is NOT RUN.

## 7. Comparison with Lab's Franka (the arm is far softer, and by how much)

SOURCE, `/home/kevin/cerberus-q-scratch/lab/source/isaaclab_assets/isaaclab_assets/robots/franka.py`:

* `FRANKA_PANDA_HIGH_PD_CFG` = clone of `FRANKA_PANDA_CFG` with `disable_gravity = True` (`:160`) and, for
  `panda_arm` (`panda_joint[1-7]`), **stiffness 400.0, damping 80.0** (`:161-162`).
* effort limits, `:116`: `joint_effort_limit={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0}`;
  velocity limits `:117`: 20 / 25 rad/s.
* the legacy flat config, for the record: `panda_shoulder`/`panda_forearm` stiffness 80, damping 4,
  armature 1e-3, effort 87 / 12 (`:64-78`).
* hand: the GA `FRANKA_PANDA_CFG` sets `stiffness=None, damping=None` (`:125-126`, drive from the USD);
  the legacy cfg had 2e3 / 1e2 with a 200 N effort limit (`:81-83`). HIGH_PD does **not** touch the hand.

### Per-joint ratio (ARX5 ÷ Franka HIGH_PD)

The pairing is positional, not anatomical (ARX5 joint4 is a wrist roll; `panda_joint4` is an elbow), so read the
ranges, not the rows.

| joint | ARX5 k | Franka k | ARX5/Franka k | ARX5/Franka damping | ARX5 effort | Franka effort | effort ratio |
|---|---|---|---|---|---|---|---|
| joint1 | 50 | 400 | 0.125 | 0.0375 | 20 | 87 | 0.230 |
| joint2 | 50 | 400 | 0.125 | 0.0250 | 20 | 87 | 0.230 |
| joint3 | 80 | 400 | 0.200 | 0.0375 | 20 | 87 | 0.230 |
| joint4 | 30 | 400 | 0.075 | 0.0375 | 7 | 87 | 0.080 |
| joint5 | 30 | 400 | 0.075 | 0.0312 | 5 | 12 | 0.417 |
| joint6 | 20 | 400 | 0.050 | 0.0125 | 5 | 12 | 0.417 |

**Stiffness: 5x to 20x softer. Damping: 27x to 80x softer. Effort: 2.4x to 12.4x smaller.** MEASURED numbers
(the ratios are arithmetic on the two source files).

Is that "far softer"? **The joint-space answer is yes, unambiguously.** The Cartesian answer is INFERRED: joint
stiffness in N·m/rad is not a Cartesian stiffness — the comparable quantity is `K_cart = (J K_q⁻¹ Jᵀ)⁻¹` at the
grasp pose, and gravity/inertia loads differ between a 3.45 kg arm and a 18 kg-class Panda. For the same reason a
bare gain ratio can mislead in the other direction too (the ARX5's shorter links mean a given joint error moves
the TCP less).

**What extra number would settle it, and is it available?**

* the Jacobian at the grasp pose (needed for `K_cart`) — available **on a box** from the env, not on the laptop.
  NOT AVAILABLE here.
* per-link masses and COM distances (needed for a gravity-torque vs. stiffness comparison) — **ARX5: available**
  (`ARX5_LINK_MASSES_KG`, `go2_arx5_spec.py:96-106`, 3.454 kg total). **Franka: NOT in the tree** — its masses
  live in the Nucleus USD named at `franka.py:101` (`ISAACLAB_NUCLEUS_DIR/…/franka_panda.usda`), and there is no
  Franka URDF on this laptop (`find` over `/home/kevin/cerberus-q-scratch/lab` finds only Python cfg files).
  So the gravity-load comparison cannot be made on the laptop and is NOT RUN.

Practical reading for the ladder: **K2 (arm gains ×3) and G4 (gripper ×3) are the right shape of knob, but ×3
still leaves the arm 1.7x–6.7x softer than the Franka HIGH_PD reference**, i.e. even K2 does not reach the
reference arm's stiffness. If K2 helps but does not hold, the next step is ×10–×20, not ×5.

## Reproduce

```bash
python3 docs/arena_spike/q4/analysis/c3_gains.py     # writes c3_gains.json, guards the Lab line numbers
```
