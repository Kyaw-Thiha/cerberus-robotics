# Stage 0 — recovery and static audit (CPU only, no box)

All numbers here are MEASURED on the laptop with usd-core / bytecode unless marked otherwise. Paths are relative to
the `s17-q3` worktree.

## 0a. The W2a recipe, recovered from code

The composed asset on disk is not the recipe: both saved assembler USDs
(`data/assets/go2_arx5/legacy/go2_arx5_assembler.usd` and `..._sdkX5_assembler.usd`) contain **0 Mesh prims and 0
CollisionAPI prims** (MEASURED, usd-core). The anonymous session layer in their stage is the standard empty session
layer every `Usd.Stage.Open` creates: it holds exactly one spec, `/`. The earlier note that the collider recipe "lives
in an unsaved session layer" is therefore **wrong about the mechanism** — the recipe never lived in a saved layer at
all; it lived in the Python that built the stage.

That Python was deleted from the repo, but its bytecode survives at
`scripts/__pycache__/compose_go2_arx5.cpython-312.pyc` (magic `cb0d0d0a`, matches the repo's Python 3.12). It was
loaded with `marshal` and disassembled. The assembly recipe, verbatim from the code object:

```
UrdfConverterCfg(
    asset_path          = <patched X5A urdf>,
    usd_dir             = <out>/arx5_arm,
    usd_file_name       = "arx5_arm.usd",
    force_usd_conversion= True,
    make_instanceable   = False,
    fix_base            = False,
    merge_fixed_joints  = False,
    collider_type       = "convex_hull",
    self_collision      = False,
    joint_drive         = JointDriveCfg(drive_type="force", target_type="none",
                                       gains=PDGainsCfg(stiffness=0.0, damping=0.0)),
)
```

then `isaacsim.robot_setup.assembler` fuses the Go2 (`base`) and the arm (`base_link`) with a fixed mount joint at the
requested `mount_xyz` (default `[0, 0, 0.07]`), exports a single-layer, single-articulation USD with 20 actuated
joints, and validates the joint names.

**What this means for the colliders:** W2a's pads were convex hulls of the *whole* `link7.STL` / `link8.STL`, exactly
like the patched asset Q3 inherits. There was no separate pad collider. So "restore the W2a collider recipe" does not
change the pad geometry at all — which is why "w2a_recipe" and "before" are the same asset for the finger shapes. The
W2a recipe *does* differ in one invisible way: the URDF converter also collides `base_link` and `eef_link`, which the
patch script does not. Neither can touch the cube in a top-down grasp.

The effective mount was z = 0.0 in W2a despite the requested 0.07 (recorded in
`docs/embodiment_asset_composition.md:31`: the assembler wrote every arm body 0.07 lower). The current converted asset
is 0.07. That is a posture difference, not a collider difference.

## 0b. W2a versus the current path, value by value

Sources: W2a session archive `data/reports/overnight/NewStackW2aSession/` (logs, `env_smoke.json`,
`scripted_close40.json`, `scripted_trace_close40.json`, `tuning_notes.txt`) and the current repo
(`policy/manipulation/go2_arx5_stack/*`, `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py`,
`common/cerberus_description/go2_arx5_cfg.py`).

| item | W2a (working) | current GA kitchen | differs? | source |
|---|---|---|---|---|
| sim dt | 0.01 s (100 Hz) | 0.01 s | no | MEASURED, W2a log warns "decimation (5)"; repo `SIM_DT=0.01` |
| decimation | 5 (20 Hz control) | 5 | no | MEASURED both |
| base | fixed | fixed | no | MEASURED `is_fixed_base: true`; repo `fix_base=True` |
| robot gravity | disabled | disabled | no | MEASURED W2a tuning note; repo `disable_gravity=True` |
| gripper stiffness | 5.0e3 N/m | **1.0e3 N/m** | **YES** | MEASURED `env_cfg.py:362` vs `GRIPPER_ACTUATOR_GAINS` |
| gripper damping | 1.0e2 N·s/m | 1.0e2 | no | MEASURED |
| gripper effort cap | 50 N | 50 N | no | MEASURED USD `drive:linear:physics:maxForce=50` |
| closing profile | binary step, hold 40 steps (2 s) | binary step, hold 40 steps | no | MEASURED `close_pause_steps=40` |
| cube edge | 0.04 m | **~0.052 m** (`dex_cube`, scale 0.8) | **YES** | MEASURED (rest z 0.328 on 0.300 riser) |
| cube mass | 0.05 kg | UNKNOWN (Arena asset) | **UNKNOWN** | W2a `layout.CUBE_MASS_KG` |
| cube friction | 5.0 (static = dynamic) | UNKNOWN (Arena USD material) | **UNKNOWN** | W2a `CUBE_FRICTION=5.0` |
| pad friction | none (PhysX default; average combine) | none (same) | no | MEASURED audit: no material on pad colliders |
| pad collider shape | convex hull of whole finger | same (patched) | no | MEASURED pyc recipe + audit |
| arm colliders present | yes (converter, convex_hull) | **no in the shipped cache; yes only after the patch** | **YES** | MEASURED audit of both assets |
| self-collision | False at conversion | not set in the task | UNKNOWN | pyc |
| mount z | 0.0 effective | 0.07 | YES (posture) | MEASURED docs + `GO2_ARX5_MOUNT_XYZ` |
| TCP / pad relation | eef_link at pad midpoint | eef_link 3.15 mm from pad faces | no | MEASURED, see 0c |
| contact/rest offset | Lab defaults (0.02 / 0.0) | same defaults, never overridden | no | INFERRED from `CollisionPropertiesCfg()` |
| solver iterations | Lab defaults | Lab defaults | no | UNKNOWN (not logged in W2a) |
| contact sensor | none in W2a | `contact_pads`, but filter path is `{ENV_REGEX_NS}/Object` while the cubes are `Cube_1/2` | **YES (bug)** | MEASURED task cfg |

The two differences that can change a grasp without any stack question are the **cube size** (4.0 vs ~5.2 cm) and the
**gripper stiffness** (5e3 vs 1e3). The sensor-filter bug means every pad–cube force reading Q2 collected was empty by
construction.

## 0c. Static audit of the two assets

Tool: `audit_asset.py` (usd-core, no Isaac). Shipped = `go2_arx5.usd` (URDF-converted, what Q2 ran before the patch);
patched = `go2_arx5_patched.usd` (`patch_arm_colliders.py`, what the Q2 box runs used).

| check | shipped | patched | reading |
|---|---|---|---|
| CollisionAPI on every arm body | **FAIL** — `base_link, link1..link8` none | PASS | the conversion lost the arm; the patch restores it |
| finger approximation | FAIL (no collider) | PASS `convexHull` | hull is a wedge (below) |
| pad material | FAIL (none) | **FAIL (none)** | pad–cube friction is the PhysX default with average combine (H5 open) |
| pad contact/rest offset | UNKNOWN | UNKNOWN (not authored) | PhysX defaults |
| finger limits | PASS 0..0.044 m each | PASS | open span 0.088 m; cube needs 0.026 m per finger |
| finger drive in USD | PASS stiffness 0, damping 0, maxForce 50 N | same | Lab's `ImplicitActuatorCfg` supplies 1e3; USD cap 50 N |
| mimic | PASS none | PASS none | X5A is two independent prismatic fingers |
| filtered pairs | PASS none | PASS none | no filter can hide the cube |
| collision groups | PASS none | PASS none | |
| finger mass | PASS 0.0648 kg each | same | |
| stage units | PASS m, Z-up | PASS | |
| TCP vs pad *body origins* | 63.6 mm | 63.6 mm | **misleading** — see below |
| TCP vs pad *faces* (mesh) | UNKNOWN (no mesh) | **3.15 mm** PASS | the grasp frame is correct |
| solver attributes in USD | UNKNOWN | UNKNOWN | set cfg-side |

### The pad hull is a wedge, not a pad (MEASURED)

Slicing the 2-D convex hull of `link7.STL` in the finger frame:

| x (finger frame) | hull y extent | thickness |
|---|---|---|
| 0.070 (pad tip) | −0.0255 .. −0.0229 | 2.6 mm |
| 0.065 | −0.0285 .. −0.0204 | 8.1 mm |
| 0.060 | −0.0314 .. −0.0178 | 13.6 mm |
| 0.055 | −0.0344 .. −0.0153 | 19.1 mm |

`link8` is the mirror. The inner face (towards the cube) therefore recedes by 3.4 mm over the 1.5 cm behind the pad
tip, at roughly 31° from the closing axis. A cube gripped near the tip is contacted by a **slanted** face, whose
normal has a +x component: closing pushes the cube forward out of the jaws. Q2 measured exactly that (cube moved 4.1 cm
in +x during one close). This is the leading H1 mechanism and the reason S1 carries an explicit pad-box variant.

Would the same wedge have hurt W2a? W2a's cube was 4.0 cm, so the pads only had to travel to 0.020 m and the wedge's
outer corner could still bite the cube's rear edge; there the 5 N friction and the 2 s hold may have converted the
push into a pinch. That is INFERRED, not measured; S1 with both cube sizes would settle it, and the pad-box variant
removes the wedge either way.
