# q4phys status

Updated 2026-12-07. Owner: `q4phys`. Scope: physics knobs (G1-G8), the read-back gate, pad-box assets, stills, plan
items C5 and C8. No GPU, no box, no cloud. Nothing here is a simulation result: every claim is about the USD files on
this laptop, the Lab 3.0 source, or a unit test.

## Done

* **Override-layer audit** of `docs/arena_spike/q3/q3_arena_run.py::apply_overrides` and `q3_readback.py` against Lab
  3.0 (`/home/kevin/cerberus-q-scratch/lab/source`, tag v3.0.0). Per-knob verdicts below.
* **`Q4/q4_physics.py`** — the five CONTRACT 3.2 functions (`apply_physics_overrides`, `install_runtime_physics`,
  `observe_physics`, `verify_physics`, `asset_for`), plus `g7_spec_fragment`, `base_timing`,
  `enable_box_contact_sensor`. Importable without Isaac.
* **`Q4/q4_readback.py`** — the gate: environment/stage observation (extends `q3_readback`, reuses its stage reader
  and its legacy checks one key at a time) and `verify()` with MEASURED baselines (scene solver 1/255/0/255,
  articulation 4/0, dt 0.01, decimation 5 from `~/cerberus-results/q3_e/E4/physics_dump.json`).
* **`Q4/q4_assets.py`** — builds pad-box assets at a requested thickness through the existing Q3 builder, records
  size/md5, runs `audit_asset.py`, and compares two builds **semantically** (the builder is not byte-reproducible).
* **`Q4/q4_stills.py`** — `StillsRecorder` per CONTRACT 3.5: three labels, lazy cameras, one stacked close+wide PNG
  per label, every failure contained.
* **`data/assets/go2_arx5/go2_arx5_padboxes10.usd`** — the 10 mm asset (md5 `4c91c7da…`), built with split
  translate/scale authoring; audited. **`Q4/ASSETS.md`** holds the table and the reproduction caveat.
* **One shared-code defect fixed** in `q3_arena_run.py` (see "Bugs found") with a `SHARED_CHANGES.md` line.

## Audit: does the old override layer reach the simulation?

| knob | old path | verdict (Lab 3.0 evidence) | what Q4 does instead |
|---|---|---|---|
| `physics_material` on the robot spawn | `spawn.replace(physics_material=RigidBodyMaterialCfg(...))` | **No.** `bind_physics_material` is `@apply_nested`, and that traversal **skips instance prims** (`isaaclab/sim/utils/prims.py:622-625`). The patched asset keeps each finger hull inside `<link>/<link>_1` (an instance proxy) — MEASURED: 2 colliders per finger, one `instance_proxy=True` (`test_phys_assets_usd.py::test_patched_finger_colliders_are_inside_an_instanceable_reference`). | `make_uninstanceable=True` (the spawner's own field, applied **before** overrides at `from_files.py:711-712`) and keep the spawner material. |
| `collision_props` (contact/rest offset) | same spawner field | **No**, same traversal (`modify_collision_properties` is `@apply_nested`, `schemas.py:1180-1190`). | same: un-instance first, then author — **finger-scoped** with a `PhysxCollisionCfg` fragment mapping on `/.*/link[78](/.*)?` (`FINGER_COLLIDER_PATTERN`), because a whole-robot 0.01 contact offset would lift the standing robot's feet and move the arm base. Whole-robot fallback only if the fragment import fails, and then it says so in `applied["collision_offsets"]`. |
| pad friction / combine | as above | **No** on the hull colliders. | as above; gate reads `material:binding:physics` on the collider prims. |
| `solver` | sets `cfg.sim.physics.solver_position_iteration_count` (does not exist on `PhysxCfg`) and min/max | **Half.** `PhysxCfg` has only `min/max_{position,velocity}_iteration_count` (`physx_manager_cfg.py:102-134`); the attributes the Q3 read-back reads are `None` — MEASURED in `E4/physics_dump.json` (`observed.sim.solver = {null, null}`). The articulation root carries 4/0 (`isaaclab_assets/robots/unitree.py:167-172`). | set scene min/max to 64/64/16/16 **and** rewrite the `PhysxArticulationCfg` fragment to 64/16; gate checks both plus the effective clamp. |
| `ccd` | not implemented | **Cannot apply on GPU.** `enable_ccd = cfg.enable_ccd and not is_gpu` with a warning (`isaaclab_physx/physics/physx_manager.py:838-843`); Lab's `PhysxRigidBodyPropertiesCfg` has no `enable_ccd` field, so the per-body attribute the Isaac Sim 6 skill documents (`PhysxRigidBodyAPI.CreateEnableCCDAttr`) is not reachable from the cfg. | set `PhysxCfg.enable_ccd` anyway, read `physxScene:enableCCD` back, and **fail** the gate with reason `ccd_unsupported_on_gpu` when it reads False under GPU dynamics. |
| `dt` / `decimation` | yes | **Yes** (plain `cfg.sim.dt` / `cfg.decimation`). | unchanged; gate checks both and that `dt*decimation` is unchanged (0.05 s). |
| `drive_stiffness/damping/effort` | replaces the gripper actuator group | **Yes**, but see the bug below: combined with `arm_drive_scale` the gripper change was silently lost. | delegated to the fixed `apply_overrides`; gate checks the instantiated actuator. |
| `arm_drive_scale` | multiplies `arx5_joint*` stiffness and damping | **Yes**, but the same stale-`rcfg` bug. | delegated; gate checks every arm group and that the gripper was NOT scaled. |
| `cube_edge_m` / `cube_mass` / `cube_mode` | pick-object scale / mass / collision flags | **Yes** for scale and mass (E5/E0 ran). | delegated; gate keeps the Q3 checks. |
| `cube_friction` | pick-object material | **Likely no**: the Arena cube's colliders are inside an instanceable reference too. | un-instance the pick spawn as well, then bind. |
| `contact_offset` on the cube | not implemented | n/a | not requested by any rung. |

## Attribute chains used (record them when reading a result)

| quantity | layer | name |
|---|---|---|
| scene solver range | built stage, `PhysxSceneAPI` prim | `physxScene:minPositionIterationCount`, `maxPositionIterationCount`, `min/maxVelocityIterationCount` |
| effective solver | PhysX | clamp(actor count, scene min, scene max); actor = articulation root here |
| articulation solver | built stage, `PhysxArticulationAPI` prim | `physxArticulation:solverPositionIterationCount`, `solverVelocityIterationCount` |
| per-body solver (not used per rung; skill documents it) | rigid body prim | `physxRigidBody:solverPositionIterationCount` |
| CCD | scene | `physxScene:enableCCD`; GPU dynamics: `physxScene:enableGPUDynamics` |
| material | collider prim | `material:binding:physics` → `UsdPhysics.MaterialAPI` `physics:staticFriction` / `dynamicFriction`; `physxMaterial:frictionCombineMode` |
| contact/rest offset | collider prim | `physxCollision:contactOffset`, `physxCollision:restOffset` |
| collider shape | collider prim | `physics:approximation` (`convexHull` for the wedge hulls; absent for a Cube) |
| pad box | collider prim | `UsdGeom.Cube` `xformOp:scale` (size) and the parent Xform's `xformOp:translate` in the split form |
| drives (operative) | built env | `env.scene["robot"].actuators[group].stiffness / damping / effort_limit` |
| drives (USD, NOT operative) | joint prim | `UsdPhysics.DriveAPI` `type=force`, stiffness 0 / damping 0, max force 50 N (fingers) — MEASURED on `go2_arx5_patched.usd` |
| asset provenance | env cfg + stage | `env.scene["robot"].cfg.spawn.usd_path`; robot prim's `PrimStack()[0].layer.identifier` |

## Bugs and findings

1. **MEASURED defect in `q3_arena_run.apply_overrides`** (`docs/arena_spike/q3/q3_arena_run.py`, drive block and arm
   block): both blocks read `rcfg = cfg.scene[name]` once at the top and each rebuilds `actuators` from that stale
   snapshot, so when `drive_*` **and** `arm_drive_scale` are requested together the second write discards the first.
   G4 (drive x3) + K2 (arm x3) would silently run the gripper at 1e3 instead of 3e3. Reproduced by
   `test_phys_apply.py::test_full_spec_applies_every_layer` (it failed before the fix). Fixed by re-reading the entity
   in both blocks; logged in `SHARED_CHANGES.md`.
2. **MEASURED: Q3's solver read-back could never pass.** It reads `solver_position_iteration_count` from the PhysxCfg,
   which has no such field (E4 dump: both `null`). Replaced by scene min/max + articulation-root attributes.
3. **MEASURED: the pad-box collider was authored translate+scale on one prim**, which the Isaac Sim 6
   `physics-simulation` skill warns makes PhysX use the wrong bounds. The new 10 mm asset uses split authoring; the
   Q3 5 mm file was left byte-identical (see `ASSETS.md`). Whether PhysX mis-sizes the single-prim form on this
   articulation is **NOT VERIFIED** (no Isaac here) — watch the first box run's contact normals.
4. **MEASURED: the pad-box builder is not byte-reproducible** (three builds, three md5s, identical geometry). The
   reproduction gate is semantic. Consequence: never compare md5s across rebuilds.
5. **C5 — KEEP E5B, one-line fix.** The contact sensor needs `PhysxContactReportAPI` on the pick body, which the
   spawner adds only when its `activate_contact_sensors` flag is set (`isaaclab/sim/utils/prims.py:739-742` →
   `schemas.py:1353-1400`; the search includes the spawn prim itself, `queries.py:207-290`). The flag lives on the
   **spawner** (`spawner_cfg.py:165-170`), and `CuboidCfg` inherits it; the earlier note "RigidBodyPropertiesCfg has no
   activate_contact_sensors" looked in the wrong class. `q4_physics.enable_box_contact_sensor(pick_cfg)` applies it
   without editing Arena. Not used by any rung; no GPU spend justified for it.
6. **G7 CCD half is not runnable on the box** (finding 4 in the table). `g7_spec_fragment()` therefore defaults to
   the plan's own alternative -- dt halved, decimation doubled (= 2x substeps, control period unchanged) -- and omits
   `ccd`. `q4_specs.py` already pulls this helper, so G7 gets the runnable form automatically. Pass
   `include_ccd=True` only for a variant you intend to record as NOT RUN for that half; `verify_physics` then fails it
   with reason `ccd_unsupported_on_gpu`. **Do not paper over it in verify.**
7. **The Isaac Sim 6 skill cross-check** (vendored read-only, not copied):
   * solver: 64 position / 16 velocity is the skill's "complex joints / articulations" row — matches G5;
   * CCD: the skill documents scene-level and per-body enable; Lab exposes only scene-level and disables it on GPU;
   * drives: the skill distinguishes `force` vs `acceleration` drive types. Our asset's USD drives are `type=force`
     with stiffness 0 (Lab sets the operative gains on the instantiated actuator), so G4's x3 stiffness is a Kp on a
     force-mode drive, bounded by the effort limit — no unit ambiguity, but do not compare it to an acceleration-mode
     Kp;
   * contacts: `UsdPhysics.MaterialAPI` friction + `PhysxMaterialAPI` combine modes, as implemented.
   * contactOffset/restOffset: not documented by the skill (as the coordinator said); Lab's writer is the reference.

## Knobs verified ONLY by reading Lab source (watch on the first box run)

* `make_uninstanceable` actually un-instancing the finger hulls at spawn, so the material/collision-props writes land
  on them. CPU evidence: the field exists and runs before overrides (`from_files.py:711-712`), and `apply_nested`
  skips instances (prims.py:622-625). Box evidence needed: `readback.json` `pad_*_friction` and
  `contact_offset` rows, plus `instance_proxy` flags in the observed collider census.
* **Side effect to watch**: un-instancing also makes the robot's other instance-proxied rigid bodies visible to the
  spawner, so `activate_contact_sensors` (on in `UNITREE_GO2_CFG`) may attach the contact-report API to more bodies
  than before. The pad sensor filters by body name, so the sensor's own columns should not change — check
  `contact_sensor` bodies in `physics_dump.json` on the first run with `make_uninstanceable` on (G3/G6 variants).
* The finger-scoped `PhysxCollisionCfg` mapping reached exactly the finger colliders and not the feet: check
  `contact_offset` on a foot collider is unchanged in `readback.json` (the gate only requires the finger colliders
  to carry 0.01).
* The articulation-root rewrite reaching the built articulation (`physxArticulation:solver*IterationCount` = 64/16 on
  the box's spawned root). The raw asset has no articulation API prim — MEASURED — so this can only be checked after
  spawn.
* `physxScene:enableCCD` being written at all (it should read False on GPU; the gate then fails as designed).
* Cube friction reaching the instance-proxied cube colliders.
* `install_runtime_physics` writes on the built stage: post-reset writes may not reach the already-created PhysX
  actor. It is belt-and-braces only; the cfg-level path is authoritative, and the gate reads the built stage.

## Cannot be made observable

* **Engine material getter**: Lab 3.0's `Articulation`/`RigidObject` classes expose no material getter (grep of the
  source tree). `observe_physics` still tries `root_physx_view.get_material_properties()` inside a guard and records
  `unavailable` if this build has no such method; if it exists, the values are checked against the request. The
  verified layer is the USD attribute on the collider prims.
* **Combine mode** from the engine: not exposed. Verified in `physxMaterial:frictionCombineMode`. With **both**
  materials at μ=2.0, average / min / max give 2.0, so the combine choice is physically a no-op here — stated in the
  gate output rather than implied.
* **Collider contact/rest offsets** from the PhysX view: not exposed by Lab; verified on the collider prims.

## Interfaces to other agents (frozen as of this commit)

* `q4_physics.apply_physics_overrides(cfg, spec)` — call inside the compose hook, before `gym.make`. `spec["asset"]`
  and `pad_box_thickness_mm` set the robot's `spawn.usd_path` itself, so the `CERBERUS_*_USD` env var is no longer
  required for correctness (still honoured by the recorder).
* `q4_physics.install_runtime_physics(env, spec)` — after make/reset; never raises; returns a dict for `report.json`.
* `q4_physics.observe_physics(env, stage, spec)` / `verify_physics(spec, observed)` — `verify` returns
  `{"ok", "checks": [{"name","ok","requested","observed"}], "failures"}`; exit 3 when `ok` is false.
* `q4_physics.asset_for(spec)` / `g7_spec_fragment(include_ccd=False)` / `base_timing()`. `q4_specs.py` already
  auto-pulls the fragment (verified: `q4_specs.py:60-87`); its G7 will be dt 0.005 / decimation 10 and no `ccd`.
* `q4_stills.StillsRecorder(env, out_dir, attempt, enabled=True)` with `capture(label)` for the three labels; optional
  `opts=` uses the Q3 rig builder, `rig_factory=` is for tests.
* `rigid_gain_scale` is applied here as an alias of `arm_drive_scale` **only when `arm_drive_scale` is absent**
  (procedure `rung1_rigid`); if the runner already folded it in, pass both and this layer will skip the second
  application and say so in `applied["rigid_gain_scale"]`. Scaling twice would produce x100.

## Not run / blocked

* No box, no GPU, no Isaac: nothing in this file is a simulation measurement. Every "applied" claim still needs the
  box's `readback.json`.
* E5B is fixable but **not run** (no rung uses it).
* The 5 mm pad-box asset was not rebuilt with split authoring (keeps its recorded md5); see `ASSETS.md`.

## Needs from others

* `q4driver`: call `verify_physics` and treat a false `ok` as exit 3 / NOT RUN, not as a warning (CONTRACT 3.3).
  G7 no longer needs a decision: the fragment you already pull omits `ccd` (see finding 6).
* `q4driver`: pass `stills=True` and call `capture("pregrasp"|"close_end"|"lift_top")` at the phase boundaries; put
  `StillsRecorder.summary()` into `report.json` (`stills_error` when a capture failed).
* `q4ctrl`: for `rung1_rigid`, either pass `rigid_gain_scale` alone (this layer applies it) or fold it into
  `arm_drive_scale` and pass that — **not both**, or the gate will (correctly) report x10 observed against x100
  expected.
* `q4ctrl`: `apply_physics_overrides` must run on the *composed* cfg before `gym.make` (it patches `spawn.usd_path`,
  `articulation_props`, materials, `collision_props`, the PhysX scene cfg).

## How to verify (exact commands)

```
python3 -m pytest docs/arena_spike/q4/tests/test_phys_readback.py docs/arena_spike/q4/tests/test_phys_apply.py \
    docs/arena_spike/q4/tests/test_phys_assets_usd.py docs/arena_spike/q4/tests/test_phys_stills.py -q
ruff check docs/arena_spike/q4 docs/arena_spike/q3/make_pad_box_asset.py docs/arena_spike/q3/q3_arena_run.py
python3 docs/arena_spike/q4/q4_assets.py --audit data/assets/go2_arx5/go2_arx5_padboxes10.usd
python3 docs/arena_spike/q4/q4_assets.py --state data/assets/go2_arx5/go2_arx5_padboxes10.usd
```

Last run at this milestone: **89 passed** across my four files (38 readback, 14 apply, 23 assets/USD, 14 stills),
`ruff check` clean on every file I touched. The Q3 read-back tests still pass (19 passed) after the shared-code
change. (An earlier line in this file said 133; that number was the whole `Q4/tests` directory, including q4driver's
tests, which are not mine.)

## Commits

* `6279b2b6b8` — "s17 Q4 q4phys: physics knobs, read-back gate, 10 mm pad boxes, stills" (the deliverables above).
* `edd044325b` — "s17 Q4 q4phys: finger-scoped contact offsets, hull-state reporting, status corrections" (five
  files, no DECISIONS/SHARED_CHANGES this time).
* `d21e3f3574` — status: record the follow-up hash.
* `ac87574826` — G7 defaults to the substep form (CCD is not runnable on GPU dynamics); `q4_specs.py`'s own tests
  still pass (17 passed).

**Contract deviation, disclosed:** that commit also contains `docs/arena_spike/q4/DECISIONS.md` (+7 lines, mine) and
`docs/arena_spike/q4/SHARED_CHANGES.md` (+2 lines, mine). CONTRACT 1.2 says no agent commits those two files. The
cause: `commit.draft().only(...)` is a coroutine and my call did not `await` it, so the de-selection never applied and
the draft's preselection stood. Nothing was lost or rewritten (both files remain append-only, and other agents'
lines that were already there before mine are untouched); the coordinator can treat those two hunks as already
committed and only commit later appends. No other agent's file is in that commit.


## Review fixes (2026-12-08, from `review/review_ctrlphys.md`)

### H1 — the solver read-back read the first articulation, not the robot's: FIXED
`~/cerberus-results/q3_e/E4/run.log` has `door_joint`/`door_handle`, so the kitchen background is an articulation and
can precede the robot in traversal order. `observe_*` now records **all** roots and selects the robot's:

* `sim["articulation_prims"]` (all), `robot_articulation_prims`, `other_articulation_prims`,
  `sim["articulation_selection"]` in `robot` / `only_articulation` / `no_robot_root` / `multiple_robot_roots`,
  `sim["robot_prim"]`; `articulation_solver` and `articulation_prim` come from the selected root only.
* new gate row `solver_articulation_root` passes only for exactly one root under the robot prim; zero or two fail.
* `install_runtime_physics` now writes **only the robot's** root and reports `roots_written`, `roots_skipped`,
  `selection`, `robot_prim` (the door must not be retuned).
* The reader also accepts a PhysX *attribute namespace* when the schema is not registered (`_has_schema_or_namespace`),
  which is what makes this testable with plain usd-core and tolerant of a stage built without the PhysX plugin.

Pre-fix evidence (old module from HEAD, same observed doc): old `verify` returned `ok=True` while the selected prim
was the door's; new returns `False` on `solver_articulation_root`. Tests:
`test_solver_readback_selects_the_robot_root_not_the_first_articulation` (synthetic door+robot stage),
`test_solver_readback_fails_with_two_robot_roots`, `test_solver_readback_fails_when_no_root_belongs_to_the_robot`,
`test_runtime_solver_write_targets_only_the_robot_root`, its ambiguous variant, and the three verify-level tests.

### H3 — a robot-wide offset fallback could pass the gate: FIXED
`observe_*` now records `robot_other_colliders`: every robot collider outside `link7`/`link8` with its
`physxCollision:contactOffset` / `restOffset`. The gate adds `collision_offsets_scope`, which FAILS when

* any non-finger collider carries the requested contact/rest offset (a foot at 0.01 means the whole-robot fallback ran),
* the observation has no non-finger census at all (a fallback cannot then be excluded), or
* the runner recorded `collision_offsets_scope == "all_robot_colliders"`.

NOTE (N8): the scope detector is **equality-based** — a non-finger collider whose offset equals the request is an
offender, and `rest_offset = 0.0` is the PhysX default, so a collider that *authors* 0.0 would be indistinguishable
from a whole-robot fallback. MEASURED safe on the real patched asset: **30 non-finger and 4 finger colliders, every
one `None`** (`test_real_robot_colliders_outside_the_fingers_are_observed_at_baseline` pins those counts), so the
scoped G6 passes and the whole-robot form fails with 30 offenders; revisit only if an asset starts authoring
`restOffset`.

Pre-fix evidence: old `verify` returned `ok=True` for a doc whose feet carry 0.01 (with and without the scope key);
new returns `False`. Tests: `test_non_finger_collider_carrying_the_requested_offset_fails`,
`test_missing_non_finger_census_fails_an_offset_request`, `test_runner_recorded_whole_robot_scope_fails`,
`test_contact_offset...` (unchanged), and the real-asset
`test_real_patched_asset_distinguishes_scoped_from_whole_robot_offsets` (scoped passes, fallback fails on the feet).

### L2 — the engine material check compared restitution to friction: FIXED
`_material_friction_pairs` splits `get_material_properties` into `[static, dynamic, restitution]` rows and the gate
compares columns 0 and 1 only. A shape that cannot be split into triples is a FAILURE (unverified is not a pass).
Pre-fix evidence: old `verify` failed a correct request of 2.0 when restitution was 0.0 or 0.6; new passes both and
fails a dynamic-column mismatch. Tests: `test_engine_material_ignores_restitution`,
`test_engine_material_dynamic_column_mismatch_fails`, `test_engine_material_uninterpretable_shape_fails`.

### N3 — the install call site is now tested, not just the helper
`test_install_runtime_physics_calls_the_robot_root_selection` (with `omni.usd` faked onto a real in-memory stage)
spies on `_solver_roots_to_write` and asserts the call, the report (`roots_written`/`roots_skipped`/`selection`) and
the consequence: the robot root is 64/16 while the door stays 4/0.
`test_install_runtime_physics_writes_no_root_when_the_selection_is_ambiguous` covers the two-robot-roots case.
MEASURED mutation: replacing the call site with "write every articulation root" makes the first test fail (spy never
called); the file was restored and its md5 re-checked.

### Observation keys added for these gates (for `q4ctrl`/`q4driver`)
`sim.articulation_prims|robot_articulation_prims|other_articulation_prims|articulation_selection|robot_prim`,
`robot_other_colliders`, and the optional `collision_offsets_scope` (set it when the runner knows which scope it
applied; the collider census is the primary evidence).
