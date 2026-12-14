# Brief — q4phys (physics knobs for G1-G8, read-back gate, pad-box assets, stills, plan items C5 and C8)

You are `q4phys`. Read `PLAN.md` (sections 1 to 4), `CONTRACT.md` (all, especially 3.1, 3.2, 3.5) first. You own the physics
side: applying each knob to the Arena env cfg or the built env, and PROVING it was applied by reading it back from the built
env, the stage or the PhysX views. `Q4` = `docs/arena_spike/q4`. `q4ctrl` writes the runner that calls your API;
`q4driver` writes the ladder that names the variants and picks the knob values.

The reason this matters: on an earlier box the pad-box and friction variants (P1/P2) produced byte-identical traces
because the override never reached the simulation and nothing noticed. A knob that is "applied" only in a cfg object is
worth nothing. A requested knob that cannot be observed applied is a FAILURE of `verify_physics`, never a silent pass.
There is no Isaac Sim on this laptop. You cannot run Lab or PhysX. You can: read the Lab 3.0 source at
`/home/kevin/cerberus-q-scratch/lab/source` (tag v3.0.0) to see exactly what each config field does and what read-back
APIs exist; use `pxr` (usd-core is installed) on the real USD assets in `data/assets/go2_arx5/` to test everything that
is a pure USD question; and unit-test the rest with fakes. Record every Lab/PhysX/USD attribute chain you use in
`Q4/status/phys.md` under "Attribute chains".

## Work order

### 1. Audit the existing override layer (`docs/arena_spike/q3/q3_arena_run.py::apply_overrides`, `q3_readback.py`)
For each knob below, answer in `status/phys.md` with Lab-source evidence: does the existing code path actually reach the
simulation? Examples to check: (a) `physics_material` on the robot's spawn config: does the spawn config class of the robot
(`UsdFileCfg` or whatever the Arena embodiment uses) have such a field, and does Lab apply it to the finger colliders? (b)
the global PhysX solver fields versus the per-articulation `solver_position_iteration_count` on the articulation root;
(c) `collision_props` contact/rest offset on a USD spawn: which prims does the spawner modify, and does it reach colliders
inside instanceable references (the Q3 notes say the cube's colliders are inside an instanceable reference and that
spawner property writes may not reach them; the asset audit says the arm colliders are inside instance proxies). Decide
per knob: spawn-time cfg change, or a stage edit before the first `sim.reset()`, or a runtime PhysX view write; then
implement the one that reaches the simulation, with the read-back from the same layer the engine uses.

### 2. `Q4/q4_physics.py` (CONTRACT 3.2) and `Q4/q4_readback.py`
Implement the five functions in CONTRACT 3.2. Spec keys and meanings are in CONTRACT 3.1; the plan's variants are:

* G2 pad boxes: `asset="padboxes"` (existing build: 15 x 5 x 18.328 mm boxes, md5 `54ff359d...` in
  `docs/arena_spike/q3/BOX_HANDOFF.md`) and `pad_box_thickness_mm=10.0` (new). Read `docs/arena_spike/q3/make_pad_box_asset.py`
  and `audit_asset.py`; produce the 10 mm asset through a wrapper script `Q4/q4_assets.py` (do not break the existing
  builder; if you must edit it, add a thickness parameter with the default reproducing the current build byte-for-byte, and
  log it in `SHARED_CHANGES.md`). Build it on this laptop with `pxr`, write it next to the others
  (`data/assets/go2_arx5/go2_arx5_padboxes10.usd`, gitignored like its siblings), record its size and md5 in
  `Q4/ASSETS.md`, and run the audit on it. The read-back must confirm: the four finger hulls are inactive, the box
  thickness and the inner face position, and that the asset the built env loaded is the requested file (md5 or path from the
  stage's reference layer).
* G3 friction 2.0 on pads and cube, combine mode max: Apply it where the engine reads it and read back the value the
  PhysX view reports (Lab's articulation/rigid-object views expose material property getters; find them) AND the USD
  attribute when there is one. If the combine mode cannot be read back from the engine, say so: when both materials are
  set to 2.0 the average and the max rules give the same result; state that explicitly and what you verified instead.
* G4 gripper stiffness and effort x3 (stiffness 3e3, damping unchanged, effort 150 N; the baseline is 1e3 / 100 / 50): the
  existing `drive_*` keys do it; make `verify_physics` read the instantiated actuator values back from the built env (the
  `physics_dump` function in `q3_arena_run.py` shows how) and check the arm did not change.
* G5 solver iterations position 64, velocity 16: articulation level (root prim `PhysxArticulationAPI` attributes) and the
  scene level; read both back.
* G6 contact offset 0.01 and rest offset 0 on the finger colliders: read back from the collider prims'
  `PhysxCollisionAPI` (through instance proxies) for the finger collision prims, and say how many colliders were checked.
* G7 CCD on and the physics dt halved (or 2x substeps): the base `dt` and `decimation` are in
  `~/cerberus-results/q3_e/E4/physics_dump.json`; produce the exact keys (`dt = base/2`, `decimation = base*2`, so the control
  period is unchanged) as a helper `g7_spec_fragment()` for the driver, and verify the built env's `dt`, `decimation` and
  control period. For CCD: find in Lab 3.0 what `enable_ccd` means (scene-level `PhysxCfg.enable_ccd` and per-rigid-body
  properties), which requires which pipeline setting, and set what is necessary; read it back.
* Arm gains (`arm_drive_scale`: x3 for K2/K3, `rigid_gain_scale` = x10 for rung 1): `verify_physics` checks every
  `arx5_joint*` group against `ARX5_ACTUATOR_GAINS * scale` for both stiffness AND damping, and that the gripper group did
  not scale (the existing E3 check in `q3_readback.verify` does this for x3; generalise).
* Cube: `cube_edge_m` (the E5 path; base edge 0.048 m is MEASURED), `cube_mass`, `cube_mode`.

`verify_physics(spec, observed)` returns `{"ok", "checks": [{"name","requested","observed","ok"}], "failures": [...]}`;
reuse `q3_readback.verify` for what it already checks (import it). Unit tests (`Q4/tests/test_phys_*.py`) cover: every knob
passes with matching observed data; every knob FAILS when the observed value is missing, equal to the baseline, or off
by more than the tolerance (this is the important half); the USD-level checks against the REAL assets in
`data/assets/go2_arx5/` with `pxr` (skip the test only if the file is absent, and say so); the 10 mm asset gate (fails
for a 5 mm asset and for one with an active hull).

### 3. C5: the 4.0 cm cube
PLAN C5: "Make the 4.0 cm cube work or drop it, and say which." Facts: E5 (scale the Arena `dex_cube`: `cube_edge_m` with base
edge 0.048 m) applied correctly in Q3 but its gate failed on the wrong constant, which is now corrected; E5B (a procedural
box `pick_kind=box`) failed because `pick_box` has no contact reporter ("could not find any bodies with contact reporter
API"). Read how the Arena pick_box is spawned and how the contact sensor `contact_sensor_*` is configured against it
(Arena code is at `/home/kevin/cerberus-q-scratch/arena-min` if the relevant file is there; otherwise reason from
`scripts/arena_mimic_go2_arx5.py` and `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py`). If the fix is a
one-line spawn flag (for example enabling the contact-report on the box's spawn config) that you can verify against the
Lab 3.0 source, make it in a new wrapper in `q4_physics.py` (not by editing Arena) and test the cfg change with fakes;
otherwise DROP E5B and keep the scaled `dex_cube` path, and say so. Either way write the decision with evidence into
`status/phys.md` and `DECISIONS.md`. The 4.0 cm cube is not used by any rung of the ladder; do not spend more than a
short block on this.

### 4. C8: `Q4/q4_stills.py` (CONTRACT 3.5)
`StillsRecorder(env, out_dir, attempt, enabled=True)` with `capture(label)`. Build on `docs/arena_spike/q3/q3_capture.py`
(`build_rig`, `MultiView`, `StillsVideo`) and the capture rig the recorder already makes
(`_make_capture_rig` in `scripts/arena_mimic_go2_arx5.py`). One close side view plus a wider view stacked into one PNG per
label, 640x360 per camera. Hard rule: it never raises and never costs a trial; any failure (including an RTX out-of-memory,
which killed the video on box 1204088) is caught and returned as `{"ok": False, "error": ...}`; and cameras are created
lazily on the first capture only when `enabled`. Tests with fake env/cameras: success path writes the three PNG names
(`stills/attempt_XX_pregrasp.png`, `..._close_end.png`, `..._lift_top.png`), a raising camera is contained, a missing PNG
writer is contained, disabled does nothing and creates no camera.

## Out of scope
The runner and the procedures (`q4ctrl`), variant tables and ladder rules (`q4driver`). Do not edit `Q4/q4_specs.py`.

## Finish
Update `Q4/status/phys.md` (done, not run, blocked, test commands, attribute chains, which knobs were verified only by
reading Lab source and therefore must be watched on the first box run, and any knob that could not be made observable).
Commit your paths. Final message per CONTRACT rule 11.
