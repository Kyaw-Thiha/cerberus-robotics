# Object physics: verification, mass overlay, support surfaces, readiness

**Verdict: PRESENT.** The GRScenes `interaction` variant already gives every pickable a rigid body and a PhysX collider
(the dataset's own `preprocess.py` method). The `raw` variant has none; `navigation` has backdrop colliders but no
bodies. The one genuine gap is mass: no `MassAPI` is authored anywhere, and this follow-up fills it with an assigned-mass
overlay.

**The generic binder is OPTIONAL.** It is kept for scene sources that ship no physics (raw/navigation variants, other
datasets) and for the collider/validation plumbing; under the PRESENT verdict the usable deliverables are the mass
overlay, the manipulation recipe, the readiness table and the GPU drop test. Nothing here claims collider behaviour in a
simulator: the drop test has not run on a GPU.

## 1. Verdict and the controls behind it

**PRESENT (interaction variant).** Every pickable object in a scene's `start_result_interaction.usd` already has, on its
`Instance` child, a `PhysicsRigidBodyAPI`, `PhysicsCollisionAPI`, `PhysicsMeshCollisionAPI`,
`PhysxConvexDecompositionCollisionAPI` and `PhysxMeshMergeCollisionAPI` (the last with the leaf meshes named in
`collection:collisionmeshes:includes`). The `raw` variant has no bodies and no colliders; `navigation` has colliders on
backdrop geometry but no bodies. That matches the dataset tools' `preprocess.py` exactly (section 3).

The verdict rests on these controls, run first (`physics_audit.py controls`):

| control | expectation | measured | pass |
|---|---|---|---|
| positive | mesh with CollisionAPI + RigidBodyAPI | collision 1, rigid 1 | yes |
| negative | same mesh without APIs | collision 0, rigid 0 | yes |
| reference, composed | physics inside a referenced model | collision 1, rigid 1, 0 unresolved of 1 | yes |
| reference, model removed | zero counts **and** an unresolved reference | collision 0, rigid 0, 1 unresolved of 1 | yes |

The reference control is the one E's measurement lacked: a stage whose references did not load reports zero physics for
a stage that has physics. A count without its resolution report proves nothing, so every stage below carries one.

`usd-core` does not register the `PhysxSchema` plugin, so `GetAppliedSchemas()`/`HasAPI` only see the `UsdPhysics` part.
The counts in section 2 are therefore **UsdPhysics counts**; the PhysX-side APIs were read from the raw `apiSchemas`
metadata of the prims themselves (section 2, "what is actually authored"), not from `HasAPI`.

## 2. Measurements (CPU, usd-core, composed stages)

`prim` = every prim with instance proxies traversed; `coll` = CollisionAPI; `rb` = RigidBodyAPI; `mass` = MassAPI;
`joint` = prims of a UsdPhysics joint type. Resolution = reference/payload asset paths that do not exist on disk,
out of those considered.

| scene | variant | prims | meshes | coll | rb | mass | joints | unresolved | complete |
|---|---|---|---|---|---|---|---|---|---|
| home `MWAX5JYKTKJZ2AABAAAAACA8` | raw | 17,650 | 5,312 | 0 | 0 | 0 | 108 | 0/513 | yes |
| home | navigation | 16,367 | 4,927 | 507 | 0 | 0 | 101 | 0/513 | yes |
| home | interaction | 17,761 | 5,312 | 622 | 115 | 0 | 108 | 0/513 | yes |
| commercial `MWF4WLIKTIFZIAABAAAAAEI8` | raw | 8,544 | 3,198 | 0 | 0 | 0 | 27 | 0/348 | yes |
| commercial | navigation | 8,340 | 3,129 | 347 | 0 | 0 | 26 | 0/348 | yes |
| commercial | interaction | 8,573 | 3,198 | 375 | 129 | 0 | 27 | 0/348 | yes |

(`MWF4WLIKTIFZIAABAAAAAEI8` is the smallest commercial scene in the catalogue, a restaurant with 5.85 M triangles. Its
fetch reported one unresolved texture, `./Materials/Textures/eyes03A.jpg`, which is not a USD reference and does not
affect composition; the stage's 348 USD references all resolve.)

Model files opened directly (no scene composition), 32 files from 16 categories — pickable `cup/bottle/bowl/box/
keyboard/mouse/lamp/tray/book/basket` (two each) and articulated `pot/pan/oven/microwave/faucet/refrigerator` (two
each): **0 CollisionAPI, 0 RigidBodyAPI, 0 MassAPI in every file**; joints (1–10) only in articulated models; 8–141
prims per file; `metersPerUnit` 0.01; every file's references resolve (0 unresolved). So physics is authored by
`preprocess.py` at the scene level and is **not** inside the model USDs — which is exactly why opening a model directly
(or a scene whose references that model failed to load into) shows nothing.

Interactive objects, checked on the prim, its ancestors and all its descendants (physics sits on the `Instance` child,
not on the listed root):

| scene | variant | articulated listed / present / any physics | pickable listed / present / any physics |
|---|---|---|---|
| home | raw | 45 / 45 / 40 | 6 / 6 / 1 |
| home | navigation | 45 / 45 / 39 | 6 / 6 / 6 |
| home | interaction | 45 / 45 / 45 | 6 / 6 / 6 |
| commercial | raw | 12 / 12 / 12 | 102 / 102 / 1 |
| commercial | navigation | 12 / 12 / 11 | 102 / 102 / 102 |
| commercial | interaction | 12 / 12 / 12 | 102 / 102 / 102 |

What is actually authored on one pickable (home, cup):

```
/Root/Meshes/Furnitures/cup/model_..._0              Xform   no APIs
  Instance                                          Xform   apiSchemas =
      prepend [SemanticsAPI:Semantics, PhysicsRigidBodyAPI, PhysicsCollisionAPI, PhysicsMeshCollisionAPI,
               PhysxConvexDecompositionCollisionAPI, PhysxMeshMergeCollisionAPI]
      physics:approximation = convexDecomposition
    SM_.../obj1                                      Mesh    no CollisionAPI
```

So the *collider* is the PhysX mesh-merge collection on the `Instance` Xform, naming the leaf meshes — not a
`CollisionAPI` on the mesh gprim. This is precisely what `preprocess.py` authors, and it is why a count that only looks
at the listed root prim (E's method) sees nothing. **No MassAPI is authored anywhere in either stage**; PhysX will derive
mass from the collider volume with a default density. That is the one real gap, and the binder's overlay fills it with
assigned masses.

## 3. `preprocess.py`: found, MIT, Isaac-only

* **Found**, in both repositories, at `toolkits/grscenes_scripts/preprocess.py`:
  `OpenRobotLab/GRUtopia` @ `b0a9520c586317c2743023c153cbf7c4f04f4732` and `internrobotics/InternUtopia` (same path).
  The repository licence is **MIT** (the scene data stays CC BY-NC-SA 4.0 and is never committed).
* **What it does** (read, not guessed): for each `model_*` under `/Root/Meshes/<scope>/<category>/`, it applies a
  semantic label, then binds depending on scope:
  - `BaseAnimation`/`Animation` (articulated): `bind_articulation` — per-part bodies and joints, with a dynamic collision
    group filtered against the static base group;
  - `Base`: static triangle-mesh collider via mesh-merge;
  - everything else: `pickable` categories get `set_rigidbody` + `set_collider_with_approx(convexDecomposition)` +
    `set_mesh_merge_collision(leaf meshes)`; the rest get a static triangle-mesh collider.
  It then defines `/Root/physicsScene` (GPU dynamics off, MBP broadphase) and, with `--logging_interactive_obj`, writes
  `interactive_obj_list.json`.
* **It writes a new file**: `copy_file(scene_path, dest_scene_path)` then edits and saves the copy (`start_result_raw.usd`
  → `start_result_navigation.usd`/`start_result_interaction.usd`). Source files are not edited in place.
* **It needs Isaac Sim, not usd-core**: `from isaacsim import SimulationApp`, `omni.isaac.core.utils.semantics`, and
  `PhysxSchema` are imported at module level. It was **not run here** (no GPU, and this box had Isaac not installed).
  Our measurement that the shipped interaction variant carries exactly its authored APIs is the evidence that it was
  used upstream, not a claim that we reproduced it.

## 4. Reconciliation with E and D

| E's row | E's numbers | our measurement | verdict |
|---|---|---|---|
| home raw | 685 prims, 0 coll, 0 rb | 17,650 prims, 0 coll, 0 rb, 0 unresolved | counts are right for the wrong stage: E's home models had not loaded (685 prims against 17.7 k). The zero is not evidence. |
| home navigation | 680 prims, 0 coll, 0 rb | 16,367 prims, 507 coll, 0 rb | **disagree**: navigation has 507 colliders (backdrop). |
| home interaction | 687 prims, 0 coll, 0 rb | 17,761 prims, 622 coll, 115 rb | **disagree**: the interaction variant has bodies and colliders. |
| store raw | 45,570 prims, 0/0 | not re-measured | method caveat: E counted only the listed prim's own APIs; bodies sit on `Instance` children. |
| store navigation | 4,700 coll, 0 rb, 2 of 2,146 with physics | not re-measured | on our commercial navigation stage the same pattern holds (347 coll, 0 rb). |
| store interaction | 4,702 coll, 3 rb, 2 of 2,146 | not re-measured; commercial interaction: 375 coll, 129 rb, 102/102 pickables | E's "3 rigid bodies" and "2 with physics" are an artefact of counting the listed root only; on our commercial scene every one of 102 pickables sits under a body. |

**D's earlier finding** ("GRScenes household objects have no physics, 187 graspable meshes") is not supported as "no
physics APIs": the APIs are present in the interaction variant. It is consistent with a *simulator-level* failure if the
loaded stage was the raw/navigation variant, if the PhysX mesh-merge schema was not registered, or if the scene was driven
with the `Instance` prims inactive. We cannot tell which from D's artefact (method unknown), so we neither confirm nor
refute D's observation; we refute only the stronger claim that the data has no physics.

## 4b. What Track D measured, and why its zero is not "no physics in the variant"

D's status says: "Measured over the GRScenes household (`scripts/host/scene_asset_report.py`): 187 graspable-size meshes
at counter height ... 0 collision APIs, 0 rigid bodies, 0 masses ...". The artefact does not record which USD it was
pointed at, so we reproduced its method (`s17/d/tools/scene_asset_report.py` is byte-identical to
`scripts/host/scene_asset_report.py` on main):

* it opens **one** USD path (its own docstring example is `<scene>/scene_walls_colliders.usd`),
* traverses with `stage.Traverse()` (no instance proxies) and keeps **Mesh** prims whose world bbox footprint is 2–16 cm
  and whose centre z is 0.30–1.20 m,
* checks `CollisionAPI`/`RigidBodyAPI`/`physics:mass` **on the mesh prim itself**.

Reproduction on the home `MWAX5…CA8`:

| run | graspable meshes | mesh-own collision/rigid API | any physics on an ancestor |
|---|---|---|---|
| D's script, `start_result_raw.usd` | **0** | 0 | 0 |
| D's script, `start_result_interaction.usd` | **0** | 0 | 0 |
| same rule with `metersPerUnit` applied, raw | **201** | 0 | 0 |
| same rule with `metersPerUnit` applied, interaction | **201** | 0 | **201** |

Two independent reasons the 187 cannot describe the interaction variant:

1. **Units.** The release stages are authored at `metersPerUnit = 0.01`; the script applies metre thresholds to stage
   units, so a 10 cm object measures 10 and nothing qualifies (our exact-script run: 0 on both variants). The 187 must
   have come from a metre-scaled stage — most plausibly a compiled package (`scene_walls_colliders.usd` is its example),
   not a release variant. This is the same class of units mistake the mass overlay guards against.
2. **Prim level.** Even with units fixed, the script finds 201 graspable meshes and **0** with physics on the mesh,
   because the shipped bodies live on the `Instance` Xform one level up. On the same 201 meshes the raw variant has no
   physics anywhere (0/201) while the interaction variant has it on all of them (201/201). D's mesh-only check would
   report zero for the interaction variant no matter what.

So D's claim is consistent with two readings — D measured the raw/navigation variant (where "no bodies" is true), or D
measured a compiled stage with the mesh-only check — and the artefact cannot distinguish them. Neither reading supports
"the interaction variant has no physics". D's 187 vs our 201 is a different stage/height band, not a contradiction of
the mechanism.

## 5. What was built (optional under PRESENT)

`common/cerberus_worlds/physics/` — small, plain-Python core that pytest can test, plus adapters:

```
core/targets.py      Target(prim_path, category, kind) + TargetSource + deterministic caps
core/shapes.py       box / convexHull / convexDecomposition from bbox fill, category hint first
core/mass.py         mass = volume x density, category override, payload clamp (ASSIGNED, not measured)
core/overlay.py      physics_overlay.usda via over specs; reuses a shipped body when one exists
core/validate_cpu.py existence, one body, collider on a gprim, mass band, no nested bodies, budget
adapters/grscenes.py interactive_obj_list.json -> pickable=rigid, articulated=counted/skipped
adapters/generic_usd.py  name tags + include/exclude globs for other datasets
physics_audit.py     Step 1 tool: controls, per-stage counts, resolution report, model survey
batch.py             one command: catalogue -> overlays + table + recipes
recipes.py           support-surface search + reach test -> manip_<scene>.yaml
drop_test.py         Isaac script for the GPU session; only --self-test has run
```

Key composition rule discovered the hard way: **the overlay must be stronger than the scene's root layer**, not merely
its strongest sublayer. The scene root layer authors explicit `apiSchemas` lists (e.g. `[SemanticsAPI]`) on the very
meshes we need to touch, and an explicit list in a stronger layer erases a weaker prepend. `open_with_overlay()` builds an
anonymous composition root with `subLayers = [overlay, scene]`; a loader on the GPU must do the same.

Validation: 15 tests pass on a usd-core host (`python3 -m pytest common/cerberus_worlds/physics/tests -q`). They include
the controls and the cases that must fail: a removed target path, a removed collider, and a forged nested body. The
overlay on both available scenes validates with 0 failures (home: 3 bodies, 26 colliders; commercial: 45 bodies, 149
colliders).

## 5a. Mass overlay (ASSIGNED, not measured)

`mass_overlay.py` writes `physics_mass_overlay.usda` as a stronger layer over the interaction stage, with
`MassAPI`/`physics:mass` on each pickable's shipped body prim and nothing else. Volume is the sum of the collider
meshes' closed-mesh volumes with the world transform applied, times `metersPerUnit^3`; density comes from
`configs/physics/physics_catalog.yaml`; the clamp is derived, not typed:

```
limit = 2 * static_friction * GRIPPER_ACTUATOR_GAINS.effort_limit / g / grip_safety_factor
      = 2 * 0.6 * 50 N / 9.80665 / 2.5 = 2.4473 kg
```

The embodiment module carries no payload constant, so the gripper effort (50 N, marked PROVISIONAL upstream) is read
from `common/cerberus_description/go2_arx5_spec.py`, and the friction (0.6) and safety factor (2.5) are ASSIGNED in
`configs/physics/manipulation.yaml`. Every row is labelled ASSIGNED.

Home `MWAX5…CA8` (4 of 6 pickables have a single body; pot and pan have two shipped bodies and are skipped, counted):

| category | n | lightest kg | median kg | heaviest kg | over clamp |
|---|---|---|---|---|---|
| cup | 1 | 1.495 | 1.495 | 1.495 | 0 |
| keyboard | 1 | 1.445 | 1.445 | 1.445 | 0 |
| lamp | 1 | 2.447 | 2.447 | 2.447 | **1** (raw 4.396) |
| mouse | 1 | 0.394 | 0.394 | 0.394 | 0 |

Restaurant `MWF4…AEI8` (101 of 102 pickables; one basket has two bodies and is skipped):

| category | n | lightest kg | median kg | heaviest kg | over clamp |
|---|---|---|---|---|---|
| bottle | 96 | 0.003 | 1.008 | 1.222 | 0 |
| cup | 1 | 0.359 | 0.359 | 0.359 | 0 |
| keyboard | 2 | 2.447 | 2.447 | 2.447 | **2** (raw 10.50, 26.72) |
| mouse | 1 | 0.984 | 0.984 | 0.984 | 0 |
| tray | 1 | 0.596 | 0.596 | 0.596 | 0 |

A 3.1 g bottle is flagged as a data anomaly: its mesh volume is near zero (a cap or a degenerate shell), not a units
bug — the median bottle at 1.0 kg and `metersPerUnit = 0.01` handled once are the checks that the pipeline is sane.
Overlays: `s17/p/followup/mass/{home,restaurant}/`.

## 5b. Support surfaces (geometry, not inference)

`support.py` finds every mesh with a substantial upward-facing area (≥35 % of its triangle area), groups by top plane,
deduplicates, and assigns each pickable whose bottom is within 6 cm of that plane and whose centre lies over it. For the
restaurant: **101 pickables, 29 candidate surfaces, 3 qualifying** (≥5 reachable from a stand pose at the configured
0.65 m reach):

| top z m | extent m | on surface | reachable |
|---|---|---|---|
| 0.648 | 0.356 × 0.912 | 18 | **10** (chosen) |
| 0.270 | 0.583 × 0.914 | 18 | 5 |
| 0.270 | 0.583 × 0.914 | 18 | 5 |

The chosen surface is the shelf/counter top under `…/Instance/Group_default_00/SM_05_component153_0`; stand pose
`(4.099, −1.490, 0)`, yaw −π/2, 0.45 m from the edge nearest the bottles. `configs/scenes/manip_MWF4WLIKTIFZIAABAAAAAEI8_usd.yaml`
now records this surface, the stand pose, ten pickables with assigned masses, and an explicit
`needs_gpu_confirmation` list: the pose is collision-free, PhysX cooks the colliders, and objects settle where the
recipe says. None of those is claimed here.

## 5c. Readiness table over what is already on R2

`readiness.py` indexes E's cache without downloading it (22,482 keys under `worlds/grscenes/home`), parses each scene
folder's USD references, resolves them through the scene's `models` symlink, and checks every key against the index.
Result: **18 home scene folders exist on R2 and all 18 are model-complete** (the earlier "17 incomplete" was our own
missing symlinks in the first session, not missing bytes). The 30 commercial scenes have no scene folders or models on
R2 (only `Materials/`) and are listed as "variant not available".

Measured interaction variants (all with 0 unresolved references):

| scene | prims | colliders | bodies | joints | pickables (listed/present/with physics) | articulated (listed/with physics) |
|---|---|---|---|---|---|---|
| `MWAX5…CA8` | 17,761 | 622 | 115 | 108 | 6/6/6 | 45/45 |
| `MVUHLWYK…AAI8` | 16,413 | 670 | 88 | 81 | 4/4/4 | 49/46 |
| `MVUCSQAK…ACI8` | 11,489 | 536 | 53 | 43 | 8/8/8 | 32/32 |
| `MVUCSQAK…AEI8` | 12,569 | 623 | 104 | 96 | 4/4/4 | 49/48 |
| restaurant `MWF4…AEI8` (fetched separately, not in E's cache) | 8,573 | 375 | 129 | 27 | 102/102/102 | 12/12 |

Fetch budget: the three extra homes cost **2.358 GB** of the 3 GB allowance (closures 0.750 + 0.786 + 0.822 GB); the
other 14 complete homes are written as "not run: readiness fetch stopped at 2.36 GB of the 3 GB budget", never skipped
silently. Table: `s17/p/followup/readiness/readiness_table.csv`.

## 5d. Drop test (written, not run)

`drop_test.py` takes the interaction stage plus the mass overlay and does two things in one command: (A) settle the
scene's own placement for 2 s and fail a pickable that falls through (>2 cm), explodes (rise >2 cm or non-finite) or
drifts (>2 cm); (B) teleport each sampled pickable 0.2 m above where it started, settle 2 s, and require it back within
2 cm at <0.05 m/s. It writes a pass/fail table and one still image per scene (best effort; the table records whether the
image exists). Sampling is N per category (configurable). On CPU only `--self-test` was run; it imports, parses
arguments and builds the object list. The unverified PhysX risk is recorded in the module and here: the shipped
colliders are `convexDecomposition` + mesh-merge collections on the `Instance` Xform, and the overlay adds `MassAPI` to
the same prim — whether PhysX cooks them at load, and whether the assigned mass wins over volume-derived density, is
exactly what experiments A and B test.

## 6. Batch result and its correction

The session-17 batch ran over all 100 catalogue rows but against a local copy in which 17 of the 18 home scene folders
had no `models`/`Materials` symlink, so their references looked missing. That was our copy, not E's cache: the
follow-up readiness check (§5c) shows **all 18 home scene folders on R2 are model-complete**. The batch's two bound
scenes and their validation still stand; its "tree not available" rows for the other homes are superseded by §5c.

Per-scene caps from `configs/physics/manipulation.yaml` (collider budget 6,000; 400 targets; bottle cap 40, other
categories 25) fired on the restaurant: 56 bottles dropped by the category cap. Sizes outside 0.02–0.60 m and targets
with more than one shipped body are skipped and counted (home: lamp 0.615 m; pot and pan have two shipped bodies).

The restaurant recipe has been **replaced** by the geometric one (§5b): a real shelf/counter top at 0.648 m with 18
pickables on it and 10 within reach, no longer an inferred plane at 0.269 m. No home qualifies for a five-pickable
recipe from the trees measured here (the home has 6 pickables, 4 with a single body), so no home is recommended for the
first pick-and-place run yet; the restaurant is the only concrete recipe today. Arm reach remains ASSIGNED (0.65 m):
the embodiment module carries joint limits and the TCP offset but no reach constant.

## 7. Storage, cost, R2

* Laptop free disk: 94 GB of 452 GB at start and at end (no scene data ever copied to the laptop).
* Box free disk: 93 GB of 96 GB at provisioning. All scene data deleted with the box.
* CPU boxes (n1-cpu-xlarge: 16 vCPU, 32 GB RAM, 100 GB disk, no GPU drivers), all deleted and confirmed gone:
  `cerberus-s17-p-cpu1` 0.39 h $0.641; `cerberus-s17-p-cpu2` 0.041 h $0.068 (session-17 verification);
  follow-up box `cerberus-s17-p3` 18:11:54Z → 18:24:28Z = **0.214 h, $0.354**. Session-17 track total $0.709;
  follow-up total **$0.354 of 2 USD**; ledger rows logged (budget line `cerberus-s17-p2` pre-written by the coordinator).
* R2 (private): `s17/p/audit/` (7 JSON files incl. controls), `s17/p/batch/` (table CSV/MD, overlays, recipe),
  `s17/p/status/p.md`, `s17/p/docs/physics_binder.md`, `s17/p/audit/models/`, and the follow-up artefacts under
  `s17/p/followup/{mass,support,readiness,audit2,d_repro}/`. Verified with `rclone check`: 0 differences for every
  prefix (audit 10, models 3, batch 5, follow-up mass 4, support 2, readiness 3, audit2 5, d_repro 3, docs 1, status 1).

## 8. Verified / unverified / not run

**Verified (CPU).**

* Audit controls (positive, negative, referenced-model, removed-model) and every stage's unresolved-reference report.
* Six release-variant measurements plus four more home interaction variants and the restaurant: primitive/API counts and
  interactive-object counts (prim, ancestors, descendants).
* The `Instance`-Xform + `PhysxMeshMergeCollisionAPI` authoring, read from raw `apiSchemas` metadata (usd-core does not
  register the PhysX schemas).
* `preprocess.py` path, commit, MIT licence and behaviour (read, not run).
* Mass overlay on both scenes: MassAPI written on every single-body pickable, masses in the clamp, three objects clamped,
  units checked with `metersPerUnit = 0.01`.
* Geometric support search: 29 candidates, 3 qualifying, one chosen, recipe rewritten.
* Readiness table: 100 rows, 18 home variants on R2, all 18 model-complete, 4 measured from the cache plus the
  restaurant measured separately; 2.358 GB of the 3 GB readiness budget spent.
* D's method reproduced and unit-corrected (0 → 201 graspable meshes; 0/201 → 201/201 with ancestor physics).
* 24 tests pass on usd-core (`python3 -m pytest common/cerberus_worlds/physics/tests -q`), including must-fail cases.
* Drop test `--self-test`: imports, parses arguments, builds the sampled object list; no Isaac and no GPU.

**Unverified.**

* Whether PhysX cooks the shipped `convexDecomposition` + mesh-merge colliders at load, and whether it uses the assigned
  mass rather than volume-derived density.
* Whether the chosen stand pose is collision-free and the objects settle where the recipe says.
* The generic adapter (written, not exercised on a non-GRScenes asset).
* The arm reach number (0.65 m, assigned).

**Not run.**

* The GPU drop test (both experiments), any simulator collider behaviour, any grasping.
* The 14 model-complete homes outside the 3 GB readiness budget; the 30 commercial scenes (no scene folders or models
  on R2); the 52 homes with no scene folder on R2.
