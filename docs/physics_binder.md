# Object physics: verification, binder, and manipulation recipes (Track P, session 17)

Status: Step 1 verdict **PRESENT** for the dataset's `interaction` variant. The binder described below was built while the
verdict was still open; under the PRESENT verdict it is optional (worth keeping for mass assignment and for raw/navigation
variants), and nothing in this document depends on it being run. The drop test is written but **has not run**: no GPU was
rented for this track.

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

## 6. Batch result

The batch ran on every scene in E's catalogue (100 rows), against the trees available on the box:

* home scene folders present: 18 of 70. **1 complete** (`MWAX5…CA8`); 17 have all model references missing (e.g.
  `MV7J6NIK…DQ8`: 522 of 522 USD references unresolved) — E's R2 cache holds their scene folders but not their models.
* commercial: 1 of 30 (the restaurant used for verification); the store and the other packages are not on R2 with their
  model trees.
* every other scene is written as **"not run: tree not available"** in `physics_table.csv`, never skipped silently.
* `physics_bound` = overlay written and CPU validation passed, on 2 of 2 scenes whose tree is complete.

Per-scene, interactive-object caps from `configs/physics/manipulation.yaml` (collider budget 6,000; 400 targets; bottle
cap 40, other categories 25) fired on the commercial scene: 56 bottles dropped by the category cap (2,123-listing
scenes would otherwise author a supermarket). Sizes outside 0.02–0.60 m and targets with more than one shipped body are
skipped and counted (home: lamp 0.615 m; pot and pan have two shipped bodies — articulated-looking, refused rather than
guessed).

Manipulation recipe: one produced, `configs/scenes/manip_MWF4WLIKTIFZIAABAAAAAEI8_usd.yaml` (commercial restaurant): a
support plane inferred from five co-planar bottle bottoms at z = 0.269 m, stand pose 0.45 m from the cluster, five
pickables within the configured 0.65 m reach. It is explicitly labelled inferred-from-object-bottoms: it is a geometric
assignment, not an IK solve, and the GPU session must confirm or correct it. The only home with a complete tree has 6
pickables, of which 3 bind, and no surface with five reachable objects — its recipe is "none" with that reason, which is
the honest result. **No home can be recommended for the first pick-and-place run from the trees available here**; the
recommendation would be re-made once E's four home trees are fetched. The commercial restaurant is the only scene with a
concrete recipe today.

Arm reach: `configs/physics/manipulation.yaml` carries 0.65 m. It is **assigned**, not measured from the embodiment —
the employed embodiment module (`common/cerberus_description/go2_arx5_spec.py`) carries joint limits and the TCP offset but
no reach constant. Treat it as a parameter to re-measure (ARX5 X5 chain) before the GPU run.

## 7. Storage, cost, R2

* Laptop free disk: 94 GB of 452 GB at start and at end (no scene data ever copied to the laptop).
* Box free disk: 93 GB of 96 GB at provisioning. All scene data deleted with the box.
* CPU boxes (n1-cpu-xlarge: 16 vCPU, 32 GB RAM, 100 GB disk, no GPU drivers), both deleted and confirmed gone:
  `cerberus-s17-p-cpu1` 17:17:53Z → 17:41:08Z = **0.39 h, $0.641** (audit, binder, batch, recipes);
  `cerberus-s17-p-cpu2` 17:47:25Z → 17:49:52Z = **0.041 h, $0.068** (direct model-file survey). Track total
  **$0.709 of 3 USD**; ledger shared, rows logged.
* R2 (private): `s17/p/audit/` (7 JSON files incl. controls), `s17/p/batch/` (table CSV/MD, overlays, recipe),
  `s17/p/status/p.md`, `s17/p/docs/physics_binder.md`, `s17/p/audit/models/`. Verified with `rclone check`: 0
  differences for audit (7 files), models (3 files), batch (5 files), docs (1 file) and status (1 file).

## 8. Verified / unverified / not run

Verified (CPU, this session): the audit controls; the direct model survey (32 files, 16 categories, 0 APIs); the six stage measurements and their resolution reports; the
`Instance`-Xform + mesh-merge authoring on the two scenes; the interactive-object counts; `preprocess.py` existence,
path, licence and behaviour (read, not run); the binder's 15 tests; overlays and validation on both available scenes;
the batch table over all 100 catalogue rows with explicit "tree not available" rows.

Unverified: the generic adapter (written, not exercised on a non-GRScenes asset — Step 4 was not reached); whether PhysX cooks the shipped mesh-merge collider correctly at load (the schema is not registered in
usd-core, so this is a simulator question); the derived mass of the shipped objects (no MassAPI); the arm reach number;
the inferred support plane and stand pose.

Not run: the drop test on a GPU; any collider behaviour in the simulator; any grasping. There is no claim in this
document about how a bound object behaves under physics, only about what is authored and what composes.
