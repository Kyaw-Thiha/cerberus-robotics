# Cerberus — Worlds Reference

Short reference for where scenes come from, how they're split, and how backends plug in.
Complements `cerberus_project_context.md` (Mission domain decision). Implementation detail and
phase gates are in `arena_integration_log.md`. Replaces the dropped OmniGibson integration.

## Why this exists

The OmniGibson integration only worked on CPU physics in our Isaac Lab setup, so it was
dropped (see git history). Scene sources now sit behind `common/cerberus_worlds/`, so a future user can add a
sim env or scene library without touching policy, perception or safety code.

## Backend interface

`WorldBackend` (`common/cerberus_worlds/base.py`) is an ABC with four abstract methods:
`list_scenes() -> list[SceneInfo]`, `load_scene(scene_id) -> Any`,
`register_embodiment(cfg: EmbodimentCfg) -> None`,
`build_env(scene, embodiment, task, num_envs) -> Any`.
`SceneInfo` is a frozen dataclass: `scene_id`, `category=""`, `source=""`, `metadata={}`.

Embodiments are described by `EmbodimentCfg` in `common/cerberus_description/embodiment.py`
(pure Python, no isaaclab imports at module level): `name`, `articulation_cfg_entry_point`
(lazy `"module:ATTR"` string), `joint_groups` (group name -> joint names, addressed by name),
`checkpoint_prefix` (defaults to `name`), `joint_names` property, and `resolve()` which
lazily imports the ArticulationCfg. `compose_embodiments(name, legs, arm,
articulation_cfg_entry_point)` merges a legs and an arm embodiment (e.g. `go2_arx5`) and raises
`ValueError` on any joint-name collision.

Backend selection (`common/cerberus_worlds/registry.py`): `get_backend(name=None)` resolves
explicit argument > `WORLD_BACKEND` env var (`arena` or `plain_usd`) > `ValueError` listing the
available backends. There is no silent default. `register_backend(name, factory)` takes a
lazy `"module:Class"` string or a callable (duplicate name -> `ValueError`); the built-ins
`arena` and `plain_usd` are registered lazily by string. Instances are cached per name;
`available_backends()` returns the sorted names.

Rule: policy, perception, safety and all other packages never import
`common.cerberus_worlds.backends.*` directly; they go through `registry.get_backend`. An
AST-scan test enforces this. Isaaclab/arena imports live inside method bodies.

Status (2026-10-05, overnight run): both backends are implemented
(`common/cerberus_worlds/backends/arena_backend.py`, `plain_usd_backend.py`). Arena embodiments live in
`common/cerberus_worlds/arena_assets/go2_embodiment.py` (legs-only Go2) and `go2_arx5_embodiment.py`
(fixed-base Go2+ARX5 with a gripper). Both are committed (`7653b8c`); the overnight run's results are in
`data/reports/overnight/NOTES.md` (local, gitignored).

| Backend | Wraps | Use |
|---|---|---|
| `arena_backend` | Isaac Lab Arena (Scene + Embodiment + Task via `ArenaEnvBuilder`) | Lightwheel kitchens, manipulation, Mimic demos. Works for Go2 and fixed-base Go2+ARX5. Does not work (stalls) on the multi-room GRScenes scene |
| `plain_usd_backend` | Any plain USD scene, configurable preprocess step | GRScenes-100 homes/commercial, navigation. The documented fallback when Arena stalls |

## Scene sources

| Source | Content | License | Role |
|---|---|---|---|
| GRScenes-100 | 69 home + 30 commercial plain-USD scenes | CC BY-NC-SA 4.0 (HF `gated: false`, no approval step) | Phase 1 navigation, secondary missions |
| Lightwheel RoboCasa/LIBERO via Arena | 100 kitchen scenes (10 layouts × 10 styles) | Apache-2.0 | Phase 2 manipulation |
| InternScenes | ~40k scenes, Real2Sim only released, Sim 4.1 | CC BY-NC-SA 4.0 | Watch item, not planned |

Measured results (Lab v3.0.0-EA and the pinned Sim 6.1 stack, 16 envs unless noted):

- GRScenes via `plain_usd`: Gate A passes, 16 envs x 200 steps, 26.9 s, final robot z 0.253 m (scene `MVUHLWYKTKJ5EAABAAAAACY8_usd`).
- GRScenes via Arena: Gate A FAILED. It stalled about 17 min inside PhysxManager warmup (`ArenaEnvBuilder.make_registered`)
  with 237 `TriangleMesh: triangles are too big` warnings. Arena is not viable for this multi-room scene; use `plain_usd`.
- Arena stock scene (Galileo background): Gate A exit 0 on the EA stack, but the robot fell through the floor
  (root z -0.73 to -0.49 m), so that pass says nothing about stock-scene physics. On the pinned Sim 6.1 stack Gate A stock passed
  16x200, 40.9 ms/step (no fall-through check recorded in NOTES.md; unverified).
- Lightwheel kitchens via Arena: Gate B passes. Pinned stack 1:1 at 98 ms/step (57.19 MB SDK download), 6:8 at 102 ms/step
  (112.19 MB); EA 1:1 in 72.8 s. The Lightwheel SDK works anonymously, no account needed for the tested assets.
- Fixed-base Go2+ARX5 in a Lightwheel kitchen (Arena mimic smoke): 16 envs pass, arm drift 7.6e-5 rad (gravity disabled on the fixed-base robot).
- Arena `stock` scene on the GA stack (2026-11-06): the Arena spike reported `passed: true` while the robot had sunk through the
  floor (`robot_z_min_max [-0.73,-0.48]`). The standing check added the same day makes that a FAIL, so the `stock`-scene Arena standing
  check currently fails and the smoke default is `plain_usd` (`--backend plain_usd --scene stock`). See "The standing check" in
  `arena_integration_log.md`.

GRScenes data in R2: private prefix `worlds/grscenes/home/` holds scene `MVUHLWYKTKJ5EAABAAAAACY8_usd`
(HF revision `4760b9031881c985e3582075cb2d8dbde1530a68`, 1052 objects, 1,406,493,050 B, manifest sha256
`77876dc639285dd77d7129dd2b94a8c41af73e851f69eaa473abafe03adc1357`, 0 unresolved USD dependencies). Consumer:
`scripts/fetch_grscenes_from_r2.py` (links the scene and writes an `env.sh` with `MDL_SYSTEM_PATH`); fetch took
1.31 GiB in 48.6 s on an EA pod. Only the home zip was extracted so far, one scene validated. Extraction ran on an A5000 GPU pod
(7z reads the split zip directly, 170,029 members); see `docs/archive.md`.

License caveats: GRScenes is CC BY-NC-SA 4.0 and the R2 copy must stay private (no redistribution). The ARX official
model (`ARXroboticsX/ARX_Model` X5/X5A) has no license file: do not redistribute, keep gitignored at `third_party/arx-model`.

**GRScenes specifics found by running (2026-10-06, see `arena_integration_log.md`):**

- Scene stages are **centimetres** (`meters_per_unit = 0.01`), Z-up. Anything built alongside a scene (e.g. the
  LiDAR proxy) must declare the same units and write source-unit coordinates; Isaac scales the reference itself.
- 1115 of one house's 3230 `Mesh` prims are empty, which kills Isaac Lab's `MultiMeshRayCaster` if the raw scene
  USD is a ray-cast target. A LiDAR rig therefore needs a cached per-scene `lidar_proxy.usd` next to the scene USD,
  built by `scripts/build_lidar_proxy.py` (valid geometry only, ~5 s, 133 MB for a 1.4 GB house). Runs built on the
  `plain_usd` backend do this automatically when the rig has a LiDAR.
- Robot spawn poses are per-scene data, not a constant: they come from `data/scenes/<source>/admission.json`
  (`common/cerberus_worlds/admission.py`), written by `scripts/validate_scenes.py`. A scene run without a manifest
  entry needs an explicit `--spawn x,y,yaw,floor_z`; there is no silent (0,0,0) fallback.
- The simulated-sensor path (walking policy + LiDAR/IMU/cameras -> ROS2 bag) passed end to end in a home scene on
  the pinned Lab 3.0 stack (2026-10-06 smoke: 1050/1050 messages on pose, TF, IMU and both cameras; 202 lidar
  points, 10 Hz; bag 1.83 GB).

- The dataset's material MDLs import a module library the dataset ships but the *extractor* used to skip:
  `Materials/KooPbr.mdl` and `Materials/KooPbr_maps.mdl` are referenced only by other `.mdl` files (`import
  ::KooPbr::KooMtl;`), never by a USD or `metadata.json`, so the USD-reference walk never asked for them. 280 of the
  dataset's 299 `.mdl` files import `::KooPbr`. A missing module makes every such material fail to compile
  (`MDLC comp error ... C120`), which the RTX renderer retries on every launch -- and a failed compile is never cached,
  so each launch paid the full cost again (10+ min per scene on a 2026-10-11 pod). Fixed 2026-10-11: the extraction
  closure follows MDL imports too (`mdl_module_imports()` / `module_member()` in `scripts/fetch_grscenes_to_r2.py`).
  `KooPbr` is NOT in Isaac Sim; do not look for it there. Camera-based SLAM backends evaluate against these materials,
  so a tree extracted before that fix renders with a partial material set.
- Mixing scene sources on one pod used to leave assets unlinked: `merge_into_tree()` linked only top-level entries, so
  when the destination already had a `Materials/` (e.g. from an earlier single-scene R2 pull) the later Hugging Face
  extraction was skipped wholesale -- 514 of 815 material files invisible on 2026-10-11. Fixed the same day by merging
  shared directories file by file (`link_missing_files()`), so the destination is a complete union of every source.

- GRScenes also ships **interaction data we do not use** (measured 2026-10-11 over all 69 homes): every home has
  `start_result_interaction.usd` and `interactive_obj_list.json` with `articulated` (32-172 per scene, median 55:
  cabinets, doors, windows, faucets, ...) and `pickable` (2-89 per scene, median 9, never 0: bottle 266, cup 254,
  plate 241, pan 102, pot 87, lamp 73, bowl 56, toy 45, tray 36, ... across the dataset; no mail/letters). The
  interaction USD authors `PhysicsRigidBodyAPI` on 115 prims in the one scene inspected (the navigation USD: 0), and
  every pickable prim has a rigid-body descendant. Articulated model assets carry joints (357 of 400 sampled) but no
  `ArticulationRootAPI` as shipped. Our `plain_usd` backend loads `start_result_navigation.usd` as static terrain
  (`TerrainImporterCfg(terrain_type="usd")`), so none of this is usable today; the rigid bodies are nested under static
  `Instance/Group_*` prims, which is not an Isaac Lab `RigidObject` (Mimic needs those). NOT verified: that the
  interaction scene behaves in a run, or that a standalone `models/object/others/<kind>/<hash>/instance.usd` spawns
  as a `RigidObject` the ARX5 can grasp (W2b: irregular objects against an 88 mm jaw failed).
- **Smallest-first selection is biased on the manipulation axis, not on size.** Navigation-USD size spans only
  1.107-1.595 MB over the 69 homes (a weak complexity proxy), but the 18 smallest homes have 2-19 pickable objects
  (median 5) against a median of 15 (max 89) for the other 51. Choose later batches stratified, not smallest-first.
- **ID prefixes are NOT layout families (answered 2026-10-12).** Six prefix groups (18/18/15/9/6/3), but composition
  similarity -- the counts of model kinds a scene references -- is the same within a prefix as across prefixes
  (mean 0.868 vs 0.872 over 465 / 1881 pairs), and wall-instance counts vary wildly inside one family
  (`MVUCSQAKTK` 104-381, `MWAX5JYKTK` 125-545). A shared floor plan would cluster tightly. So a scene-level holdout
  does not leak layouts through the id, and no prefix group needs holding out wholesale. (Asset-overlap could not
  answer this: reuse is ~1.00, 51,565 distinct of 51,775 references, and no wall/floor asset is shared.)
- **Free complexity and manipulability proxies for all 69 homes** (no extra fetch; from each scene's `metadata.json`
  and `interactive_obj_list.json`, which are 2 KB each): wall-instance count spans **104-545** (median 206) and
  pickable-object count spans **2-89** (median 9), and the two are **uncorrelated (r = 0.054)**. So they are separate
  axes: a batch chosen for one says nothing about the other, and a stratified selection has to stratify on both.
  Full per-scene table: `data/reports/scene_admission/scene_pool.csv` (69 rows: walls, layout/object asset counts,
  pickable, articulated, nav-USD bytes). Navigation-USD byte size, which the current smallest-first selection uses,
  is a weak proxy (1.107-1.595 MB, a 44% spread).

GRScenes has hashed IDs and only home vs commercial labels. **Session 17: the retail/restaurant/office split is now a
stated heuristic** over measured prim-name counts plus layout (`common/cerberus_worlds/compiler/catalogue/build_catalogue.py`
-> `classify_commercial`, tabulated with its vote shares in `docs/scene_catalogue.md`). It is labelled heuristic, not
ground truth: the ids carry no category and there is nothing else to read it from.

## Split and sampling

- One policy across all categories, not one per category.
- Scene-level holdout: hold out whole scenes, never parts of a scene seen in training.
- Sample category uniformly, then scene uniformly within it, so the largest category doesn't
  dominate gradients. Add DRATS-style adaptive upweighting only if proficiency is uneven.
- Held-out scenes are not locked yet. Decide when the Phase 1 scene set is final.

## Remote workflow

**Pod-only (2026-11-09):** scene assets are downloaded, preprocessed and read on the pod only -- nothing scene-sized is ever fetched to the development laptop, and every script that touches scenes refuses to run without `CERBERUS_ON_POD=1` (`scripts/pod_guard.py`), because a house is tens of GB and the laptop disk is a few GB.

Scene assets are fetched to gitignored `data/scenes/` (from R2 with `scripts/fetch_grscenes_from_r2.py`; correction 2026-10-05: no
network volume is used, and the old OmniGibson volume text no longer applies), not into git. Cerberus code stays outside the image and is git-synced per pod, as in
`isaac_lab_workflow.md`. GRScenes needs the `MDL_SYSTEM_PATH` env var and its own preprocess
step (`preprocess.py -n` for navigation, `-i` for interaction).

## The scene compiler (session 17)

Every derived file a scene needs (occupancy grid, slim colliders, depth/height-scan proxies, doors, rooms, exposure) used
to be prepared by hand, one scene at a time. It is now a cached, validated pipeline:
`python -m common.cerberus_worlds.compiler.cli compile` / `compile-all` / `catalogue`, documented in
`docs/scene_compiler.md`, with the per-scene verdicts in `docs/scene_catalogue.md`. A compiled package lives at
`data/scenes_compiled/<source>/<scene_id>/<profile_hash>/` and `plain_usd` loads it (render layer + proxies + grid +
doors + rooms) instead of the raw dataset files; a scene with no package still loads from the raw files exactly as before.

Status of the dataset's own tools: **`preprocess.py` (pinned to Isaac Sim 4.2) is not run and not needed for
navigation.** The three things it would do are done against the same USDs by the compiler's own stages: metre scale
(`metersPerUnit` is not authored; the stages multiply by it), the MDL material root (`Materials/` is rewritten to
`UsdPreviewSurface`, which is what stops Kit crashing on the 800-file MDL folder), and the USD closure (`fetch_check`
computes it with `UsdUtils.ComputeAllDependencies` and reports every unresolved path). Every scene that loads at all
loads on Sim 6.2 in the merged stack. What is still untried is anything that needs the dataset's *interaction* tooling
(Mimic-style manipulation), which would be a new adapter stage, not a change to these.

OmniGibson stays shelved (see "Why this exists" above) and the Lightwheel adapter in the compiler is a documented stub
that raises with the reason: Lightwheel/RoboCasa kitchens load through `arena_backend` and need no compiled package.


### Where the commercial set stands (end of session 17)

Eight commercial scenes are compiled **complete** through Tier 1, and they are the ones a policy would drive: retail
`MWF4WLIKTIFZIAABAAAAACY8` (the retail floor, 53.5 M triangles), `MVSYCXYKTKJ66AABAAAAAAA8`, `MV4AFHQKTKJZ2AABAAAAADY8`,
`MVJWVGYKTLDAYAABAAAAAAQ8`; restaurant/canteen `MWF4WLIKTIFZIAABAAAAAEA8`, `MV7J6NIKTKJZ2AABAAAAAAI8`,
`MV5M25QKTKJZ2AABAAAAAAA8`, `MV5M25QKTKJZ2AABAAAAAAI8`. Their grids show free fractions of 0.31-0.72, largest open areas of
20-141 m2, aisle p90 of 0.9-1.9 m (all above the 0.604 m hull, so the default planning profile is enough) and 2-9 areas.
The store is routable at that profile: 4/4 legs with seeded goals, 4/4 with the door templates off, and 4/4 with the
0.15 m `astar_circle` variant; the earlier "0/4" came from using area centroids as goals, which drop into shelf runs.

Three facts about the dataset that cost real time and belong here rather than only in the compiler doc:

* **A scene needs three trees, not one**: its own folder, the shared `models/` beside it (one `instance.usd` per model
  hash), and the shared `Materials/` beside it (`<hash>.mdl` + `Textures/`, 8,451 files / 11.9 GB for the commercial
  release). Because the release nests the last two under `*/`, an extraction that keeps the archive's prefix produces
  `commercial_scenes/models` and `commercial_scenes/Materials` while the scenes resolve `models/...` and
  `Materials/...`; the symptom is either a 5,000-entry unresolved-material wall or `inspect` reporting "every mesh prim
  was classified as a backdrop".
* **The dataset renders its props as `purpose = guide`** (RTX proxy semantics; the viewport hides them unless it shows
  guides) and its facade as `default`, which is why the shell renders and the contents do not. The compiler's `materials
  --to-lit` copies `guide` onto the facades; the default stays `preview` because that is the portable one.
* **The dataset's geometry is far too heavy for PhysX as-is.** A 13-50 M-triangle commercial scene costs 8+ minutes of
  `omni.physx.cooking` before the first physics step if the render mesh is handed to the terrain importer, and that is
  what stopped session 16's store work. The compiler already emits a 316-box `collision_proxy.usd`; the loader now uses
  it (terrain = the boxes, the detailed scene = a visual layer whose collisions are switched off explicitly). Spawning
  the visual layer with `collision_props=None` is **not** enough - measured 282 `Cooking::cookConvexMesh` warnings past
  7 min 55 s with that - which is why `scene_env.author_collision_off` writes `physics:collisionEnabled = false` over
  the layer's prims.

What is still owed on the GPU side (each needs a box, and the queue for it is `scripts/host/s17e_round5.sh`): the first
rendered still of a commercial scene, `smoke`'s `lidar_ok` + VRAM numbers on a commercial scene, and a policy tour in the
store. Everything above about routing, grids and proxies is measured on CPU and does not depend on those.

## Open items

Answered (2026-10-05):
- Arena's Scene abstraction on a full multi-room GRScenes home: no. It stalled in PhysX warmup on the one scene tried; use `plain_usd`.
  Other GRScenes scenes were not tried.
- GRScenes tools on Sim 5.1/6.x: the scene USDs load on Sim 6.1 (EA and pinned) through `plain_usd`. The GRScenes preprocess tools
  themselves (`preprocess.py`) were not run; unverified.

Still open:
- GRScenes access: not open. `arena_integration_log.md` records that the Hugging Face repo `InternRobotics/GRScenes` reports
  `gated: false` (checked via the API without a token), so there is no approval step; the home zip was obtained.
- Scene inventory (session 17): the dataset holds **99 scenes — 69 home, 30 commercial** — listed from the archives'
  own central directories by `scripts/host/grscenes_list_and_extract.py --list` (no full download: a few hundred KB of
  range requests). The R2 mirror `worlds/grscenes/home` holds 18 of the 69 homes **plus the full shared `models/`
  (20.2 GiB) and `Materials/` (4.7 GiB) trees**; it holds no commercial scene. The other 81 scene folders are ~4 MB each
  and can be fetched without the archives, but their referenced model instances are only partly in R2's tree, which is
  exactly what the compiler's `fetch_check` reports per scene as a measured "assets missing" count.
- Scene admission: **18 of 69 home scenes have a `pass` row, 0 failures** (8 on 2026-10-07; a 10-scene batch finished
  2026-10-12T01:35Z, where one scene crashed on its first attempt and passed on one retry -- a flake, see the log).
  The remaining 51 homes and all 30 commercial scenes are unswept. Measured cost on an A5000: **10-26 min per scene**,
  almost all of it `build_env` (143-885 s per launch on the same host, three launches per scene), so this is
  host/scene-setup bound, not a defect. Manifest + scenes are mirrored to R2 (`worlds/grscenes/`).
- Commercial-scene classification: replaced by the heuristic above (session 17); it is a heuristic, not a label.
- The whole-scene occupancy rule over-blocks: `planning/occupancy.py`'s overhang test compares a cell's `down_min..down_max`
  interval against the clearance band, so a cell holding both a floor-level and a ceiling-level down-facing sample reads
  as "an overhang inside the band". Measured on the reference house: 4 621 of 5 076 cells differ between the whole-scene
  grid and the band grid for this reason. Fixing it means a per-cell height histogram for down-facing samples; the
  compiler's `validate` reports the number and gates only on its own write-path fidelity until that lands.
- Held-out scene split is not locked.
