# Scene compiler

A raw scene dataset gives geometry and materials. A robot needs more: the planner's occupancy grid, physics colliders that
are not the render mesh, a depth-camera proxy and a height-scan proxy the frozen policy can afford, a door and room
description, an exposure calibration, and a measured verdict on whether the scene is drivable at all.

Until session 17 every one of those was prepared by hand, one scene at a time, rediscovering the same problems. Session 16
measured the cost: the retail floor `MWF4WLIKTIFZIAABAAAAACY8_usd` has 51.7 M triangles and produces a 155 M-face depth
proxy; Isaac Lab's ray caster was OOM-killed building it on a 56 GB host, and the repo's own lite-scene builder rejected
its output on a whole-scene occupancy IoU of 0.886 < 0.98. The ray caster only casts 1,500 rays (60x25) — the cost is the
**size of the target mesh**, not the number of rays.

The scene compiler turns that derivation into a literal, cached, validated pipeline. "Which scenes are ready" is then a
table (`docs/scene_catalogue.md`), not an investigation.

## Layout

```
common/cerberus_worlds/compiler/
  __init__.py            COMPILER_VERSION (part of every cache key)
  types.py               SceneRef, Profile, StageResult, Manifest, CompiledScene
  cache.py               content-hash keys, .done markers
  budget.py              face budgets, per-stage peak-RAM and wall-clock budgets
  stream.py              per-prim geometry, deterministic decimation, heuristic prim tags
  pipeline.py            stage order, the per-scene context, the runner
  sources/               grscenes.py (implemented), lightwheel_arena.py (documented stub)
  stages/                one file per stage
  catalogue/             manifests -> catalogue.csv + docs/scene_catalogue.md
  tests/                 synthetic scenes generated in the test (no dataset needed); synth.py is the fixture
configs/scene_profiles/go2_arx5_jeplo.yaml    the consumer profile
data/scenes_compiled/<source>/<scene_id>/<profile_hash>/   gitignored, mirrored to R2
```

## Stages

| stage | kind | what it does | product |
|---|---|---|---|
| `fetch_check` | CPU | assets present: tree file/byte counts, USD closure (`ComputeAllDependencies`), unresolved asset paths by extension, `metersPerUnit`, up axis, MDL root | manifest detail |
| `inspect` | CPU | one streaming pass: mesh prims, triangles, vertices, **empty meshes**, bounds in metres, up-facing area histogram (the floor vote), classifier keyword counts, largest prims | manifest detail |
| `materials` | CPU | runs the repo's MDL → `UsdPreviewSurface` rewrite (the dataset's MDL root crashes Kit on our image) and reports materials, textured materials and missing texture files | `render_layer.usd` |
| `band_geometry` | CPU | keeps the geometry inside the robot's height band, prim by prim, tagging each prim (wall/floor/furniture/storage/clutter/high_up/…) and decimating to the band face budget | `band_mesh.usd` |
| `proxies` | CPU | one pass, three slim stand-ins: the depth/LiDAR proxy (ceilings dropped, budgeted), the floor proxy (height scan, reach `scan_high_m` = 0.45 m), the collision proxy (one static box per blocking prim, budgeted) | `lidar_proxy.usd`, `floor_proxy.usd`, `collision_proxy.usd` |
| `occupancy` | CPU | rasterises the band mesh into the planner's grid (`planning.occupancy`'s rules) and measures it | `occupancy.npz`, `occupancy.meta.yaml` |
| `doors_rooms` | CPU | `doors.yaml` from door prims, else the planner's occupancy-gap fallback; `rooms.yaml` from the neck split | `doors.yaml`, `rooms.yaml` |
| `lighting` | GPU | renders a still, measures it against the render gate's exposure band, corrects the tonemapper exposure in stops and re-measures | `lighting.yaml`, `stills/` |
| `validate` | CPU | budgets, grid sanity, **band-vs-full blocked-cell recall**, aisles, footprint-feasible area, doors, materials | manifest detail |
| `smoke` | GPU | loads the package in Isaac, stands the robot, casts the policy's own 60x25 pattern at the compiled depth proxy, renders a still, records peak RAM and VRAM | `work/smoke/smoke.json` |
| `tour_candidates` | CPU | runs the Session-16 planning stack on the compiled grid between areas and records which routes are reachable | `tour_candidates.yaml` |
| `report` | CPU | `report.json` + `report.md`: every stage's status/time/peak memory and every check | `report.json`, `report.md` |

Stage order, the tier split and the required set live in code, not in prose: `pipeline.STAGE_ORDER`,
`profile.tier2_stages`, `types.REQUIRED_TIER1`.

## Streaming, never merging

`common/cerberus_worlds/scene_geometry.gather_world_triangles` builds **one array of every triangle in the scene**. That
is fine for a small scene and fatal for a store: 51.7 M triangles is ~1.2 GB of points and indices before anything is
done with them, and every later copy doubles it.

Every compiler stage therefore streams prim by prim (`compiler/stream.py`), and the two places that need a whole scene
accumulate instead:

* `planning.occupancy.GridAccumulator` — feed triangle chunks, get the grid. It shares its cell rules with
  `build_grid` (`_finalise`), so a streamed grid and a one-shot grid of the same geometry agree cell for cell.
* `budget.StageGuard.checkpoint()` — called inside the streaming loop, samples `/proc/self/status` at most every 0.2 s
  and raises `BudgetExceeded` with the prim path it was on. A stage that would need more memory than the profile allows
  aborts **with a number**, and the manifest records `budget-exceeded`.

Detours are cheap: a prim whose world box misses the height band is skipped **without reading its points**
(`band_geometry`), and a prim entirely above the depth camera's reach is skipped the same way (`proxies`). On a house that
is most of the ceiling, roof and upper cabinets.

## The consumer profile

Everything robot- and policy-specific is in `configs/scene_profiles/go2_arx5_jeplo.yaml`, because a different robot or
policy means a different file, never an edit to a stage:

* **footprint** — *read* from `configs/planning/default.yaml` at compile time (project_structure.md: embodiment identity
  is a config, never a hardcoded assumption). The profile names the file and the planning margin; it does not copy the
  numbers.
* **height bands** — `body_high_m` = 0.80 m (what the body can touch) and `scan_high_m` = 0.45 m (how far the height scan
  must reach). The 0.45 m number is a session-16 measurement: a 0.25 m floor-proxy ceiling read 0.0 over a 0.30 m box,
  i.e. the policy was blind to the tallest obstacle.
* **depth camera** — the JEPLO/Mid-360 60x25 pattern over −4.5..45.5° and ±60°, 2.0 m range (`plugins/jeplo/pattern.py`).
* **occupancy** — `planning/occupancy.py`'s house values (0.05 m, band 0.12-0.45 m, 0.25 m inflation), unchanged,
  because the compiled house must reproduce the existing grid.
* **doors/rooms** — the planner's gap range, the neck width, the minimum leg length.
* **exposure** — the render gate's own band (`scripts/host/clip_qa.py`: mean luminance in [60, 240], spread ≥ 25) and the
  s14/s16 light scale (0.30).
* **budgets** — see below.

The profile is half of every cache key: change it and every stage of every scene rebuilds, which is the honest
consequence of "different robot, different package".

## Budgets and where the numbers come from

| budget | value | why |
|---|---|---|
| `max_depth_proxy_faces` | 2,000,000 | 1/78 of the 155 M faces that OOM-killed the ray caster at 56 GB; the ray pattern is 1,500 rays |
| `max_floor_proxy_faces` | 3,000,000 | the height scan only needs horizontal surfaces near the floor; 3 M covers a large open floor at 5 cm |
| `max_collision_faces` | 200,000 | boxes (12 faces each): 16,600 boxes. Session 16's merged 50 M-triangle collision mesh failed PhysX's BV4 tree build ("Too many child nodes") |
| `max_band_faces` | 8,000,000 | the grid is 5 cm; 8 M faces over a 30 x 20 m house is ~200k cells, already far more than the rasteriser can distinguish |
| `max_peak_ram_gb` | 8.0 | the host had 56 GB and the ray caster died there; a CPU-only stage should never need 8 GB, and if it does that is the finding |
| `max_stage_seconds` | 1,800 | a stage is bounded; a stuck stage is a failed stage |

Overflow is handled by **deterministic smallest-triangle decimation** (`stream.decimate_by_area`): a triangle smaller
than a 5 cm cell cannot change a cell's occupancy, while a wall quad can. Ties break by triangle index, so two compiles of
the same scene produce byte-identical packages — otherwise the cache key would be a lie.

## Caching

```
key = sha256(COMPILER_VERSION, profile_hash, source_hash, stage, upstream stage keys)
```

* `source_hash` is a **content** hash of the scene folder's own files (a few MB) plus nothing else. The 25 GB shared
  `models/`+`Materials/` trees are not hashed on every run; `--force <stage>` and `--rebuild` exist for that. The
  pipeline's own products (`cache.DERIVED_SCENE_FILES`) are excluded, because the materials stage writes its preview
  beside the scene and a compile must not invalidate itself (measured; it did).
* `profile_hash` is the profile's content.
* upstream keys chain the stages, so changing the band geometry invalidates everything that reads it without anyone
  remembering the dependency graph.
* a stage's result is stored **with** its marker (`stages/<stage>.done`), so a cached run still reports the times, the
  peak memory and the numbers, and a `cached` status is not a stage without evidence.

## Adding a source adapter (three steps)

1. **Write the file.** `common/cerberus_worlds/compiler/sources/<dataset>.py`, subclass `SourceAdapter`, set `name`, and
   answer its four questions: `resolve` (where the scene is: folder, USD layer, material root, what is missing),
   `required_trees` (which shared directories must be non-empty for the references to resolve), `preprocess` (dataset
   preprocessing; return `{}` when there is none) and `discover` (which scene ids the dataset root knows).
2. **Register it.** One branch in `sources.get_source`.
3. **Prove it.** Add a synthetic fixture shaped like that dataset (units, empty prims, whatever the dataset does
   awkwardly) to `compiler/tests/`, and assert that `run_scene` reaches `complete` on it. No stage changes.

`lightwheel_arena.py` is the worked counter-example: those scenes load through `arena_backend` (Isaac Lab Arena), need no
compiled package, and the adapter raises with that reason instead of half-working.

**The Sim 4.2 question** (open in `worlds.md`): GRScenes' own `preprocess.py` is pinned to Isaac Sim 4.2 and we do not run
it. Everything it does that this pipeline needs — metre scale (`metersPerUnit` is not authored; the stages multiply by
it), the MDL material root, and the USD closure — is done by `fetch_check`/`materials` against the same USD files, and
every scene that loads does so on Sim 6.2 in the merged stack. So the adapter question is answered by not needing the
dataset's tools: `GrScenesSource.preprocess` reports "nothing to run" and says why. The remaining risk is the dataset's
own tooling becoming necessary for something we have not tried (interaction/Mimic), which would be a new adapter stage,
not a change to these.

## What validate gates on (and why not IoU)

Session 16 rejected a perfectly usable scene with one number: whole-scene occupancy IoU 0.886 < 0.98. That number cannot
tell "the filter removed a wall" (dangerous) from "the filter also removed a ceiling the planner never used" (harmless).
So `validate` asks two separate questions on the band grid's own frame, where the band grid and a **streamed** full-scene
grid are comparable cell for cell:

* **blocked-cell recall** (the gate, ≥ 0.99): of the cells the full scene blocks, how many does the band-based grid still
  block? A lost wall is many cells wide and fails. Reported both exactly and with a one-cell tolerance, because a surface
  lying exactly on a 5 cm cell boundary rasterises to one side or the other depending on the last bit of its coordinate
  (`(2.3 + 0.05) / 0.05` is 46.99999999999999 through one path and 47.00000000000001 through another) — that is phase,
  not a lost surface.
* **free-fraction gain** (the gate, ≤ 0.02): how much free space the band adds. Precision is reported, not gated: extra
  blocked cells are conservative.

Everything else is *measured and reported*, not gated: aisles p50/p90, footprint-feasible area, door counts, textured
materials, whether the room split is fragmented. The catalogue tabulates them, so a scene can be "compiled, narrow aisles"
instead of "failed".

## The three fetch layers (what a scene needs, and where each layer lives)

A commercial scene has three separate asset layers and they fail in ways that look alike until they are separated:

1. **The scene folder** (`commercial/scenes/<id>/`): `start_result_navigation.usd`, `metadata.json`,
   `interactive_obj_list.json`. Small (a few MB), fetched by `grscenes_list_and_extract.py --extract-missing`.
2. **The shared `models/` tree**: one `instance.usd` (plus its textures) per model hash the scene references. It must sit
   at `<category>/models/`, i.e. *beside* `scenes/` — the references are written as `models/<kind>/<hash>/instance.usd`
   and resolve against that root. Extracted by `--extract-missing-assets`, which reads the scene's unresolved list and
   pulls exactly those members. **A scene whose models are still downloading resolves to a stage with no meshes**, and the
   symptom is `inspect: every mesh prim was classified as a backdrop`, not "file not found".
3. **The shared `Materials/` tree**: `<hash>.mdl` modules plus their `Textures/`. The published release nests them under
   `*/Materials`, so an extraction that keeps the archive's prefix gives `commercial_scenes/Materials` while the scenes
   ask for `<category>/Materials`. That single directory is worth 8,451 files / 11.9 GB for the commercial category, and
   getting it wrong leaves a 5,000-entry wall of unresolved `.mdl` paths that reads like a missing release. The retail
   store's 8,620 unresolved paths were exactly this: `commercial/Materials` was a symlink to the home tree.

A fourth link, one level deeper, is what finally takes the closure to zero: **every model folder needs its own
`Materials` adjacency link** (`models/<kind>/<hash>/Materials -> <category>/Materials`). A model's `instance.usd`
references `./Materials/<hash>.mdl` relative to *its own* folder, so a shared tree at the category root leaves 19,167
unresolved paths on the `MV4AFHQKTKJZ2AABAAAAADY8` retail scene even though every model file is present. Creating the link
in all 3,499 model folders took that count from 19,167 to **0** in one step (measured on the laptop, `fetch_check
assets_present: True`), after which the scene compiled on CPU in 2 min 30 s with `validate` 4/4 hard, 5/5 soft, peak
4,735 MiB - the same numbers the VM produced in round 2 (free 0.5574, 65.2 m², aisles 1.04 m).

**A fifth rule: make keys relative to the root you actually pass, and never trust rclone's exit code.** Measured in
session 17: a per-scene fetch listed `models/<kind>/<hash>/instance.usd` and applied it to a source root that already
ended in `.../home/models`, so the key became `.../home/models/models/...`; rclone matched **zero files and exited 0**,
and the next compile called the scene "assets missing" with every byte present in the bucket. `scripts/host/
fetch_scene_assets_r2.py` fixes this with `relative_key(path, root)` (a root ending in `models` strips that component),
prints the `instance.usd` count after each pass, and re-reads the closure until it has no *new* key to ask for. The same
class of bug sits one level up: the release wraps everything in `<category>_scenes/`, so `--extract-missing-assets` used
to leave files at `<root>/commercial_scenes/models/...` while the closure looked at `<root>/models/...`;
`grscenes_list_and_extract.move_into_place()` now moves them into the category root without overwriting anything.

Two consequences worth keeping:

* The adjacency rule applies at **two depths**: `<category>/models` and `<category>/Materials` beside `scenes/`, and a
  `Materials` link inside every `models/<kind>/<hash>/`. Getting only the first right looks like "all the models are
  there but nothing resolves".
* `fetch_check` must gate the pipeline on layer 2 and 3 together: geometry complete with materials missing is a *render*
  problem, geometry missing is a *scene* problem, and both exit non-zero (`compile` exits 3) unless
  `--allow-unresolved-assets` says otherwise on purpose.
* The compiled package's physics is the package's `collision_proxy.usd`; the detailed geometry is a visual layer whose
  collision must be switched off explicitly (`policy/locomotion/eval/scene_env.py:author_collision_off`). Spawning it with
  `UsdFileCfg(collision_props=None)` is not enough: measured on `MV5M25QKTKJZ2AABAAAAAAI8` (13.1 M triangles), 282
  `Cooking::cookConvexMesh` warnings and 7 min 55 s of `omni.physx.cooking` before any frame.

## What "complete" means, in one place

`common/cerberus_worlds/compiler/types.py` owns the definition:

```python
REQUIRED_FILES = ("render_layer.usd", "collision_proxy.usd", "lidar_proxy.usd",
                  "floor_proxy.usd", "occupancy.npz", "doors.yaml", "rooms.yaml")
CompiledScene.complete      # every file above exists and is non-empty
CompiledScene.missing_files # exactly which ones are not, for the message
CompiledScene.status        # the manifest's stage status, downgraded to "incomplete" when a file is missing
CompiledScene.usable        # stage status ok AND complete
```

Everything reads that one definition: the CLI exits **3** on an incomplete package, the catalogue writes `status:
incomplete` with the missing files in `reason`, and `scene_env.loco_scene_paths` raises naming every missing file at once.

Why it had to be a *file* check: a package whose stages stop at `fetch_check` still writes a manifest and a report, so a
stage table can read "ok" while the package holds none of the artefacts the loader opens. That is exactly how a package
with no `collision_proxy.usd` reached a GPU session (session 17, round D's check) and why the loader's guard - which was
right - failed instead of the compiler.

## The GPU validation run (prepared, one command)

`scripts/host/s17e_gpu_validate.sh` is the single command for the next GPU session. It spends nothing until its
**precondition** passes, which is CPU-only: for each requested scene it opens the package and drops it unless
`CompiledScene.complete`, printing the missing files (`exit 4` if none survive).

Then, per scene:

| step | what it measures | pass |
|---|---|---|
| still with the shipped proxies (`purpose=guide`) | loader loads, `first_frame_s` = t0 -> first `[stills] <camera> frame` line | a PNG exists; mean luminance 60-240; grey-pixel share < 25 % |
| `compiler_smoke.py --scene <id>` | `lidar_ok`, `lidar_hits`, peak VRAM | `lidar_ok: true`, hits >= 1,300 of 1,500 |
| still with the proxies forced `purpose=default` | the A/B for camera visibility | its grey share is measurably **higher** than the guide still's - i.e. the proxy is drawn when nothing hides it, which is what proves the guide run was hiding it |

The run writes one JSON line per scene (`~/s17e_gpu_validate.json`) with both stills' statistics and the smoke numbers, so a
reader can see the A/B rather than take a verdict on trust. Exit codes: 0 all passed, 4 precondition, 5 CUDA gate, 6 a
scene failed. The script was dry-run in this session against the local packages: the precondition passed one scene and
dropped another with `missing render_layer.usd, collision_proxy.usd, lidar_proxy.usd, floor_proxy.usd`.

## Spawn/render traps found on the VM (each cost a debugging round)

* **Asset placement.** GRScenes resolves per-instance materials as `<dataset>/<category>/Materials/<hash>.mdl`, so a
  scene's `Materials/` must sit under its own category (`commercial/Materials`, `home/Materials`); a symlink from one to
  the other leaves the other category's textures unresolved with a 5,000-entry wall that looks like a missing release.
  `fetch_scene_assets.py` now rebuilds `Materials/` at the dataset root from whatever `Materials/<hash>.*` it finds in the
  tree (the release nests them under `*/Materials`), so the closure resolves without a manual copy.
* **Lit materials are `guide` purpose.** GRScenes authors every prop with `purpose = guide` (RTX "proxy" semantics; the
  viewport hides them unless it shows guides). The facade is `default`, which is why the shell renders and the contents
  do not. `materials --to-lit` copies `guide` onto the facades; the default stays `preview` (works everywhere).
* **Proxy visibility.** The compiled proxies are written with `purpose = guide` and spawned `visible=True`: the ray caster
  traverses them (1,442-1,443 hits measured) and the render purpose does not draw them. The session-16 spawn
  (`visible=False`) gives the caster 0 hits *on the compiled wrapper scene*; on the raw scene session 16 did get depth
  data, so this is an init-order interaction with the wrapper, not a property of the proxy file (both files are
  structurally identical apart from `purpose`). See `outputs/s17_status/e.md`.
* **Negative spawn coordinates.** `scene_stills.py --spawn -6.38,-0.76,0.0` is parsed as an option by argparse: the
  renderer never starts and the stage logs what looks like a renderer failure. Pass `--spawn=<coords>`.

## Limits, and what is not done

* **Physics still uses the scene's own geometry.** The package ships a collision proxy, and `plain_usd` loads the
  package's render layer as the scene; replacing the render layer's colliders with `collision_proxy.usd` is a loader
  change (spawn with collision disabled + add the proxy) that this session did not land. The depth-camera proxy — the
  expensive half, and the half that OOM-killed the ray caster — *is* used, because the smoke driver ray-casts at
  `lidar_proxy.usd`.
* **`smoke` stands the robot with a zero action** when no checkpoint is on the host (the checkpoints are gitignored). It
  measures standing, the depth camera and cost; it does not drive the policy. Driving is `scripts/run_tour.py`'s job and
  item 5's tours.
* **Tier 1 measures no exposure.** `lighting` needs Kit; a tier-1 package says `skipped: tier 1` and the catalogue shows
  the exposure column empty rather than assumed.
* **Hierarchy and multi-floor scenes** are out of scope: the grid's single-floor assumption is documented in
  `planning/occupancy.py`, and the ceiling filter drops an upper floor slab by the same rule that drops a ceiling.
* **The heuristic tags** (wall/furniture/clutter/…) and the commercial classification (retail/restaurant/office) are
  heuristics over prim names and measured layout. They are labelled as such in the catalogue and their vote shares are
  printed, so a wrong call is visible.
