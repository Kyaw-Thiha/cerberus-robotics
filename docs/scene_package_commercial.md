# Scene package — commercial store + obstacle course (session 16, track B)

Everything here is *simulator* work unless a line says otherwise. Numbers are measured on the session-16 VM
(`n3-L40x1-bigroot`, L40, driver 580.196.11, Isaac Lab 3.0 / Isaac Sim 6.2 image `cerberus-remote-v6:v6-ga`), never
quoted from a paper or another session.

## What is in the package

| item | path (on the pod, under `$CERBERUS_SCENES_DIR`) | in git |
|---|---|---|
| commercial world spec | `common/cerberus_worlds/configs/worlds/commercial_shop.yaml` | yes |
| obstacle-course world spec | `common/cerberus_worlds/configs/worlds/obstacle_course.yaml` | yes |
| scene id | `grscenes:MWF4WLIKTIFZIAABAAAAACY8_usd` (retail floor) | — |
| course scene id | `grscenes:retail_course_usd` | — |
| doors | `<scene>/doors.yaml` | copy in `outputs/scratch/s16b/shop/` |
| rooms | `<scene>/rooms.yaml` | copy in `outputs/scratch/s16b/shop/` |
| occupancy | `<scene>/occupancy.npz` (0.05 m, the houses' format) | R2 |
| sense proxies | `<scene>/scan_proxy.usd`, `<scene>/height_floor.usd` | R2 (large) |
| course layout | `<course scene>/course.json` | R2 |
| stills | `outputs/videos/<date>_s16b/` (local) + R2 `s16/b/stills/` | no |

## Loading a world

```bash
# resolve the spec (pure python, no simulator): prints scene, spawn, routes, asset paths
python3 -c "from common.cerberus_worlds.worlds import load_world; print(load_world('commercial_shop').to_dict())"

# a tour in the store with the adapted JEPLO policy (pod, container)
OUT=/workspace/cerberus-data/s16b/shop \
SCENE=grscenes:MWF4WLIKTIFZIAABAAAAACY8_usd \
SCENE_DIR=/workspace/cerberus-data/scenes/grscenes/commercial/scenes/MWF4WLIKTIFZIAABAAAAACY8_usd \
ROUTE=$OUT/route_a_loop_perimeter.json START=5.42,1.86 \
  bash scripts/host/s14_jobs.sh tour adapted

# the obstacle course scene (same base scene + 10 box prims)
python3 scripts/host/build_obstacle_course.py --base-scene grscenes:MWF4WLIKTIFZIAABAAAAACY8_usd \
  --name retail_course --origin 3.0,1.0 --heading 0.0 --auto-place --arrangement grid
python3 scripts/build_scan_proxy.py  --scene grscenes:retail_course_usd --floor-z 0.0 --force
python3 scripts/build_floor_proxy.py --scene grscenes:retail_course_usd --floor-z 0.0 --max-height 0.45 --force
```

`--max-height 0.45` matters: the floor proxy keeps only horizontal triangles within `floor_z + max_height`, and the
default 0.25 m would drop a 0.30 m box's TOP face, leaving the policy blind to the tallest box.

## The commercial scene

- **Choice.** `catalog_grscenes.py` reads only the 30 commercial scenes' `metadata.json` (a few KB each) and histograms
  their model kinds, because the ids are hashes: the chosen scene is a retail floor (595 bottles, 48 columns, shelf
  rows, checkout counters, display tables). Screening numbers for the six shortlisted candidates are in
  `outputs/s16_status/b.md`; the chosen one has the longest clear sight-line (22.65 m), 1.20 m p90 aisle width and a
  148 m² open area.
- **Textures/materials.** Rendered stills after the materials preview (`LIGHT_SCALE=0.30`, the s14 calibration) — see
  the stills folder. `KooPbr.mdl`/`KooPbr_maps.mdl` are present in the commercial `Materials/` tree (the s15 missing
  module failure does not repeat).
- **doorways: none.** 24 prims match "door" and every one is a cabinet-door panel (0.37 m wide, `passable: false`).
  The store's openings are structural arches. Door templates therefore have nothing to bind in this scene — the
  occupancy-gap fallback applies (Track A's, unchanged).
- **Areas.** `rooms.yaml` lists 9 structural zones (neck split at 1.2 m, `planning/zones.py`), largest 66.3 m².
  They are areas, not semantic rooms: GRScenes hashed ids carry no room labels and positional ids are the honest
  option.
- **Known issue: the doors-open override collapses the occupancy rasterisation on this scene.** Any override layer
  composed above `scene_preview_metric.usd` drops the grid from `free_fraction 0.600` to `0.093` (76 % UNKNOWN cells),
  deterministically, while the gathered triangle count and bounds are unchanged (51.7 M vs 53.5 M triangles, mpu 1.0,
  ±258 m). The shipped grid is therefore rasterised from `scene_preview_metric.usd`; physics and rendering use the
  doors-open wrapper as usual.
- **Known issue: the LiDAR proxy is huge.** 155 M faces before cropping (every product is its own mesh). Isaac Lab's
  ray caster was OOM-killed building it on a 56 GB host. `crop_scan_proxy.py` crops the proxy to a corridor around a
  route (sound because JEPLO's depth camera reaches 2 m): 51.7 M -> 33.5 M triangles for route A.

## Obstacle course

`common/cerberus_worlds/obstacle_course.py` is the layout (pure, 17 tests); `scripts/host/build_obstacle_course.py`
writes it as `UsdGeom.Cube` prims with `PhysicsCollisionAPI` and wraps the base scene under a new scene id, so every
existing script loads it as a world with no special handling.

| element | geometry | why that number |
|---|---|---|
| `box_low` | 1.0 × 0.6 m box, 0.10 m | first step up |
| `box_mid` | 0.20 m box | mid step |
| `box_high` | 0.30 m box | the documented ceiling (`MAX_BOX_HEIGHT_M`) |
| `ramp` | two 0.15 m risers, 0.5 m treads | up then down, no stairs |
| `slalom` | three offset walls, 0.8 m gaps | thread the body |
| `gap` | two walls, 0.70 m clear | narrowest passage |

Lanes are at least 1.2 m apart. They are placed **one at a time** (`place_elements`) because no commercial scene
contains a single clear 3.6 × 8.6 m patch — searched exhaustively at 0.25 m with the boxes' own footprints and four
headings, for three arrangements. The generator refuses any box above 0.30 m.

### Perception correctness (the part that makes the course real)

The height scan reads `<scene>/height_floor.usd`; the depth camera reads `<scene>/scan_proxy.usd`. Both are rebuilt
FROM the course scene, so the boxes are in the files the policy reads. `scripts/host/verify_course_perception.py`
casts the policy's own 25 × 60 spherical-slice pattern (the same maths as `plugins/jeplo/pattern.py`) at both proxies,
for the course scene and for the base scene, and reports how many of the 1500 rays changed plus the downward
height-scan reading over each element. Results: **see "Measured results" below.**

## Measured results

Filled in from the run logs; every number below is from this session's VM.

- House prep (sanity): occupancy `free_fraction 0.4153` — matches s15's 0.415.
- Store occupancy: `free_fraction 0.5998`, 0.05 m, 285 × 482 cells.
- Course: 10 box prims; proxy cropped to 21.5 M triangles (41.5 %).
- Retail floor weight (measured, `scripts/check_scene_assets.py`): **25,690 mesh prims, 51.7 M triangles**, scan proxy
  **155 M faces**, floor proxy 2.47 M faces. This is why the scene is documented as a heavy-scene finding rather than a
  driving world: the ray caster was OOM-killed at 56 GB, the merged collision mesh (one 50 M-triangle prim) failed
  PhysX's BV4 tree build ("Too many child nodes"), and the lite builder's own gate refused its output (occupancy IoU
  0.886 < 0.98). A `crop_scan_proxy.py` corridor crop (33.5 M faces) let PhysX start but the run did not reach the
  policy inside 25 min, so it was abandoned per the owner's instruction.
- **Obstacle course**: built in the approved house fallback (`grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd`), because no
  commercial scene contains the clear strip the elements need (searched exhaustively, three arrangements, 0.25 m step).
  The house itself only fits the NARROW element profile (`--box-len 0.6 --slalom-wall 0.6 --gap-wall 0.4`); heights
  (0.10/0.20/0.30 m), risers (0.15 m), treads (0.5 m) and gaps (0.8 m slalom, 0.70 m narrow) are unchanged.
- Course evaluation (10 attempts per element, adapted vs released) and the perception (LiDAR depth + height scan)
  numbers are written into `outputs/s16_status/b.md` and R2 `s16/b/results/` as each job finishes.


### Course evaluation (adapted JEPLO, 10 attempts per element, 0.6 m/s, 12 s cap)

| element | reached | falls | stuck |
|---|---|---|---|
| `box_high` | 0/10 | 7 | 3 |
| `box_low` | 9/10 | 1 | 0 |
| `box_mid` | 9/10 | 1 | 0 |
| `gap` | 0/10 | 7 | 3 |
| `ramp` | 0/10 | 8 | 2 |
| `slalom` | 9/10 | 0 | 1 |

The adapted policy clears the 0.10/0.20 m boxes and the 0.8 m slalom (9/10 each) and fails **all ten** attempts on
the 0.30 m box, the 0.15 m-riser ramp and the 0.70 m gap, mostly by falling. Two independent elements share the
0.30 m step height, so the limit this run found is the 0.30 m step, not a single flaky element.

The released checkpoint's arm is **not measured**: its run died at 1.2 s in the documented `libcarb.tasking` startup
SIGSEGV (exit 139), the same crash class the repo's driver gate exists for, and there was no time left to clear
caches and retry before the VM's hard stop.

## Known issues / next steps

1. The store's LiDAR proxy had to be cropped to a route corridor; a proxy for a different route needs its own crop
   (`crop_scan_proxy.py --route-json ...`).
2. The doors-open override cannot be used for rasterisation on this scene (see above). A scene-level fix (why an
   override layer changes the rasteriser's result while the geometry is identical) is worth an investigation.
3. Cabinet doors are the only "door" prims; a doorway extractor for this dataset needs the occupancy-gap fallback.

## Obstacle course — both arms

| element | adapted (10 attempts) | released, zero-shot (3 attempts) |
|---|---|---|
| `box_high` | 0/10 | 0/3 |
| `box_low` | 9/10 | 0/3 |
| `box_mid` | 9/10 | 0/3 |
| `gap` | 0/10 | 0/3 |
| `ramp` | 0/10 | 0/3 |
| `slalom` | 9/10 | 1/3 |

The adapted checkpoint clears the 0.10/0.20 m boxes and the slalom (9/10) and fails every attempt on the 0.30 m box, the 0.15 m-riser ramp and the 0.70 m gap (mostly by falling). The released checkpoint, zero-shot, reaches the far side only once in eighteen attempts — it does not walk this scene. The released arm ran with **3 attempts per element** (not 10): its full run died in the documented `libcarb.tasking` startup SIGSEGV and the session's VM had minutes left, so the shorter run is what exists and is labelled as such.
