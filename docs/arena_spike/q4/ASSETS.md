# Q4 assets: what was built, what is in the files, and how the gate identifies them

Owner: `q4phys`. All paths are relative to the repo root and live under `data/` (gitignored), so this document and the
md5s are the record: the bytes themselves are not committed.

## Table (MEASURED on this laptop, 2026-12-07)

| file | size (bytes) | md5 | source |
|---|---|---|---|
| `data/assets/go2_arx5/go2_arx5.usd` | 7 805 106 | `5ae69bb81abc9d4203b8c13bcc8a2f79` | shipped converter output |
| `data/assets/go2_arx5/go2_arx5_patched.usd` | 13 016 856 | `44b8980a9fe63dfdbc1b4d41f3cf6e87` | patched X5A URDF, `convex_hull` on the fingers (the G0 asset) |
| `data/assets/go2_arx5/go2_arx5_padboxes.usd` | 12 879 180 | `54ff359dc7b03235abf98e22434606e8` | Q3 flat pad boxes, 5 mm (G2 as the plan names it) |
| `data/assets/go2_arx5/go2_arx5_padboxes10.usd` | 12 879 314 | `4c91c7da7077eea9b9bbd9bc5250b325` | Q4 flat pad boxes, 10 mm, split translate/scale authoring |

The 10 mm file is built by:

```
python docs/arena_spike/q4/q4_assets.py --thickness-mm 10 --split-scale \
    --out data/assets/go2_arx5/go2_arx5_padboxes10.usd \
    --json docs/arena_spike/q4/q4_artifact_padboxes10.json
```

## The builder is not byte-reproducible (MEASURED)

Three builds of the 5 mm asset from the same `go2_arx5_patched.usd` and `go2_arx5.urdf` produced three different
md5s (`252e36c1…`, `8a277ce4…`, `a66acf42…`) while the geometry reports and the composed finger state were identical:
the USD crate export numbers the flattened prototypes in a different order each run. Consequences:

* an md5 identifies **which build ran**, it cannot be a reproduction gate;
* the reproduction gate used by `tests/test_phys_assets_usd.py` is semantic (`q4_assets.compare`): the same collider
  set, the same box size and pose, and the same four hull prim states (absent in the built file: the crate export
  drops inactive prims). The rebuilt 5 mm asset passes it against the
  committed file (MEASURED, `test_builder_reproduces_the_5mm_asset_semantically`);
* a numeric md5 table must be regenerated whenever a file is rebuilt; the 5 mm md5 above is the Q3 build and is
  unchanged.

## What is inside the pad-box assets

Both files keep every arm/leg collider and, for `link7`/`link8` only, deactivate the four hull collider prims

```
.../link7/link7_1            .../link8/link8_1
.../link7/colliders/link7_collision
.../link8/colliders/link8_collision
```

and add one flat box per finger whose inner face is the measured pad-face plane
`y = ∓0.021898 m` in the finger frame (from `link7.STL` / `link8.STL`, `artifact_padboxes.json`):

| | 5 mm file | 10 mm file |
|---|---|---|
| box size (x, y, z) | 0.015, 0.005, 0.018328 m | 0.015, 0.010, 0.018328 m |
| link7 box centre (finger frame) | (0.0635, −0.024398, −0.001057) | (0.0635, −0.026898, −0.001057) |
| link7/8 inner face | ∓0.021898 m | ∓0.021898 m (unchanged: the box grows outwards) |
| collider prim | `<link>/colliders/<link>_pad_box` (Cube) | `<link>/colliders/<link>_pad_box/box` (Cube) |
| authoring | translate **and** scale on the Cube | translate on the parent Xform, scale on the Cube |

Inactive prims are not traversed, so in the built file the hull paths do not exist at all; the gate therefore checks
both the active-collider census (`no active non-Cube collider per finger`) and, by absolute path, that no known hull
prim is active.

## Why the 10 mm file uses split authoring

The Isaac Sim 6 `physics-simulation` skill (vendored read-only at
`/home/kevin/Documents/Projects/cerberus-m/docs/ref/isaacsim_skills/physics-simulation/SKILL.md`, section "Static
Colliders with Scale") states that applying a scale op and `CollisionAPI` on the same prim makes PhysX use the wrong
collision bounds, and shows the correct pattern as a parent xform for position plus a child mesh for scale. The 5 mm
Q3 asset authors translate and scale on the same Cube prim; the 10 mm file follows the guidance instead
(`--split-scale`). The composed geometry is identical (same size, same inner face, checked by the gate); only the
prim structure differs.

This is a **structural** difference between G2 (5 mm, single-prim) and the 10 mm variant. If G2 is rerun, the 5 mm
asset should be rebuilt with `--split-scale` so the two differ in thickness only; that would change the 5 mm md5, so
it is logged here rather than done silently.

The guidance is about static colliders; the pad box is a collider of a moving finger body. Whether PhysX actually
mis-sizes the single-prim form on this articulation is NOT VERIFIED here (no Isaac on the laptop). The box-side
read-back records the collider prim structure it loaded, and the per-attempt contact normals will show whether the box
contact happened where the geometry says it should.

## How the gate identifies an asset

`q4_physics.asset_for(spec)` maps the spec to one of the four files (`patched` default, `shipped`, `padboxes` with
`pad_box_thickness_mm` 5 or 10, or an explicit `.usd` path). `q4_physics.verify_physics` checks the basename that the
built env spawned (`env.scene["robot"].cfg.spawn.usd_path`) and the prim's layer, and records the local md5 when the
file is on the machine. A request for a file that does not exist is a failure, not a skip.
