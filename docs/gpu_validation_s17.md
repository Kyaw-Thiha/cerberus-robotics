# GPU validation, session 17 (Track V)

One L40S box (`cerberus-s17-v-gpu`, 1.086559 USD/h), 2026-12-02 03:40:30Z → 06:25Z, driver 580.196.11, Isaac Sim 6.2 /
Isaac Lab 3.0 image `kevinkyawthiha/cerberus-remote-v6:v6-ga`. Everything below was measured on that box; nothing is
inferred from a dry run.

The job had three parts: validate the scene compiler's loader fix (`b7f72bb`) on three complete scenes, run Track P's
physics drop test on two scenes, and check the restaurant's stand pose. The results are **not what the brief expected**,
and the reason matters more than the pass counts:

| item | verdict |
|---|---|
| 1. loader on 3 scenes | **loads and renders, but no scene passes**: the home is fully desaturated and its robot falls 78 m; the restaurant and office render a nearly empty room; `lidar_ok` is measurable on one scene only and is false |
| 2. physics drop test | **not measured**: the harness's numbers are self-refuting (heights in scene centimetres, 2 s of settle changing nothing by 1e-12, no PhysX cook, teleport ineffective) |
| 3. restaurant stand pose | **confirmed**: surface 0.648 m / 0.356 × 0.912 m and 18 on surface / 10 in reach, all reproduced from geometry; the pose is physically clear but sits inside the planner's 0.25 m inflation band |

## Item 1 — the loader

Scenes (from the catalogue's measured state; the brief's `MV4AFHQK...` home is *incomplete* in the catalogue, so the
complete home `MV7J6NIK...DQ8` was used):

| scene | type | triangles | first frame | guide still | `lidar_ok` | hits |
|---|---|---|---|---|---|---|
| `MV7J6NIKTKJZ2AABAAAAADQ8_usd` | home | 20.8 M | 149 s | renders the room, **grey_share 1.0** | false | 0 / 1500 |
| `MWF4WLIKTIFZIAABAAAAAEI8_usd` | restaurant | 5.85 M | 62 s | renders floor + one wall, **grey_share 1.0** | not run (see fault 7) | - |
| `MVSYCXYKTKJ66AABAAAAADI8_usd` | office | 17.8 M | 58 s | renders, **grey_share 1.0** | not run (see fault 7) | - |

All three reach a physics step and write stills, so the loader itself works: the package's `collision_proxy.usd` becomes
the terrain, `render_layer.usd` the visual layer, and the stills are produced. What fails is the *content*:

* **Everything renders grey** (`grey_share` = 1.0 on every still: every pixel has max-min < 0.02). The home still shows
  the furniture, bed, shelves and a washing machine in correct geometry but with no colour: the materials stage's MDL →
  `UsdPreviewSurface` rewrite carries no texture bindings for these scenes.
* **The restaurant's render layer points at a file the release does not ship.** Its `render_layer.usd` has exactly one
  dependency, `../../../../../../../data/scenes/grscenes/commercial/scenes/MWF4..._usd/scene_preview_metric.usd`. The
  extracted commercial scene folder contains `start_result_{raw,navigation,interaction}.usd` and **no
  `scene_preview_metric.usd`**, so the reference resolves to nothing and the room is empty (floor + one wall). The home
  folder has no preview file either.
* **The A/B cannot answer the camera question.** E's test compares the grey-pixel share with the proxies shipped
  (`purpose=guide`) against the same still with the file rewritten to `purpose=default`. The flip did run (the log says
  `forced purpose=default on .../lidar_proxy.usd`), and the two stills are **pixel-identical** (mean |diff| = 0.000 on
  all four views). That is expected once the render is desaturated: the proxy material and the room material are the same
  grey. The check needs a different signal (a proxy deleted from the package, or a colour render), not a grey-share
  difference.
* **The home's collision proxy makes the spawn a fall.** Smoke: `loaded_ok true`, `standing_ok false`, root z **-78.11 m**
  after 200 steps, 0 of 1,500 rays finite. Measured in the package: `/CollisionProxy/box_00000` is an **80.8 m² box from
  z = 0.00 to 0.80 m** covering the house footprint, and the package's own spawn candidate (-3.42, 1.07) is inside it, so
  PhysX ejects the robot downward. The restaurant's proxy is sane in the same check (347 boxes, largest 2.0 m²,
  z 0.03–0.39), so this is a scene-specific proxy defect, not the format.

## Item 2 — the physics drop test

P's `drop_test.py` was run on the interaction variant plus the assigned-mass overlay, for the home `MWAX5JYK...CA8` and
the restaurant `MWF4...AEI8`. It produced tables; **none of them is a measurement**, and the table proves it:

```
phase | category | pass | start_z  | final_z  | speed | teleport_ok | signal
settle | pan      | True | 98.05312 | 98.05312 | None  | -           | rest
settle | pot      | True | 91.68499 | 91.68499 | None  | -           | rest
drop   | cup      | False| 109.9659 | 109.9659 | None  | False       | restored
```

* `start_z` 81–110 **in scene units**: the stage is authored at `metersPerUnit = 0.01`, and the test reads raw USD
  transforms, so these are centimetres, not metres.
* every settle value is **identical to the last digit** after 120 steps: PhysX does not write poses back into this stage,
  so the test measured USD, not the simulator (`state_sources: ["usd"]`).
* `speed` is `None` for every row: the velocity attribute is never authored, which is why the original code's `0.0`
  default made the rest test unfailable.
* the teleport "succeeded" in USD and the object did not return (pot, pan: `final_z = start + 0.20` exactly), or reverted
  (the rest): neither is a physics result.
* **cook time 0.75 s to the first step, 0.03 s for the step itself** — PhysX did not cook the scene's 375 colliders or
  129 bodies. A real cook on a scene this size is minutes (session 17 measured 7:55 on 13 M triangles).

Two hypotheses were tested before this was labelled:

1. **units** — confirmed from the stage's own `metersPerUnit` and the 81–110 values.
2. **state source** — the image exposes `isaacsim.core.prims`, `omni.isaac.core.prims` and `omni.physx` only *inside* a
   running Kit app, not to a plain import (`ModuleNotFoundError` for all three in the container). The test's simulator
   path therefore degrades to USD, and USD is not updated here.

What would make it a measurement: drive the bodies through Isaac Lab's own physics view (an `InteractiveScene` with the
overlay as a spawnable layer) and read poses from it, apply the stage's `metersPerUnit`, and refuse to report a row whose
state source is USD. That is a harness change, not a parameter.

**Fourth box: the harness was proved, and the bodies were counted.** With the working recipe (purge 570 including
`nvidia-persistenced` → install the `nvidia-driver-580` metapackage + `libnvidia-extra-580` → `ldconfig` → **reboot**),
containers see the L40 (`GATE_TRUE NVIDIA L40`), the cube free-fall proof passes at **0.31 % error** against
`(-v0)t + ½gt²` over 0.30 s, and the restaurant stage reports **129 `RigidBodyAPI` prims (0 instance proxies) and 375
`CollisionAPI` prims** in USD while `create_rigid_body_view` logs *"Pattern '/Root/Meshes/Furnitures/\*/\*' did not
match any rigid bodies"* — a pattern one level too shallow for bodies that sit on `…/*/*/Instance`, so the tensor view's
empty result is **not** evidence that PhysX failed to parse them; the corrected-pattern test is the next step. Cooking those 375 convex decompositions takes **more than 200 s** before the first
simulated frame (the compiled package reaches a first frame in 62 s with its box proxy). The drop test therefore has no
subject on the shipped variant: it is a loader-path result, not an object-behaviour result.

**Second session, five backends.** The harness was rebuilt to read PhysX directly and the search ended at an API wall
that is worth recording, because it is where a re-run should start:

| backend | measured outcome |
|---|---|
| `isaacsim.core.prims.RigidPrim` | module does not exist on this image, even after `isaacsim.core.prims` is enabled |
| `omni.isaac.core.prims` | same: `ModuleNotFoundError` |
| `omni.physics.tensors.create_simulation_view("numpy")` | `Failed to get a valid attached USD stage id from PhysX simulation` — the stage is opened after the app starts, and the wrapper has no `UsdPhysics.Scene` (`existing physics scenes: []`) |
| `isaaclab.assets.RigidObject(spawn=None)` | constructs; `.data` needs a second `sim.reset()`; then PhysX refuses the body: `Failed to create rigid body at /Root/Meshes/Furnitures/cup/..._0/Instance` |
| PhysX → USD write-back (`--backend usd`) | same silent exit; with file logging in place the run ends before a row |

Every run now writes `progress.txt`, `error.txt` and (once rows exist) `drop_test.txt/json` into the mounted output
directory and flushes after each line — the fix the coordinator asked for, and the only reason the last three failures
are diagnosis rather than guesswork. The evidence is in `s17/v/drop_evidence/`.

What would make it work: open the interaction USD as the app's **startup** stage (so PhysX attaches and the tensor view
gets a stage id), or let an `InteractiveScene` own the pickable bodies instead of binding a view to bodies the dataset
authored. Units (`metersPerUnit 0.01`), the multi-body skip rule, teleport verification and the refusal to print
USD-only numbers are already in the harness.

The restaurant run never got that far: the **interaction variant fails to load on this box**. Three launches under the
supervisor: attempt 1 SIGKILLed at the 120 s window after Kit crashed at 264 ms (crash dump written), attempt 2 exited 1
after 16 s ("There was an error running python"), attempt 3 SIGKILLed at the 120 s window. The bundle for each is in
`s17/v/crash/drop_rest/`. The restaurant's *compiled* package still renders stills (item 1), so the failure is specific to
opening the raw interaction stage (8,573 prims, 3,198 meshes, 375 colliders), not to the scene's assets being absent: the
same tree composes fine under `usd-core` (the stand-pose geometry check measured all 102 pickables and the support
surface from it).

The mass anomalies P flagged were fed in explicitly (`--extra-prim`): a 3.1 g bottle
(`.../bottle/model_b353b28f...`), keyboards clamped from 10.5 and 26.7 kg (`.../keyboard/model_fe66858...`,
`.../keyboard/model_b2d9f63b...`), and the 4.4 kg lamp (`.../lamp/model_4cc924ee...`, present as the only lamp in the home
sample). **No statement can be made about what the simulator did with them**, because the simulator was not observed.

## Item 3 — the restaurant stand pose

Verified independently from geometry (`scripts/host/s17v_stand_pose.py`), not from P's recorded numbers:

| claim | P's value | measured |
|---|---|---|
| support top | 0.648 m | **0.648 m** (delta 0.0) |
| support extent | 0.356 × 0.912 m | **0.356 × 0.912 m**, area 0.3244 m² |
| pickables on the surface | 18 | **18 of 102** measured |
| pickables in reach | 10 | **10**, all 10 of the recipe's own list |
| stand pose collision-free | yes | **physically clear, planner-infeasible**: 112/112 footprint samples free on the raw grid, no collision box within 0.054 m, but only 28/112 free on the inflated grid and `is_free(x, y, inflated=True)` is **false** at the pose |

The scene is `MWF4...AEI8` with the interaction variant and the assigned-mass overlay; the arm is stowed in the embodiment
the loader builds. No grasp was attempted (out of scope).

## Faults found and fixed in the shared tooling (each was blocking)

| file | fault | fix |
|---|---|---|
| `scripts/host/s17e_gpu_validate.sh` | calls `python` | `python3` shim on the box |
| same | smoke gets `--package $(basename)` | pass the container path `pkg_c` |
| same | purpose flip on the container's system python (no `pxr`) | `/isaac-sim/python.sh` |
| same | stills written to `/workspace/stills_*`, outside the mount | write under `/workspace/cerberus-data/` |
| same | a Kit startup segfault counted as a scene verdict | every start now runs under `s17v_kit_run.py` (120 s window, 3 launches, crash bundle) |
| `scripts/host/vm_container.sh` | `onnx`-era path only; no `libnvidia-gl` on the host | host package install (see the provisioning note below) |
| `common/cerberus_worlds/physics/drop_test.py` | velocity from USD, teleport via USD, no anomaly selection, no cook timing | simulator state where available (reported `null` when not), verified teleport, `--extra-prim`, open→first-step timing, progress lines |
| publishing | `occupancy.meta.yaml` is not in the publish set | restaurant and office packages cannot run `compiler_smoke` at all ("has no occupancy.meta.yaml") while `CompiledScene.complete` calls them complete |
| `render_layer.usd` | not relocatable (escapes to `/data/scenes/...`) | `/data/scenes/...` materialised on the box to render at all |

## Provisioning note (cost real box time)

The checklist's `nvidia-570*` purge misses `libnvidia-extra-570`, which owns
`/usr/lib/x86_64-linux-gnu/gbm/nvidia-drm_gbm.so`; that file then blocks `libnvidia-gl-580`, leaving a working kernel
module (`nvidia-smi` fine) but **no Vulkan ICD** (`vkCreateInstance failed. Vulkan 1.1 is not supported`). Purge
`libnvidia-extra-570` explicitly, then install `libnvidia-gl-580 libnvidia-extra-580`. Also: a `systemd-run
--on-active` timer plus a `Persistent=true` calendar unit fired within minutes and rebooted the box mid-install (a
persistent timer with no stamp file fires immediately); use a plain transient `--on-calendar`.

Two files that the loader needs are gitignored and must be copied: `data/assets/go2_arx5/go2_arx5.usd` (+ `.convert.json`)
and `policy/locomotion/checkpoints/go2_locomotion_ga_v1_candidate.pt`.
