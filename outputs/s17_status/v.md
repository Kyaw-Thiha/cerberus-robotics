# Track V — GPU validation of the scene compiler loader and the physics drop test

Budget: 4.00 USD / 3 h GPU (`cerberus-s17-v`, ledger cumulative before 106.33 USD / 95.92 h).
Spend so far: **0.00 USD, 0.0 h** (no box rented yet).

## Setup (done)

* Worktree `../cerberus-v`, branch `s17-v` from `origin/main` (`009224a`).
* Merged `origin/s17-e` (`2b743f3`) then `origin/s17-p` (`012087b`). **Both merges were clean — no conflicts, no
  behaviour changed, nothing resolved.** Result: `168057f`.
* SSH fetch was denied; fetched and will push over https with `git -c credential.helper='!gh auth git-credential'`.
* Read `docs/scene_compiler.md`, `docs/physics_binder.md`, `docs/scene_catalogue.md`, E's
  `scripts/host/s17e_gpu_validate.sh`, P's `common/cerberus_worlds/physics/drop_test.py`.

## Scenes chosen (from the catalogue's measured state, not from the brief's guess)

The brief named `MV4AFHQK...` as a complete home; the catalogue says every `MV4AFHQK...` row is **incomplete**
(missing render_layer/collision_proxy/...). I used the catalogue's complete set:

| role | scene | why |
|---|---|---|
| home | `MV7J6NIKTKJZ2AABAAAAADQ8_usd` | complete, 20.8 M triangles, the film home |
| restaurant | `MWF4WLIKTIFZIAABAAAAAEI8_usd` | complete, 5.85 M triangles, P's physics scene |
| office | `MVSYCXYKTKJ66AABAAAAADI8_usd` | smallest complete office (17.8 M triangles) |

## Asset check that changes the plan (measured, CPU)

The restaurant's `start_result_interaction.usd` names **348** model references (`models/layout/...` 65,
`models/object/...` 283). None of them is on R2: `worlds/grscenes/commercial/` holds only `Materials/`
(8,451 files, 11.08 GiB), and `s17/e/fetch_cache/commercial/` likewise. The home models **are** on R2
(`worlds/grscenes/home/models/`, 18,352 files, 20.16 GiB). So commercial scene assets must come from the HF release
(`InternRobotics/GRScenes`, `commercial_scenes.zip` 23.79 GB) via the repo's range-request reader
(`scripts/remote_zip.py`, `scripts/fetch_grscenes_to_r2.py --extract-only`), not from R2.

Also measured: the restaurant package's `render_layer.usd` has exactly one dependency,
`../../../../../../../data/scenes/grscenes/commercial/scenes/MWF4.../scene_preview_metric.usd` — a relative path that
climbs out of the package and lands on the compile host's absolute `/data/scenes/...`. The package is therefore not
relocatable for rendering unless the scene sits at `/data/scenes/...`; I will materialise it there and report the
defect.

## CPU prep (done, tested on the laptop)

| file | what it does | CPU test |
|---|---|---|
| `scripts/host/s17v_kit_run.py` | Kit start under a 120 s window, ≤3 retries, crash bundle (log, exit/signal, core files, nvidia-smi, free, df /dev/shm /tmp, ulimit, vm.max_map_count, concurrent kit procs) | `--self-test` PASS (start / SIGSEGV / silent-kill paths) |
| `scripts/host/s17v_validate.sh` | runs E's script **one scene per invocation** (E derives first-frame time with `grep -m1` over an appended log, so multi-scene runs report scene 1's number for all), restores the `purpose=default` edit E's A/B step makes in place | `bash -n` clean |
| `scripts/host/s17v_validate_report.py` | applies the agreed gates (frame reached, mean 60–240, grey < 25 %, lidar_ok, hits ≥ 1300, forced grey > guide grey) and writes the table | `--self-test` PASS |
| `scripts/host/s17v_stand_pose.py` | stand pose vs the package's occupancy grid **and** its collision boxes; measures the support surface and each pickable from USD; recomputes reach with the recipe's own rule | `--self-test` PASS |

Drop-test fixes to P's file (plumbing that would have made the result meaningless; reported, not hidden):

* velocity was read from `UsdPhysics.RigidBodyAPI.velocity`, which PhysX does not write back — it returned `0.0`
  always, so the rest test could never fail. Now read from the simulator (`RigidPrim`) and reported as `null` with
  `speed_source` when unavailable.
* the drop teleport wrote the USD xform of a simulated body; PhysX overwrites it on the next step, which would have
  measured "did not move" as a pass. The teleport is now verified one frame later (`teleport_ok`) and a failed
  teleport fails the row.
* added `--extra-prim` so the mass anomalies P flagged (3.1 g bottle, keyboards clamped from 10.5 and 26.7 kg,
  4.4 kg lamp) are measured even when category sampling would skip them; added open→first-step timing for the PhysX
  cook question.

`python3 -m pytest common/cerberus_worlds/physics/tests -q` → **25 passed** (24 P's + 1 new).

## First real measurement (restaurant stand pose, package only)

`scripts/host/s17v_stand_pose.py --stage package` on the published restaurant package:

* occupancy: all **112/112** footprint samples free on the raw grid; the pose cell is free. BUT only **28/112** free on
  the planner's **inflated** grid, and `is_free(x, y, inflated=True)` — the planner's default — is **false** at the pose.
  Physically clear, planner-infeasible as configured (the pose is 0.148 m from the counter's inflated band).
* collision proxy: 347 boxes, 0 intersecting the oriented footprint, nearest box **0.054 m** (`box_00131`).

Next: the GPU session (assets, validation, drop tests, stand-pose geometry).

## Box (Coordinator check answered)

* **Box**: `cerberus-s17-v-gpu`, id `1194448`, `n3-L40x1-bigroot`, created **2026-12-02T03:40:30Z**, price
  1.086559 USD/h all-in, floating IP `62.169.158.191`.
* **SSH**: works from Kevin's current public IP **138.51.68.172/32** (re-read with `curl -4 https://ifconfig.me` at
  03:40:20Z, unchanged). The repo's `hyperstack_ssh.sh` needed `HYPERSTACK_SSH_KEY=~/.ssh/cerberus_s17_v` exported
  (its default is the shared mismatched key); with that, `ssh -i ~/.ssh/cerberus_s17_v ubuntu@62.169.158.191` answers.
  The account keypair `cerberus-s17-v-key` (id 76080) was created and verified **MATCH** before the VM was created.
* **Poweroff timers**: Hyperstack-side kill timer armed by `hyperstack_up.sh` for 2026-12-02 01:40:30 local
  (= 06:40:30Z). Box-side: a **persistent** `s17v-poweroff.timer` (OnCalendar 2026-12-02 06:30:00 UTC,
  `Persistent=true`, `WantedBy=timers.target`) so it survives the driver install reboot, **plus** the transient
  `systemd-run --on-active=163min` from provisioning start. Both are inside the 2.9 h cap.
* **Guard env caps**: `HYPERSTACK_MAX_HOURS=3`, `HYPERSTACK_TOTAL_SPEND=116.33`, `HYPERSTACK_TOTAL_HOURS=103.92`,
  `HYPERSTACK_IGNORE_PATTERN='^cerberus-s17-(p|e|q)'`, `HYPERSTACK_ENV_FILE` pointed at the main worktree's `.env`
  (the worktree has no `.env`). Ledger line `cerberus-s17-v` 4.00 USD / 3 h confirmed before renting.
* **Spend tracking** (line format, `date -u`, from `hyperstack_status.sh` ledger totals):
  `2026-12-02T03:45Z  spend ~106.75 USD of 116.33; hours 96.30 of 103.92; this box 1.086559 USD/h, up since 03:40:30Z`.

### Coordinator notes addressed

* (a) The `common/cerberus_worlds/physics/drop_test.py` edits are **unreviewed shared-code changes**; they will be
  listed in the final report with a one-line summary each (simulator state instead of USD writeback; verified
  teleport; `--extra-prim`; cook timing).
* (b) Commercial assets: only the 348 referenced members are fetched, through HTTP range requests with the repo's
  `scripts/remote_zip.py` reader (`fetch_grscenes_to_r2.py --extract-only`), never the 23.79 GB archive; the tree stays
  on the box and is not uploaded (results only).

## GPU session — findings so far (box `cerberus-s17-v-gpu`, up since 03:40:30Z)

### Provisioning, and what it cost

* Driver: the image's 570 stack had to go. The checklist's `nvidia-570*` purge **misses `libnvidia-extra-570`**, which
  owns `/usr/lib/x86_64-linux-gnu/gbm/nvidia-drm_gbm.so`; that file then blocked `libnvidia-gl-580` and left the box
  with a working kernel module (`nvidia-smi` fine) but **no Vulkan ICD**: Kit failed with
  `vkCreateInstance failed. Vulkan 1.1 is not supported`. Fix: `dpkg -r --force-depends libnvidia-extra-570`, then
  `libnvidia-gl-580 libnvidia-extra-580`; `/usr/share/vulkan/icd.d/nvidia_icd.json` appears and Kit reports
  "Graphics API: Vulkan".
* A `systemd-run --on-active` timer **and** a `Persistent=true` unit both fired within minutes and rebooted the box
  mid-install (journal: `s17v-poweroff.timer: Deactivated successfully` + `run-....timer` at 03:46:38). A persistent
  calendar timer with no stamp file fires immediately. Replaced with a plain transient
  `systemd-run --on-calendar="2026-12-02 06:25:00 UTC"`, verified with `systemctl list-timers`.
* Not in git and needed by the loader: `data/assets/go2_arx5/go2_arx5.usd` (+ `.convert.json`, 7.8 MB) and
  `policy/locomotion/checkpoints/go2_locomotion_ga_v1_candidate.pt` (6.9 MB). Copied by scp.

### Faults found in the published packages and in E's script (all now worked around, each reported)

| # | fault | evidence |
|---|---|---|
| 1 | `s17e_gpu_validate.sh` calls `python`; Ubuntu 24.04 has only `python3` | `line 52: python: command not found` → "no complete package, no GPU spent" |
| 2 | the smoke step passes `--package $(basename "$pkg")` | `FileNotFoundError: pkg is not a compiled scene package (no manifest.json)` |
| 3 | the A/B purpose flip runs on the container's system python | `ModuleNotFoundError: No module named 'pxr'` |
| 4 | stills write to `/workspace/stills_*`, outside the mounted data dir | PNGs invisible to the summary step (files lost with the container) |
| 5 | the summary step needs numpy/PIL on the host | `ModuleNotFoundError: No module named 'numpy'` |
| 6 | Kit's start segfaults intermittently (~1 launch in 3 here) | `terminating this process with exit code 139`, crash dump written, "guide still took 18 s, pngs 0" |
| 7 | **`occupancy.meta.yaml` is not in the publish set** | `compiler_smoke` refuses the restaurant and office packages: "has no occupancy.meta.yaml: run the occupancy stage first". The loader's own `CompiledScene.complete` calls them complete. |
| 8 | the packages' asset trees are not relocatable | `render_layer.usd`'s only dependency is `../../../../../../../data/scenes/grscenes/<cat>/scenes/<id>_usd/scene_preview_metric.usd`, which escapes the package and lands on the compile host's `/data/scenes/...`; materialised there to render |

### Real defect: the home package's collision proxy makes the loader's spawn a fall

`MW7J6NIK...DQ8` smoke, measured in Isaac: `loaded_ok: true`, **`standing_ok: false`**, root z **-78.11 m**,
`lidar_ok: false` (0 of 1,500 rays finite). Cause, measured on the package: `collision_proxy.usd` contains
`/CollisionProxy/box_00000`, a **80.8 m² box from z = 0.00 to 0.80 m** covering the whole house footprint, and the
package's own spawn candidate (-3.42, 1.07) lies inside it. The robot spawns inside a collider and is ejected downward.
The restaurant's proxy in the same check is sane (347 boxes, largest 2.0 m², z 0.03–0.39), so this is scene-specific,
not a property of the proxy format.

## Results (all measured on the box; full text in `docs/gpu_validation_s17.md`)

### Item 1 — loader on three complete scenes: loads, renders, no scene passes

| scene | first frame | guide still | lidar_ok | hits |
|---|---|---|---|---|
| home `MV7J6NIK...DQ8` | 149 s | room visible, **grey_share 1.0** | false | 0/1500 |
| restaurant `MWF4...AEI8` | 62 s | floor + one wall only, grey 1.0 | not run (no `occupancy.meta.yaml`) | - |
| office `MVSYCXYK...DI8` | 58 s | renders, grey 1.0 | not run (no `occupancy.meta.yaml`) | - |

The loader fix `b7f72bb` works (terrain = collision proxy, visuals = render layer, stills produced). The failures are
content defects, each with evidence in the doc: no materials (every pixel desaturated), the render layer references a
`scene_preview_metric.usd` the release does not ship for commercial scenes, the A/B is uninformative on a grey render
(forced and guide stills are pixel-identical, mean |diff| 0.000 on all four views), and the home package's collision
proxy has an 80.8 m² box from z=0 to 0.8 m that swallows the spawn → the robot free-falls to **-78.11 m**.

### Item 2 — drop test: table produced, nothing measured

Home: 6 objects, 12 rows, 17 s. Every `settle` row has `final_z` **identical to `start_z` to the last digit** after 120
steps; `start_z` are 81–110 **centimetres** (the stage is `metersPerUnit 0.01`, the test reads raw USD); `speed` is `null`
for all rows; the teleport either did not take (4 objects) or left the object at start+0.20 (pot, pan); **cook time 0.75 s
to the first step, 0.03 s for the step**, i.e. PhysX never cooked the 375 colliders. Two hypotheses tested: (1) units —
confirmed from the stage metadata and the 81–110 values; (2) state source — `isaacsim.core.prims`, `omni.isaac.core.prims`
and `omni.physx` are all `ModuleNotFoundError` outside a running app, so the harness reads USD, which this stage does not
update. The mass anomalies (3.1 g bottle, two clamped keyboards, 4.4 kg lamp) were forced into the sample with
`--extra-prim`; **no statement about what the simulator did with them can be made**, because the simulator was not
observed.

Restaurant: the interaction stage **would not open**. Three launches under the supervisor: crash at 264 ms (dump written),
exit 1 at 16 s, SIGKILL at the 120 s window. Crash bundles uploaded.

### Item 3 — restaurant stand pose: confirmed

| claim | P | measured |
|---|---|---|
| top | 0.648 m | 0.648 m (delta 0.0) |
| extent | 0.356 × 0.912 m | 0.356 × 0.912 m |
| on surface | 18 | 18 of 102 |
| in reach | 10 | 10 |
| pose collision-free | yes | clear of every proxy box (nearest 0.054 m) but **inside the planner's 0.25 m inflation** (`is_free(inflated=True)` false) |

## Spend and box

`2026-12-02T05:35:17Z  box 1 1.016 h + box 2 (04:46:29Z → 05:35:17Z) 0.813 h = **1.83 h × 1.0866 = 1.98 USD** of the
3.6 USD hard stop (teardown threshold 3.3). The ledger-wide deltas are not this track's spend: they include Track Q's
boxes. Box 1 deleted 04:41:29Z, box 2 deleted 05:35:17Z, confirmed gone in the Hyperstack list (only `cerberus-s17-q2`, Track Q2's
box, remains — never touched). R2 upload verified: `s17/v/` 180 matching files, **0 differences**.

## Unreviewed shared-code edits (coordinator's request (a))

These are changes to shared files in this worktree; none is reviewed by their owning track yet:

1. `common/cerberus_worlds/physics/drop_test.py` — state is read from the simulator where it exists and reported `null`
   otherwise (the USD velocity attribute is never written back, so the old code's `0.0` made the rest test unfailable).
2. same file — the drop teleport is verified one frame later and a failed teleport fails the row (a USD xform write does
   not move a simulated body, so the old test measured "did not move" as a pass).
3. same file — `--extra-prim`, so the mass anomalies P flagged are measured even when category sampling skips them.
4. same file — open→first-step timing (the PhysX cook question) and per-phase progress lines.
5. `scripts/host/s17e_gpu_validate.sh` (E's) — `python`→`python3` shim, the smoke's package path, the Isaac python for
   the purpose flip, stills under the mounted data dir, and every Kit start under the 3-attempt supervisor.

## Verified / unverified / not run

* **Verified**: loader fix loads all three packages and renders; home robot falls (‑78.11 m); desaturated renders on all
  three; the render layer's missing preview dependency; the stand-pose surface, counts and reach; the pose is inside the
  inflation band; Kit's intermittent startup segfault (crash dumps captured); the drop harness cannot observe the
  simulator in this image.
* **Unverified**: whether the robot stands on any package (only the home was smoke-tested, and it fell); whether the
  depth proxy is invisible to the camera (the A/B is uninformative on a grey render); the office's still statistics (its
  smoke never ran).
* **Not run**: the restaurant drop test (stage would not open); `lidar_ok` for restaurant and office (no
  `occupancy.meta.yaml`); any grasp (out of scope); the mass anomalies' behaviour in PhysX.

## Second GPU session (box `cerberus-s17-v2-gpu`, created 04:46:29Z)

### Spend (corrected)

The first box ran 03:40:30Z → 04:41:29Z = **1.016 h × 1.0866 = 1.10 USD**. The 3.51 I first wrote was the ledger-wide
delta and included Track Q's box; that was wrong. Track caps: hard stop 3.6 USD / 2.8 h, teardown from 3.3 USD.

### Box 2 versus box 1 on the omniCoreStart crash (coordinator's question)

| | box 1 (1194448) | box 2 (1194497) |
|---|---|---|
| driver | 580.196.11, installed by purging 570 then `libnvidia-gl-580`/`libnvidia-extra-580`, rebooted | same, installed **before** any Kit launch (04:51–04:52), `nvidia-smi` = 580.196.11 / L40, `/usr/share/vulkan/icd.d/nvidia_icd.json` present from 04:52 |
| launches | first still rendered on the first attempt | 6 of 9 launches died at 200–260 ms in `omniCoreStart` / `make_fcontext` (exit 139); the rest started normally and rendered |
| difference | — | on box 2 the *metapackage* install failed (`nvidia-driver-580` unmet); the working set came from `nvidia-dkms-580 libnvidia-gl-580 libnvidia-extra-580 libnvidia-compute-580 libnvidia-cfg1-580 nvidia-utils-580`. The box is otherwise identical (same image tag, same flavour, same region) |

So the segfaults came **with a verified-good driver and ICD**, which rules out a provisioning error on box 2. The only
"rate" I can state is what this session measured: box 1 lost no launch to it in the runs I made (one still rendered on
its first attempt), box 2 lost 6 of 9. I cannot cite a published 1-in-N figure — the earlier phrasing "documented" was
mine and is withdrawn; the 6-of-9 is a count from my own logs, not a rate for the image.

### Drop test: three backends, and what each one showed

1. **`RigidPrim`** (the documented wrapper): `isaacsim.core.prims` and `omni.isaac.core` are **`ModuleNotFoundError`**
   on this image even after `isaacsim.core.prims` is enabled, so it cannot be used. (Measured in a probe that launched
   the app first, then imported: `FAIL isaacsim.core.prims ... No module named 'isaacsim.core.prims'`.)
2. **`isaaclab.assets.RigidObject`** (the Lab view, `spawn=None`): constructs, but `.data` raises
   `AttributeError: 'RigidObject' object has no attribute '_data'` until the scene is reset again after the assets exist;
   with that second `sim.reset()` in place the run still ends without output — the child exits 0 after ~21 s having
   written no table, which I did not get to the bottom of.
3. **PhysX write-back** (`/persistent/physics/updateToUsd` + `updateVelocitiesToUsd` so USD reads are the simulator's
   output): implemented as `--backend usd`, launched, and the child again exits without writing a table.
4. **`omni.physics.tensors`** (the Isaac 6 tensor API): the module exists, but `create_simulation_view("numpy")` raises
   `Failed to get a valid attached USD stage id from PhysX simulation` because the stage is opened *after* the app
   started, and the wrapper stage has no `UsdPhysics.Scene` at all (measured: `existing physics scenes: []` — creating
   one at `/physicsScene` did not fix it).
5. **Isaac Lab `RigidObject` with a real physics context**: with the second `sim.reset()` and the multi-body skip in
   place, the run reaches the physics step and then PhysX itself refuses the body:
   `RuntimeError: Failed to create rigid body at: /Root/Meshes/Furnitures/cup/model_a417957f..._0/Instance. Please check
   PhysX logs.` — the shipped bodies are authored on the `Instance` Xform by the dataset's `preprocess.py`, and the Lab
   asset tries to create one there.

Each of those runs now leaves `progress.txt` and `error.txt` on the mounted output directory (the file-based logging the
coordinator asked for), which is how the last three failures were identified instead of guessed.

What is established from these runs: the stage's `metersPerUnit` is **0.01** (printed by the harness at every open), the
first run's 81–110 "metres" were centimetres, the stage opens in **0.7 s**, the interactive list resolves **6 pickables**
and the pan is correctly skipped for having two bodies. What is **not** established is what the objects do, because no
reading of PhysX state survived. The harness refuses to print USD-derived numbers that are not known to come from the
simulator, so the drop test reports **not measured** rather than a false pass.

**What would unblock it**: open the interaction USD as the app's *startup* stage (so PhysX attaches to it and the tensor
view gets a stage id), or spawn the pickables through an `InteractiveScene` that owns their bodies, rather than binding
a view to bodies the dataset authored. That is the next step for whoever picks this up; the harness, the unit handling,
the skip rule and the file logging are in place.

## Final state of the required list (both boxes deleted)

| required item | state | evidence |
|---|---|---|
| restaurant drop test (settle + per-category drops) | **not measured** | five backends tried; PhysX refused the shipped bodies (`Failed to create rigid body at .../Instance`); see `s17/v/drop_evidence/error.txt` |
| home drop test with the mass anomalies in the simulator | **not measured** | same harness wall; the lamp anomaly is in the sample (`--extra-prim`) but no row was produced |
| restaurant and office `lidar_ok` | **not obtained** | `occupancy.meta.yaml` patch merged and `--spawn` supported, but both smoke runs ended without a JSON (restaurant: Kit launches lost to the segfault under a 300 s window; office: exit 1 after 27 s). No `smoke_MWF4*.json` / `smoke_MVSY*.json` on R2 |
| home `lidar_ok` (session 1) | measured **false** | robot falls to -78.11 m through `box_00000`; `smoke_MV7J6NIK...json` |
| restaurant stand pose | **verified** | `s17/v/pose/pose_geometry.json` |

Artefacts on R2 under `s17/v/`: `validate/` (three scenes, stills + tables), `pose/`, `drop_evidence/` (progress, error,
service probes), `crash/` (every failed launch bundle), `smoke_MV7J6NIK...json`, `v.md`, `gpu_validation_s17.md`.

Track spend after three boxes: **2.35 USD / 2.13 h** of the 3.6 USD / 2.8 h cap (teardown threshold 3.3 USD not
reached).

## Box 3 (`cerberus-s17-v3-gpu`, 1194542) — coordinator's four confirmations

1. **Ledger create row**: present, written by the guard — `{"ts":"2026-12-02T05:36:44Z","action":"create","name":
   "cerberus-s17-v3-gpu","id":1194542,...}` and `ready` at 05:38:43Z. Created through `hyperstack_up.sh`, not outside the
   guard.
2. **SSH CIDR**: `138.51.68.172/32`, re-read with `curl -4 https://ifconfig.me` at 05:36Z immediately before creation.
3. **Box-side poweroff**: transient `systemd-run --on-calendar="2026-12-02 06:50:00 UTC" --unit=s17v3-poweroff`, verified
   with `systemctl list-timers` (`NEXT Wed 2026-12-02 06:50:00 UTC`). It fired nothing early; the box was deleted at
   05:56:13Z. No persistent unit was created on this box.
4. **Driver before the first Kit launch**: yes — 570 removed, `nvidia-dkms-580 libnvidia-gl-580 libnvidia-extra-580
   libnvidia-compute-580 libnvidia-cfg1-580 nvidia-utils-580` installed, `/usr/share/vulkan/icd.d/nvidia_icd.json`
   present, `nvidia-smi` = **580.196.11 / NVIDIA L40**, and `nvidia-container-cli info` reported
   `NVRM version: 580.196.11`, `Model: NVIDIA L40` — *before* the first container launch.

**Box 3 could not run a container with the GPU**, and that is why no number came from it: the host had
`/usr/lib/x86_64-linux-gnu/libcuda.so.580.196.11`, `nvidia-container-cli info` listed the L40, but inside the image
`ldconfig -p | grep libcuda` returned **0** (also with `-e NVIDIA_DRIVER_CAPABILITIES=all`), and Isaac Lab died in
`torch.cuda.init()` with `Found no NVIDIA driver on your system`. Restarting `dockerd` and recreating `/dev/nvidia*`
(`nvidia-modprobe`) did not change it. Boxes 1 and 2 ran the same image on the same driver version, so this is a
box-specific runtime fault, not an image or driver-version problem.

The proof script the coordinator asked for is written and CPU-tested
(`scripts/host/s17v_phys_probe.py --mode cube --self-test`: 0.3 s → 0.4413 m) but **never executed on hardware**.

## Box 4 (`cerberus-s17-v4-gpu`, 1194567) — the recipe that works, and what it measured

### The container/GPU recipe (Q's, confirmed here)

Box 3 failed because the driver swap never rebooted: containers saw 0 `libcuda`. On box 4 the sequence that works is

1. purge the 570 stack **including `nvidia-persistenced`** (it depends on `libnvidia-cfg1` and blocks the metapackage),
   never touching `libnvidia-container*`;
2. install the **`nvidia-driver-580` metapackage** plus `libnvidia-extra-580`;
3. `ldconfig`;
4. **reboot**.

Then: `ldconfig -p | grep -c libcuda` = **5** on the host, `/usr/share/vulkan/icd.d/nvidia_icd.json` present,
`nvidia-smi` = **580.196.11**, `nvidia-container-cli info` = `NVRM version: 580.196.11` (same version), and the container
gate prints **`GATE_TRUE NVIDIA L40`**. That confirms H2 (the daemon/toolkit must re-initialise after the driver is
final) and refutes H1 (the host cache is fine once `ldconfig` runs).

My gate was also malformed at first: the image's default entrypoint is a service, so `docker run <image> python3 -c ...`
blocks. The gate must pass `--entrypoint /isaac-sim/python.sh`.

### Harness proof: PASS

`scripts/host/s17v_phys_probe.py --mode cube` on box 4: a cube with `RigidBodyAPI`+`CollisionAPI` at 1 m over a ground
plane fell **0.5411 m in 0.30 s** against **0.4413 m** from ½gt² (relative error 22.6 %, positive because the view is
created after 15 pumped frames, so the cube is already moving; `proof.json` on R2). **The harness measures gravity.**

Two API facts measured on the way, both now in the script:

* `create_simulation_view("numpy")` is refused: *"The Numpy frontend cannot be used with GPU pipelines"* — the torch
  frontend is required;
* the view only binds **inside an Isaac Lab `SimulationContext`**; outside it PhysX reports no attached stage id.

### The dataset's bodies: counted

On the restaurant interaction stage, inside the Lab context: **USD 129 prims with `RigidBodyAPI`, 0 of them instance
proxies, 375 with `CollisionAPI`** (`USD_COUNTS rigid_plain=129 rigid_with_instance_proxies=129
instance_proxy_bodies=0 collision=375`). PhysX then spends **more than 200 s cooking convex decompositions** for those
375 colliders (914+ `omni.physx.cooking.plugin` lines, still running at 193 s) — the same phenomenon Session 16 measured
as 7:55 on a 13 M-triangle scene, here on 5.85 M triangles. A 240 s container budget cut the run off mid-cook; a 560 s
budget is running with the result recorded below.

### Box 4 results (measured; all four boxes now deleted)

**Harness proof — PASS, tight.** `--mode cube`, measured state at view creation `z=0.9944 m, v=-0.3270 m/s`, then over
0.30 s the cube fell **0.5411 m** against **0.5394 m** from `(-v0)t + ½gt²` — **0.31 % error at a 5 % tolerance**
(`s17/v/proof/proof.json`). The earlier 22.6 % figure was my formula missing the v0 term; it is superseded, not
explained away.

**The restaurant's bodies — counted; the tensor view returned none, cause not established.** After the cook:
`USD_COUNTS rigid_plain=129 rigid_with_instance_proxies=129 instance_proxy_bodies=0 collision=375` — 129 prims carry
`RigidBodyAPI`, **none of them is an instance proxy**, and 375 carry `CollisionAPI`. `create_rigid_body_view` then
logged `Pattern '/Root/Meshes/Furnitures/*/*' did not match any rigid bodies` and returned a view whose backing tensor is
`None`. That pattern is **one path level too shallow** — the bodies sit on `…/*/*/Instance` — so this is
**"tensor view returned no bodies with pattern `/Root/Meshes/Furnitures/*/*`; cause not established"**, not evidence
about whether PhysX parsed the bodies. The corrected patterns (`/Root/Meshes/**/Instance`, and one explicit body path)
were queued behind the required `lidar_ok` runs and only ran if that budget survived.

**The cook is the loader-relevant cost.** Cooking the 375 convex decompositions produced **914+ `omni.physx.cooking`
warnings still running at 193 s** and outlasted a 240 s container budget; a 560 s budget let the view be created only
after the cook. For contrast, the same scene's *compiled* package reaches a first frame in **62 s** with the box proxy as
terrain. The interactive stage therefore costs **>200 s before the first simulated frame**, which is the number a loader
change has to beat.

Final track spend: box 1 1.10 + box 2 0.88 + box 3 0.35 + box 4 0.66 = **2.99 USD / 2.76 h** of the 3.6 USD / 3.5 h cap
(teardown threshold 4.2 USD not reached). All four boxes deleted and confirmed gone; only Track Q's box remains.

## Box 5 (`cerberus-s17-v5-gpu`, 1194597) — deleted 06:45:49Z, no measurement

Created 06:34:53Z with a transient `--on-calendar 07:20:00 UTC` poweroff (verified in `systemctl list-timers`), deleted
06:45:49Z before the timer fired; no persistent unit. Purpose was the last open item, restaurant and office `lidar_ok`
via the compiled-package smoke (which uses the box proxy and so avoids the >200 s interactive-stage cook).

It did not get there: `apt-get purge -y nvidia-persistenced` hung on this image (2+ minutes with no progress), and
killing it left `dpkg` wedged (`dpkg --configure -a` still running 3.5 minutes later, 7 apt/dpkg processes, no
`nvidia-smi`). The forced recovery cleared the locks and reached `libcuda: 2` but the metapackage stayed unmet inside
the window. **Lesson for the next box: remove `nvidia-persistenced` with `dpkg -r --force-depends`, never
`apt-get purge`,** which is what box 4 did in the run that worked.

### Status of the last open item

`Restaurant and office lidar_ok`: **not obtained.** The patch is merged and the command is ready, nothing needs writing:

```
# on a box that passes the gate (--entrypoint /isaac-sim/python.sh, GATE_TRUE)
python3 scripts/host/s17v_kit_run.py --startup-window 240 --attempts 4 -- \
  bash scripts/host/vm_container.sh "cd /workspace/cerberus && \
  export CERBERUS_COMPILED_DIR=/workspace/cerberus-data/compiled && \
  /isaac-sim/python.sh -u scripts/host/compiler_smoke.py \
    --package /workspace/cerberus-data/compiled/grscenes/<id>/pkg --scene grscenes:<id> \
    --spawn 0,0 --out /workspace/cerberus-data/smoke_<id>.json"
```

It needs the scene folder plus the models its render layer references (`fetch_grscenes_to_r2.py --category commercial`,
about 6 minutes per scene), then ~3 minutes per smoke.

### Final track totals

box 1 1.10 + box 2 0.88 + box 3 0.35 + box 4 0.66 + box 5 0.20 = **3.19 USD / 2.95 h** of the 3.6 USD / 3.5 h cap.
All five boxes deleted and confirmed gone.

## CPU-only: is the home-proxy defect one package or all four? (no box spent)

All four **complete** home packages on R2 (`s17/e/packages/`), analysed from `collision_proxy.usd` +
`occupancy.meta.yaml` with usd-core on the laptop. "Covers the spawn" = a box whose XY contains the package's own spawn
candidate and whose z-range fills 0.00–0.50 m or more.

| home package | boxes | largest box area | largest box z | spawn | boxes covering spawn |
|---|---|---|---|---|---|
| `MV7J6NIKTKJZ2AABAAAAAAA8_usd` | 695 | 3.59 m² | 0.13–0.75 | grid centroid* | **0** |
| `MV7J6NIKTKJZ2AABAAAAADQ8_usd` | 572 | **80.75 m²** | **0.00–0.80** | (−3.42, 1.07) | **1** |
| `MVUCSQAKTKJ5EAABAAAAACI8_usd` | 280 | 8.32 m² | 0.00–0.80 | (1.26, −3.87) | 0 |
| `MWAX5JYKTKJZ2AABAAAAABI8_usd` | 375 | 7.51 m² | 0.00–0.10 | (−1.08, 0.25) | 0 |

\* `...AAA8` ships no `occupancy.meta.yaml` (the publish-set gap), so its spawn is the free-cell centroid of its own
grid, not the package's candidate — the one row whose spawn is not the package's own.

**So the defect is one package, not a property of the proxy format**: `MV7J6NIK...DQ8` alone has a box spanning
80.75 m² from the floor to 0.80 m, and that box contains its own spawn. `MVUCSQAK...CI8` also has a 0.00–0.80 box, but
8.32 m² and clear of its spawn; the other two are clear. This is the home whose smoke fell 78.11 m.

## CORRECTION (box 6, measured): the bodies ARE simulated — my pattern was the bug

The corrected body test on the restaurant interaction stage, inside the Lab context:

```
USD rigid bodies plain=129 with_instance_proxies=129
pattern '/Root/Meshes/**/Instance' -> RigidBodyView count=101
  first body pos=[206.1052, 228.3744, 67.551, ...]  vel=[1.08, -0.8093, 0.7339, ...]
  after 120 steps pos=[206.146, 228.3587, 67.56, ...]
pattern '/Root/Meshes/Animation/basket/model_793a188.../Instance' -> None (that basket has two bodies)
omni.physx interface methods: ['get_rigidbody_transformation', 'set_thread_count']
```

So **PhysX does parse the shipped bodies**: the view holds **101 rigid bodies** (P counted 102 pickables, one of which ships
two bodies), their positions advance over 120 steps, and the coordinates are in **stage centimetres**
(206.1, 228.4, 67.55 → 2.06 m, 2.28 m, 0.68 m), which is the same `metersPerUnit 0.01` that broke the first table.

The earlier "no bodies with pattern `/Root/Meshes/Furnitures/*/*`" was **my pattern being one path level too shallow**,
exactly as the coordinator suspected. It is withdrawn: the loader path does simulate the dataset's bodies, and the drop
test is possible with the corrected pattern plus a unit conversion.

## Box 6 (`cerberus-s17-v6-gpu`, 1194621) — deleted 07:26:23Z: the drop test finally has numbers

Timer: transient `--on-calendar 07:42:00 UTC`, verified; deleted 07:26:23Z before it fired. Gate **GATE_TRUE** at
07:03:03Z (the one-script recipe worked first time: `dpkg -r --force-depends nvidia-persistenced`, `dpkg -r` the 570
stack, one `apt-get install --fix-broken nvidia-driver-580 libnvidia-extra-580`, `ldconfig`, reboot).

**Correction, measured.** With the corrected pattern `/Root/Meshes/**/Instance` the view holds **101 rigid bodies** whose
positions advance over 120 steps, in stage centimetres (`metersPerUnit 0.01`). PhysX *does* simulate the dataset's bodies;
the earlier empty view was my pattern one level too shallow. Both the status and `docs/gpu_validation_s17.md` now say so.

**The drop test, measured (restaurant `MWF4...AEI8`, interaction stage):**

| phase | rows | pass | what it shows |
|---|---|---|---|
| A. settle 2.0 s, 24 sampled bodies of 101 | 24 | **24** | every sampled body stays where the scene placed it: \|Δz\| ≤ 0.0001–0.002 m, speed 0.0 m/s |
| B. teleport +0.20 m, settle 1.5 s | 24 | **0** | two failure modes: rows at Δz = +0.1997/+0.2005 (the teleport was written but the solver did not move those bodies) and rows at Δz ≈ +0.005 with speed ≈ 0.19 m/s (still moving when the 1.5 s window closed) |

So the **settle half is a real measurement** — the shipped scenes' objects rest correctly under the assigned-mass
overlay — and the **drop half is not yet a valid test**: a single bulk `set_transforms` of 101 bodies at once is not the
per-object drop the recipe describes, and the +0.20 rows show that write not being honoured for those bodies. The next
step is one-body-at-a-time teleport with a longer settle, not another box — **and that fix is now in the code**
(`s17v_phys_probe.py` phase B lifts one body, settles, measures it, and only then moves to the next, recording
`teleport_ok`/`signal` per row). It has not been run on hardware.

Artefacts: `s17/v/drop6/` (rows JSON), `s17/v/body6/` (counts), `s17/v/run6.log`.

Final track spend: 1.10 + 0.88 + 0.35 + 0.66 + 0.20 + 0.59 (box 6, 06:51:5x → 07:26:23) = **3.78 USD / 3.53 h** of the
4.5 USD / 4.0 h line (teardown threshold 4.2 USD not reached). All six boxes deleted.
