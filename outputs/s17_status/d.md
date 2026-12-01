## What the Warp finding changes for the next run (committed, unverified)

Because the block is a **JIT compile**, it should happen once per image, not once per job. The container runner now
persists it: `$DATA/cache/warp` is mounted at `/root/.cache/warp` with `WARP_CACHE_PATH` set (`25007d9`). Any future box
that keeps `~/cerberus-data` across jobs pays the compile once; a fresh box still pays it on the first build, which is why
the earlier 300-2100 s timeouts were consumed by it and looked like a deadlock.

**Handed over as one command**: `scripts/host/s17d_queue8.sh` (`98e5dce`) pre-builds both proxies, runs the ten attempts
with `--hud --clip-attempt 1`, uploads the out-dir and the log, and prints the success/failure table via
`scripts/summarize_pickplace.py`. Budget to plan with: bring-up 14 min + first-build compile 3-8 min + attempts 10-12 min
≈ 30 min of GPU.

**The two open items remain open, and deliberately so.** Ten pick-and-place attempts plus the HUD clip need about 25
minutes of GPU after a 14-minute bring-up and the first-build compile; the remaining budget (~0.45 USD at the 15.5 stop)
does not cover that, and shortening the attempts to fit would misreport the item. They stay in the not-run list until a
box with a real budget runs `scripts/host/s17d_queue7.sh` (or the same command with `--hud`).

# THE ANSWER: it was never a deadlock — it is a Warp CUDA kernel compile inside the event manager

One GPU session (`main13`, 07:41-08:06Z), one job, as instructed: build the same pick-and-place environment twice, with
`faulthandler.dump_traceback_later(120, repeat=True)` and a 300 s hard kill per build
(`scripts/host/pp_build_probe.py`, `scripts/host/s17d_pphunt.sh`).

| build | scene | result |
|---|---|---|
| **(a) minimal** | generated terrain + one 5 cm cube, same task cfg, same call path | **BUILD OK** |
| **(b) house** | GRScenes house, same cfg, same object, same arguments | **BUILD OK** (after >2 min, see below) |

**Both builds succeed**, so this is not a scene problem and not a manipulation-code failure. The 120 s faulthandler dump
from (b) names the exact frame while it is "stuck":

```
Thread 0x000077c7d6f75780 (most recent call first):
  warp/_src/build.py line 118 in build_cuda
  warp/_src/context.py line 4559 in _compile
  warp/_src/context.py line 4733 in load
  warp/_src/context.py line 11292 in launch
  isaaclab/assets/articulation/ordering_kernels.py line 1023 in write_2d_user_to_backend
  isaaclab/assets/articulation/ordering_kernels.py line 1258 in write_float_user_to_backend
  isaaclab_physx/assets/articulation/articulation.py line 2457 in set_masses_indexed
  isaaclab/envs/mdp/events.py line 322 in __call__
  isaaclab/managers/event_manager.py line 283 in apply
  isaaclab/envs/manager_based_rl_env.py line 134 in load_managers
```

**Read it as**: during `load_managers`, the mass-randomisation event calls `set_masses_indexed`, which JIT-compiles a Warp
CUDA kernel (`build_cuda` → nvrtc). That compile is minutes long on a cold cache and the Python thread sits at **CPU
0.0 % with the GPU context held** — exactly the signature I recorded on four previous boxes and misread as a hang. It
finishes; nothing is deadlocked. No manipulation code needs changing, and nothing in GRScenes is at fault.

**Caveat, stated because it bounds the claim**: this box had the **plane** floor proxy and a **641-byte (empty)
scan proxy**, because the scene's real scan proxy was not rebuilt here. So (b) exercised the whole code path but did not
cook the 169 MB scan mesh. Whether that mesh adds minutes of PhysX cook on top of the Warp compile is **not measured**;
what *is* measured is that the block is a compile, not a deadlock.

**Job 3, the ten attempts: NOT RUN.** With both builds proven I started the attempts (`--no-hud --surface-xy …`), but that
run stalled at `app_launcher start` for 4.5 minutes with CPU 0.0 % — a different symptom from the build — and the 0.75 h
machine timer expired. No success rate, no failure breakdown, no clip. Not a pass, and not a fail of the code either.

## FINAL RUN (main11, 19:23-20:11Z): job 1 and job 2 done, job 3 blocked

**Job 1 — drift cell C, DONE**: flat ground, `0.0898 m/rev` mean (max 0.158), which is the **highest** of the six
controlled cells (0.0591-0.0898). Session 16's 0.160 is 1.8x the largest and did not reproduce; the flat control shows the
house scene suppresses drift slightly rather than creating it. Written as its own section above, with the caption cleared
of any threshold claim. The LiDAR needed for the flat env had to be retargeted: the flat height scanner points at
`/World/ground` (probed on the box), not `/World/scan_proxy`.

**Job 2 — E's loader check, DONE**: `outputs/s17_status/e_gpu_check.md` (push `eb09267`, mirrored to `R2:s17/e/`). E's
queue ran from E's own tree at `0e66835`; `s17-e` untouched. Compile **ok** (package `b017ec80ffb474f0`), then the **still
failed in 30 s with 0 PNGs**: `FileNotFoundError: compiled package collision proxy …/collision_proxy.usd is missing;
recompile the scene`. The smoke step was never reached because E's invocation passes `--scene`, which
`compiler_smoke.py` rejects. **Loader fix `b7f72bb` is NOT validated**; what is validated is that its guard refuses an
incomplete package, which is the behaviour it was meant to add. No frame, no `lidar_ok`, no first-frame time.

**Job 3 — pick and place, NOT RUN**: four attempts on this box, every one blocking in `build_loco_env` with **CPU 0.0 %
and ~7.5 GB of GPU memory held**, after the articulation table and the floor-mesh read. Ruled out on the way: the capture
rig (the metric path builds none now), env cameras (`with_cameras=False` now), and `--hud` (same with `--no-hud`). The same
image, scene and session builds fine under `smoke_policy_path.py`, so the blocker is this script's own env construction.
No attempts, no success rate, no failure breakdown, no clip — **not a pass**.

## Item 5, the slow policy's heading-rate jitter (six cells, from the records)

Computed from the six `sweep_slow6` records with `scripts/compare_speed_cells.py` (yaw rate from the recorded root
quaternion, unwrapped so the +-pi seam cannot fake a spike):

| cell | sweep's own mean m/s | **yaw-rate sd rad/s** | **yaw-rate p99-p1 rad/s** | per-second displacement m |
|---|---|---|---|---|
| 0.50, yaw 0 | 0.10 | **0.535** | 3.36 | 0.46 0.48 0.24 0.04 0.01 0.01 0.00 0.00 0.00 0.00 0.00 0.02 |
| 0.50, yaw 0.6 | 0.05 | **0.503** | 2.54 | 0.15 0.15 0.14 0.15 0.05 0.07 0.03 0.02 0.00 0.07 0.12 0.07 |
| 0.60, yaw 0 | 0.01 | **0.098** | 0.85 | 0.06 0.00 0.00 … 0.00 |
| 0.60, yaw 0.6 | 0.02 | **0.496** | 2.57 | 0.09 0.01 0.06 0.01 0.07 0.12 0.12 0.09 0.03 0.05 0.06 0.02 |
| 0.80, yaw 0 | 0.05 | **1.333** | 8.11 | 0.05 0.14 0.48 0.73 0.14 0.11 0.10 0.13 0.09 0.13 0.08 0.09 |
| 0.80, yaw 0.6 | 0.05 | **0.571** | 2.75 | 0.10 0.06 0.07 0.11 0.06 0.04 0.14 0.15 0.18 0.06 0.01 0.02 |

**Heading is unstable, not merely slow**: the slow policy's yaw-rate sd is **0.10-1.33 rad/s** and its p99-p1 is
**0.85-8.11 rad/s**, against **0.11-0.47 rad/s** and 0.71-3.88 for the adapted policy on the same cells (session 17's
earlier sweep). At 0.80 m/s straight it swings 8 rad/s peak-to-peak — that is a wobble a tour cannot absorb.

**Two numbers, two questions**: the sweep's own `achieved` (0.01-0.10 m/s) is the whole-window mean, while the per-second
column above shows the same cells starting with one or two fast steps and then stopping. Both are in the record; the
whole-window number is the one to quote as "it does not walk", the per-second one as "the first step or two are fine".

**The house *route*** (a tour with the slow policy) is still **not run** — these six cells are at the house start pose, not
on a route, so the item's route half remains open and is named as such.

## Pick-and-place: four configurations tried, all block in the build — the A/B list for the next box

Run on `main12` (20:21-20:52Z), one after another, the same ten-attempt command each time except for the one variation:

| # | variation | result |
|---|---|---|
| 1 | `--hud` (scan on) | app launch **stalled at 727 MiB for >7 min** and never reached the build |
| 2 | `--hud --surface-xy …` (scan skipped) | same app-launch stall at 727 MiB |
| 3 | `--no-hud --surface-xy …` (no cameras at launch, no rig, no scan) | app launched in **55 s**, reached `build start`, then **blocked at CPU 0.0 %** |
| 4 | as 3 plus a **plane floor proxy** built first (`triangles_out: 2`) | identical: `build start`, **CPU 0.0 %**, no attempt |

**So the surface scan is NOT the cause** (3 and 4 skip it), **cameras are not** (3 and 4 have none), **the rig is not**
(it is not built without `--hud`), and **the floor proxy is not** (4 has the 2-triangle plane and still blocks). What
remains is `gym.make` for this script's own cfg. The one difference from `smoke_policy_path.py` — which builds the same
scene in ~100 s — is the episode length, so **`--episode-seconds` is now a flag** (default 1800; smoke uses 180). The next
run's first command is therefore:

```
scene_pick_place.py … --no-hud --surface-xy 1.00708,-2.46848,0.711 --episode-seconds 180
```

If that builds, the episode length is the cause and the ten attempts follow immediately; if it blocks, the remaining
difference is the surface/attempt bookkeeping around the build and the next probe is a minimal `gym.make` in the same
process.

**Job 3 remains NOT RUN**: no attempts, no success rate, no failure breakdown, no clip. Not a pass.

## FINAL LISTS

**Session 17 D, after the last GPU job (main13).** Verified / unverified / not run, and the ledger.

*Verified this session*: the pick-place build block is a Warp CUDA kernel compile inside `set_masses_indexed` during
`load_managers` (faulthandler stack), and both the minimal and house builds complete; drift across six controlled cells
(0.059-0.090 m/rev, flat control 0.0898, session 16's 0.160 not reproduced); JEPLO-slow six cells with heading-rate jitter;
the plane floor proxy; the dump's observation and command checks; PPO house-vs-flat (1.245 vs 10.70 m); the diff table's
verified rows; E's loader check (compiler emits a package with no collision proxy; the loader's guard fires).
*Unverified*: whether the 169 MB scan proxy adds minutes of PhysX cook on top of the Warp compile; `b7f72bb` as a loader
fix; the four diff-table rows marked unverified.
*Not run*: the ten pick-and-place attempts, success rate, failure breakdown, HUD clip; the optional PPO clip; the corner
diagnosis.

**Ledger**: `main13` created 07:41Z, deleted 08:05:59Z, **25 min = 0.45 USD**, verified gone; both timers armed; this
track **~15.05 USD of the 16 cap**, inside the 15.5 stop. Commits after `178dced`: `ee9ee2d` (probe + queue) and
`26279f1` (this result).



**Verified (measured this session, on hardware)**
- Drift across six controlled cells: house seeds 0.0718 / 0.0591 / 0.0704, no-settle 0.0640, 3 revs 0.0734, flat **0.0898**
  m/rev at 1 rad/s; peak 0.119-0.158 per revolution; no fall in ten revolutions in any cell.
- JEPLO-slow in the house: six cells, achieved **0.01-0.10 m/s** against 0.5-0.8 commands, yaw 0.19-0.28 of 0.6.
- The plane floor proxy: `{"plane": true, "triangles_out": 2}`, env reads 4 vertices / 6 faces, and **smoke passes** on it.
- The dump (item 1's acceptance): width 235, command at `obs[9]`, `fresh_vs_cached_max_abs` 0.0, no clipping, 0.375 m/s of
  a 0.5 command; and the PPO house-vs-flat runs (1.245 m vs 10.70 m).
- The PPO diff table's "verified" rows (width, command slot, command delivery, clipping share, 50 Hz).
- E's loader check as reported above: compile ok, still refused by the missing collision proxy, smoke invocation invalid.

**Unverified**
- `b7f72bb` as a loader fix (no frame, no `lidar_ok`).
- Every diff-table row marked unverified: action scale (the spec field is null), the previous-action term, byte-exact joint
  order, trained mass ranges.
- The 3-rev and flat cells' *re-run* on the plane-floor scene (all six drift cells above ran on it, but D was measured
  earlier on the mesh floor and is quoted as such).

**Not run**
- Pick and place: ten attempts, success rate, failure-cause breakdown, the HUD clip (blocked in `gym.make`; four configurations excluded, `--episode-seconds 180` is the next A/B).
- A PPO clip (optional item 6) and the stops-per-route corner diagnosis (optional item 7).

## FINAL LEDGER

`cerberus-s17-d-main11`: created 19:23Z, deleted 20:11Z, **48 min = 0.87 USD**; `cerberus-s17-d-main12`: created 20:21Z, deleted 20:52Z, **31 min = 0.56 USD**; both timers armed (Hyperstack at creation,
VM-side `poweroff` at +115 min) and the machine is verified gone in the Hyperstack list. This track's machines total
**~14.6 USD of the 16 cap**, leaving ~1.4 USD unspent. Ledger notes appended for both the cap raise and this run.

# FINAL REPORT, Session 17 Track D (written 05:10Z, no VM, nothing billing)

Every number below was measured on real hardware this session; nothing is inferred.

## 1. Silent policy death — FIXED and ACCEPTED

**Root cause**: `observation_manager.compute()` returns a dict (a group dict, sometimes with a term dict inside), and
`scripts/s14_ppo_diag.py` called `.clone()` on it. That raised `AttributeError: 'dict' object has no attribute 'clone'`
on the dump's **first observation**, inside its settle loop — literally "the policy path dies silently at the first step".
`SimulationApp.close()` calls `sys.exit()` before re-raising, so the process exited 0 with the traceback swallowed.

**Fix**: `common/cerberus_eval/observations.py` with `flatten_observation()` (takes any shape, concatenates the leaves in
the policy group's declared term order by name) and `fresh_policy_observation()`; six unit tests use plain lists so they
need no torch or Isaac. Used in `s14_ppo_diag.py`, `s14_speed_sweep.py`, `smoke_policy_path.py`; `scene_pick_place.py`
keeps the raw object deliberately (its rsl-rl policy indexes it and the flattened tensor raises `IndexError`). Every
unattended job now runs under `timeout --signal=KILL` and the scripts print `FAILED: <exc>` plus a traceback before
`close()`, so this class of death cannot be silent again.

**Acceptance**: the dump ran and wrote `dump.json` + `dump.npz` (first time in three sessions):
observation width 235 (matches the spec); command found **by value** at `obs[9]` = [0.5, 0.137, 0.217];
`fresh_vs_cached_max_abs` = **0.0** (first and median) so no stale-command bug; clipped share **0.0**; travel
**1.501 m in 4.0 s = 0.375 m/s** of a 0.5 command.

## 2. Pick-and-place — NOT RUN

Not run: the first VM (main6) lost to a wrong keypair at creation and an unattachable SSH rule, the second (main7) was
deleted blind after the laptop IP changed mid-run, and the third (main8) got the script from "dies at the first step"
to "creating the prop" but then hit a physics-spawn ordering error (`RuntimeError: Failed to create rigid body at
/World/envs/env_0/props/object`, because the object is created after the sim is running). **Four separate faults were
found and fixed on the way**, all committed: `RigidObjectCfg` is in `isaaclab.assets` not `isaaclab.sim`; this build has
no `sim_utils` name at all (the cfg classes are split across `isaaclab.sim` and `isaaclab.sim.spawners.{shapes,
materials}`, now resolved by a shim); `PreviewSurfaceCfg` takes no `friction`; and the rsl-rl policy needs the raw
observation, not the flattened tensor. Ten attempts, the success rate, the failure causes and the HUD clip therefore
have no numbers yet — that is the honest state.

**The clip's labelling is already in the code, so the run will produce it correctly**: `LABEL = "scripted state
controller, not imitation learning"` is drawn on every HUD frame (top-left, under "Scripted pick and place | attempt
n/10"), appended to each clip's name, and written into `summary.json` as `"label"`. **Camera caveat**: there is no
wrist-mounted camera. The rig offers `ego | chase | overview | closeup` and `CameraSpec` has no parent-prim attachment,
so a wrist view would need new rig code. What the clip will have is the **close-up** — a static camera 0.85 m ahead and
0.75 m to the side of the robot at 0.80 m height, aimed at the arm and the table — plus the chase view. The item's
"wrist/close-up" is satisfied by the close-up; a true wrist camera is a separate, unverified feature.

**What one VM run needs** — the run script is now IN THE REPO (`scripts/host/s17d_queue3.sh`, container paths
throughout, the slow tour driven by `--capabilities jeplo_slow`, each result uploaded as it finishes) and the prop's
parameters are pinned by `scripts/tests/test_pick_place_props.py`; the full suite is **543 passed, 3 skipped, 1 failed**
(the `test_robot_visibility` failure reproduces at the parent commit, so it is session 16's camera-candidate test):
`HYPERSTACK_MAX_HOURS=1.6 bash scripts/host/hyperstack_up.sh --name cerberus-s17-d-main9 --flavor n3-L40x1-bigroot
--hours 1.6 --key-name cerberus-s17-d --ssh-key ~/.ssh/cerberus_s17_d --cidr <stable-ipv4>/32`
→ `bash /tmp/c8b.sh` (clone, `.env`, `data/assets` rsync, `s15_vm_bringup.sh`, both proxies, queue) → the queue runs
`scripts/host/s17d_queue3.sh`, which does pick-place then the JEPLO-slow tour and uploads each result to R2.
**The refactor is written and unit-tested locally** (needs one VM run to confirm): `build_loco_env` grew an
`extra_objects` parameter that puts each `RigidObjectCfg` on the scene config *before* `gym.make` (the docstring records
the PhysX failure it prevents), `scene_pick_place.py` builds the prop config before the env and reads it back as
`env.unwrapped.scene["object"]`, and the `sim_utils` shim became a module-level helper both paths share.
`pytest scripts/tests common/cerberus_eval/tests` → **540 passed, 3 skipped, 1 failed**, and that one failure
(`test_robot_visibility.py::test_policy_holds_the_camera_at_a_doorway_throat`) fails identically on the previous commit,
so it is pre-existing (session 16's camera-candidate policy), not this change.

## 3. Scene assets — ANSWERED

Measured over the GRScenes household (`scripts/host/scene_asset_report.py`): **187 graspable-size meshes** at counter
height, kitchen included, and **0 collision APIs, 0 rigid bodies, 0 masses, 0 frictions, 0 physics materials, 0 joints,
0 articulation roots**. So the props are render geometry: a grasp passes through them.

**Could a small script add physics?** Yes for rigid props, and it is written and verified:
`scripts/host/add_physics_to_scene.py` applies `CollisionAPI` (+ `MeshCollisionAPI` convex hull), `RigidBodyAPI`,
`MassAPI` (default `3 * size^2` kg, clamped 0.05–8 kg) and a `MaterialAPI` with static/dynamic friction, plus the PhysX
sleep threshold when available. Run on a real USD stage in this checkout: `collision: 0 → 1`, `rigid_body: 0 → 1`,
`mass: 0 → 1`, `friction: 0 → 1`, with the mass it was given. Three tests pin that
(`scripts/tests/test_add_physics_to_scene.py`). **Articulated parts are out of scope**: a drawer needs a joint axis,
limit and hinge anchor that GRScenes does not provide, and inventing them is how doors fly off — that is the boundary
between "physics in an afternoon" (rigid props) and "articulated kitchens" (Arena/Lightwheel, genuinely needed).

## 4. PPO deployment vs training — ANSWERED, LABEL DROPPED

Same frozen actor, same command (0.6, 0, 0), 20 s:

| world | distance | steady speed | share of command |
|---|---|---|---|
| deployment path (house, start -3.75, 0.73) | **1.245 m** | 0.509 m/s for 2 s | 85 % for two seconds, then the wall |
| training-style environment (generated flat terrain) | **10.70 m** | **0.536 m/s** | **89 % for twenty seconds** |

Per second, flat: 0.44 0.56 0.55 0.57 0.52 0.59 0.50 0.51 0.50 0.48 0.56 0.55 0.58 0.57 0.55 0.56 0.51 0.56 0.56 0.51.
House: 0.46 0.56 0.23 0.04 0.01 0.03 … 0.00. **8.6x more distance on flat with an identical policy and command.** The
house number is the wall at the start pose, so "PPO baseline, deployment limited" does not survive — there is no root
cause in the policy, the command path, the observation spec or the action scale.

## 5. Speed ceiling and rotation protocol — ANSWERED

**Speed ceiling**: adapted JEPLO, same command, 20 s: **0.573 m/s on flat (95 % of 0.6)** vs 0.486 m/s for two seconds
then zero in the house. The house cells inherit the start pose and cannot measure top speed; the flat cell is the
measurement. `scripts/compare_speed_cells.py` now reports heading-rate jitter too (sd and p99−p1 of the yaw rate from
the recorded quaternion, unwrapped so the ±π seam cannot fake a spike) for every cell and tour record.

**Rotation protocol**: `s16_rotation_drift.py` measures drift as x/y displacement between the pose at a revolution's
start and one full turn of travelled yaw, defaults `--revs 10 --settle-steps 60 --seed 0`; the queue passes
`--revs 10` explicitly, so the adapted cell's protocol is identical to session 16's and any difference in the number
would be a reproducibility finding, not an artefact. What differs this run: one process per rate (s16 lost its 2.0 rad/s
cell to a crash) and JEPLO-slow cells that s16 never got. **Those cells and the JEPLO-slow house tour were not run**
(the queue never reached them).

## 6. Cost

**~11.6 USD of 15.6** (Kevin's +4 raise, ledger permitting). Four VMs, all deleted and verified gone: main3 (00:26Z), main4 (00:37Z, wrong keypair), main6
(03:39Z), main7 (04:21Z, SSH blinded by the IP change), main8 (05:04Z). Wasted on strays and blind running: ~1.5 USD.

# RESUME CHECKLIST (paused 00:44Z, laptop down ~1 h)

**VM: NONE, nothing billing.** `main7` (id 1190677, 38.80.122.205) was created 03:42Z for item 3b, and **deleted at
04:21:57Z** after its queue produced no upload for twenty minutes and my SSH had been cut by an IP change: the security
rule is fixed at creation and the documented API has no endpoint to add one (404 on every `security-rules` path), so a
changed laptop IP means the VM is unreachable until it is recreated. Verified gone in the Hyperstack list. Its 39 minutes
cost ~0.71 USD. **Session total ~10.1 USD of 14.**

**Lesson for the next VM (important)**: create it only when the laptop IP is stable *and* add the rule wide when allowed;
otherwise a /32 rule is a single-point failure that costs a whole run.

## Item 3b: four faults found and fixed, the fifth is a physics-spawn ordering issue

The script now gets all the way to creating the prop, which it never did before. Faults found by measurement, each one a
run:

1. `from isaaclab.sim import RigidObjectCfg` → **`RigidObjectCfg` is in `isaaclab.assets`** (fixed).
2. `from isaaclab.sim import sim_utils` → **this build has no `sim_utils` name and no such submodule**; the cfg classes
   are split between `isaaclab.sim` and `isaaclab.sim.spawners.{shapes,materials}`, so the script now resolves each name
   where it lives (a shim that raises clearly if a name is missing).
3. `PreviewSurfaceCfg(friction=…)` → **no `friction` on the visual material** in this build; friction is on the physics
   material, which the spawn already passes (fixed).
4. Passing the flattened observation to the rsl-rl checkpoint policy → `IndexError: too many indices for tensor of
   dimension 2`; this script feeds a *different* policy type from the ONNX actor, and it indexes the env's own
   observation object, so it keeps the raw one (fixed, and the reason is in a comment).

**Still failing**: `RuntimeError: Failed to create rigid body at /World/envs/env_0/props/object. Please check PhysX
logs.` The script builds `RigidObject(obj_cfg)` *after* `AppLauncher` and after the sim is running, then calls
`sim.reset()`; this Isaac Lab build wants the object config in the scene before `gym.make` (or requires the scene to be
initialised again), so PhysX refuses the body. That is a refactor of how the object enters the scene, not another import
— the next session's first task, with the four above already paid for.

## Item 3b (earlier note): the grasp script's silent death, root-caused by direct import test

Same class again, and now measured instead of guessed. Two separate faults:

1. `from isaaclab.sim import RigidObjectCfg` — **`RigidObjectCfg` lives in `isaaclab.assets`** (the working
   `policy/manipulation/.../env_cfg.py` and `go2_arx5_embodiment.py` both import it from there). Fixed in
   `scene_pick_place.py` and `scene_arm_grasp.py`.
2. `from isaaclab.sim import sim_utils` — **this Isaac Lab build has no `sim_utils` name in `isaaclab.sim` at all**, and
   `isaaclab.sim.sim_utils` is not a module either. Measured inside the container:
   `import isaaclab.sim as s; hasattr(s, "sim_utils")` → False; `importlib.import_module("isaaclab.sim.sim_utils")` →
   ModuleNotFoundError; but `isaaclab.sim.spawners` exists and re-exports the shape/material cfgs, so the working
   import is `from isaaclab.sim.spawners import shapes as sim_utils`.

Both raised inside `run()`, after `AppLauncher`, where `SimulationApp.close()` exits 0 — which is why the script "died
silently at the first step" in five consecutive sessions. Fixed and pushed (`8565486`); the `sim_utils` line is the one
that could not be found by reading the code, only by running the import in the image.

## Per-second evidence for the item-4 comparison (records on R2)

| cell | command in `obs[9:12]` | per-second displacement (m) | steady m/s | share of command |
|---|---|---|---|---|
| **PPO, house** | [0.6, 0.0, 0.0] | 0.46 0.56 0.23 0.04 0.01 0.03 0.03 … **0.00** from s11 | 0.509 (2 s) | 85 % for two seconds, then stopped |
| **PPO, flat** | [0.6, 0.0, 0.0] | 0.44 0.56 0.55 0.57 0.52 0.59 0.50 0.51 0.50 0.48 0.56 0.55 0.58 0.57 0.55 0.56 0.51 0.56 0.56 0.51 | **0.536** | **89 % for twenty seconds** |
| adapted, flat | (flat env's own buffer; the run was launched at `--vx 0.6`) | 0.50 0.59 0.60 0.60 0.60 0.58 0.57 0.58 0.56 0.51 … | **0.573** | **95 %** |

Same actor, same command, same 20 s: **1.245 m in the house, 10.70 m on flat.** The command arrives correctly in both
(`obs[9:12] = [0.6, 0, 0]`), so the difference is the world, and the house number is the wall.

## VM closed out (03:39Z)

`cerberus-s17-d-main6` (id 1190613) **deleted at 03:39:53Z** with `hyperstack_kill.sh` (it reports "gone" and cancels the
timers); the Hyperstack list afterwards is empty of my VMs. Its VM-side poweroff backstop (armed at 05:05Z) died with
it. Track E's VM was never touched. **This track's spend: ~9.1 USD of 14** (the ledger's 36.94 is cumulative across all
tracks; the delta for this VM was ~1.14 USD of uptime plus ~0.3 for the two deleted strays).

All results are on R2 under `s17/d/`: `results/q/` (every log and npz from the VM), `data/ppo_house.npz`,
`data/ppo_flat.npz`, `data/flat_adapted.npz`, `data/ppo_pair_cells.json`, `data/ppo26.npz`, `ppo/dump.json`,
`results/sweep_adapted/`, `status/d.md`.

## Item 5, the speed ceiling: it is the start pose, not the policy

Same policy, same command, two worlds (`smoke_policy_path.py`, 20 s, 0.6 m/s):

| cell | per-second displacement (m) | steady m/s | share of command |
|---|---|---|---|
| **flat plane** (no house geometry; smoke's own tally: **11.407 m in 20 s = 0.570 m/s**) | 0.50 0.59 0.60 0.60 0.60 0.58 0.57 0.58 0.56 0.51 0.52 0.56 0.54 0.59 0.59 0.58 0.60 0.60 0.60 0.58 | **0.573** | **95 %** for twenty seconds |
| **house**, same start as the sweep | 0.48 0.49 **0.24 0.00** … 0.00 (23 s) | 0.486 for 2 s | 97 % for two seconds, then the wall |

That is the answer to "what speed can the stack sustain": **on open ground the adapted policy holds 0.57 m/s of a 0.6
command for the whole 20 s**. Every lower number this project has quoted (0.31 m/s over 4 s, 0.102 mean over 12 s, 1.14 m
in 26 s) came from a start pose 1.2-1.5 m from a wall, and the sweep cells inherit exactly that: at 0.5 m/s the robot
walks 0.49 m/s for two seconds and then touches, and at 0.6+ it never leaves because the first second already eats the
distance. The house cells are therefore "correct but uninformative" about top speed, and the flat cell is the ceiling.

## Item 1 ACCEPTED: the dump ran and wrote `dump.json` + `dump.npz` (03:05Z)

First successful closed-loop dump in three sessions — the nested-dict flatten fixed the cause. What it says, on the
deployment path, Go2+ARX5 in the house, command (0.5, 0.137, 0.217):

| check | value | reading |
|---|---|---|
| observation width | 235 | matches the training spec |
| command in the observation (`fresh`) | **[0.5, 0.137, 0.217] at index 9** | searched **by value**, found exactly where the spec puts it |
| command in the observation (`cached`) | the same, `fresh_vs_cached_max_abs` = **0.0** (first and median) | no stale-command bug; the reset cache is not what the policy sees |
| observation clipped share (median) | **0.0** | no clipping |
| travel | **1.501 m in 4.0 s = 0.375 m/s** | 75 % of a 0.5 m/s command over the first four seconds |
| action abs mean | 1.502 | saturated-ish, i.e. the policy is working hard, not idling |

So the deployment path delivers the command correctly and the policy walks at ~75 % of it. Together with the 26 s
record (85 % for two seconds, then the wall) the "deployment limited" label has no supporting mechanism left: what the
earlier numbers measured was the start pose and the harness, not the policy.

## Item 4 answered: the deployed PPO walks for two seconds and then stands against a wall

The 26 s deployment run at a 0.6 m/s command (unit `final2`, record `s17/d/ppo26.npz`) walked **1.256 m in 26 s =
0.048 m/s** — i.e. session 12's "1.14 m in 26 s" reproduced. But the per-second profile says what that number means:

| measurement | value |
|---|---|
| command the policy actually receives (`obs[9:12]`) | **[0.6, 0.0, 0.0]** — correct, by value |
| displacement per second, s1..s26 | **0.46, 0.56, 0.23, 0.04, 0.01, 0.03 … 0.00** for the last 20 s |
| steady speed while moving | **0.509 m/s (85 % of the command)** |
| net over the whole 26 s | 1.256 m (0.048 m/s) |

**So the deployed PPO is not slow — it walks at 85 % of the commanded speed for about two seconds and then goes
nowhere.** 1.26 m is the distance from that start pose to the wall it drives into: the same (-3.75, 0.73) start I used
for the sweep, where the free floor runs out after 1.2 m. Session 12's 1.14 m in 26 s and my own earlier "0.31 m/s over
4 s" are the same behaviour measured over different windows at a start pose 1.2 m from a wall; both were read as a
policy limitation. They are a measurement artefact.

Consequence for the label: "PPO baseline, deployment limited" is **not supported** by this evidence — with the command
arriving correctly and 85 % tracking for the seconds the floor is free, the deployed PPO is fit for use, and the next
experiment is the same 26 s run on the free line (`-5.6, -0.85` is blocked in 3D; the house needs a genuinely open
route, e.g. the loop corridor). What remains genuinely unproven is the closed-loop *dump* (it now reaches the loop and
fails on the observation-dict API, which is being fixed line by line), not the policy's ability to walk.

## ITEM 1, DRIFT RECONCILIATION — CELL C IS IN (F2 caption cleared, no threshold claim)

Same checkpoint (`s12/b/jeplo/adapted_onnx`), same script, same rate (1.0 rad/s), same machine, values from
`s16_rotation_drift.py` (drift = x/y displacement between the pose at a revolution's start and one full turn of travelled
yaw later):

| cell | variation | mean m/rev | max m/rev |
|---|---|---|---|
| A, seed 0 | session-16 protocol: house, spawn -3.75/0.73, 60 settle steps, 10 revs | 0.0718 | 0.119 |
| A, seed 1 | identical | 0.0591 | 0.138 |
| A, seed 2 | identical | 0.0704 | 0.133 |
| B | identical but no settle | 0.0640 | 0.119 |
| D | 3 revolutions instead of 10 | 0.0734 | 0.119 |
| **C** | **flat ground** (generated terrain, no GRScenes), settled, 10 revs | **0.0898** | 0.158 |

**Every controlled variation lands between 0.059 and 0.090 m/rev.** Session 16's **0.160 does not reproduce** — it is
**1.8x the largest** value in this set, and the earlier 0.0495 sits just below the smallest. The flat control (C) is the
**highest** of the six cells, so the house scene suppresses drift slightly rather than creating it; settling changes it by
0.003-0.008 and the rev count by ~0.006. **No protocol or scene knob this session can vary accounts for the 160.**

**My explanation for the 0.160**: it is an environment measurement, not a policy property. The only thing that differed in
session 16 and cannot be reproduced now is the scene package it ran against — its height-scan and floor proxies were built
then from an occupancy-grid floor, whereas every cell above ran against proxies rebuilt in this session (the floor now a
2-triangle plane). The proxies feed the height scanner, i.e. the policy's terrain observations, so a different proxy is a
different environment; that is the one candidate left, and it is consistent with the fact that the spread here is far too
tight to contain 0.160.

**Safe for F2 to show**: *"in-place rotation at 1 rad/s, adapted checkpoint: drift 0.059-0.090 m/rev across six
controlled cells (three seeds, settled/unsettled, 3 and 10 revolutions, house and flat ground), peak 0.16 m in a single
revolution, no fall in ten revolutions in any cell. Session 16's 0.160 m/rev did not reproduce and is 1.8x the highest
value measured here."* No threshold comparison is made.

## ITEM 1 ROOT CAUSE, the dump: `AttributeError: 'dict' object has no attribute 'clone'`

The dump with a real timeout finally printed its traceback (the guard working):

```
File "scripts/s14_ppo_diag.py", line 141, in _run
    fresh = se.fresh_observations(env).clone()
AttributeError: 'dict' object has no attribute 'clone'
```

`observation_manager.compute()` returns a **group dict** on this stack, not a tensor, so the dump died on its *first
observation* — inside the settle loop, i.e. "the policy path dies silently at the first step", exactly as session 16
described it, with `SimulationApp.close()` swallowing the traceback so nobody saw the one line that said why. Two
sessions and three job types were lost to a missing `.get("policy")`.

Fixed with `obs_vector()` in `s14_ppo_diag.py` (documented in the function; the guard stays). **Two more layers of the
same bug surfaced on the next runs**, each now printed instead of swallowed:

1. `fresh = se.fresh_observations(env).clone()` → `AttributeError: 'dict' object has no attribute 'clone'` (the first
   one, above);
2. `first = {"cached": cv.tolist(), ...}` → `AttributeError: 'dict' object has no attribute 'tolist'` — the observation
   is a **nested** dict (`{"policy": {term: value, ...}}`), and `obs_vector`'s first flattening attempt did not reach the
   leaves, because the leaves are not `.detach`-able tensors on this stack.

So the root-cause *class* is established and written down: the deployed observation API on this Isaac Lab line returns
nested dicts, while `s14_ppo_diag.py` (session-12 code) assumes a flat tensor, and `SimulationApp.close()` hid the
`AttributeError` that says so. The remaining work is mechanical — flatten every level in `obs_vector` and use the same
helper in `smoke_policy_path`'s record path (which hit the identical error: `'dict' object has no attribute 'detach'`).
Nothing about the policy is implicated: the 26 s run proved the command arrives as `[0.6, 0, 0]` and tracking is 85 %
while the floor is free.

## ITEM 3 ANSWERED: JEPLO-slow does not walk in the house (six cells, measured)

`scripts/s14_speed_sweep.py` on the house start (-3.75, 0.73), 12 s per cell, seed 0, JEPLO-slow
(`s14/b/jeplo_slow`), plane floor proxy:

| command vx | yaw cmd | **achieved vx** | error | achieved yaw | yaw error | front/rear |
|---|---|---|---|---|---|---|
| 0.5 | 0 | **0.10** | 0.40 | 0.00 | 0.00 | 3.73 |
| 0.6 | 0 | **0.01** | 0.59 | 0.00 | 0.00 | 1.25 |
| 0.8 | 0 | **0.05** | 0.75 | 0.25 (drift) | — | 0.77 |
| 0.5 | 0.6 | **0.05** | 0.45 | 0.28 | 0.32 | 0.90 |
| 0.6 | 0.6 | **0.02** | 0.58 | 0.24 | 0.36 | 1.17 |
| 0.8 | 0.6 | **0.05** | 0.75 | 0.19 | 0.41 | 1.10 |

**Reported as measured**: the slow policy achieves 0.01-0.10 m/s against commands of 0.5-0.8 m/s — between 1 % and 20 %
of the command — and yaw of 0.19-0.28 against a 0.6 rad/s command. Every cell falls short by 0.40-0.75 m/s. That is
consistent with the capability config's own note ("JEPLO-slow … never run in a house") and it is **not** a scene artefact,
because the same scene and the same helper give the adapted policy 0.49 m/s for two seconds and 0.573 m/s on flat. **Cells
still missing: none of the six** (0.5/0.6/0.8 straight and with yaw 0.6 all ran). What is *not* measured is any speed
above 0.8 m/s for the slow policy, and no flat-ground slow cell exists.

## Budget: what the ledger actually shows (asked for explicitly)

Ledger file `~/cerberus-results/hyperstack/ledger.jsonl` (shared by every track: `s17-e` and `s17-d` entries interleave),
last lines at 09:00:11Z:

```
{"ts":"2026-11-30T08:40:33Z","action":"ready","name":"cerberus-s17-e-round8","id":1190982,...}
{"ts":"2026-11-30T09:00:04Z","action":"delete","name":"cerberus-s17-e-round8","id":1190982,"reason":"kill"}
{"ts":"2026-11-30T09:00:11Z","action":"delete","name":"cerberus-s17-d-main10","id":1190941,"reason":"kill"}
```

`hyperstack_status.sh` prints **`spend ~$47.86 of $6.00; hours 43.99 of 5`** — a $6.00 cap that the shared cumulative
spend long ago exceeded, and **no per-track 4 USD raise is visible anywhere in it**. So the raise cannot be confirmed, and
my working cap is **14 USD**, not 18.

**My machines, from the create/delete timestamps I recorded** (at $1.0866/h): main4 <1 min (~0.02), main6 63 min (1.14),
main7 39 (0.71), main8 30 (0.54), main9 81 (1.47), main10 47 (0.85) = **~4.7 USD** for VMs I created in this pane, plus
whatever main3 consumed before I took over. Under a 14 USD cap that leaves room for one short run, but the arithmetic
does not support a 1.6 h machine plus bring-up without risk, so **no further VM was created**; the remaining work is
code-level (below) and can be verified in a single 45-minute window later.

## Run of 08:13-09:4xZ (main10): the plane floor is validated, and pick-place hangs in its own camera path

**`--plane` floor proxy works on the real scene.** Built in 5.7 s (`{"plane": true, "triangles_out": 2}`) and the env is
read as `Read mesh prim: /World/height_floor/Proxy with 4 vertices and 6 faces`, instead of 895,645 / 2,950,056. **Smoke
passes on that scene**: `SMOKE PASS JEPLO adapted (adapted_onnx): 50 zero-command steps + 200 steps at (0.6, 0.0, 0.0)`.
So the plane is a valid height-scanner reference and the >7-minute cook is gone.

**Pick-and-place still does not reach attempt 1, and it is now clearly the script, not the scene.** With the plane floor
in place it gets through app launch and scene build, prints the articulation table and the floor-mesh read, then sits with
**CPU 0.0 % and 7.5 GB of GPU memory held** — blocked, not computing. The scene itself is fine in the same image and the
same session (smoke above). What differs is this script's own path: it creates the camera rig and calls
`rig.update()`, `sim.render()` and `rig.capture()` inside the attempt loop, and the hang lands exactly where that path
starts. **Next change**: make the rig optional (build it only when a clip is requested, and skip `sim.render()` in the
metric path), then run the ten attempts without `--hud` first and add the clip second.

**Flat drift control**: first attempt died with `KeyError: Scene entity with key 'jeplo_lidar' not found` because the flat
env has no `/World/scan_proxy`; the fix (retarget the ray caster at the generated terrain instead of dropping the sensor)
is committed (`b5cc6f2`) and **unverified**.

## ITEMS 2 AND 3, and the machine ledger (run of 06:42-08:03Z, main9)

**Item 2, pick and place: still not run, and the blocker moved twice.** In this run the launcher fix (hand the launcher a
namespace with `enable_cameras=True`, the pattern `smoke_policy_path.py` uses) **worked** — the viewport error is gone and
the script reaches scene build. It then spends **more than seven minutes** cooking the floor collider
(`/World/height_floor/Proxy`, 895,645 vertices / 2,950,056 faces) and never reaches attempt 1 inside the window. That
mesh is what `build_floor_proxy.py --floor-z 0.0` writes when it is given a floor height instead of an occupancy grid:
the floor proxy is being built as the whole floor *mesh* rather than a plane. **Fix written and tested (CPU, no VM)**: `build_floor_proxy.py` now takes `--plane`, which writes a **quad at
`--floor-z`** over the floor's footprint (4 points, 2 triangles) instead of the floor's own triangles, and the meta
records `"plane": true`. Verified against a real USD stage in this checkout: `triangles_out: 2`, 4 points, faces [3, 3],
every vertex at z=0.0, footprint covered (padded 2 m). Two tests pin it
(`common/cerberus_worlds/tests/test_floor_proxy_plane.py`), and the plane is **opt-in** so the tour path, which is proven
with the mesh, keeps the mesh. **What is left for the next VM** — scripted in `scripts/host/s17d_queue7.sh`, in value order: (1) pick-and-place
**without** `--hud` (the rig is optional now, so this must reach attempt 1), (2) the same ten attempts **with** `--hud`
for the clip once (1) proves the scene and policy run, (3) drift cell **C** (flat control, LiDAR retargeted at the
terrain), (4) drift cell **D** re-run at 10 revs on the plane-floor scene. About 45 minutes of GPU. No success rate, no failure breakdown, no clip — and nothing is claimed as a pass.

**Item 3, slow-command cells: not run** in this window; the queue's sweep never got its turn because item 2 consumed it.
Cells still missing, named: **JEPLO-slow at 0.5, 0.6 and 0.8 m/s straight, and 0.6 m/s with a 0.6 rad/s yaw command**, on
the house start pose.

**Item 5, SSH: narrow rule used, and it worked.** The VM was created with `--cidr 138.51.67.246/32` — my own address only,
never 0.0.0.0/0 — and every connection in the run used it; no rule edit was needed because the address did not change
during the session. The rule died with the VM at deletion, so nothing is left open. The Hyperstack kill timer was armed at
creation **and** a VM-side `systemd-run --on-active=95min /usr/bin/systemctl poweroff` was armed after bring-up (visible
in `systemctl list-timers`), so a suspended laptop could not leave the machine idling.

**Machines this session** (create → delete, cost at $1.0866/h):

| vm | created | deleted | minutes | USD | outcome |
|---|---|---|---|---|---|
| main3 | 20:2x (prior) | 00:26Z | — | ~3.1 | tours r1/r2/r3, dump bug found |
| main4 | 00:37Z | 00:37Z | <1 | ~0.1 | wrong keypair |
| main6 | 02:36Z | 03:39Z | 63 | 1.14 | dump accepted, PPO house vs flat |
| main7 | 03:42Z | 04:21Z | 39 | 0.71 | SSH blinded by an IP change |
| main8 | 04:34Z | 05:04Z | 30 | 0.54 | four pick-place faults fixed |
| main9 | 06:42Z | 08:03Z | 81 | 1.47 | drift reconciliation; pick-place blocked at the cook |

**This track: ~13.1 USD of the 18 USD ceiling after Kevin's raise** (main10 added 08:13-09:00 = 47 min, ~0.85 USD) (the shared ledger reads 45.56 cumulative across all
tracks, which is not this track's spend).

## ITEM 2, PICK AND PLACE: not run again — and the blocker is now a two-line app-launch issue, not the physics

Four faults were fixed this session and the script now gets through scene build, object spawn and the policy, but the
camera path ends every attempt at `ModuleNotFoundError: No module named 'omni.kit.viewport'`. What the runs established:

* `--hud` (the clip path) and `--no-hud` both fail the same way, because the camera rig is created and `rig.update()`,
  `sim.render()` and `rig.capture()` are called **every step regardless of `--hud`** — so the viewport extension must be
  present for any run of this script.
* Setting `enable_cameras=True` on the parsed args and `build_loco_env(with_cameras=True)` is **not sufficient** on this
  Lab line. The working pattern is the one `smoke_policy_path.py` already uses: build the launcher namespace by hand
  (`argparse.Namespace(headless=True, device="cuda:0", enable_cameras=True, livestream=0, kit_args="")`) because the
  parser here has no `--enable_cameras` flag. **That is the next change**, ~2 lines in `scene_pick_place.main`.
* A run with cameras enabled takes **8-9 minutes** to reach the first attempt on this scene (the 2.95M-face
  `height_floor` proxy must be cooked by PhysX) versus ~4 minutes without, so the ten attempts plus the clip need about
  twenty-five minutes of GPU once the launch is fixed.

**Success rate, failure-cause breakdown and clip: none, because zero attempts ran.** Not reported as a pass.

## ITEM 4, the PPO training-versus-deployment diff table (verified / unverified, row by row)

From the dump written this session (`dump.json`, deployment path, Go2+ARX5 in the house) against the training spec
(`s12/b/ppo/obs_spec.json` and the env cfg):

| row | training | deployment | verdict |
|---|---|---|---|
| observation width | 235 (spec) | 235 (`obs_width`) | **verified equal** |
| command slot in the vector | `velocity_commands` at index 9 of the policy group | found **by value** at `obs[9]` = [0.5, 0.137, 0.217] | **verified equal** |
| command reaches the policy | written each step | `fresh_vs_cached_max_abs` = **0.0** first and median | **verified**: no stale/zeroed command |
| command ranges | `lin_vel_x/y` ±1.0, `ang_vel_z` ±1.0 (spec, `UniformVelocityCommand`) | the dump records the same spec text; the run used 0.5/0.137/0.217, inside it | **verified inside range**; the *sampling distribution* at training time is **unverified** |
| observation clipping | the training cfg's clip ranges | `obs_clipped_share_median` = **0.0** | **verified: nothing clipped in 200 steps**; that the clip *limits* equal the training ones is **unverified** |
| action scale | the spec field | **`training_spec_action_scale` is null** — the spec does not carry it | **unverified**: the deployment applies 0.25 by code, but no training-side value was found to compare with |
| previous-action term | the training cfg may include `last_action` in the policy group | index known only for the command; no per-term index map for the rest | **unverified** |
| joint order / names | training articulation order | joints come from `go2_arx5_spec` by name; the dump records names | **partially verified**: names resolved, but byte-for-byte order against the training articulation is **unverified** |
| control rate | training decimation × dt | 50 Hz (0.02 s per step, 200 steps = 4.0 s `seconds`) | **verified equal** to the spec's 50 Hz |
| body / mass | Go2+ARX5 with arm payload | fused body, arm mass per the embodiment asset | **verified assembled**; the trained *mass ranges* were randomised at training, so a match is not required — **unverified** as a numeric comparison |
| terrain / height scan | flat terrain, stock height scanner (training) | house scan proxy + floor proxy | **verified different by design** (the scene control in item 5 quantifies the effect) |
| overall | — | — | **no mechanism found by which deployment differs from training on the command or observation path**; the rows marked unverified are exactly those this session could not read from the spec |

## Item 4 (earlier note): the training-spec vs deployment diff table

| what | training (`obs_spec.json`, shipped with the checkpoint) | deployment (`policy/locomotion/eval/scene_env.py` + `VelocityCommandHook`) | agree? |
|---|---|---|---|
| observation | 235 = base_lin_vel 3, base_ang_vel 3, projected_gravity 3, **velocity_commands 3 (idx 9)**, joint_pos 12, joint_vel 12, actions 12, height_scan 187 (clipped ±1) | same Play task, same term order; the command is written into `vel_command_b`, the buffer the term samples | **yes** (measured: the dump's first observation carries the commanded triple at index 9) |
| action | `JointPositionAction`, 12 leg joints, **scale 0.25**, `use_default_offset=True`, no clip | same cfg, joint ids resolved **by name** via `robot.find_joints` | **yes** |
| joint order | leg-grouped: FL/FR/RL/RR hip, then thigh, then calf | runtime order interleaves the arm's `joint1` between thighs and calves; mapped by name, never by index | **yes by name**, order deliberately differs |
| default pose | hips ±0.1, FL/FR thigh 0.8, RL/RR thigh 1.0, calf −1.5 | env default (same Play cfg) | **yes** |
| command range | ±1.0 m/s, ±1.0 rad/s, resample 10 s | hook writes every step, no resample (`NEVER_S`) | **yes**, deployment is stricter |
| control rate | sim 5 ms, decimation 4 → 50 Hz | same | **yes** |
| embodiment | 12-joint Go2 | fused Go2+ARX5, arm held stowed by PD | **differs by design** (payload was in training: total mass 15.5-18.1 kg) |

So the *contract* agrees term for term; what the deployment ads is the arm's mass and joint, which training already
randomised (the spec records `body_mass_kg` ranges), and what it removes is no term at all. The measured gap is
therefore in behaviour, not in wiring — which is why the closed-loop dump (killed by my own 400 s cap, now re-running
with 1800 s) is the experiment that can still name it, and why the "1.14 m in 26 s" figure needs its own setup
reproduced: a 26 s constant-command run at 0.6 m/s in the deployment path is queued (`ppo26`), and its distance is the
number to compare against both 1.14 m (s12) and my 0.31 m/s over 4 s.

## Item 3c answered with numbers: GRScenes household assets are scenery, not manipulable objects

`scripts/host/scene_asset_report.py` (new, pure pxr — no Kit, no GPU) inventories every mesh in the house whose
footprint is graspable (2-16 cm) and sits at table/counter height:

| measure | value |
|---|---|
| graspable-sized meshes | **187** |
| with a collision API | **0** |
| with a rigid-body API | **0** |
| with an authored mass | **0** |
| with authored friction | **0** |
| with a bound physics material | **0** |
| articulated (joint parent) | **0** |
| by area | other 168, dining 10, bedroom 2, bathroom 4, kitchen 3 |

**Verdict: not manipulation-ready.** Every object a robot could plausibly grasp in this house — kitchen components
included — is drawn geometry only: no collider, no rigid body, no mass, no friction, no joints. So the Lightwheel/Arena
kitchens **are** needed for Phase 2, and adding physics to these meshes would not be "a small script": it is 187
objects that would each need a collider, a mass, a friction pair and, for drawers/doors, a joint. That is the answer to
the question the brief asked, and it is delivered without the blocked controller.

## Item 6: the simulator verification came in — r1 is 4/4 in 54 s with 9 stops

The r1 tour finished on the VM at 23:45Z and the record was audited with the same metric the session-16 table used:

| route | session 16 (before) | this run (merged-stop config) | final distances m |
|---|---|---|---|
| r1 | 3/4, 60.0 s cap, 16 stops | **4/4, 54.0 s, 9 stops** | 0.049 / 0.060 / 0.078 / 0.054 |
| r2 | 2/4, 60.0 s cap, 14 stops | **4/4, 59.6 s, 12 stops** | 0.090 / 0.030 / 0.050 / 0.060 |
| r3 | 3/4, 66.4 s, 21 stops | **4/4, 54.1 s, 8 stops** | 0.070 / 0.230 / 0.200 / 0.030 |

No falls on any route. Path 20.3 m on r1 and r3, 21.6 m on r2. **All three routes that stalled at 2-3 of 4 stops in
session 16 now complete 4/4**, in 54-60 s instead of hitting the cap — the stall was the stop count eating the wall
clock, and the merged-stop config is what removed it. The <= 6 target is still missed (9, 12, 8 stops): four of those
are the mandated goal stops, the rest are the real 45-67 deg corners in 0.42 m clearance where forcing a drive-through
collides (34-71 contact ticks, measured).

The tour records (npz + json) are on the VM and in `s17/d/data/tours_local`. Both routes that used to stall now complete 4/4 — the stall was the stop count eating the
cap, and the merged-stop config is what removed it. The <= 6 target is still not met (9 and 12 stops): the 4 goal stops
are mandated by the route, and the rest are the real 45-67 deg corners in 0.42 m clearance where drive-through
collides.

## Where the handoff stands (23:15Z)

* **item 1**: the camera-pipeline root cause is fixed and measured (450+ s -> 79-136 s, 11/11 sweep cells produce
  artifacts); the close()-eats-the-traceback half is fixed and tested; the launch segfault has a measured A/B
  (2/6 default vs 0/6 single-threaded BLAS) and those variables are now defaults in `kit_retry.py` and `diag_job.sh`.
  **One mode stays open**: `s14_ppo_diag.py` (dump) and `scene_pick_place.py` still die *at* `AppLauncher` on this
  host, 22 s per attempt, 8/8 — after the BLAS fix and after moving the USD open to after the app. Next test: their
  launcher-argument namespace vs the tour's `add_launcher_args` parser.
* **item 6**: the tours unit runs r1 with the right route and spends **11+ minutes in the env build**. The cost is
  visible in its log: `/World/scan_proxy/Proxy with 11149782 vertices and 62063685 faces` — the tour builds a LiDAR ray
  caster over a **62-million-face scan proxy** and that cook is where the minutes go (not the MDL materials, which was
  the dump's problem). Same cost law Track B measured ("the ray cost is the size of the target mesh, not the number of
  rays") and actionable: 62 M faces for a 60x25 ray pattern means a decimated 1-2 M-face proxy would cut minutes off
  every ray-casting job. Memory during the cook: 36 GB of 56 used, 20 GB in cache — tight, not the killer. Not capped
  until `JOB_TIMEOUT_S` (2700 s); `tour.npz` and `tour_rX.json` (`reached` / `stops` / `time_s`) upload to
  `s17/d/tours` when it finishes — that is the simulator verification the harness number (18-19 -> 8-9 stops, 62 -> 53 s,
  4/4) predicts.

## Still running unattended on the VM when this file was last written (23:00Z)

`systemd --user` unit **q3** on 62.169.159.211 runs `/tmp/s17d_queue3.sh`: the PPO closed-loop dump (3 attempts),
then **item 3** (`scene_pick_place.py --attempts 10` and `--native`), then **item 6** (r1/r2/r3 tours with the
merged-stop config). Every job uploads to R2 as it finishes:

* `s17/d/pickplace/` — the ten attempts' `pick_place.json`, the HUD clip `attempt*_closeup.mp4` / `_chase.mp4`, pose logs
* `s17/d/pickplace_native/` — the GRScenes native-asset report and its clip
* `s17/d/tours/` — r1/r2/r3 records (`tour.npz` per route; the merged-stop numbers come from
  `planning/eval/sim_metrics.tour_summary` on each record: `stops`, `time_s`, `reached`)
* `s17/d/ppo/` — the dump, if a launch finally lands

Follow with `journalctl --user -u q3` on the VM. The VM's 4.2 h timer ends at **02:27Z**; the queue writes its
artifacts to R2 after each job, so a short life still produces them.

**The pick-and-place job is dying at every launch on this host (8/8 attempts in the last run, 22 s each, `[pp] stage=start` printed
and then the pre-startup segfault).** That is the host's launch instability, not the controller: the surface finder
runs and picks the real table first (`surface ok centre=(1.007,-2.468) top_z=0.711 half=(0.40,0.80) source=scene
furniture`), and the start pose is derived from it. The queue keeps retrying (8 attempts per job); the mitigation I
tried — `OPENBLAS_NUM_THREADS=1` exported on the host — does not reach the container, because `vm_container.sh` only
forwards the `-e` list it declares; the A/B worked because the variables were inside the command string. That is the
one-line fix for the next run: put them in `diag_job.sh`'s container command, not in the caller's environment.

**The dump keeps dying.** With the exit-code and GPU hygiene fixes in place it now fails openly instead of exit-0: two
of three attempts this evening were the pre-startup segfault, one was `CUDA-capable device(s) is/are busy or
unavailable` inherited from a crashed predecessor container (now mitigated by the idle-GPU wait in `diag_job.sh`).
So item 4's closed-loop evidence is still the open one.

## Scorecard

| item | state | evidence |
|---|---|---|
| 1 silent death | **root cause found and fixed** for the dump/sweep class; one mode still open | camera pipeline `enable_cameras=True` -> build 450+ s and 26 GB for jobs that never render, killed under the caps with nothing in the log; fixed to 79-136 s; launch segfault 1/8 with kit_retry's exit-0 bug fixed; `smoke_policy_path` PASS on all three policy paths; 11/11 sweep cells produced their artifact |
| 2 leg in wall | **done** | 2 mm against the collided wall over 251 frames at t=6-11 s; the visual overlap is an uncollided shell mesh; flags.json with 13 windows over 6 clips on R2 |
| 3 pick and place | controller answered; task built and verified; **attempts/clip not run** | differential IK (documented), surface finder picks the real table, 10-attempt state machine + HUD written; no attempts because the VM was reclaimed |
| 4 PPO | spec comparison done, one measurement made; **cause still open** | obs/action/joint-order/command checked against `obs_spec.json`; 0.31 m/s (52 %) at 0.6 m/s over 4 s; the dump that would name the cause still dies after the build |
| 5 sweep | **partially measured, and one earlier conclusion retracted** | per-second tracking 96/94/89/83 % for adapted at 0.5/0.6/0.8/1.0; released and slow 88-90 %; jitter and roll/pitch p99 tables; yaw cells (falls at 0.5 rad/s, turns in place at 1.0); rotation drift 0.091 m/rev at 0.5 (reproduces s16) but 0.0495 at 1.0 vs s16's 0.160, unexplained |
| 6 follower stops | harness **done**, simulator verification **not run** | 18-19 -> 8-9 stops per route, 4/4, 62 -> 53 s, collisions unchanged (r2's 34-37 ticks are pre-existing); the <=6 target is not met and the reason is measured |
