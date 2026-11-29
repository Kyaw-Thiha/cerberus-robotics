# Session 17, Track D — silent policy death, leg-in-wall, pick and place

Branch `s17-d` in worktree `/home/kevin/Documents/Projects/cerberus-d`, branched from merged main `f05542b`
(Track 0 merge of s16-planner + s16-gpu + s16-scenes). R2 prefix `s17/d/`. This file is the newest-first log.

## Plan (as started)

1. **Item 1 (silent death)** — reproduce with the smallest script next to a known-good tour command on the same VM,
   capture exit code / kernel log / RAM / VRAM / faulthandler stack / gdb backtrace, then bisect the dying path
   against the working tour path component by component. Add `scripts/smoke_policy_path.py` and document the root
   cause in `NOTES.md`.
2. **Item 2 (leg in wall)** — locate 00:08.8 of the gait-telemetry clip in sim time, replay, per-link signed distance
   against render mesh and physics collider, classify, fix, re-measure, then audit all seven s16 routes into
   `flags.json`.
3. **Item 3 (pick and place)** — confirm the controller type, scripted state machine on a spawned object with
   randomized pose (10+ attempts), then the same task on a GRScenes native asset to answer whether those assets are
   manipulation-ready. One clean clip with Mission HUD + close-up, labelled scripted.
4. **Item 4 (PPO diagnosis)** — training-vs-deployment comparison of observation, action scale, joint order by name,
   command interface and default pose; run both, fix, report before/after.
5. **Item 5 (speed sweep)** — 0 / 0.5 / 0.6 / 0.8 / 1.0 m/s straight and with yaw per policy, one cell per process
   with `PYTHONFAULTHANDLER=1`; JEPLO-slow on the same house route; measured recommendation.
6. **Item 6 (follower stops)** — harness reproduction of the r1/r2/r3 stalls, reduce stops to <= 6 per route, verify
   4/4 in the simulator.

## Decisions

- VM: one `n3-L40x1-bigroot` (1.0866 USD/h), own Hyperstack ledger (`~/cerberus-results/hyperstack_s17d`), caps
  raised only for this track: per-VM 7.5 h, run total 8 h / 14 USD, other tracks' VM names ignored so a parallel
  agent's box does not block creation.
- Item 6 is CPU/harness work and needs no VM, so it runs locally while the VM provisions.
- `NOTES.md` does not exist at the repo root (session 16 wrote `NOTES.md` inside its video folder and said so); this
  run creates a root `NOTES.md` as the brief asks, and links it from the status file.

## Running cost

VM `cerberus-s17-d-main` (n3-L40x1-bigroot, 1.0866 USD/h) up since 19:50Z; at the last read the Hyperstack ledger was
**~2.4 USD of the 14 USD cap** (~2.2 VM-hours of 7.5), plus ~0.05 USD for the 60-second first VM. Updated at wrap-up.

## VM (real state, checked after the laptop suspend)

- `cerberus-s17-d-main`, id **1190195**, n3-L40x1-bigroot (L40 48 GB, 28 cores, 56 GB RAM), floating IP
  38.80.123.90. **Created 19:50:30Z**; kill timer armed for **22:20:30 EST** (7.5 h). Spend at 20:33Z: **0.80 USD**
  of the 14 USD cap.
- The first VM (1190165) was deleted at 19:50:25Z after 60 s: its `cerberus-hyperstack` keypair held a public key no
  local private key matches, so SSH was refused. The replacement was created with its own keypair
  (`--key-name cerberus-s17-d`, key `~/.ssh/cerberus_s17_d`). Cost of that mistake: ~0.05 USD.
- **Laptop suspend 15:00:46–15:28 froze the bring-up and changed the laptop's public IP**, so the VM's ingress rule
  (SSH from the old /32) refused connections. Fixed by adding a rule through the API's real endpoint
  `POST /core/virtual-machines/<id>/sg-rules` with a flat body (the `/security-rules` and `/attach-security-rules`
  paths are 404s; the body is not nested under `security_rules`). SSH works again on 138.51.70.73/32.
- Image `kevinkyawthiha/cerberus-remote-v6:v6-ga` pulled, driver 580.196.11 installed, GRScenes home on disk
  (25 GB); the setup run was resumed detached at 20:33Z (`s14_vm_local_setup.sh`).

## Item 1: the silent death — two failure modes, both found on the VM

### Failure 1: a segfault inside Kit's own startup (exit 139), before our code runs

Evidence (first smoke run, full log on the VM at `s17/diag/`):

```
[Fatal] [carb.crashreporter-breakpad.plugin] [crash] Crash detected in pid 29 thread 63
000: libcarb.crashreporter-breakpad.plugin.so!...SignalHandler
001: libc.so.6!__sigaction+0x50
002: libc.so.6!pthread_join+0x6d
003: libscipy_openblas64_-fdde5778.so!blas_thread_shutdown_+0xdf
004: libc.so.6!__register_atfork+0x3df
005: libc.so.6!__libc_fork+0x41
006: libomni.platforminfo.plugin.so!...
...
[Warning] terminating this process with exit code 139
```

Kit's platform-info plugin **forks** to collect host info; the child runs OpenBLAS's `atfork` handler, which shuts
down a BLAS thread pool that does not exist in the child. Classic "fork after BLAS threads started". `dmesg` shows no
OOM kill and no kernel record, host RAM free at the time (53 GB), GPU 435 MB: not memory, not the policy.

It is a **race**: the identical command line succeeded on the next attempt (see the table below). `UptimeSeconds`
11 in the crash metadata. It kills the job before the script's first print, which is exactly why session 16 saw a
silent death with no traceback.

### Failure 2: a log that looks dead while the process is alive

The s16 pick-and-place logs end at 93 lines on Kit's `[INFO] Using Python:` line. A **healthy** run prints nothing
for the next 100-115 s (measured here: `build start t=16 s` -> first step `t=129 s`), because the house build cooks
the 169 MB scan-proxy mesh and the articulation. Nothing was wrong with those logs; a slow healthy run and a killed
run look the same. What was missing was a stage line that proves which stage was running.

### The fix

- `scripts/smoke_policy_path.py`: one flushed line per stage with wall clock, RSS and GPU memory, `faulthandler` on,
  a stack dump registered for SIGTERM/SIGINT, `smoke.json` verdict, and `--stop-after/--no-lidar/--app-style` to
  bisect. It is the first job on every future VM.
- Long jobs run under a launcher that retries a **launch** crash (`scripts/host/kit_retry.sh`, up to 8 launches) and
  print a progress line at least every 30 s.
- A job's verdict comes from its artifact, never from an exit code: a killed child exits 137 with a normal-looking
  log and Isaac exits 0 with an empty directory.
- Documented in the new root `NOTES.md`.

### Item 1 — ROOT CAUSE FOUND (21:30Z): the physics-only jobs turned the camera pipeline on, and that is what ate them

The measured pair, same VM, same scene, same script, same host:

| job | `enable_cameras` | env build | RSS | Kit uptime when the job is still in the build |
|---|---|---|---|---|
| `smoke_policy_path.py --stop-after build` (parser args, no camera flag) | **False** | **61-80 s** | 7.4 GB | finishes, `build ok` |
| `s14_ppo_diag.py --mode dump` (bare Namespace, `enable_cameras=True`) | **True** | **> 450 s** | **26 GB** | 445 s of uptime still in `Neuray::LoadModule(...)` / `omni.usdMdl` loading the scene's ~3.5k MDL materials |

With the camera pipeline on, Kit loads every MDL material in the house before the env exists. That is the missing
eight minutes. Every failing job in session 16 ran under a wall-clock cap (`timeout 900` for `pickplace`,
`run_isaac`'s cap and its 90 s log-growth watchdog for the rest) with **no output at all during those minutes** —
so it was killed with no traceback and no artifact, which is exactly the "silent death at the first step" every
session-16 report describes. The tour survives because it genuinely renders (the camera is needed) and because it
alone ran under `kit_retry.sh`.

Three failure modes, then, in order of how much they cost:

1. **`enable_cameras=True` in three physics-only scripts** (`s14_ppo_diag.py`, `s14_speed_sweep.py`,
   `s16_rotation_drift.py`): build 450+ s and 26 GB for a job that never renders. **Fixed** (`enable_cameras=False`,
   with the measurement in the comment). This is the root cause of the dump/sweep deaths.
2. **No retry wrapper on those jobs.** A pre-startup segfault (fork + OpenBLAS `atfork` in Kit's platform-info probe,
   backtrace in the log above) hits ~1 launch in 8; `kit_retry.sh` already matches its text and retries, the tour had
   it and the failing jobs did not. `kit_retry` itself had a bug found while testing this: it never sees
   `Simulation App Startup Complete` on this image, so a healthy exit-0 run was relabelled LAUNCH_FAIL and relaunched
   to the cap (measured: 8 attempts, `retry_1=75` in the first A/B). **Fixed**: exit 0 now counts as started.
3. **Verdicts from exit codes.** Isaac exits 0 with an empty output directory and a killed child exits 137 with a
   log that looks like a normal stop. Every job now writes a per-stage line and an artifact the queue checks.

### Item 1, corrected evidence (coordinator review, 21:30Z): one crash mode found with n>1, root cause open

**(a) The diff step (c) the brief asks for — the tour has a retry wrapper, the failing jobs do not.** In
`scripts/host/s14_jobs.sh` the tour is launched as `bash scripts/host/kit_retry.sh -- $P scripts/house_tour.py ...`
(line ~90) while `sweep` (~425), `ppo_diag` (~473) and `pickplace`/`pickplace_n` (~499, ~543) call `$P scripts/...`
directly. So a launch crash costs the tour nothing and costs those jobs everything.

**(b) The launch crash, measured (not n=1 any more).** `scripts/smoke_policy_path.py --stop-after app`, identical
command, direct:
`direct_1` exit 139 with the breakpad block (fork + `libscipy_openblas64_!blas_thread_shutdown_` at uptime 11 s),
`direct_2..8` exit 0 — **1 crash in 8 direct launches**. `ppo_diag` and the speed-sweep cell each hit the same
signature on their first direct run today (`Fatal ... Crash detected`, `terminating this process with exit code 139`
at uptime 1.6-2.2 s), which is the same class as their session-16 deaths.

**(c) `kit_retry.sh` already catches this signature** (`CRASH_PATTERNS` contains `libcarb.tasking`, `make_fcontext`
and `A crash has occurred`, all three of which appear in the crash text), and it retries. **But it has a second bug
that my first A/B exposed:** when the command does not build an environment (`--stop-after app`), the
`Simulation App Startup Complete` marker never appears, so a *healthy* 16 s run that exits 0 is classified
`LAUNCH_FAIL ... exit=0 sig=-` and relaunched up to 10 times, ending in exit 75. Real jobs (which build an env) do
print the marker, which is why the tour survives. Anything that does not build an env must therefore not be wrapped
in kit_retry, or the wrapper must treat `exit 0 + no marker` as "started, nothing to retry".

**(d) Reconcile with "died at the first moving step / after the first saved cell" — I cannot confirm it, and the logs
say something weaker.** The four session-16 pick-and-place logs (`s16/c/data/pickplace/attempt_*/run.log`, 93-94 lines
each) contain **no** `[Fatal] ... Crash detected` block, so those four deaths were not this segfault. They also do not
record a death time: Kit's last line is at uptime 25.8 s, and a *healthy* build on this VM prints nothing for 113 s
(measured: `build start t=16 s` -> first step `t=129 s`). A `timeout 900` SIGTERM and a segfault both leave a log that
ends there. **Honest position: the s16 grasp deaths are unexplained by this evidence; the sweep/dump signature is
explained.** The new `scene_pick_place.py` replaces the old grasp script and is instrumented per stage, so the next
death names its stage.

**(e) Also found: `scene_arm_grasp.py` exits 0 without running its own body in this image.** Two runs today: rc=0,
92-line log, no `[grasp]` line, no traceback, no crash block — and its full import list plus the same env build
succeed inside `smoke_policy_path.py --imports grasp` (all 9 modules, `build ok` in 61 s) in the same container. So it
is not its imports and not the build; something about that script's launch path exits cleanly. Recorded as a separate
finding, not as the s16 cause.

**(f) What is measured and what is not.** Measured: the deployment env, the ONNX actor and the torch `.pt` loader all
build and step (SMOKE PASS x3, ~1.22-1.25 m in 200 steps at 0.6 m/s); the launch crash exists at ~1/8 direct; kit_retry
retries it and has the marker bug above; the build takes 61-113 s silently. Not measured: whether *every* s16 death was
this crash (the four grasp logs say no), and how often each failing script hits it over N runs (the retry arm with a
job that builds the env is running now).

### Measured (VM `cerberus-s17-d-main`, after scene prep + wall colliders, rc=0 both)

| attempt | path | result |
|---|---|---|
| smoke 1 (adapted) | JEPLO `JeploIsaacBackend` | exit 139, launch segfault (failure 1) |
| smoke 2 (ppo) | ONNX actor `OnnxVecPolicy` | **SMOKE PASS**: 50 zero-command steps + 200 steps at 0.6 m/s, 1.236 m, 133 s total |
| smoke 3 (torch) | `.pt` through `scene_env.load_policy` (the grasp's loader) | **SMOKE PASS**: same stages, 1.248 m, 84 s total |

So neither the deployment env, the ONNX path nor the torch-checkpoint loader is broken: the policy path that "died"
is the launch, and it dies before the policy is loaded.

## Item 5: speed sweep (first cells, simulator, one process per cell, cameras off)

| speed cmd | achieved m/s | tracking error | jitter rad/s^2 | roll p99 deg/s | pitch p99 | min height | fell |
|---|---|---|---|---|---|---|---|
| 0.00 | 0.014 | 0.014 | 0.73 | 44.1 | 14.4 | 0.322 | no |
| 0.50 | 0.203 | 0.297 | 1.55 | 73.3 | 58.5 | 0.301 | no |
| 0.60 | 0.202 | 0.398 | 2.24 | 75.1 | 44.0 | 0.308 | no |
| 0.80 | 0.203 | 0.597 | 4.52 | 213.3 | 132.7 | 0.277 | no |
| 1.00 | 0.204 | 0.796 | 2.94 | 74.4 | 70.9 | 0.269 | no |

**CORRECTION (coordinator review): this site is obstacle-limited, not policy-limited.** The per-second displacement
from the same cells settles it:

| cell | 0-1 s | 1-2 s | 2-3 s | 3-4 s | 4-5 s | 5-6 s |
|---|---|---|---|---|---|---|
| 0.5 m/s | 0.483 m | 0.490 m | 0.244 m | **0.000** | **0.000** | **0.000** |
| 0.6 m/s | 0.564 m | 0.564 m | 0.082 m | **0.000** | **0.000** | **0.000** |
| 1.0 m/s | 0.830 m | 0.385 m | 0.004 m | **0.000** | **0.000** | **0.000** |

The robot drove 1.2 m from the start pose at (-3.75, 0.73, yaw 0) and then stood against a wall for the rest of the
cell, so "achieved = net/span" measured the distance to the wall, not the policy. **First-second speed is 0.48 / 0.56
/ 0.83 m/s for 0.5 / 0.6 / 1.0** — i.e. 96 %, 94 % and 83 % tracking. The 0.20 m/s figures above and anything I wrote
about a policy ceiling from them are withdrawn. The clean measurement is the second site (the 8.4 m free line at
y=-0.85 in the scene grid, `sweep2`), which is what the table below should be read against.

## Item 5: JEPLO-slow, the released checkpoint and the yaw cells (simulator)

`0.6 m/s` straight, same start, one process per cell, cameras off:

| policy | achieved m/s | jitter rad/s^2 | roll p99 deg/s | pitch p99 deg/s | fell |
|---|---|---|---|---|---|
| adapted | 0.202 | 2.24 | 75.1 | 44.0 | no |
| released (zero-shot) | 0.209 | 6.96 | 231.5 | 138.4 | no |
| JEPLO-slow | 0.201 | 4.87 | 141.8 | 203.0 | no |

Driving with yaw (adapted, 0.6 m/s + yaw):
`yaw 0.5 rad/s` -> fell (jitter 37.1 rad/s^2, roll p99 109 deg/s); `yaw 1.0 rad/s` -> 0.053 m/s forward with the yaw
tracked (1.019 rad/s achieved): the policy turns in place instead of driving an arc.

In-place rotation drift (adapted, 5 revolutions per cell):

| rate | this run (5 revs, cameras off) | session 16 (10 revs, cameras on) |
|---|---|---|
| 0.5 rad/s | mean 0.0908, max 0.1313, final 0.114 m, roll peak 11.3 deg | 0.086 mean, 0.174 max, 0.555 final |
| 1.0 rad/s | mean 0.0495, max 0.0766, final 0.150 m | **0.160 mean**, 0.443 max, 0.987 final |

The 0.5 rad/s cell reproduces (0.091 vs 0.086). **The 1.0 rad/s cell does NOT (0.0495 vs 0.160) and the 0.160 figure
stands until the protocol difference is explained.** What differs: this run used 5 revolutions instead of 10 (so two
samples at 1.0 rad/s instead of nine) and cameras off; the drift function, the checkpoint (`adapted_onnx`, 16199) and
the start pose are the same. A 10-revolution cell at 1.0 rad/s is queued to separate "short sample" from "different
behaviour"; if it still comes out near 0.05 the earlier figure was a camera-on/one-off result, and both will be
reported.

**Recommendation, from these numbers:** keep the adapted checkpoint as the tour policy. It is the only one of the three
that is calm at 0.6 m/s (jitter 2.2 vs 7.0 released and 4.9 slow), it does not fall in a straight line, and its
rotation drift at 0.5 rad/s (0.091 m/rev) reproduces session 16's measured 0.086. The released checkpoint tracks the
same mean speed but with three times the shaking; JEPLO-slow is no calmer than adapted here and its pitch p99 is the
worst of the three (203 deg/s). None of them tracks a fast command: all three saturate near 0.20-0.21 m/s in this
house, so the tour speed is set by the policy, not by the command, and asking for 0.8-1.0 m/s only adds shaking.

## Item 2: the leg-in-wall — measured, classified, and the flags file

**(a) The moment.** `07_gait_telemetry.mp4` = `tour_s16_r3.mp4` (960x1080, 25 fps, 66.4 s) side by side with a gait
panel; the tour record is 66.38 s at 50 Hz, so **clip time = sim time** and 00:08.8 is t=8.8 s of route r3.

**(b) Per link, at full rate, against the physics collider.** `link_penetration_audit.py --t-window 6.0,11.0
--stride 1` (251 frames) against `scene_walls_colliders.usd`, whose wall/jamb triangles are the ones
`author_wall_colliders.py` gives exact mesh colliders:

| link | max depth | frames inside | frames over the 2 cm gate |
|---|---|---|---|
| RL_thigh | 0.002 m | 12 | 0 |
| RL_hip | 0.002 m | 31 | 0 |
| RL_calf | 0.002 m | 5 | 0 |
| RR_thigh | 0.000 m | 1 | 0 |

**Worst depth 2 mm — PASS.** No leg is inside a collided wall at the moment Kevin saw.

**(c) Classification: cause (1), the collider set misses visible geometry — not contact softness, not drift, not
perspective.** The prim query at the worst grid point (-5.36, 0.164) shows the wall mesh
(`Base/wall/..._face_mesh_fd_arch_3000076180_w_848134_r_0`, z 0-2.8 m) and its **molding/skirting**
(`..._molding_mesh_856838_0`, z 0-0.05 m) both selected by the wall rule **and collided**, but a large drawn
**shell** mesh (`Base/other/..._face_mesh_fd_shell_...`, z 0-2.588 m, xy gap 0.000 m) sitting at the same point with
**no collider**, because `is_wall_structure_mesh` only matches paths containing `wall` or jamb/frame/casing/threshold.
So the camera shows the robot's leg inside a mesh physics does not know about, while the wall it can actually hit is
2 mm away. The s16 grid audit's 0.15 m for the same window (6.22-10.12 s) is a footprint-rectangle-vs-0.05 m-raster
artefact, not an intrusion.

**(d) flags.json (13 windows over 6 clips, `s17/d/flags.json` + local).** Caveat stated in the file: the inside test
is a parity test against the drawn wall triangles, which the s16 run already showed can enter an open shell (its own
docstring records a door-header false positive), and the end-of-route windows re-measured at full rate still flag
`base` at 0.28 m where a 28 cm body intrusion is not physical. They are listed for Track F as windows to avoid, and
the one window Kevin pointed at is NOT among them.
The seventh s16 clip's route (the push-into-wall test) has no record on R2 (`s16/c/data/push` is empty), so six
records were audited, not seven.

## Item 6: follower stops — measured on the harness (CPU, no VM)

Reproduced the s16 stall class locally on the scene's own occupancy grid (`s16/c/results/harness/house_real_grid.npz`)
with the same stack and the same four goals the simulator ran (`plan_s16_r*.json`). New tool:
`scripts/harness_tour.py` (HARNESS, NOT SIMULATOR) drives `run_planned_tour` on `KinematicRobot`, counts stops with
the *same* function the simulator table uses (`sim_metrics.stops_per_route`, commanded zero >= 0.3 s) and now also
counts wall contact with the harness's exact footprint-vs-cell test.

| route | config | reached | time s | stops | collisions (ticks) |
|---|---|---|---|---|---|
| r1 | before (session 16) | 4/4 | 62.3 | 18 | 0 |
| r2 | before | 4/4 | 61.9 | 18 | 34 |
| r3 | before | 4/4 | 62.5 | 19 | 0 |
| r1 | stop merge on | 4/4 | 54.2 | 9 | 0 |
| r2 | stop merge on | 4/4 | 55.3 | 9 | 37 |
| r3 | stop merge on | 4/4 | 52.9 | 8 | 0 |

Cause found: **every** commanded stop is a route pose with `stop_here` (14–15 of them per route, plus one per goal);
zero recovery stops and zero shaper chatter. `lattice_hull` marks a stop at every heading-bin change and a one-bin
change is 22.5 deg, so a winding route carries a stop every ~1.3 m. Fix: `planning/global_planner/core/route_stops.py`
clears `stop_here` on shallow corners (`local.stop_merge` in the config) and leaves the route geometry untouched.

Tested, rejected by measurement: forcing *all* corners to drive-through (max_turn 70 deg) gives 4 stops per route but
54/34/71 collision ticks and clearance down to 0.116 m; 32 heading bins gives the same 9 stops and 65 collision ticks
on r2. So the remaining 4–5 corner stops are 45–67 deg turns in 0.42 m clearance where stopping is the correct
behaviour. **The <=6 target is not met (8–9 stops = 4 goal stops + 4–5 tight corners)** and that is written here
rather than bought with wall contact. r2's 34–37 collision ticks are pre-existing (identical with the merge off) and
are a corner-cutting/path-centring issue, not a stop issue.

**CORRECTION (coordinator review): this site is obstacle-limited, not policy-limited.** The per-second displacement
from the same cells settles it:

| cell | 0-1 s | 1-2 s | 2-3 s | 3-4 s | 4-5 s | 5-6 s |
|---|---|---|---|---|---|---|
| 0.5 m/s | 0.483 m | 0.490 m | 0.244 m | **0.000** | **0.000** | **0.000** |
| 0.6 m/s | 0.564 m | 0.564 m | 0.082 m | **0.000** | **0.000** | **0.000** |
| 1.0 m/s | 0.830 m | 0.385 m | 0.004 m | **0.000** | **0.000** | **0.000** |

The robot drove 1.2 m from the start pose at (-3.75, 0.73, yaw 0) and then stood against a wall for the rest of the
cell, so "achieved = net/span" measured the distance to the wall, not the policy. **First-second speed is 0.48 / 0.56
/ 0.83 m/s for 0.5 / 0.6 / 1.0** — i.e. 96 %, 94 % and 83 % tracking. The 0.20 m/s figures above and anything I wrote
about a policy ceiling from them are withdrawn. The clean measurement is the second site (the 8.4 m free line at
y=-0.85 in the scene grid, `sweep2`), which is what the table below should be read against.

**Recommendation, from these numbers:** keep the adapted checkpoint as the tour policy. It is the only one of the three
that is calm at 0.6 m/s (jitter 2.2 vs 7.0 released and 4.9 slow), it does not fall in a straight line, and its
rotation drift at 0.5 rad/s (0.091 m/rev) reproduces session 16's measured 0.086. The released checkpoint tracks the
same mean speed but with three times the shaking; JEPLO-slow is no calmer than adapted here and its pitch p99 is the
worst of the three (203 deg/s). None of them tracks a fast command: all three saturate near 0.20-0.21 m/s in this
house, so the tour speed is set by the policy, not by the command, and asking for 0.8-1.0 m/s only adds shaking.

## Item 2: the leg-in-wall moment, located

`07_gait_telemetry.mp4` is a side-by-side of `tour_s16_r3` (960x1080, 25 fps, 66.4 s) and a gait panel: the two
durations match the tour record's 66.38 s, so **clip time = sim time**, and 00:08.8 is `tour_s16_r3` t=8.8 s. At that
moment the front-left leg overlaps the wall/baseboard next to the robot. The s16 per-link audit already flags exactly
that window: segment **6.22–10.12 s, 196 steps, max depth 0.15 m at t=6.78 s** (xy -5.36, 0.164; yaw 113 deg), so the
moment is inside a measured flagged window. Classification against mesh vs collider is next (needs the VM's USD).

## Status: in progress

Next: adapted-policy smoke retries (the JEPLO path is the one that hit the launch crash), the launch-crash A/B
(BLAS threads), then the item-1 acceptance jobs (ppo dump, one sweep cell, one grasp), item 4, item 5, item 2,
item 3, and the simulator verification of item 6's routes.
