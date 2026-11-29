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

### Measured (VM `cerberus-s17-d-main`, after scene prep + wall colliders, rc=0 both)

| attempt | path | result |
|---|---|---|
| smoke 1 (adapted) | JEPLO `JeploIsaacBackend` | exit 139, launch segfault (failure 1) |
| smoke 2 (ppo) | ONNX actor `OnnxVecPolicy` | **SMOKE PASS**: 50 zero-command steps + 200 steps at 0.6 m/s, 1.236 m, 133 s total |
| smoke 3 (torch) | `.pt` through `scene_env.load_policy` (the grasp's loader) | **SMOKE PASS**: same stages, 1.248 m, 84 s total |

So neither the deployment env, the ONNX path nor the torch-checkpoint loader is broken: the policy path that "died"
is the launch, and it dies before the policy is loaded.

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
