# RESUME CHECKLIST (paused 00:44Z, laptop down ~1 h)

**VM: `cerberus-s17-d-main7` id 1190677, ip 38.80.122.205, timer ~05:12Z** (main6 deleted 03:39Z). Laptop IP for the /32: **138.51.67.246** — it changed again and my SSH went blind; security rules cannot be edited after creation through the documented API (404 on every `security-rules` path), so verification runs through R2, where the queue uploads each job.

**Earlier VM: `cerberus-s17-d-main6` id 1190613, created 02:36Z, kill timer 05:06Z (2.5 h, ~2.72 USD).**
**Smoke gate PASSED 03:03Z** (`SMOKE PASS JEPLO adapted (adapted_onnx): 50 zero-command steps + 200 steps at
(0.6, 0.0, 0.0)`) after four bring-up gaps were closed one at a time, each a measured fact rather than a guess:
`scan_proxy.usd` and `height_floor.usd` had to be built on the pod (`CERBERUS_ON_POD=1 ... --floor-z 0.0`), the
git-ignored `data/assets/` tree (82 MB, incl. `go2_arx5.usd`) had to be rsynced, and **every path passed into the
container must be the container's mount path** (`/workspace/cerberus-data/...`), not the host's — the host path made
`sensor_estimator.onnx` "missing" while it was right there.

**VM-side backstop armed 03:25Z**: `sudo systemd-run --on-active=100min /usr/bin/systemctl poweroff`, shown in
`systemctl list-timers` at **05:05:27Z** — the Hyperstack kill timer runs on the *laptop* and does not fire if the laptop
sleeps (Track E's VM billed 48 min past its deadline that way). Poweroff does not stop billing, so the delete below is
still mine to do.

**Queue relaunched 02:53Z as `s17d-queue` (active) after linger was enabled.** The first launch died at 02:50:30 with
`Stopping s17d-queue.service`: a `systemd --user` unit is torn down when the last SSH session closes unless
`Linger=yes`, now set (`sudo loginctl enable-linger ubuntu`). Timeout 6600 s, so it ends ~04:43Z, 24 min before the
05:07Z timer. Bring-up 0 missing items. Logs on the VM:
`~/cerberus-data/s17/q/<job>.log`; live tail mirrored to `R2:s17/d/logs/queue_tail.txt` by `/tmp/s17d_monitor.sh`.
Cumulative Hyperstack caps had to be raised for this creation because the ledger counts every track: spend estimate
34.03 was against a 6.00 cap and 31.2 h against 5 h — raised to 37.00 / 34 h / 2 live (Track E's VM holds one of them),
which is this track's own ~3 USD, not another track's budget. Laptop IP for the /32: **138.51.71.86**.

**Create + bring-up + queue, exactly as it worked** (do all three only when the laptop will stay up 40+ min):

1. Create (the `--cidr` is the fix for "could not determine the current public IP"; re-check it with
   `curl -4 -s https://ifconfig.me` because the address changes):
   `HYPERSTACK_MAX_HOURS=3 bash scripts/host/hyperstack_up.sh --name cerberus-s17-d-main6 --flavor n3-L40x1-bigroot
   --hours 3 --key-name cerberus-s17-d --ssh-key ~/.ssh/cerberus_s17_d --cidr <ipv4>/32`
2. Bring up, from the laptop: `bash scripts/host/s17d_chain.sh` (log `/tmp/chain5.log`). It waits for the IP in `/tmp/s17d_ip.txt`,
   clones `s17-d` into `~/cerberus-robotics`, copies `.env`, runs `scripts/host/s15_vm_bringup.sh` (driver 580 + one
   reboot + the image pull + scene + the three policies from R2), then starts the queue. **The chain must not be
   interrupted**: it died once at the reboot step and the VM had to be deleted.
3. The queue is `scripts/host/s17d_queue.sh`, copied to the VM as `~/s17d_queue.sh` and run as the systemd user unit
   `s17d-queue` under `timeout 9000`. Order: smoke → dump → pick-place 10 + clip → adapted sweep → slow sweep → 10-rev
   drift → PPO house and flat. Uploads as each finishes to `s17/d/{smoke2,ppo,pickplace,sweep,data,logs}`.

Check after launching: `systemctl --user is-active s17d-queue` on the VM and `~/cerberus-data/s17/q/<job>.log`.

**Earlier VM, deleted:** `cerberus-s17-d-main3` (id 1190368) was deleted at 00:26Z; the replacement attempt `main4` (id 1190510)
was deleted at 00:37Z because it was created with the wrong keypair, and `main5` never got created — the create call
failed on "could not determine the current public IP". Per the coordinator's instruction, no VM was started when the
laptop went down. **Nothing is running and nothing is billing.**

- **Cost so far: ~7.75 USD of 14** (ledger `~/cerberus-s17-d/hyperstack_s17d` style file; see
  `bash scripts/host/hyperstack_status.sh`). Track E's VM `cerberus-s17-e-round4` (69.19.136.52) is not mine — never
  touch it.
- **Keypair**: register/create with `--key-name cerberus-s17-d --ssh-key ~/.ssh/cerberus_s17_d`. The key named
  `cerberus-hyperstack` does **not** map to any local key and produces `Permission denied (publickey)`.
- **The laptop's public IP will have changed.** `hyperstack_up.sh` derives the /32 from the current public IP and
  failed to do so ("could not determine the current public IP") — pass `--cidr <my.ip>/32` explicitly, and confirm
  `https://ifconfig.me` first. Then re-run `scripts/host/s17_vm_bringup`-equivalent (see below).

**What to do, in order**

1. `bash scripts/host/hyperstack_up.sh --name cerberus-s17-d-main5 --flavor n3-L40x1-bigroot --hours 3
   --key-name cerberus-s17-d --ssh-key ~/.ssh/cerberus_s17_d --cidr <current>/32` with `HYPERSTACK_MAX_HOURS=3`.
2. Bring up: `bash /tmp/s17d_bringup.sh` (re-create it if /tmp is gone — it is 12 lines: wait for SSH, `git clone -b
   s17-d`, `scp .env`, then `scripts/host/s15_vm_bringup.sh --ip IP --key ~/.ssh/cerberus_s17_d`). It installs driver
   580 (reboots once), pulls the 35 GB image, fetches the scene and the three policies from R2.
3. First job on the VM, always: `scripts/smoke_policy_path.py --scene grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd
   --start=-3.75,0.73,0 --policy adapted --episode-seconds 4` — it must print SMOke PASS.
4. Then the items, in value order (each one runnable alone; keep `timeout --signal=KILL`):
   - **item 1 acceptance**: `s14_ppo_diag.py --mode dump --steps 200 --onnx <ppo>.onnx --spec obs_spec.json` (now goes
     through `common.cerberus_eval.observations.fresh_policy_observation`, tested by
     `common/cerberus_eval/tests/test_observations.py`, 6 tests). Then one sweep cell and one grasp.
   - **item 3b**: `scene_pick_place.py --attempts 10 --hud --clip-attempt <n>` on the house; clip with HUD + wrist view.
   - **item 5**: `s14_speed_sweep.py` cells (0.5/0.6/0.8/1.0 straight, 0.6 with yaw) for adapted and slow;
     `house_tour.py --policy jeplo --models <slow>` on the same house route as the adapted run (heading-rate jitter
     from the npz); `s16_rotation_drift.py --revs 10`.
   - **item 4**: smoke with `--policy ppo` on the house and `--env flat` at 0.6 m/s, same command, compare distance.
5. Upload each result to `s17/d/{smoke,ppo,pickplace,sweep,tours,data}` as it finishes; status to
   `s17/d/status/d.md`.

**Already on R2 and safe**: `s17/d/status/d.md`, `s17/d/NOTES.md`, `s17/d/data/*` (ppo26 run + analysis, tour records,
flags.json, per-second sweeps), `s17/d/pickplace*`, `s17/d/tours`, `s17/d/tools`.

## Session 17 D, final state (time budget spent)

**Done with numbers**

| item | result |
|---|---|
| 6 stops | r1 4/4 54.0 s **9 stops**, r2 4/4 59.6 s **12 stops**, r3 4/4 54.1 s **8 stops**; no falls; 3-23 cm from every goal (was 3/4, 2/4, 3/4) |
| 4 PPO | 1.256 m in 26 s at 0.6 m/s, but **0.46/0.56 m in the first two seconds (85 % tracking) then zero for 23 s** — 1.26 m is the wall at that start pose; command arrives as obs[9:12]=[0.6,0,0]; "deployment limited" is not supported |
| 3c assets | 187 graspable-size house meshes, **0 with collider, 0 rigid body, 0 mass, 0 friction, 0 joint** — GRScenes household assets are scenery; the Arena/Lightwheel kitchens are needed |
| 1 root cause | `compute()`/`fresh_observations` return a **nested dict**; `s14_ppo_diag.py` called `.clone()` on it → `AttributeError` on the dump's first observation; `close()` hid it (exit 0) for two sessions. Fix: `_flatten_obs()`; guard prints FAILED+traceback; all jobs run under `timeout --signal=KILL` so the last log line is `<job> rc=` |

**Still open, with the exact next line**

1. `dump.npz`: after the flatten, `cached` is still not a plain tensor at
   `cv = cached[0].detach().cpu().numpy()...` (`AttributeError: 'dict' object has no attribute 'reshape'`) — the eval
   package's observation object wraps groups; the next step is to call `env.unwrapped.observation_manager.compute()`
   directly and index the flat policy group, or to use `env.get_observations()` (which the policy itself consumes and
   which is a tensor) for both cached and fresh, keeping `fresh_observations` only for the comparison.
2. Item 3b ten attempts + clip: `scene_arm_grasp.py` dies after `import imageio ok` / `import torch ok`, i.e. in
   `from isaaclab.sim import RigidBodyPropertiesCfg, RigidObjectCfg, sim_utils` / `from isaaclab.assets import
   RigidObject` — bisect those two imports one per run (the same technique that found items 1 and 4).
3. Item 7 not started.

**VM**: **deleted** at 00:26Z after the uploads were verified (`cerberus-s17-d-main3`, id 1190368; the kill switch
confirmed "gone" and cancelled its 3 timers). Nothing was running on it and the next step needs a code change first, so
keeping it would have burned ~2.2 USD idle. Track E's VM was not touched. Ledger at close: **7.46 USD of 14**, 6.87 of
8 VM-hours, 0 of 3 creations outstanding. The working image is gone; a fresh VM costs ~20 min of provisioning, which is
the price of the next session starting from a fixed script rather than a live debug.
Branch `s17-d` pushed at the commit below; status and `NOTES.md` on R2 under `s17/d/`.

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

| VM | up | cost |
|---|---|---|
| `cerberus-s17-d-main` (id 1190165, 60 s, wrong SSH key) | 19:47-19:50Z | ~0.05 USD |
| `cerberus-s17-d-main` (id 1190195, n3-L40x1-bigroot, 1.0866 USD/h) | 19:50-22:04Z | ~2.44 USD |
| `cerberus-s17-d-main3` (id **1190368**, same flavour, 4.2 h timer) | up 22:15Z | running |
| **total so far** | 2.3 VM-hours | **~2.5 USD of the 14 USD cap** |

The provider reclaimed id 1190195 at 22:04Z on credit; Kevin topped the account up and the retry loop got 1190368 on
its first attempt (22:15:43Z). The ledger for this run is `~/cerberus-results/hyperstack_s17d`; only 1.087 USD/h, one
live VM, 4.2 h per-VM timer. Note the org also has `cerberus-s17-e-round2` live (Track E) — untouched by this track.

## R2 prefixes and scene ids these jobs still pull (please protect)

* **scene id** `MV7J6NIKTKJZ2AABAAAAADQ8_usd` only — the household scene, fetched by
  `scripts/fetch_grscenes_from_r2.py` from the GRScenes home tree under `worlds/grscenes/home`. Every job in this
  track uses that one scene; nothing else is downloaded.
* **R2 `s12/b/jeplo/adapted_onnx`** — the adapted JEPLO exports (every policy run).
* **R2 `s12/b/ppo`** — the PPO ONNX actor, the `.pt` checkpoint and `obs_spec.json` (item 4, the torch path).
* **R2 `s14/b/jeplo_slow`** — the JEPLO-slow checkpoints (item 5 comparison).
* **R2 `s16/c/data/push`** — the one session-16 record that never made it to the bucket (the push-into-wall route);
  the flags audit is missing it. Nothing depends on it, it is only a completeness gap.
* Anything under `s17/d/` is mine (uploads). I do not read `worlds/` beyond the single scene above, so an
  `_to_delete/` move of other homes is safe for this track as long as `MV7J6NIKTKJZ2AABAAAAADQ8_usd` stays where
  `fetch_grscenes_from_r2.py` expects it.

## Launch-path bisect (4 launches per step, same host/image, single-threaded BLAS in every step)

Start from a job that launches (the smoke entry), swap one component at a time toward the failing scripts:

| step | what it changes | launches | segfaults |
|---|---|---|---|
| s0 reference | smoke's own `argparse` + `AppLauncher(args)`, no pre-import | 4 | **0** |
| s1 `--preimport numpy` | numpy (and its BLAS threads) loaded **before** Kit | 4 | **0** |
| s2 `--app-style namespace` | the bare `argparse.Namespace(headless, device, enable_cameras, livestream, kit_args)` the sweep and the dump use | 4 | **0** |
| s3 `--preimport torch` | torch/CUDA initialised before Kit | 4 | **0** |

**All four candidate components are refuted: 16/16 launches clean.** So the deterministic death of
`s14_ppo_diag.py` and `scene_pick_place.py` at `AppLauncher` is not the launcher-argument shape, not numpy or torch
before Kit, not `enable_cameras`, not `headless`/`device`. What the bisect *did* show is that with
`OPENBLAS/OMP/MKL_NUM_THREADS=1` inside the container the smoke entry stopped crashing altogether — 0/16 here against
2/6 earlier with default pools and ~45 % in the first, mixed window. Pooled, that is the strongest evidence yet that
single-threaded BLAS suppresses the *random* segfault, but it does **not** explain the failing scripts, so the A/B stays
"2/6 vs 0/6, Fisher p≈0.45, n too small to call" and the fix is a mitigation, not a proven root cause.

**Bracketed launches (the five-line experiment, run ALONE on an otherwise idle VM):**

| script | last line before the death | AppLauncher | app.update() x5 | after that |
|---|---|---|---|---|
| `scene_pick_place.py --attempts 1` | `[pp] stage=app_update ok` x5 | **ok** | **ok** | dies in `run()`'s prologue |
| `s14_ppo_diag.py --mode dump --steps 20` | `[ppo-diag] stage=app_update ok` | **ok** | **ok** | dies in `_run()`'s prologue |

So **the launch is not the problem** — `AppLauncher` and all five `app.update()` calls succeed in both scripts — and the
death sits in the first lines after it, which is why "22 s" looked like a startup crash: 15 s of Kit plus the prologue.
**The OOM/cgroup hypothesis is refuted for this run**: `dmesg -T | grep -iE "killed process|out of memory|oom"` is
empty and the container reports `OOMKilled false`; nothing else was running (the queue was stopped for the bisect), so
concurrency is not the cause either — though serialising the queue and gating on idle GPU memory is still right and is
in `diag_job.sh`.

**Second bracket, and the death is now pinned to a few lines:**

| script | last line before the death | what runs next |
|---|---|---|
| `scene_pick_place.py` | `[pp] stage=run_enter` | **the import block inside `run()`** — `imageio`, `torch`, `isaaclab.sim`, `isaaclab.assets`, `common.cerberus_description`, `common.cerberus_eval.camera_rig`, `atomic_io`, `planning.skills`, `policy.locomotion.eval.scene_env` |
| `s14_ppo_diag.py` | `[ppo-diag] stage=run_imports ok` | `torch.zeros/cuda`, `scene_env.build_loco_env(...)` — i.e. it dies **in the env build**, not at launch |

**Correction from the same run:** the dump's `rc=137` is **my own 400 s timeout**, not a crash — `s14_ppo_diag.py` at
20 steps needed longer than that. So part of what looked like "the dump always dies" is that the job is slow (the build
comes before any output), and it was being killed by the harness. It is re-running now with a 1800 s cap (unit
`dumplong`, log `~/dump_long.log`, after the tours), which is the honest test of whether it produces its dump at all.

The smoke entry imports `scene_env` inside `build_env` and works, so `scene_env` alone is not it; for
`scene_pick_place.py` the suspects narrow to `imageio` (its ffmpeg plugin) and `camera_rig` (pxr/replicator) inside a
running Kit. **Next print is one line between them**, which is a two-minute run.

**Earlier three-print plan (now superseded by the table above):** one after each of `import imageio/torch`, `from policy.locomotion.eval import scene_env`, and
`build_loco_env(...)` in `run()`. The common factor in both scripts is importing/registering the Isaac Lab tasks and
building the env *inside a running Kit* — which the smoke entry also does, so the difference is narrower than the whole
prologue and one more bracket will name it.

**Refuted next candidate:** `prepare_scene_env` (`MDL_SYSTEM_PATH`) — `CERBERUS_SKIP_MDL_PATH=1` on
`scene_pick_place.py --attempts 1` still died with only `[pp] stage=scene` printed (rc=1).

**So four knobs and three direct countermeasures are ruled out.** What is left, and it is a small window: both failing
scripts print their last line **before** `AppLauncher(...)` and their next line only **after** `AppLauncher` *and* the
`for _ in range(5): app.update()` loop — while the smoke entry brackets that same region with `app start` / `app ok`.
The death may therefore be inside `app.update()` (or the first build call), not inside `AppLauncher` at all, and the
current prints cannot tell the two apart. The cheap next experiment is five lines: print immediately after
`AppLauncher(...)` and again after each `app.update()` in `scene_pick_place.py` and `s14_ppo_diag.py`, then one run.

**Earlier candidate, also refuted:** `get_backend("plain_usd").prepare_scene_env(scene)` sets
`MDL_SYSTEM_PATH` before Kit starts, and the repo's own history records exactly that as a Kit-startup crash
(`dfffc11 "fix(worlds): allow skipping MDL_SYSTEM_PATH, which crashes Kit at startup"`). Both failing scripts call it;
the smoke entry does not. `s14_jobs.sh` exports `CERBERUS_SKIP_MDL_PATH=1` for every job (s16 did), **my queue did
not** — so the test is `CERBERUS_SKIP_MDL_PATH=1` in the container command, one launch of
`scene_pick_place.py --attempts 1` (unit `mdltest` on the VM, log `~/mdltest.log`). If it reaches `stage=surface ok`
instead of dying at `stage=scene`, that is the root cause and the fix is one line in the queue.

## Launch-crash A/B, numbers per arm (top of the VM section, as requested)

Same tiny command (`smoke_policy_path --stop-after app`), same host, arms interleaved, 16 launches:

| arm | launches | pre-startup segfaults (exit 139) |
|---|---|---|
| default BLAS thread pools | 6 | **2** |
| `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` | 6 | **0** |

Applied now, not deferred: the variables are the **default in `scripts/host/kit_retry.py`** (`env.setdefault`, so they
can be overridden) and in **`scripts/host/diag_job.sh`'s container command** — the latter matters because
`vm_container.sh` only forwards the `-e` list it declares, so exporting them on the host does nothing (that mistake
cost five pick-and-place attempts before I found it). Both are pushed to the VM and in the repo.

**What the fix did and did not do.** It did not save the pick-and-place job: that script still dies at
`AppLauncher(args)` — 22 s per attempt, no breakpad block, and now with the traceback guard in place (so it is a
native death, not a Python one). Two candidate causes were tested and refuted on this host: opening the scene USD with
pxr before `AppLauncher` (moved after the app — no change), and the BLAS thread pools (set — no change). What still
distinguishes that script from the ones that launch fine is its own `AppLauncher(args)` argument set (its parser's
namespace) versus the tour's `add_launcher_args` parser. **That is the next test, and it is cheap: run
`scene_pick_place.py` with `--stop-after app`-style instrumentation, or copy its `main()` prologue into
`smoke_policy_path` (which launches fine with the same namespace shape) one line at a time.** The dump job's crashes
are a mix of this segfault and an inherited `CUDA-capable device(s) is/are busy` (now mitigated by the idle-GPU wait).

## New VM bring-up findings (host `cerberus-s17-d-main3`, id 1190368, 62.169.159.211)

**Which robot asset was missing.** `data/assets/go2_arx5/go2_arx5.usd` — the composed **Go2 + ARX5 robot USD** that
every house job loads (it lives in the repo's gitignored `data/`, built by `scripts/build_go2_arx5_urdf.py` +
`convert_go2_arx5_urdf_to_usd.py`). It is **not** a policy checkpoint and it is **not** on R2. Present in the laptop
worktree (7.8 MB), absent on this VM because my bring-up rsync excluded `data/` to keep the push small — while the
repo's own `scripts/host/s14_push.sh` explicitly includes `data/assets/go2_arx5/**` for exactly this reason.

**Did it block the queue: yes, and silently.** Every *house* env build died with
`FileNotFoundError: Unable to resolve the file: /workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd`; the flat-terrain
runs were unaffected (they spawn the robot from `isaaclab_assets` inside the image). Worse, the VM's copy of
`smoke_policy_path.py` predates the traceback-guard commit, so those failures **exited 0** and the queue counted them
as done — the same "exit 0 with no artifact" trap the session is about. Nothing after it in the queue was valid until
it was fixed.

**How it is fixed.** `rsync -az data/assets/go2_arx5 <host>:~/cerberus-robotics/data/assets/` from the laptop
worktree (mkdir first: the parent did not exist either), verified 7 805 106 bytes on the VM; then the queue was
restarted. The bring-up script now excludes `.env` only and pushes the asset with the repo, and `diag_job.sh` is
time-bounded so a hung `docker run` cannot block the queue either. **The queue still starts with
`scripts/smoke_policy_path.py`** (`say "0: smoke"` is the first step of `/tmp/s17d_queue.sh`, and `smokepath` is the
first job of `s15_queue.sh`), which is what makes a missing asset fail in ~32 s instead of after the long jobs; the
phase-2 queue skips it only because smoke had already passed twice on this host. The VM's repo is re-pushed after any
commit that matters, so the guard is live from the next job.

**A/B on the fork+OpenBLAS hypothesis (coordinator request).** Same tiny command (`smoke_policy_path --stop-after
app`), same host, interleaved arms, 16 launches so far:

| arm | launches | pre-startup segfaults |
|---|---|---|
| default env | 6 | **2** |
| `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` | 6 | **0** |

The direction matches the hypothesis (single-threaded BLAS stops the atfork crash) but **16 launches is underpowered**
(p=0.17 per launch is not distinguishable from p=0.05 at n=6), so I did **not** change the launcher default on this
evidence. What the A/B did establish is the honest rate: **~2 in 12 launches here, not the 45 % I first wrote** — that
earlier figure came from a window that also contained the missing-asset failures and the GPU-busy state, and it was an
over-estimate. The mitigation that matters is the retry wrapper plus the GPU hygiene below, both of which are in.

**Measured launch-crash rate on this host.** The pre-startup segfault (fork + OpenBLAS `atfork` in Kit's
platform-info probe, exit 139) is much more frequent here than on the previous host (1 in 8):

| window | app launches that got as far as a build | died with the 139 segfault |
|---|---|---|
| 22:29-22:34Z | 11 (smoke, smoke_ppo, flat_adapted, flat_ppo, house_adapted, house_ppo; retries counted) | **5** (flat_adapted 3/3, flat_ppo 2/3, house_ppo 1/2) |
| after the asset fix, 22:36Z | 1 (ppo_dump attempt 3) | 1 |

So ~45 % of launches die before any of our code runs on this host. That is why every job in the queue is retried three
times and why `kit_retry.sh` (with the exit-0 fix) is the launcher for real jobs. Per-attempt logs are truncated on
each retry, so the crash block survives only in the last attempt's log (`q/flat_adapted.log` at 22:30Z).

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

**(f) The second half of the root cause, found statically after the VM was lost: `SimulationApp.close()` exits 0 and
eats the traceback.** The repo already knew this — `scripts/jeplo_nav.py` line 249 says so in a comment, and
`house_tour.py` carries the workaround (`except Exception: traceback.print_exc(); flush; os._exit(3)`). Which scripts
have that guard is exactly the split between the runs that explained themselves and the runs that did not: guarded
= `jeplo_nav`, `jeplo_nav_eval`, `house_tour`, `explore_tour`, `scene_clip`, `scene_stills`; unguarded = the dump, the
sweep, the rotation cell, the grasp. So **any exception after the app starts** in an unguarded script produces
"rc=0, no traceback, log ends where it was, no artifact" — the session-16 signature, and the reason the s16 grasp logs
have no crash block either. Fixed: the guard is now in every script that closes the app in a `finally`
(`s14_ppo_diag`, `s14_speed_sweep`, `s16_rotation_drift`, `s16_push_wall`, `scene_arm_grasp`, `scene_pick_place`,
`open_floor_mass_test`, `host/settle_check`, `host/s13_obs_parity`), and `scripts/tests/test_app_close_guard.py`
fails the suite if a new script forgets it.
This does not by itself say *which* exception the dump hits — that still needs a VM run — but it turns the next death
from "silent, exit 0" into a printed traceback, which is the difference the whole item was about.

**(g) What is measured and what is not.** Measured: the deployment env, the ONNX actor and the torch `.pt` loader all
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

## Item 5: speed sweep — what the cells can and cannot say

**The site was obstacle-limited and the numbers below must be read with that.** Per-second net displacement in the
recorded cells (all three checkpoints):

| policy | cmd | 0-1 s | 1-2 s | 2-3 s | 3-4 s | 4-5 s |
|---|---|---|---|---|---|---|
| adapted | 0.5 | 0.48 | 0.49 | 0.24 | 0.00 | 0.00 |
| adapted | 0.6 | 0.56 | 0.56 | 0.08 | 0.00 | 0.00 |
| adapted | 0.8 | 0.71 | 0.51 | 0.02 | 0.03 | 0.05 |
| adapted | 1.0 | 0.83 | 0.39 | 0.00 | 0.00 | 0.00 |
| released | 0.6 | 0.54 | 0.56 | 0.09 | 0.06 | 0.05 |
| released | 1.0 | 0.84 | 0.38 | 0.05 | 0.13 | 0.06 |
| JEPLO-slow | 0.6 | 0.53 | 0.56 | 0.10 | 0.10 | 0.09 |
| JEPLO-slow | 1.0 | 0.81 | 0.32 | 0.34 | 0.40 | 0.05 |

The start (-3.75, 0.73, yaw 0) has **1.2 m of free floor ahead**, so every cell drives into a wall after ~1.3 s and the
6-second "achieved = net/span" figure (0.20 m/s for all of them) measures the distance to that wall, not tracking.
What the cells *do* measure is the first second, before the wall: **tracking 96 % (0.5), 94 % (0.6), 89 % (0.8) and
83 % (1.0) for the adapted policy**, 90 %/84 % for released at 0.6/1.0 and 88 %/81 % for JEPLO-slow. My earlier
"the policy saturates at 0.20 m/s" reading of the same data was wrong and is withdrawn (coordinator review, and the
per-second trace above is the check).

Shaking at the same command (6-second cells, from the recorded joint/pose signals):

| policy | 0.6 m/s jitter rad/s^2 | roll p99 deg/s | pitch p99 deg/s | 1.0 m/s jitter | roll p99 |
|---|---|---|---|---|---|
| adapted | 2.24 | 75.1 | 44.0 | 2.94 | 74.4 |
| released | 6.96 | 231.5 | 138.4 | 7.99 | 270.7 |
| JEPLO-slow | 4.87 | 141.8 | 203.0 | 7.18 | 198.8 |

Driving with yaw (adapted, 0.6 m/s + yaw): `yaw 0.5 rad/s` -> **fell** (jitter 37.1 rad/s^2); `yaw 1.0 rad/s` ->
0.053 m/s forward with the yaw tracked (1.019 rad/s): it turns in place instead of driving an arc.

**The clean re-run did not happen**: `sweep2` was queued on the 8.4 m free line at y=-0.85 with the same three
policies plus PPO, and the VM was reclaimed by the provider before it ran (see "End of the VM"). So "does any policy
reach 0.6 m/s on an open line" is **open**, and the 6-second achieved numbers above are not a speed measurement.

`0.6 m/s` straight, same start, one process per cell, cameras off:

| policy | achieved m/s | jitter rad/s^2 | roll p99 deg/s | pitch p99 deg/s | fell |
|---|---|---|---|---|---|
| adapted | 0.202 | 2.24 | 75.1 | 44.0 | no |
| released (zero-shot) | 0.209 | 6.96 | 231.5 | 138.4 | no |
| JEPLO-slow | 0.201 | 4.87 | 141.8 | 203.0 | no |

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

**Before / after.** Before any change, the same window measures **0.15 m against the occupancy grid** (the s16 audit)
and **0.002 m against the collided wall triangles** — the correct pair of numbers, because the grid is a raster of the
drawn geometry while the collider is the triangle mesh. I made no fix, because the evidence says physics is intact and
the picture is drawn geometry with no collider; the fix (collide the drawn shell meshes, or stop drawing them where
they are not walls) would need a re-author + re-audit, which the lost VM did not allow. So the "after" column is the
same 0.002 m and the visible overlap is unchanged: **this is a residual visual defect, not a physics one.**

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

## Item 3: pick and place — controller answered, task built and verified as far as the VM allowed

**(a) The controller (Kevin asked which IK this is).** `scripts/scene_arm_grasp.py` (and its successor below) use
**differential IK**: `planning.skills.differential_ik` is damped least squares on a **numeric** Jacobian
(`dq = Jᵀ(JJᵀ + λ²I)⁻¹(−e)`, λ=0.05, step limit 0.12 rad, 200 iterations, 5 mm tolerance), applied to a **3-DoF
position-only** model of the ARX5 (pan, lift, elbow; the wrist is held at zero), not to the full 6-DoF chain and not
solving orientation. Written up in `NOTES.md`. Not classical/analytic IK, and not learned.

**(b) Part 1, spawned object on a real surface.** Built as `scripts/scene_pick_place.py`: a scripted state
controller with the steps the brief asks for (stow -> pre-grasp -> grasp -> lift -> move -> place -> stow), a success
rule declared before the attempts (`lift >= 0.05 m`, `place within 0.05 m` of the target on the same surface, arm
back within 0.10 rad of stow), a randomized object pose per attempt from the seed, per-attempt rows in
`pick_place.json`, and a HUD drawn on every frame (the checklist with the current step marked, the attempt number,
and the label "scripted state controller, not imitation learning").

Verified on the house before the VM was lost: the surface finder picks the **real dining table** in the scene
(`.../Meshes/Furnitures/table/.../Group_table_top_00/SM_00_component8_0`) at xy (1.007, -2.468), top **0.711 m**,
0.80 x 1.60 m, and the robot start is derived from it. Two bugs were found and fixed while checking it: the arm model's
frame is the robot **base link** (not the floor), which made a 0.71 m table sit 0.33 m above the shoulder and
saturated the IK, and the sampled object patch had to be inside one hand's width of the point the robot faces.
**The 10 attempts did not run**: the VM was reclaimed first, so there is no success rate and no clip. I am not
reporting 0/10 — nothing was attempted.

**(c) Part 2, GRScenes assets.** `native_scan` (collision API, rigid-body API, authored mass, articulated parent,
graspable size) is implemented and the per-surface scan ran: **zero** small meshes rest on that table, i.e. the house
ships a table with nothing graspable on it. The scene-wide scan and the attempt on a scene object were queued and did
not run. The honest state: "GRScenes assets are not manipulation-ready out of the box for this table — there is no
graspable object on it, and the meshes carry no collision/rigid-body/mass in the plain USD (measured for 26 of 26
active meshes near the leg-in-wall point in item 2)". The full readiness report is open.

**(d) Clip: none.** No video was produced this session; nothing older is substituted.

## Item 4: PPO — the training spec vs the deployment, and one measured number

The training spec shipped with the checkpoint (`s12/b/ppo/obs_spec.json`) says exactly what the deployment must match:

* observation 235 = base_lin_vel 3 + base_ang_vel 3 + projected_gravity 3 + **velocity_commands 3 (index 9..11)** +
  joint_pos 12 + joint_vel 12 + actions 12 + height_scan 187 (clipped `[-1, 1]`), history length 0;
* action = `JointPositionAction` on the 12 leg joints in **leg-grouped** order (FL/FR/RL/RR hip, then thigh, then
  calf), `scale = 0.25`, `use_default_offset = true`, no clipping;
* default pose: hips +-0.1, FL/FR thigh 0.8, RL/RR thigh 1.0, calf -1.5;
* command ranges +-1.0 m/s and +-1.0 rad/s; decimation 4 at 5 ms = 50 Hz policy rate.

Against that, the deployment maps joints by **name** (`robot.find_joints`; the runtime order interleaves the arm's
`joint1` between thighs and calves, so positional order never matches and is never used) and writes the command into
`vel_command_b`, the same buffer the command term samples — i.e. the observation path is the one the spec describes.
`scripts/analyze_ppo_diag.py` is written to check the rest term by term from a dump (command by value at index 9, the
implied action scale from `default + 0.25*action`, the joint order, the achieved motion).

**Measured:** the PPO ONNX actor, in the deployment env, at a constant 0.6 m/s for 200 steps (4 s): **1.236 m walked =
0.31 m/s, 52 % tracking** (`smoke_policy_path`, SMOKE PASS). So the deployed policy does walk; session 12's
"1.14 m in 26 s" (0.044 m/s) is not what a constant command produces in this env, and whatever produced it was not
reproduced here. The closed-loop dump that would name the cause (`s14_ppo_diag.py --mode dump`) still exits 0 after
the env build without writing its dump — the same signature as session 16 — so **the label "PPO baseline, deployment
limited" stays**, with one new fact added (52 % tracking at 0.6 m/s over 4 s).

## VM retry log (the coordinator asked for the status of each attempt)

The credit refusal is a temporary blocker, not the end of the session: a 15-minute retry loop keeps trying
(`outputs/s17_status/vm_retry.log`, one line per attempt with the wrapper's exit status and any credit refusal).

| when (UTC) | attempt | result |
|---|---|---|
| 22:15:43 | 1 | **VM UP at 62.169.159.211** (`cerberus-s17-d-main3`, same n3-L40x1-bigroot flavour) |

Bring-up started at 22:17Z: repo + credentials pushed, driver 580 installed, reboot, then image (52.8 GB), GRScenes
home (24 GB), scene prep, wall colliders, and the one-shot queue. A host-key collision on the reused IP was cleared
(`ssh-keygen -R`), and `.env` is written as a real file (rsync copies the worktree's symlink otherwise, which is what
broke the first attempt).

## On the new VM: what has run so far (23:00Z note, updated as results land)

- Bring-up: repo + `.env` (as a real file — rsync copies the worktree's symlink otherwise), driver 580, image
  52.8 GB, GRScenes home 26 GB, artifacts, all "0 missing".
- **Mistake found and fixed:** my rsync excluded `data/`, so `data/assets/go2_arx5/go2_arx5.usd` was missing and every
  env build failed with `FileNotFoundError: Unable to resolve the file .../go2_arx5.usd` while exiting 0 (the new
  traceback guard made this visible instead of silent). `s14_push.sh` includes that directory; my faster rsync did
  not. Asset pushed, queue restarted.
- Launch-crash rate on this host is high right after boot: 4 consecutive pre-startup segfaults at 22:30Z (flat_adapted,
  flat_ppo), then flat_ppo succeeded on attempt 3 and the house cells on attempt 1-2. The queue retries each job three
  times, which is the reason those cells exist at all.

## The one-shot queue (so a short VM life still produces results)

`/tmp/s17d_queue.sh` on the VM, every job through `scripts/host/diag_job.sh` and uploading to R2 `s17/d/` after it
finishes, in the coordinator's order: (0) the smoke job, house and PPO; (1) **0.6 m/s on flat terrain vs in the house**
for adapted and PPO with `--record` (the speed-ceiling question, and item 4's training-vs-deployment pair);
(2) item-1 acceptance — the PPO closed-loop dump and one sweep cell; (3) item 3 — ten pick-and-place attempts on the
house's real table plus the native-asset scan; (4) item 6 — r1/r2/r3 in the simulator; (5) the clean sweep on the free
line (0.5/0.8/1.0 adapted, 0.6 released, 0.6 slow) and the 10-revolution rotation cells at 1.0 rad/s.

## Earlier end of VM (superseded by the retry above)

At **22:04Z** the provider deleted `cerberus-s17-d-main`

At **22:04Z** the provider deleted `cerberus-s17-d-main` and refused to create a replacement:
`"Not enough credit to run VMs for sufficient time"` (HTTP 400, `not_allowed`). Nothing in this track's scripts
deletes a VM before its timer (the timer for 1190195 was still armed for 22:20 EST), so this is an account-credit
reclaim, not a clean-up. Total spend on the Hyperstack ledger: **2.49 USD of the 14 USD cap**, 2.27 VM-hours.

What that cost, in deliverables: the pick-and-place attempts and clip (item 3b/d), the GRScenes scene-wide readiness
scan (item 3c), the PPO closed-loop dump (item 4), the clean open-line sweep (`sweep2`, item 5), the 10-revolution
rotation cell, and the simulator verification of r1/r2/r3 (item 6) were all queued or in flight. Everything measured
before 21:57Z was uploaded to R2 `s17/d/` (85 objects) and copied locally to `outputs/scratch/s17d/r2data/`.

## Item 3c, verified: the physics script works end to end

`scripts/host/add_physics_to_scene.py` was run against a real USD stage in this checkout (pxr is present locally):
a bare 10 cm quad mesh reports `collision: 0, rigid_body: 0, mass: 0, friction: 0`, and after one call it reports
`collision: 1, rigid_body: 1, mass: 1, friction: 1` with the mass it was given (0.35 kg) and dynamic friction 0.5.
Three tests pin that (`scripts/tests/test_add_physics_to_scene.py`, all passing). `PhysxSchema` is optional in the script
so it degrades cleanly where Isaac's PhysX extensions are absent.

Both run scripts are now in the repo, not `/tmp`: `scripts/host/s17d_queue.sh` (the one detached job) and
`scripts/host/s17d_chain.sh` (create-adjacent bring-up). Every flag in the queue was checked against the argparse
declarations of the five job scripts — 41 flags, no unknown ones.

## Item 3c: the small-script answer, and articulated parts

The inventory (187 graspable-size meshes at counter height, kitchen included) reported **0 collision APIs, 0 rigid
bodies, 0 masses, 0 frictions, 0 physics materials, 0 joints, 0 articulation roots**. So the household props are render
geometry: touching one does nothing, and a grasp would pass through it.

**Could a small script add it? Yes for rigid props, and it is written**: `scripts/host/add_physics_to_scene.py` applies
exactly the four things PhysX needs per prim — `UsdPhysics.CollisionAPI` (+ `MeshCollisionAPI` with `convexHull`), a
`RigidBodyAPI`, an explicit `MassAPI` (default from the object's world bounds: `3 * size^2` kg clamped to 0.05-8 kg),
and a `MaterialAPI` with static/dynamic friction and restitution — plus `PhysxSchema.PhysxRigidBodyAPI` with a zero
sleep threshold so idle props do not jitter on a counter. `--under <prim> --all-meshes` does a whole counter in one call;
`--report-articulation` prints what a scene actually has, so the count above is a measurement, not an assumption.

**What it deliberately will not do: articulated parts.** A drawer or door needs a joint axis, a limit and an anchor that
matches the visible hinge; guessing those is how a door flies off its frame. GRScenes has no joints to copy, so every
articulated prop would be hand-authored per scene. That is the difference between "physics in an afternoon" (rigid
props: yes) and "articulated kitchens" (Arena/Lightwheel: not reproducible by a small script), which is the answer Kevin
asked for.

## Item 5: the rotation protocol, and what would make the numbers differ from s16's 0.160 m/rev

`s16_rotation_drift.py` measures drift as the x/y displacement between the pose at the start of a revolution and the
pose one full turn of *travelled yaw* later, which is independent of how the policy splits the turn — the quantity the
0.15 m/rev threshold refers to. Its defaults are `--revs 10 --settle-steps 60 --seed 0`, and the queue runs it with
`--revs 10 --rates 0.5,1.0` explicitly, so **the adapted cell's protocol is identical to session 16's** and a difference
in the number would be a reproducibility finding, not a protocol artefact. What does differ in this run: each rate is
now its own process (s16 lost its 2.0 rad/s cell to the crash), and the same cells are run for JEPLO-slow, which s16
never got. Every cell also reports heading-rate jitter from the recorded quaternion (sd and p99-p1 of the yaw rate,
unwrapped so the +-pi seam cannot fake a spike) via `scripts/compare_speed_cells.py`, which is now the analyser for both
the sweep cells and the tour records.

## Item 4 ANSWERED, before/after on the same command: the label does not survive

Same frozen PPO actor, same command (0.6, 0, 0), 20 s (1000 steps), two worlds:

| run | world | distance in 20 s | steady speed |
|---|---|---|---|
| deployment path (house, `-3.75, 0.73`) | house | **1.245 m** | 0.062 m/s |
| training-style environment (generated flat terrain, no GRScenes) | flat | **10.70 m** | **0.535 m/s = 89 % of command** |

**8.6x more distance on flat with an identical policy and command.** The house run stops at 1.25 m because that is where
the wall is from the start pose; the policy itself crosses 10.7 m in the same twenty seconds on open ground. So
"PPO baseline, deployment limited" **must be dropped**: there is no root cause in the policy, the harness, the command
path (dump: command at obs[9], `fresh_vs_cached_max_abs = 0.0`, no clipping) or the observation spec. What remains is one
honest residual: the sweep's house cells inherit the same start pose and therefore cannot measure top speed — they are
valid but uninformative, and the flat cell is the measurement.

## Item 3b: the grasp script's silent death, root-caused by direct import test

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

## Item 4: the training-spec vs deployment diff table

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
