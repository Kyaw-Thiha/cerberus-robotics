# BOX_HANDOFF — Track Q3 E-series (2026-12-07)

Everything below is CPU-verified on the laptop. The box is yours (the coordinator's): this track never creates,
deletes or SSHes into one. Read §1 and §8 before starting; the whole run is one command.

## 1. What to run (one command, from the repo checkout on the box)

```bash
cd ~/cerberus-q3                      # the s17-q3 checkout, with the assets copied in (§2)
bash docs/arena_spike/q3/box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> 0.6
```

* `<R2_BUCKET>` and `<R2_PREFIX>` are the bucket name and prefix. Both are **required positional arguments with no
  defaults**; neither is a secret. Everything lands under `<PREFIX>/…` (§5).
* `<SESSION_START_EPOCH>` is the box **create** time in epoch seconds, e.g.
  `$(date -d '2026-12-07T12:00:00Z' +%s)`. The driver subtracts it from `time.time()` and stops before a variant (and
  before the video) when the 0.6 h budget is gone. Passing the script start instead of the create time overstates the
  remaining budget by the setup minutes; pass the create time.
* `0.6` is the next session budget in hours (the cap; the previous session used 0.7). Override only with a
  logged reason.

The only credential is the rclone remote **`r2`** in `~/.config/rclone/rclone.conf` (mode 600), installed by the
coordinator. The script exports `RCLONE_CONFIG=/run/secrets/q3-rclone.conf` (a read-only mount of that file) and
`Q3_R2_TARGET=r2:<bucket>/<prefix>`; **no other environment variable is required**. There is no repo `.env` on the
box, and the script never reads one.

## 2. What to ship to the box

Ship the branch `s17-q3` checkout (any method you use for the other tracks), then copy these three **gitignored**
assets into it — the code cannot rebuild them on the box (the URDF's mesh paths point at the laptop's `third_party/`):

| file | bytes | md5 |
|---|---|---|
| `data/assets/go2_arx5/go2_arx5_patched.usd` | 13,016,856 | `44b8980a9fe63dfdbc1b4d41f3cf6e87` |
| `data/assets/go2_arx5/go2_arx5_padboxes.usd` | 12,879,180 | `54ff359dc7b03235abf98e22434606e8` |
| `data/assets/go2_arx5/go2_arx5.urdf` | 25,965 | `8a3480aa7aa9c3df7dc1376415bdf856` |

`go2_arx5_padboxes.usd` **must be this build** (2026-12-07, md5 above): the boxes are 15 × 5 × 18.328 mm with the
inner face on the measured pad face, and **all four** existing finger hulls are deactivated — the converter's
instance-proxy hull (`link7/link7_1/link7`) *and* the patch's `colliders/link7_collision`, on both fingers. The
2026-12-07 gate found the earlier padboxes build still had the converter wedge active, so an older build is not a pad
box at all; the read-back gate now rejects it (`pad_box_*_hull_inactive`) and E1/E2 would be marked NOT RUN. `prep`
prints the md5s, so the run log proves which asset was used.

Code that matters (all in the checkout): `docs/arena_spike/q3/{box_session.sh, q3_arena_driver.py, q3_arena_run.py,
q3_arena_fake.py, q3_e_rules.py, q3_contacts.py, q3_readback.py, q3_video.py, upload.py, verdicts.py}` and the shared
`common/cerberus_compat/contact_geometry.py` (xyzw fix).

## 3. Image and install steps

Same as the previous Q3 boxes: Ubuntu 24.04 host with Docker and the NVIDIA driver working (`nvidia-smi`), image

```
kevinkyawthiha/cerberus-remote-v6:v6-ga
```

```bash
docker pull kevinkyawthiha/cerberus-remote-v6:v6-ga
# The image entrypoint is /start.sh, so a plain `docker run IMG nvidia-smi` HANGS; override the entrypoint:
docker run --rm --gpus all --entrypoint nvidia-smi kevinkyawthiha/cerberus-remote-v6:v6-ga -L
```

Operator finding (box 1204007): the image pull is interrupted by the driver reboot; **re-run `docker pull` after the
reboot** before the GPU gate. The first pull is not resumable across the reboot.

Host GPU setup is unchanged from the previous Q3 boxes: the same driver/reboot procedure that produced a working
`nvidia-smi` and `--gpus all` (the q3_box_run*.sh sessions used 580 + one reboot). This session adds **no** install
step. No installs inside the image either: it already has `/isaac-sim/python.sh`, torch+CUDA,
`usd-core`/`PhysxSchema`, `rclone`, `numpy`, `imageio` (with its own ffmpeg), and the Lab 3.0 stack. The host needs
`rclone` for the copy-back only.

The container runs as:
`docker run --rm --gpus all --ipc=host --entrypoint bash -e OMNI_KIT_ACCEPT_EULA=YES -e CERBERUS_DRIVER=warp
-e LW_API_ENDPOINT=https://api-dev.lightwheel.net -e RCLONE_CONFIG=/run/secrets/q3-rclone.conf -e Q3_R2_TARGET
-v <repo>:/workspace/cerberus -v ~/cerberus-data/s17/q3:/workspace/cerberus-data/s17/q3
-v <rclone.conf>:/run/secrets/q3-rclone.conf:ro <image> -lc "<command>"`
(`box_session.sh` does this; do not hand-assemble it.)

## 4. Steps, expected wall clock, and what each one proves

| step | what runs | expected | notes |
|---|---|---|---|
| image pull | `docker pull` (if not cached), re-run after the reboot | 3–8 min | biggest variance; count it against the 36 min |
| `prep` | asset md5s, torch CUDA, `pxr.Usd`/`UsdPhysics`, `PhysxSchema` | 1–2 min | **stops the session** (exit 3) on `PREP_FAILED`; `PREP_OK_WITH_WARNINGS` means assets+torch+Usd are fine and only the bare-interpreter PhysxSchema check is unverified |
| `experiments` | `q3_arena_driver.py --mode real --stage e` | 18–24 min | six fixed variants × 3 trials, one process each, upload after each |
| `video` | `q3_video.py`, one process per planned recording | 3–9 min | only if ≥ 0.15 h remains; up to 3 entries, one retry each |
| `sweep` | `rclone copy` of the host data dir | < 1 min | runs after **every** step, so logs are never lost |

Within `experiments`, the driver may add rule-driven variants (R1/R2/R3) — each ~3–5 min, budget-gated. The fixed six
are ordered E4, E5, E0, E1, E2, E3. R4 is evaluated after E4 and can stop the session before E5.

### Variants

| name | asset | cube | other knobs | question |
|---|---|---|---|---|
| E4 | patched | normal (0.048 m measured) | drive 1e3/1e2/50, offset 0 | control; repeats Stage A |
| E5 | patched | **4.0 cm** (in-process scale) | same | does W2a's cube size change the wedge interaction? |
| E0 | patched | **none** | colliders disabled + kinematic | is the rise an arm/controller effect, not contact? |
| E1 | pad boxes | **none** | — | same, flat pads |
| E2 | pad boxes | normal | — | is the wedge the cause? |
| E3 | patched | normal | arm joint gains **×3** | does a stiffer arm hold stop the rise? |

E0/E1 “no cube” = the pick object is kept (so the recorder's pose reads and the arm plan are unchanged) but made
kinematic, shrunk to **1 mm**, and its colliders disabled — two independent mechanisms because the spawner's property
write may not reach colliders inside the cube's instanceable reference. The read-back gate accepts either no enabled
collider or an edge ≤ 2 mm, and requires the kinematic flag; a silently ignored override aborts the variant instead
of producing a number. Caveat, logged in the verdict: the frozen cube stays at its spawn height (~6 mm above where the
E4 cube settles), so E0/E1 close at a slightly different absolute workspace height; the rise is still the arm's close
reaction, which is what the variant isolates.

E5 resize: Arena's `dex_cube` is a `UsdFileCfg` with `scale=(0.8, 0.8, 0.8)` and a **measured 0.048 m** built z extent
(box 1204088 read-back; the earlier 0.052 came from rest-height inference and was wrong — with it the E5 gate saw
0.036923 m and correctly refused). The driver now replaces the spawn scale with `0.8 × 0.040/0.048 = 0.6666667`
**before `gym.make`** (in-process, no re-import) and the read-back gate measures the built cube's z extent (must be
0.040 ± 3 mm). If it cannot, E5 is marked NOT RUN and the
driver runs **E5B**, a procedural 4.0 cm box (`--pick_kind box --pick_box_size_m 0.04`), labelled as the substitute in
`verdict_E.json`. E5B is the closest cube that can be built in-process without the STL tree.

E3 changes exactly the six `arx5_joint*` groups: stiffness 50/50/80/30/30/20 → **150/150/240/90/90/60** N·m/rad and
damping 3/2/3/3/2.5/1 → **9/6/9/9/7.5/3**. The gripper stays 1e3/1e2/50 N. The gate checks every arm group against
`ARX5_ACTUATOR_GAINS × 3` and checks the gripper did **not** scale.

### Per-trial logging (every trial)

`eef_rise_mm` (end-effector height change during the close, signed), `arm_joint_tracking_err_rad` (max |q − q_target|
over joint1..6, plus per-joint), finger separation and travel, cube displacement, and raw PhysX **contact normals**
between each pad and the cube. The normals come from a `RigidContactView` created on the **cube** (the task's
`contact_sensor_dex_cube` proves the cube carries the contact-report API) with the two pad bodies as filters; the
Arena path has no pad sensor. If the view cannot be created, each trace row records
`pad_cube_contacts.available=false` with the reason, plus the cube's net contact force (direction only) — it is
**NOT RUN**, not zero.

### Rules the driver applies by itself

Thresholds use the **max rise over the 3 trials** (one repeat means Stage A repeated). R4 (E4 < 10 mm → stop), R5 (E5 < 5 mm and HELD ≥ 2/3 → H1 support; E5 ≥ 15 mm → wedge not primary), R1 (E0 ≥ 10 mm →
arm holds ×3 and ×10 with no cube until < 5 mm, then the cube at offsets 0 and −0.012), R2 (E0 < 5, E4 ≥ 15, E2 < 5 →
pad-box offsets −0.012/−0.019 then 10 attempts at the best), R3 (E0 < 5 and E2 ≥ 15 → pad friction override + log
normals + cube collision approximation), anything else → stop. Every extra run is budget-gated; the thresholds are
constants in `q3_e_rules.py`.

## 5. R2 layout

```
<PREFIX>/E/<VARIANT>/summary.json          # spec, per-trial metrics, tags, rise, contact summary
<PREFIX>/E/<VARIANT>/readback.json         # requested vs observed; ok=true or the error
<PREFIX>/E/<VARIANT>/physics_dump.json     # built env: actuator gains, dt/decimation, cube/scale, sensor
<PREFIX>/E/<VARIANT>/trace.jsonl           # recorder rows + arm tracking + pad_cube_contacts per close/lift step
<PREFIX>/E/<VARIANT>/contact_normals.jsonl # per-step raw contact points/normals/forces (streamed)
<PREFIX>/E/<VARIANT>/report.json           # recorder report (attempt statuses)
<PREFIX>/E/<VARIANT>/run.log               # recorder stdout/stderr
<PREFIX>/verdict_E.json                    # all variants, rules, trials table, budget, contact summary
<PREFIX>/video_plan.json                   # which recordings to make (E4, best, maybe E2)
<PREFIX>/video/<NAME>/attempt_00.mp4       # real time (10 fps capture)
<PREFIX>/video/<NAME>/attempt_00_0p25x.mp4 # 4x slowed copy (ffmpeg), when the encoder allowed
<PREFIX>/video/<NAME>/still_000..002.png   # first/middle/last frame per attempt
<PREFIX>/video/<NAME>/report.json, video_summary.json
<PREFIX>/{prep,experiments,video_*,session}.log
```

## 6. Kill-safe design

* One process per variant. The recorder writes `trace.jsonl` at the end of each attempt; the driver then writes
  `summary.json` and **uploads summary, read-back, dump, trace, report and contact JSONL before the next variant
  starts**. A crash or timeout loses at most the variant in flight.
* `contact_normals.jsonl` is written per step and flushed, so it survives even a mid-variant crash.
* The host data dir (`~/cerberus-data/s17/q3`) is outside the container; `box_session.sh` runs an rclone sweep after
  every step, so a container failure leaves logs on the host and they reach R2 at the next sweep.
* If the box dies, the last sweep is the last uploaded variant; everything before it is intact on R2.
* `verdict_E.json` is written and uploaded at the end even when the run stopped early (`stopped`, `missing` list the
  variants that did not run).

## 7. Copy back to the laptop

On the laptop, with the coordinator's rclone config:

```bash
mkdir -p ~/cerberus-results/q3_e
rclone --config <scoped conf> copy r2:<BUCKET>/<PREFIX> ~/cerberus-results/q3_e
```

Exact files to hand to Q3 afterwards: the whole tree above, in particular `verdict_E.json`, every
`E/<VARIANT>/{summary.json,readback.json,physics_dump.json,trace.jsonl,contact_normals.jsonl}`, and
`video/<NAME>/*.mp4`. A tarball of the data dir also works:
`tar -czf q3e.tgz -C ~/cerberus-data/s17/q3 .`.

## 7a. Postmortem of box 1204007 (2026-12-07) — read before the next launch

The E-series box launched E4 twice and Isaac Kit died at startup both times with **exit 139 (SIGSEGV)**:

```
libscipy_openblas64_-fdde5778.so!blas_thread_shutdown_+0xdf -> __libc_fork+0x41 -> libomni.platforminfo.plugin.so
```

`appState=startup`, uptime 11 s, build 110.4.0, `isaacsim: null`. This is the known OpenBLAS thread-shutdown/fork
crash. It is **intermittent, not new**: the same signature hit the S0 smoke on 2026-12-04
(`evidence/S0_smoke/groups/smoke/launch/attempt_2/core_dumps/crash_2026-12-04_06-27-11_35.txt`, `appState='startup'`,
uptime 11 s) and that launch succeeded on a retry; boxes 1198387/1198108/1199984 ran Arena launches with the same bare
launcher and no BLAS variables. The repo's remedy is `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`
(`scripts/host/kit_retry.py:218`, `scripts/host/s17d_queue.sh:27`); its own note is 2 crashes in 6 launches with
default BLAS threads and 0 in 6 with them set (n=6, not proof), so **prevention is INFERRED**. Why 1204007 crashed
twice in a row when earlier boxes did not is **NOT KNOWN**.

What is now fixed in code:
* `box_session.sh` passes those three variables plus `PYTHONFAULTHANDLER=1` to every container.
* Every Kit launch site (both driver launches and `q3_video.py`) uses `q3_launch.launch_with_crash_retry`: a
  non-zero exit with the startup-crash signature and no artefacts is relaunched, **up to 3 launches per logical
  attempt, 5 s apart**. A relaunch is not a trial. Every launch (index, rc, seconds, signature) is in `launches.json`
  and the variant `summary.json`; crashes count against the budget before a relaunch.
* Three crashes mark the variant **NOT RUN** with reason `kit_startup_crash x3`; the series continues to the next
  variant, except E4 (no control -> stop) as before.

`prep` on 1204007 printed `pxr None` / `PhysxSchema absent` yet `PREP_OK`. `pxr.__file__ = None` is normal for a
namespace package; `PhysxSchema` is registered by the omni.physx extension at Kit startup, so its absence in the bare
`/isaac-sim/python.sh` prep interpreter is **likely a prep artefact**, not proof of a broken image (not verified on
this laptop). Prep now checks `pxr.Usd`/`UsdPhysics` (the readback's real dependency) as fatal and reports
`PREP_OK_WITH_WARNINGS` instead of a bare `PREP_OK` when `PhysxSchema` is absent.

Consequence: E4 had 0 trials, no `readback.json`, no trace; E5-E3 never ran; the video plan was `run:false` and no
video was produced. Evidence: `evidence/box_1204007/`, `report.md` §2.

## 7b. Postmortem of box 1204088 (2026-12-07, q3f) — read before the next launch

`prep` printed `PREP_OK_WITH_WARNINGS` as intended; there was **no Kit startup crash** (the v2 retry never fired).

* **E4 ran and repeated Stage A:** rise 23.7 / 26.0 / 21.3 mm, mean 23.67, 0/3 held, no tags; close-end pad-face
  offsets numerically identical to `evidence/stage_a/Z0p0/`.
* **E0 ran (no cube):** rise 2.4 / 2.4 / 1.4 mm, mean 2.07, 0/3 held; read-back confirms a kinematic 0.923 mm cube.
  The rise needs cube contact.
* **E5** was refused by the gate: observed cube edge **0.036923** for a requested 0.04. The built default edge is
  **0.048 m**, so the scale override worked but used the old 0.052 base. Fixed (0.048). E5B failed the procedural-box
  contact-sensor check (`pick_box` has no contact reporter); do not chase it.
* **E1/E2/E3** each died in ~2.3 s with `torch.cuda.init() -> RuntimeError: No CUDA GPUs are available`, reproduced in
  a second invocation. At 18:58:33Z `nvidia-smi` was healthy (L40, 41 C, 926 MiB/46068 MiB, 1 %, ECC on, persistence
  on) and `dmesg` had no Xid and no bus-drop; the only NVRM line was the 18:38:55 module load. The GPU answered
  nvidia-smi, but a fresh container's torch saw no device. **Cause unknown.** Before the next experiment, run in the
  same container:
  `docker run --rm --gpus all --entrypoint /isaac-sim/python.sh IMG -c "import torch;print(torch.cuda.is_available())"`.
  If it prints False, stop and recreate the container/host state instead of burning the headroom on Kit launches.
* **Contact normals NOT RUN:** the probe returned `prims not found (cube=None, pads=[None, None])`; every
  `contact_normals.jsonl` is 0 bytes. The lookup now falls back to a stage-wide name scan (CPU-tested).
* **Video:** E4 started 18:50:13Z, hit RTX `ERROR_OUT_OF_DEVICE_MEMORY` (`vkAllocateMemory failed`,
  `RM-Pooled Buffer Memory`) and produced no mp4/png; it was killed at the coordinator's instruction and not retried.
  Do not spend headroom on video.
* **Second invocation defect:** `--only E2,E3` reran the whole series because `--only` was ignored, and E4/E0 counted
  as successful because the first run's report/trace were already on disk. Both are fixed: `--only` filters the fixed
  list, and an artefact counts only if written during the launch (mtime). The results directory's `verdict_E.json` is
  from that second invocation; the E4/E0 numbers in it are the first run's trace, not new physics.

## 8. First five minutes on the box (what to watch)

1. `prep` prints the asset md5s, `torch cuda True <gpu>`, `pxr.Usd/UsdPhysics import ok`, and either `PREP_OK` or
   `PREP_OK_WITH_WARNINGS` (PhysxSchema absent in the bare interpreter) or `PREP_FAILED`. Only `PREP_FAILED` means do
   not start. A warning is expected on this image and is not a reason to stop.
1b. In the same container, before `experiments`: `nvidia-smi -L` **and** `python -c "import torch; print(torch.cuda.is_available())"`.
   If torch reports False while nvidia-smi is healthy, stop; this is the box 1204088 failure.
2. `experiments` logs `launch E4 (...)` then `E4 launches=N crashes=M success=...`; a startup crash is relaunched
   automatically (up to 3 per attempt, 5 s apart) and is not a trial. E4 logs `rise [...] mm held …` within ~5 min of
   Kit starting; the R4 line right after it tells you whether Stage A repeated. Three crashes in a row are NOT RUN
   (`kit_startup_crash x3`); for E4 that stops the session, for any other variant the series continues.
3. Each variant logs `READ-BACK NOT OK: …` if an override did not apply. That variant is marked NOT RUN; the series
   continues (except E4, which stops it — there is no control).
4. The contact probe logs into `physics_dump.json`/the trace only via `pad_cube_contacts`. If it says
   `available: false`, the normals are NOT RUN; the rest of the metrics are still valid.
5. The video step only starts if the plan says `run: true` and ≥ 0.15 h remain. A first failure is retried once at
   480×270 with one camera; stills are uploaded even when the MP4 fails. An RTX OOM is the known cause.

## 9. Budget

* **Track headroom: 0.2201 h / 0.3496 USD.** Track so far: **4.2799 h / 4.6504 USD** of 4.5 h / 5.0 USD (boxes
  1198108, 1198387, 1199984, 1203985, 1204007, 1204088). There is no separate next-session cap: the whole remaining
  headroom is **0.2201 h**, enough for one short box with setup and **one** experiment (E2 first). A full six-variant
  run, a bisect or a video does not fit.
* The script's `remaining_h` and the driver's checks use `now − <SESSION_START_EPOCH>`. The driver estimates 0.06 h
  per fixed variant, 0.05–0.06 h per extra, 0.20 h for the 10-attempt run, and the video gate is 0.15 h. A crash
  chain costs its real seconds and is checked against this gate before every relaunch.
* After the box: record its create/delete timestamps and add the row to `spend.md`, `status.md`, `report.md` §6.
* One box, one experiment launch. Do not create a second box without checking the 4.5 h / 5.0 USD cap.

## 10. CPU verification already done (run these again if you change anything)

```bash
python3 -m pytest docs/arena_spike/q3/tests common/cerberus_compat/tests -q
# 211 passed, 2 skipped (2026-12-07, laptop)
python3 docs/arena_spike/q3/recompute_geometry.py \
  --trace docs/arena_spike/q3/evidence/arena/trace_V0.jsonl \
  --trace docs/arena_spike/q3/evidence/stage_a/Z0p0/trace.jsonl
python3 scripts/host/preflight_ga_api.py          # 24 chains, 0 missing  -> evidence/preflight_ga_api.txt
python3 docs/arena_spike/q3/q3_preflight_attrs.py # 25 chains, 0 missing  -> evidence/preflight_ga_api_q3.txt
```

The E-series CPU gate runs the **real** driver, writers, read-back verifier and rclone upload against a local-directory
remote named `r2` (the same name the box has) for seven fake scenarios; the end-to-end cases are in
`tests/test_e_driver_gate.py` (default full tree, R4 stop, R1 chain, E5 read-back failure -> E5B, budget exhausted),
and the remaining branches are unit-tested in `tests/test_e_rules.py`. `evidence/session_prep/tests.txt` has the
counts, `verdict_E_fake_default.json` the full-tree verdict, `readback_E4_fake.json` /
`readback_E1_padboxes_fake.json` the gate documents.

## 11. Secrets

No `.env` was read, sourced, copied or printed by this session; the box gets only the scoped rclone config. If any
value that looks like a key appears in a log or tool pane, stop, do not copy it, and rotate it (the 2026-12-05 report
already lists W&B/R2/RunPod/Vast/Hyperstack as rotated-or-to-rotate after an earlier display leak).
