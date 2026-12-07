# Track B report — the W2a reserve (items 1–3)

Agent `q4trackb`, branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`, 2026-12-07.
Nothing was run on a GPU or a box; no cloud API was called. Read-only research on files and public metadata.
Labels: **MEASURED** (path:line or the exact command and its result), **INFERRED** (from what), **NOT RUN /
NOT FOUND** (what was searched). Machine-readable artefacts: `artifacts.json` (item 3).

Item 3 is written first because the coordinator starts Track C from it.

---

## 1. Why did Q2's attempt to bring up the W2a-pinned stack never reach a pick?

**Short answer: our own code, not the image and not the pins.** The first fatal error was our embodiment importing a
class the W2a Arena does not have (`ImportError: cannot import name 'IsaacLabArenaManagerBasedRLMimicEnv'`). Kit
then shut down with the crash-reporter dump that the first report read as a "startup crash". After that import was
fixed the next run got much further — Kit smoke passed and three more version gaps were found and fixed in sequence
— and stopped at a harness limitation on Lab's own `lift_cube_sm.py`, not at a stack defect. One genuine stack pin
*is* unrecoverable: Sim `6.1.0-rc.26` no longer exists (§2), so the run used Sim 6.1.0 final.

### Which pinned versions were installed (MEASURED, from the record)

`outputs/s17_status/q.md:657-687` (box `cerberus-s17-q9-w2a`, id 1195009, 11:27:26Z → 12:16:33Z; q.md gives box
time only — the date 2026-12-02 is from the session's commit timestamps):

- `docker build --build-arg ISAACSIM_VERSION=6.1.0 --build-arg ISAACLAB_REF=bb0c8e1b9… --build-arg
  ARENA_REF=311d0f0f…` finished in 31m45s (11:29:52 → 12:01:37 box time), image 56.8 GB `w2a-local`;
- inside: **isaaclab 16.4.0** (editable `/workspace/isaaclab`), **isaaclab_arena 0.3.0** (editable), **torch
  2.11.0+cu128** with `torch.cuda.is_available() True`, `import isaacsim` OK (`q.md:660-663`).
- Sim is **6.1.0 final**, not rc.26: rc.26 was already gone from NGC and PyPI when Q2 checked (`q.md:632-644`); §2
  re-verifies that today. The Kit build string is `110.3.0+feature.371399.00c488ae.gl` on both this image and the GA
  image (`q.md:691-700(b)`).

So: Lab and Arena matched their pins exactly; **the Sim pin alone was substituted**, and that substitution was
recorded before the run.

### The first fatal error, exactly

`go2.log` line 62 — quoted with its path and line in `outputs/s17_status/q.md:730-735`:

```
ImportError: cannot import name 'IsaacLabArenaManagerBasedRLMimicEnv' from
'isaaclab_arena.environments.isaaclab_arena_manager_based_env'
```

Independent CPU confirmation of the mechanism (MEASURED in the source trees, no box):

- At Arena `311d0f0f`, only `IsaacLabArenaManagerBasedRLEnv` exists
  (`git grep -n "class IsaacLabArenaManagerBased" 311d0f0f -- isaaclab_arena` →
  `isaaclab_arena/environments/isaaclab_arena_manager_based_env.py:24:class IsaacLabArenaManagerBasedRLEnv(ManagerBasedRLEnv):`),
  and `git grep -c IsaacLabArenaManagerBasedRLMimicEnv 311d0f0f` returns **nothing**.
- Before the fix, our file imported that name unconditionally
  (`git show 2ea9bf4 -- common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py`: the pre-image has
  `from isaaclab_arena.environments.isaaclab_arena_manager_based_env import (IsaacLabArenaManagerBasedRLMimicEnv,)`
  and the class inherits it; the post-image falls back to `IsaacLabArenaManagerBasedRLEnv`).

The same session's first reading — "Kit crashes at startup, exit 139, 5/5 on both drivers" (`q.md:657-671`, commit
`35a03e4`) — was corrected in the next pass (`q.md:689-700(a)`, commit `e2f051b`): **Kit starts**; the script raises
at 20.9-21.5 s and the crash-reporter dump is written on that exit. Two operator-level differences were also named
there: the q9 runner passed only `-e DATA` while every working GA run exports `OMNI_KIT_ACCEPT_EULA`,
`CERBERUS_DRIVER`, `LW_API_ENDPOINT`, `CERBERUS_FUSED_USD`; q11 later made the env identical by construction
(`q.md:744-749`, `docs/arena_spike/q11_w2a_runs.sh`).

The raw `go2.log` itself is on R2 only (`CR2:s17/q/box-q11`, `CR2:s17/q/box-q9`), and R2 listing is blocked today
(§3). **The exact log timestamp inside `go2.log` is therefore NOT FOUND**; the box timestamps above are the outer
bounds.

### Did later runs get further? Yes — two more boxes' worth

| run | result | evidence |
|---|---|---|
| q9 (1195009), 11:27-12:16Z | image built; all 5 python launches exited 139. First read as a startup crash (`q.md:657-671`), corrected to "script raises, Kit exits via the crash reporter" (`q.md:689-700`); the python error behind it is the import below (`q.md:730-735`). The runner also passed only `-e DATA` | `q.md:657-700`, `35a03e4`, `e2f051b` |
| q11 (1195097), 12:52-13:49Z | build 29m39s; **Kit-start smoke passed** (`KIT_SMOKE_OK True`, driver 570.195.03, isaaclab 16.4.0); then three named gaps, each fixed: (1) the Mimic-class import, (2) `backend=None` pre-GA `SimulationCfg` (accepted as `implicit-physx`), (3) `ArticulationView` has no `get_net_contact_forces` (gated behind `CERBERUS_REQUIRE_CONTACT`) | `q.md:761-786`, commit `085a771` |
| q11, fourth blocker | **stopped the harness**: at `bb0c8e1b9` Lab's `lift_cube_sm.py` calls `parser.parse_args()` and constructs `AppLauncher` **at module import** (`scripts/environments/state_machine/lift_cube_sm.py:33,36` in the local Lab clone — MEASURED), so the instrumented harness cannot import Lab's state machine. The prepared fix (execute the file truncated at that line) is `q.md:791-817(iii)` / commit `10f074c`. Per the stop rule the window ended there | `q.md:778-786`; Lab source as above |

**No pick was reached on the W2a pins in any run.** Whether the Go2 recorder step itself ran after the three fixes
in q11 is not stated anywhere in the record — **NOT DETERMINED** (the q11 run log is on R2 only).

### Sources read (and one that does not exist)

Read: `outputs/s17_status/q.md` (1,284 lines; the W2a/q9/q10/q11 sections read in full, the rest covered by its
section outline plus targeted greps), `docs/arena_spike/q9_w2a_runs.sh` and
`q11_w2a_runs.sh` (the two W2a-pinned runners — `IMG=…:w2a-local` at `q11:5`), `q12_ga_runs.sh`, `q13_final.sh`,
`q14_final.sh` (all three `IMG=…:v6-ga`, i.e. **GA-only**, not W2a), `kit_segfault_hypotheses.md`,
`docs/arena_spike/q3/{status,report}.md`, the Q2 branch history (`git log origin/s17-q2`; head `52ff2ad`, plus the
q9/q11 commits `35a03e4`, `e2f051b`, `085a771`, `2ea9bf4`, `10f074c`), the current embodiment and its fix
(`git show 2ea9bf4`), and Arena/Lab source at the pins. **`outputs/s17_status/q2.md` does not exist** — the listing
is `d.md e_gpu_check.md e_round5_main11.log f.md f2.md pp_house_build_dump.log pp_minimal_build.log q.md`. The box
result directories under `~/cerberus-results/` (`hyperstack/`, `hyperstack-s12-b`, `hyperstack-s14`, `-s15`,
`hyperstack_s16c`, `hyperstack_s17d`, `q3_e`, `q3_session`, the `bootstrap-*` dirs) hold no W2a session; the W2a
box's own logs exist only on R2.

### Stack problem or operator problem? (VERDICT)

**Operator/our-code, with real but non-defective stack differences.** MEASURED support:

- the image built and, on the second box, Kit started and a marker printed (`q.md:763-764`);
- the first failure was an import of a class our file assumed, and each later failure was a named API difference
  between our code and the **old** stack (no `SimulationCfg` physics container, no
  `ArticulationView.get_net_contact_forces`), handled by a fallback/gate, not an image or install defect
  (`q.md:767-776`);
- Q3's own re-adjudication: the image is unchanged since 2026-10-25 and Q2 built Arena envs on it >40 times
  (`docs/arena_spike/q3/status.md:24-25`);
- the one unrecoverable *pin* is Sim rc.26 (§2), which made an exact W2a rebuild impossible before the first
  container started (`q.md:632-644`) — an availability fact, not a failure of the run.

Two caveats that keep this from being "the pins are proven good": the fourth blocker was never cleared, so no
W2a-pinned grasp was ever attempted; and the only place the W2a asset existed (`legacy/go2_arx5_assembler.usd`) is
gone too (§3), so even a working W2a stack could not reproduce W2a's robot exactly.

---

## 2. Can each W2a pin be fetched today? (metadata / HEAD only; nothing multi-MB downloaded)

### Pins

| pin | fetchable today? | exact request and result (2026-12-07, MEASURED) |
|---|---|---|
| **Lab `bb0c8e1b9af381bf13064ec3303e17db79e4b6ef`** | **YES** | `GET https://api.github.com/repos/isaac-sim/IsaacLab/commits/bb0c8e1b9…` → HTTP 200, `.sha` = the pin, committer date 2026-08-25T03:04:11Z; `curl -sSI https://codeload.github.com/isaac-sim/IsaacLab/tar.gz/bb0c8e1b9…` → HTTP/2 200, `content-disposition: attachment; filename=IsaacLab-bb0c8e1b9…tar.gz`; **already in the local clone** (`/home/kevin/cerberus-q-scratch/lab`, non-shallow): `git cat-file -t bb0c8e1b9…` → `commit` |
| **Arena `311d0f0fc6724eb953313f04765f76d947982c40`** | **YES** | same API on `isaac-sim/IsaacLab-Arena` → HTTP 200, committer date 2026-09-11T12:00:17Z; codeload HEAD → 200; **local clone is AT it**: `/home/kevin/cerberus-q-scratch/arena-min` `git rev-parse HEAD` = `311d0f0f…` (shallow, so this commit only) |
| **Sim `6.1.0-rc.26`** | **NO** | Both channels checked today, independently: (a) NGC — anonymous pull token from `https://nvcr.io/proxy_auth?scope=repository:nvidia/isaac-sim:pull`, then `GET https://nvcr.io/v2/nvidia/isaac-sim/manifests/6.1.0-rc.26` → **HTTP 404**; same for `6.1.0-rc.25` → 404; controls `6.1.0` → **200**, `6.2.0` → **200**. The full tag list (`/v2/nvidia/isaac-sim/tags/list`, 127 tags) contains exactly one 6.1 tag: `6.1.0` — no `-rc.N` at all. (b) PyPI — `https://pypi.nvidia.com/isaacsim/` → HTTP 200, 5,528 B; versions listed are finals only (4.0.0.0 … 6.0.1.0, 6.1.0.0, 6.2.0.0); `grep -c rc26` → **0** |

So **two of the three W2a pins are still fetchable today; the Sim pin is not.** This matches Q2's 2026-12-02 check
(`q.md:632-644`) and Q3's note (`q.md:643-645`) — re-verified here, not assumed. The nearest Sim for a W2a
reconstruction is **6.1.0 final** (present on both channels).

### The 2026-10-25 image (`kevinkyawthiha/cerberus-remote-v6:v6-ga`)

The image is **not cached locally** (MEASURED: `docker images` → only `osrf/ros:jazzy-desktop`, `ubuntu:22.04`,
`viz-render`). It is **public**, so only metadata was fetched — no layers, nothing pulled:

- Docker Hub tag API `https://hub.docker.com/v2/repositories/kevinkyawthiha/cerberus-remote-v6/tags/v6-ga` → HTTP
  200; amd64 digest **`sha256:da1dc4cf73cb1955f062921d35147bf8fc7519d8c7bca26dbde790a16367b19c`**, last pushed
  **2026-10-25T18:31:19Z**, Hub-reported size 17,255,793,873 B (compressed; the build log records 34.4 GB on disk). The digest is the same one recorded when the image was
  built (`docs/arena_integration_log.md:1176`).
- Manifest (24 KB config blob + layer list) and config blob fetched; the **build ARGs substituted into the layer
  history** are (MEASURED from the config blob):
  `ISAACSIM_VERSION=6.2.0`, `ISAACLAB_REF=e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`,
  `ARENA_REF=276d9731356e77e974173f6c47cf53d719a764a9`, `LIGHTWHEEL_SDK_VERSION=1.0.3`; base
  `org.opencontainers.image.ref.name=ubuntu`, version `24.04`; config `created` 2026-10-25T14:19:54-04:00.

So the Oct 25 image contains **Sim 6.2.0, Lab v3.0.0 `e3f7d9ff`, Arena `main` `276d973`, lightwheel-sdk 1.0.3** — note
**Arena `276d973`, not release/0.4.0 `880f5c1`** (this repo's `docker/remote_v6/Dockerfile:70` pins the same
`276d973`). The rest of the stack is in the image's `/etc/cerberus_versions.json`, which is a *file* inside a layer
and therefore not readable without a multi-GB pull; the recorded values from the build session are torch
**2.11.0+cu130**, rsl-rl **5.5.1**, Warp **1.17**, Python **3.12.14**, isaaclab pkg **28.0.0**
(`docs/arena_integration_log.md:1176-1179`, MEASURED there via `/etc/cerberus_versions.json`; not re-measured here).

Q3's statement about the image: "**The image is unchanged since 2026-10-25**" (`docs/arena_spike/q3/status.md:24`),
with the same digest, so every Q2/Q3 box ran this stack.

---

## 3. Do the W2a artefacts exist anywhere recoverable?

**Short answer: no demo file, video or W2a-era bytecode survives on this laptop, and the object store could not be
listed today (403). The W2a demos were produced on RunPod pod `g3lsuv9jse9of4` on 2026-10-05 under
`data/reports/overnight/<session>/` (the path the W1 section names at `:299`; the W2a entry itself names no path)
and were never committed; the only surviving record of their contents is the integration log's summary line.** Full inventory with sizes and mtimes: `artifacts.json`.

### What W2a produced (MEASURED, from the record, not from a file)

`docs/arena_integration_log.md:330-341` ("W2a", dated 2026-10-05):

- scripted seed demos: **10 successes in 21 attempts**;
- annotation: **7/10** (3 skipped, replay did not complete the task);
- Mimic generation: **20 successes in 155 attempts (12.9 %)**, "**HDF5 3.37 MB, 20 demos, first action shape
  (216, 7)**";
- EA rerun, same Arena `311d0f0f`: **10/10 source, 7/7 annotated, 20/20 generated (3.36 MB)**.

`:299` (W1 section, same pattern): "Raw reports are under `data/reports/overnight/<session>/` … Nothing was
committed or pushed." So the numbers above are the only surviving description of those files; no path, no
checksum, no file was ever named.

### Laptop search (MEASURED; every root and command listed)

Roots: the whole of `/home/kevin` (hidden directories included), `/tmp`, `/mnt`, `/run/media`, `/opt`, `/srv`,
`/var/tmp`, `/usr/local`.

| query | result |
|---|---|
| `fd -t f -H '\\.(hdf5|h5)$' /home/kevin /tmp /mnt` | **2 hits, both upstream IsaacLab-Arena test fixtures** (see below); zero W2a files |
| `fd -t f -H '\\.(mp4|mov|avi|webm)$' ~/Documents/Projects ~/cerberus-results /tmp /mnt` | 6 hits, none W2a (5 in `Projects/reward-centering-vids/`, 1 `~/Downloads/project-demo.mp4`) |
| `git log --all --diff-filter=A -- '*.hdf5' '*.h5'` in this repo | **0 commits** — no demo file was ever committed |
| `git log --all --diff-filter=A -- '*.mp4'` | 0 commits |
| `fd -t f -H 'go2\\.log|pilot\\.log|lab_lift\\.log|versions\\.log' /home/kevin` | 0 hits — the W2a box logs exist only on R2 |
| `fd -t f -H 'w2a.*|.*w2a.*'` | 4 hits: the two `q*_w2a_runs.sh` in this repo and two systemd timer stamps for the deleted boxes; no artefact |

HDF5 files found, both upstream fixtures (MEASURED, `stat`):

| path | bytes | mtime | what |
|---|---|---|---|
| `~/cerberus-q-scratch/arena-min/isaaclab_arena/tests/test_data/test_demo_gr1_open_microwave.hdf5` | 365,180 | 2026-12-02 04:04:43 -05:00 | Arena's own GR1 microwave test demo, shipped at `311d0f0f`; not ours |
| `…/test_sequential_task_mimic_data_generation.hdf5` | 835,528 | 2026-12-02 04:04:43 -05:00 | Arena's own sequential-task mock-generation fixture |

No `data/reports/` directory exists in this worktree or in any of the other six `cerberus-*` worktrees
(`ls data/` → `assets` only; `fd -t d 'overnight|reports'` over `~/Documents/Projects` returns only repo
`docs/reports/` directories and another project's report dirs).

### Object store (BLOCKED today; last recorded inventory used instead)

The brief says the remote is `r2`; on this laptop `rclone listremotes` prints **`r2remote`**. The bucket name is
**`cerberus-robotics`** (named in `docs/arena_spike/q3/evidence/box_1204007/OPERATOR_NOTES.md:36`; not a
credential). Listing only, nothing downloaded, no config read:

```
rclone lsf r2remote:                                       -> 403 AccessDenied (ListBuckets)
rclone lsf --max-depth 1 r2remote:cerberus-robotics         -> 403 AccessDenied (ListObjects)
rclone lsf r2remote:cerberus-robotics/s17/q                 -> 403 AccessDenied (ListObjects)
```

**MEASURED: the laptop's rclone credential can no longer list the bucket.** (Q3's box used its own scoped
`rclone.conf`; Q3's status records a rotation instruction for R2 and the other keys.) This is why item 3 cannot be closed from
the store today.

The last full R2 inventory on this laptop is **`docs/storage_audit.md`** (2026-11-21; method `rclone lsf -R
--format sp` + `rclone size --fast-list`, "Nothing was downloaded"). It lists **every top-level prefix and,
for each, objects/size/oldest/newest**: `backups/` 1, `cache/` 1, `jobs/` 596, `locomotion/` 465, `migration/` 308,
`scene_admission/` 68, `slam/` 18, `spike/` 45, `worlds/` 22,492. There is **no `s17/` prefix** (the s17 runs are
later) and **no W2a-named prefix**. The only 2026-10-25 prefix is `migration/ga_upgrade_2026-10-25/` (9 objects,
1.0 MiB — build logs, too small for the 3.37 MB HDF5). `migration/` is 0.23 GiB of Phase-0.5/H4 evidence, itemised
per sub-prefix, with no W2a demo. **INFERRED (strong): no W2a demo file was on R2 as of 2026-11-21**; today's
inability to list leaves a small residual chance that one was uploaded after that date, but nothing in the repo
says it was (W2a predates the s17 upload conventions by two months).

### Scripts and bytecode (FOUND, but successors — not the W2a code)

The producer chain is named in the record; the files now in the repo were first committed **after** W2a ran
(2026-10-05). MEASURED (`stat`, `git log --follow`):

| file | bytes | mtime | first commit |
|---|---|---|---|
| `scripts/record_scripted_demos_go2_arx5.py` | 20,671 | 2026-12-01 12:45:02 | `77d9083` 2026-11-06 |
| `scripts/arena_mimic_go2_arx5.py` | 80,660 | 2026-12-05 01:35:55 | `fbfdc88` 2026-12-01 |
| `policy/manipulation/go2_arx5_stack/waypoints.py` | 10,283 | 2026-12-01 12:45:02 | `c3f0714` 2026-11-06 |
| `policy/manipulation/go2_arx5_stack/mimic_env.py` | 7,537 | 2026-12-01 12:45:02 | `5d55828` 2026-11-21 |
| `policy/manipulation/go2_arx5_stack/register.py` | 2,496 | 2026-12-01 12:45:02 | `c3f0714` 2026-11-06 |
| `policy/manipulation/go2_arx5_stack/env_cfg.py` | 18,704 | 2026-12-02 16:24:55 | `94eb243` 2026-12-02 |

**No bytecode**: `fd 'waypoints.*\\.pyc|record_scripted.*\\.pyc|arena_mimic.*\\.pyc'` → 0 hits.

The chain, as recorded (`docs/arena_mimic_check.md:345-361`, `docs/arena_integration_log.md:337`):
seed = `record_scripted_demos_go2_arx5.py` with `ScriptedPickPlace`; annotate = Lab `annotate_demos.py` auto mode
via the **in-process port** (Lab's own script reads `args_cli.headless`, gone on the Lab 3.0 line); generate =
Lab `generate_dataset.py` through the Arena interop callback. The **exact W2a command line is NOT FOUND** (it was
on the pod log; no pod log survives locally).

### The W2a asset, separately

`docs/embodiment_asset_composition.md:3` names the W2a robot as `legacy/go2_arx5_assembler.usd` (31.5 MB). That
file does not exist anywhere (`fd 'legacy'` under `data/` → 0). The repo holds only the later URDF-converted
`data/assets/go2_arx5/go2_arx5.usd` (7,805,106 B, 2026-12-04). So **the demo data and the asset it was produced
on are both unrecoverable locally**, which matches Q2's finding that the assembler asset's geometry lived in a
session layer that was never saved (`docs/arena_integration_log.md:715`, `:832`).

### What would be needed to recover anything

1. A working R2 credential (or Kevin's listing from a terminal) to enumerate `cerberus-robotics` and diff against
   `docs/storage_audit.md`; if any W2a HDF5 exists it would be under a pre-s17 prefix this audit did not itemise,
   or under a new one.
2. Failing that, the RunPod account's own pod list/history for `g3lsuv9jse9of4` — pod filesystems are ephemeral,
   so this is a long shot.

---

## What this means for the plan

**The stack half is recoverable only approximately; the demos are not recoverable from anything on this laptop.**

- *Stack:* two of the three W2a pins are fetchable today (Lab `bb0c8e1b9`, Arena `311d0f0f`, both HTTP 200 and both
  already on disk), but the Sim pin `6.1.0-rc.26` is gone from both NGC (404; the full 127-tag list has no rc) and
  the NVIDIA PyPI index (finals only; zero `rc26`). A near-W2a rebuild (Sim 6.1.0 final + the exact Lab/Arena pins)
  is buildable in ~30 min and has already been built once; it does **not** reach a pick, and what stands in the way
  is our harness (Lab's `lift_cube_sm.py` runs `AppLauncher` at import) plus the missing W2a assembler asset, not a
  stack break. So Track B item 4 (the W2a revival box) can be *attempted*, but it cannot reproduce W2a exactly, and
  its first cost is a harness fix, not a GPU hour. Rung R of the plan asks whether "this stack [can] grasp a
  cube when nothing of ours is involved" — Sim 6.1.0 + Lab `bb0c8e1b9` + Arena `311d0f0f` is still the only tree that
  would answer that, and it is buildable today.
- *Demos:* none of the 10 seed / 7 annotated / 20 generated HDF5s, no video, and no W2a-era bytecode exists on this
  laptop; `data/reports/overnight/` (where the record says they lived) is absent from every worktree; no HDF5 was
  ever committed; and R2 cannot be listed (403 with the laptop credential). The last full R2 inventory (2026-11-21,
  `docs/storage_audit.md`) has no W2a prefix and no `s17/` prefix. **Track C should be planned as if there are no
  W2a demos**, and only started from a fresh R2 listing if Kevin can provide one. Even if a file surfaces, it was
  recorded on a different robot asset and a different stack, so its value is a format/schema reference, not a
  training set.

## Could not determine (and what would settle it)

| # | open question | what would settle it |
|---|---|---|
| 1 | the exact timestamp and full surrounding text of `go2.log:62` | a working R2 listing/read of `s17/q/box-q9` or `s17/q/box-q11` |
| 2 | whether the Go2 recorder step itself ran on the q11 box after the three compat fixes | same (`box-q11/go2.log`) |
| 3 | whether any W2a HDF5 exists in `cerberus-robotics` today | `rclone lsf -R --format sp` from a credential that can list the bucket (Kevin), diffed against `docs/storage_audit.md` |
| 4 | the exact `/etc/cerberus_versions.json` of `v6-ga` (torch/rsl-rl/Warp/py pins) | a pull of the image (multi-GB, forbidden here) or a `docker run ... cat /etc/cerberus_versions.json` on the box |
| 5 | the exact W2a command lines (not just the documented pipeline) | the pod logs, which are ephemeral |
