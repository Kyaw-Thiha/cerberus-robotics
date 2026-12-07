# Track B report — the W2a reserve (items 1–3)

Agent `q4trackb`, branch `s17-q3`, worktree `/home/kevin/Documents/Projects/cerberus-q2`, 2026-12-07.
Nothing was run on a GPU or a box; no cloud API was called. Read-only research on files and public metadata.
Labels: **MEASURED** (path:line or the exact command and its result), **INFERRED** (from what), **NOT RUN /
NOT FOUND** (what was searched). Machine-readable artefacts: `artifacts.json` (item 3).

Item 3 is written first because the coordinator starts Track C from it.

---

## 3. Do the W2a artefacts exist anywhere recoverable?

**Short answer: no demo file, video or W2a-era bytecode survives on this laptop, and the object store could not be
listed today (403). The W2a demos were produced on RunPod pod `g3lsuv9jse9of4` on 2026-10-05 under
`data/reports/overnight/<session>/` and were never committed; the only surviving record of their contents is the
integration log's summary line.** Full inventory with sizes and mtimes: `artifacts.json`.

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

No `data/reports/` directory exists in this worktree or in any of the other seven `cerberus-*` worktrees
(`ls data/` → `assets` only; `fd -t d 'overnight|reports'` over `~/Documents/Projects` returns only repo
`docs/reports/` and another project's report dirs).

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
`rclone.conf`; Q3's status also records a 2026-12-05 key-rotation note.) This is why item 3 cannot be closed from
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
