# Brief — q4trackb (Track B: the W2a reserve, items 1 to 3; item 4 is NOT yours)

You are `q4trackb`. Read `PLAN.md` (section 6, Track B, and section 1 for context) and `CONTRACT.md` first. This is read-only
research on files and public metadata: you change no code. Your output directory is `docs/arena_spike/q4/trackb/` (you own it),
report at `docs/arena_spike/q4/trackb/report.md`, and a machine-readable `artifacts.json` for item 3. Everything labelled
MEASURED (cite path:line or the exact command and its result), INFERRED, or NOT FOUND (list what you searched).

W2a is the earlier, working stack: ARX5 pick with the 4.0 cm cube, annotated and generated demos. The pins to bring it back are
Sim 6.1.0-rc.26, Lab commit `bb0c8e1b9`, Arena commit `311d0f0f`. The current stack is Sim 6.2, Lab 3.0, Arena 0.4.0.
Item 4 of the plan (a W2a revival box) only starts if a stop rule fires later; you do not prepare it.

## Item 1 — why did Q2's attempt to bring up the W2a-pinned stack never reach a pick?

Find the logs and the EXACT failing line (file, line, message, timestamp). Start from `outputs/s17_status/` (especially `q.md`, `q2.md` if present),
`docs/arena_spike/q11_w2a_runs.sh`, `q12_ga_runs.sh`, `q13_final.sh`, `q14_final.sh`, `kit_segfault_hypotheses.md`, `docs/arena_spike/q3/status.md`
and `report.md` (they discuss Q2), the Q2 worktree history (`git log` on branch `s17-q2` and `s17-q`, read-only: `git log --oneline origin/s17-q2`,
`git show`), and `~/cerberus-results/` (box result directories: `hyperstack*`, `q3_session`, bootstrap logs). State: which pinned versions were
installed, what the first fatal error was, whether it was a stack problem (version mismatch, missing wheel, crash) or an operator problem, and whether
later runs got further. If the log cannot be found, say NOT FOUND and where it would be.

## Item 2 — can each W2a pin be fetched today? (metadata or HEAD requests only; no multi-GB downloads)

For Sim 6.1.0-rc.26, Lab `bb0c8e1b9` and Arena `311d0f0f`: say whether it can still be fetched, with the exact request and its result. Suggestions (check, do not
assume): Lab and Arena are GitHub repos; ask for the commit by SHA through the GitHub commits API or `git ls-remote` plus a HEAD of the archive URL; local clones may
already exist under `/home/kevin/cerberus-q-scratch/{lab,arena-min}` (see `git log`/`git cat-file -e <sha>` there: a local hit is MEASURED too). For Sim use the package
index metadata (the NVIDIA PyPI index page or the pip JSON/`--dry-run`-free listing; HEAD the wheel URLs; never download a wheel). Also report which stack versions the
Oct 25 container image contains: the image is `kevinkyawthiha/cerberus-remote-v6:v6-ga`; read `docker/` in this repo and `NOTES.md` for what its Dockerfile pins,
check `docker images` and `docker history` locally if it is cached (do not pull it), and otherwise fetch ONLY the registry manifest and config blob (a few KB) with an anonymous
or no-auth request if the repository is public; if it is private, say so and stop that sub-item (do not look for credentials). Never print a token.
Also report what Q3 says about the image (`docs/arena_spike/q3/status.md`: "the image is unchanged since 2026-10-25").

## Item 3 — locate every W2a artefact

The 10 seed demos, the annotated demos and the 20 generated demos (HDF5), any videos, the scripts or their bytecode. List path, size and modified time for each; classify
(seed / annotated / generated / video / script / bytecode / config). Search the laptop (`~`, `~/Documents/Projects/*` including every worktree and `third_party`, `~/cerberus-results`,
`/tmp`, `/mnt`, external mounts if any; use `fd`/`find` with `-size`, `-newer`, name globs `*.hdf5 *.h5 *.mp4 *.pyc`, and grep in text files for `generated_dataset`, `annotated`, `seed`, `W2a`)
and the object store through the already-configured `r2` rclone remote with LISTING ONLY (`rclone lsf`, `rclone size --json`; do not read the config file, do not copy or download files, do not print any
config). Record the bucket prefixes you list. For each HDF5 you find, record its size and, if it can be opened safely, what it contains. NOTE: `h5py` is not installed on this laptop; do not install
packages into the repo environment. If you need to open an HDF5, either use the `h5dump`/`h5ls` binaries if present, or create a throw-away virtual environment under `/tmp/q4trackb-venv`
(small packages only, `h5py` and `numpy`; log it in DECISIONS.md) — but do not spend long on contents; Track C will do the deep look. Report: do the W2a demos exist anywhere recoverable, in
what format, how many demos each file holds, and which scripts converted/annotated/generated them (name the scripts and the commands in the logs).

## Finish

`report.md` with three sections (items 1, 2, 3), a one-paragraph "what this means for the plan" (stack recoverable? demos recoverable? both answers with the evidence), `artifacts.json`, and a
short list of anything you could not determine and what would be needed. Update `docs/arena_spike/q4/status/trackb.md`, commit your paths, final message per CONTRACT rule 11. The coordinator starts Track C
from your item 3 as soon as it is committed: commit item 3 first if you finish it before the others.
