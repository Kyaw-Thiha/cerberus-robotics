# q4post status

Updated 2026-12-07. Owner: `q4post` (CPU prep for PLAN Rung 4's second half). Nothing here has run on a GPU or a box.

## Done

| deliverable | file | state |
|---|---|---|
| sequence, commands, artefact layout, blockers with file:line, what only a box can verify | `post/POST_ACCEPTANCE.md` | written |
| box-side orchestrator (same conventions as `q4_box_session.sh`) | `post/q4_post_acceptance.sh` | written; `bash -n` clean; dry-run tested (executes no docker/python) |
| box-side step runner (seed/annotate/generate/convert/version, crash retry, budget) | `post/q4_post_run.py` | written; argument mapping + launch/budget branches unit-tested |
| HDF5 -> LeRobot v3.0 converter + version check | `post/hdf5_to_lerobot.py`, `post/lerobot_version.py` | written; round-tripped on both real Arena fixtures and a SYNTHETIC ARX5-shaped file |
| reset-safe external environment factory (fixes Lab `generate_dataset.py:162` `env.reset()` on Arena's reset event) | `post/q4_reset_env.py` | written; unit-tested with fakes |
| tests | `tests/test_post_mapping.py`, `test_post_orchestrator.py`, `test_post_reset_env.py`, `test_post_lerobot.py` | 16 passed + 1 skipped (repo env), 26 passed (`/tmp/q4post-venv`) |

Key findings (details and citations in `POST_ACCEPTANCE.md`):

* The trainer's LeRobot is **v3.0**, not v2.1: the repo provisions no trainer, the local clone is
  `v0.4.1-3-gb464d9f8b` with `CODEBASE_VERSION = "v3.0"` (`src/lerobot/datasets/lerobot_dataset.py:79`), and the
  intended 0.7.1 is also v3.0. Arena's converter writes v2.1 and is the wrong target.
* `generate` does not run as written on this stack: `generate_dataset.py:162` calls bare `env.reset()`, which reaches
  Arena's `ResetBackgroundPhysics` with `slice(None)` (`isaaclab_arena/terms/events.py:191` at the local `311d0f0`
  checkout; `docs/arena_integration_log.md:1199` on the GA pin) and raises `TypeError`. The new
  `post/q4_reset_env.py` factory fixes it through Arena's own `--external_environment_class_path`, no shared edit.
* `annotate` needs two shims, both in `post/q4_post_run.py`: the committed physics overrides (cfg + runtime, the same
  calls `q4_run.py` makes) and `reset_to(state, None)` -> explicit ids (the same slice bug). The in-process port stays
  the route; Lab's own `annotate_demos.py` at v3.0.0 no longer reads `args_cli.headless`, so the W2a reason for the
  port is stale, but its bare `env.reset()` at line 282 hits the slice bug.
* No shared code was edited. `q4_run._recorder_args`, `q4_specs.runtime_spec`, `q4_physics`, `q3_launch`,
  `q4_budget` and `scripts/arena_mimic_go2_arx5.py` are imported, not copied.

## How to verify (exact commands)

Repo environment (no h5py: the converter suite skips with a reason):

```
python3 -m pytest docs/arena_spike/q4/tests/test_post_mapping.py docs/arena_spike/q4/tests/test_post_orchestrator.py \
    docs/arena_spike/q4/tests/test_post_reset_env.py docs/arena_spike/q4/tests/test_post_lerobot.py -q
ruff check docs/arena_spike/q4/post docs/arena_spike/q4/tests/test_post_*.py
```

Venv (h5py + pandas; numpy/pyarrow come from system site-packages):

```
python3 -m venv --system-site-packages /tmp/q4post-venv
/tmp/q4post-venv/bin/pip install h5py pandas
/tmp/q4post-venv/bin/python -m pytest docs/arena_spike/q4/tests/test_post_*.py -q
```

Dry run of the orchestrator (prints every docker command, runs none):

```
bash docs/arena_spike/q4/post/q4_post_acceptance.sh bucket s17/q4 1700000000 2.5 2.7 \
    /tmp/committed_config.json --dry-run
```

Converter on the real fixtures and the version probe:

```
/tmp/q4post-venv/bin/python docs/arena_spike/q4/post/hdf5_to_lerobot.py \
  --hdf5 ~/cerberus-q-scratch/arena-min/isaaclab_arena/tests/test_data/test_sequential_task_mimic_data_generation.hdf5 \
  --out-dir /tmp/lr --repo-id cerberus/fixture --fps 50
python3 docs/arena_spike/q4/post/lerobot_version.py
```

## NOT RUN

* Any Kit launch, GPU gate, container run, rclone upload, or box lifecycle action (contract 1.4).
* `annotate` / `generate` end to end: the APIs are checked against Lab v3.0.0 source and the shims are unit-tested, but
  neither has executed against a live env.
* The `lerobot` writer backend and `--verify-load` (no `lerobot` install here; installing it pulls torch-class
  dependencies, a multi-GB download the contract forbids). The direct v3.0 writer is verified structurally instead.
* Real sizes and wall clock: the table in `POST_ACCEPTANCE.md` is INFERRED from `EST_H` and W2a's numbers.

## Blocked

Nothing blocks the CPU work.

## Needs from others

* Coordinator: after `ACCEPTANCE_PASS`, run `post/q4_post_acceptance.sh` on the same box with the shared session
  epoch; the generate step needs `ARENA_ROOT` (the orchestrator discovers it from a candidate list and fails the step
  clearly if it cannot). Decide whether a LeRobot venv is allowed on the box (`--backend lerobot --verify-load`).
* Coordinator: `DECISIONS.md` has my four lines (venv, v3.0 target, advisory version step, stills off for demos);
  I did not commit that file.
* `q4ctrl`: none required. If `q4_run.py --procedure` ever grows annotate/generate passthroughs, this directory can
  drop its two shims.

## Full-suite note (2026-12-08)

`python3 -m pytest docs/arena_spike/q4/tests -q` -> 336 passed, 1 skipped, 3 failed. All three failures are in
`tests/test_driver_gate.py` (startup-crash NOT RUN text, torch-false stop message, rung-1 winner G1 vs G3) and exercise
`q4_ladder_driver.py` / `q4_rules.py`, which `q4driver` has **uncommitted** edits to in this worktree (`git status`).
Commit `8999785` (this agent) adds only new files: `post/**`, `status/post.md`, `tests/test_post_*.py`; it changes no
file the driver tests import. Not mine to fix — flagged for `q4driver`.
