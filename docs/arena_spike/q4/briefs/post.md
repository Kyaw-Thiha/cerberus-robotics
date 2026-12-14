# Brief — q4post (CPU prep for PLAN Rung 4's second half: annotate, generate demos, convert to LeRobot)

You are `q4post`. Read `PLAN.md` (Rung 4 in section 4, Track C in section 6, section 7) and `CONTRACT.md` first. Everything is CPU
only; there is no Isaac Sim on this laptop and no GPU. You prepare, test and document the work that runs on the box ONLY IF
acceptance passes (at least 5 of 10 HELD through the real pipeline); you do not run it on a box and you do not create one.
You own `docs/arena_spike/q4/post/**` and `docs/arena_spike/q4/status/post.md`. The coordinator owns the box and will run your
script; the ladder driver (`q4driver`) is NOT changed by you: your script is launched separately after `ACCEPTANCE_PASS`.

Facts to start from (verify each against the files, do not trust this text):
* PLAN Rung 4: "If it passes: annotate, generate demos as W2a did, save the HDF5, check the LeRobot version question (v2.1 against
  the trainer's lerobot), upload, STOP and report."
* W2a's recorded chain (`docs/arena_integration_log.md` lines about 330-341, `docs/arena_mimic_check.md` lines about 345-361): seed
  demos by `scripts/record_scripted_demos_go2_arx5.py` (`ScriptedPickPlace`), annotation by Lab's `annotate_demos.py` auto mode via an
  in-process port (Lab's script reads `args_cli.headless`, gone on the Lab 3.0 line), generation by Lab's `generate_dataset.py`
  through the Arena interop callback; results then: 10 seed successes, 7 annotated, 20 generated demos in a ~3.4 MB HDF5, first
  action shape (216, 7). No W2a demo file survives anywhere (Track B + coordinator addendum), so demos must be generated fresh.
* The Arena recorder `scripts/arena_mimic_go2_arx5.py` has subcommands; `record` is what the ladder runs. Find out which other
  subcommands exist for annotate and generate (read its argparse and `docs/arena_spike/README.md`), whether they run on the CURRENT
  stack (Lab 3.0, Arena 0.4.0 in image `kevinkyawthiha/cerberus-remote-v6:v6-ga`), and what is still missing (the in-process port).
* The committed config from the ladder is `committed_config.json` written by `q4_ladder_driver.py` (read `write_acceptance`): the
  effective variant spec. Your script must take that file and turn it into recorder arguments / env overrides using the same
  spec-to-arguments mapping `q4_run.py` uses (import it, do not copy it).

## Deliverables

1. `post/POST_ACCEPTANCE.md`: the exact sequence with the exact commands, what each step needs from the previous one, expected
   wall clock and size, where artefacts go (R2 layout under the same prefix as the ladder: `<PREFIX>/post/...`), and what could not be verified
   on CPU. Include a table "step / script / stack API it uses / verified how". Be explicit about every step that CANNOT run on the
   current stack as written (for example the annotate port) and what the smallest change would be, with file and line.
2. `post/q4_post_acceptance.sh`: box-side orchestrator, arguments `<R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> <CAP_H> <CAP_USD>
   <COMMITTED_CONFIG_JSON>`, same container, env and credential conventions as `q4_box_session.sh` (read it; scoped rclone config only,
   OPENBLAS/OMP/MKL threads = 1, Kit startup-crash retry through `docs/arena_spike/q3/q3_launch.py`, GPU gate before every launch,
   budget check from the create epoch, upload after every step, `--dry-run` that prints every command and runs none). Steps: seed demos at the
   committed config (10 attempts, successes saved to HDF5), annotate, generate 20 demos, save the HDF5, upload; stop on the first failed
   step with a clear message and upload what exists.
3. `post/hdf5_to_lerobot.py` plus the LeRobot version check: find which `lerobot` the trainer uses (look at `pixi.toml`, `policy/`,
   `docs/arena_spike/lerobot_check.py`, and the local clone `/home/kevin/Documents/Projects/lerobot` with `git describe`/its
   dataset codebase version constant), say whether v2.1 versus the trainer's version differs, and write the converter for Lab Mimic
   HDF5 (the layout of `generate_dataset.py` output: `data/demo_N/{actions, obs/..., states...}`; use the Arena test fixtures
   `~/cerberus-q-scratch/arena-min/isaaclab_arena/tests/test_data/*.hdf5` as REAL examples of the layout) to a LeRobot dataset of
   the version the trainer needs. Test it on those two real fixture HDF5 files (a different robot, but the same Mimic layout) and on a small
   synthetic ARX5-shaped file (label it SYNTHETIC; action dim 7). h5py is not installed on this laptop: create a throw-away venv
   under `/tmp/q4post-venv` (h5py, numpy, and whatever lerobot needs if it is small; if lerobot itself needs a heavy install, vendor
   only the dataset writer you need or write the parquet/meta layout directly and verify it against lerobot's own reader in the
   local clone by reading its source; say which). Log the venv in `DECISIONS.md`. Do not install anything into the repo environment.
4. Tests in `Q4/tests/test_post_*.py` (unique names, no `__init__.py`): dry-run of the orchestrator (subprocess; prints all steps, runs
   none), config-to-arguments mapping from a sample `committed_config.json` produced by the REAL driver in fake mode (see
   `Q4/tests/test_driver_gate.py` for how to run it), converter round trip on the fixtures. Any test that needs the venv's `h5py`
   must skip with a clear reason if it is missing so the main suite stays green on the repo environment; run those tests inside your
   venv and report the counts for both.

## Out of scope
Training or behaviour-cloning models (Track C stops because no W2a demos exist; do not write a loader or trainer), anything that needs
the GPU, changing the ladder driver or runner (write needed changes under "Needs from others" in your status file).

## Finish
Update `Q4/status/post.md` (done, NOT RUN, blocked, test commands and counts, what only a box can verify), commit your own files, final message per
CONTRACT rule 11.
