# Brief — q4review (independent, read-only review of the Q4 CPU code before any box is paid for)

You are `q4review`. Read `PLAN.md`, `CONTRACT.md` and `status/*.md` first. You change NO code and NO tests. You write one
report, `docs/arena_spike/q4/review/review_<part>.md` (you own `Q4/review/**`), and update `Q4/status/review.md`.
The same rules as every agent (CONTRACT section 1): no secrets, no cloud, no GPU, MEASURED / INFERRED / NOT RUN labels with
file:line, unattended, commit only your own files.

Why you exist: the next step is a rented GPU box at about 1.09 USD per hour with a hard budget. A defect that only shows up on
the box costs real money and a lost session. Every previous box session lost time to a bug that CPU tests did not see (a cfg
override that never reached the simulation, a lookup that returned None, a constant that was wrong, a stale artefact counted as
success). Your job is to find the next one of those before the box does. Assume the authors are competent but unable to run Isaac.

## What to review (your part is named in the prompt you received: `ctrlphys` or `driver`)

### Part `ctrlphys` — the box-side code
Files: `Q4/q4_run.py`, `Q4/q4_rigid.py`, `Q4/q4_hold.py`, `Q4/q4_kin.py`, `Q4/q4_trace.py`, `Q4/TRACE_SCHEMA.md`, the hold-mode
changes in `policy/manipulation/go2_arx5_stack/waypoints.py` and the new flags in `scripts/arena_mimic_go2_arx5.py` (see
`git log -p` for the commits of `q4ctrl`), `Q4/q4_physics.py`, `Q4/q4_readback.py`, `Q4/q4_assets.py`, `Q4/q4_stills.py`, the fix in
`docs/arena_spike/q3/q3_arena_run.py`, and their tests.
Check, and for each item give a verdict with evidence:
1. PLAN C1 / C2 / C8 are implemented as written (read PLAN section 3 again line by line). List every deviation, whether it is
   logged in `DECISIONS.md`, and whether it is acceptable.
2. Every Lab, PhysX, USD and Isaac API call on the box path exists in Lab 3.0 at `/home/kevin/cerberus-q-scratch/lab/source` with
   that name, signature, argument order, tensor shape, dtype, device and index convention (for example joint id ordering,
   `write_joint_state_to_sim`, `set_joint_position_target`, `root_physx_view` getters, quaternion order xyzw, env-local versus world
   frames, `env.step` internals the rigid mode replaces). Open the Lab file for each and quote the line. A call that is wrong for
   this Lab is a critical finding.
3. Silent-pass hazards: any place a failure becomes `ok`, `None`, an empty list, a default, or a skipped check (try/except that
   swallows, `.get(..., default)` on a safety value, a gate that compares a value with itself or with the baseline, a verification that
   reads the cfg instead of the built env, a tolerance so loose it cannot fail). The read-back gate must FAIL when a knob was not applied.
4. Hazards that only appear on the box: first-use imports of `isaaclab`/`omni`/`pxr` at module scope in code that must run on the
   laptop, device mismatches (cpu tensors fed to cuda), shape mismatches (num_envs dimension), things that assume a single env,
   a reset that clears state the procedure set, targets overwritten by the env's action manager between substeps, a camera or
   stills path that can block or take the process down, anything that can hang (no timeout), anything that writes outside the
   out-dir, anything that makes artefacts look fresh when they are stale (the launcher counts artefacts only if written during the
   launch).
5. Tests: for the ten most important tests, say whether they test the real code or a fake that makes them pass trivially. Run the
   whole Q4 test directory and the Q3 baseline yourself (`python3 -m pytest docs/arena_spike/q4/tests docs/arena_spike/q3/tests
   common/cerberus_compat/tests policy/manipulation/go2_arx5_stack -q`) and report counts. Run `ruff check docs/arena_spike/q4`.
   Pick 3 tests and mutate the code under test in a scratch copy under `/tmp` (never in the repo), confirm the test fails; report
   which mutations survived (a surviving mutation is a test that does not test).
6. Does the physics of the rung 1 procedure make sense? Check the geometry arithmetic by hand with the real numbers (pad box size,
   cube edge 0.048 m, finger travel, close target, TCP offset 0.0636 m, base height 0.335 m): where are the pads relative to the cube
   at close start, what separation does the close target imply versus the cube, is the lift trajectory within the arm's joint limits
   and reach (use `q4_kin`), could the cube be knocked or fall before the close, what happens at `rigid_gain_scale=10` (is it stable
   at the env's control rate; look at the damping and effort limits in `cpu_findings/c3_gains.md`).

### Part `driver` — the orchestration (review when `q4driver` is done; its status file says so)
Files: `Q4/q4_specs.py`, `Q4/q4_rules.py`, `Q4/q4_budget.py`, `Q4/q4_ladder_driver.py`, `Q4/q4_fake_run.py`, `Q4/q4_box_session.sh`,
`Q4/q4_preflight_attrs.py`, `Q4/q4_video.py`, `Q4/BOX_HANDOFF_Q4.md`, and their tests.
1. Every branch of PLAN section 4 (rung 1 branches, rung 2 branches, rung 3, rung 4, rung R) and section 5 (caps, 80 percent rule,
   uncovered results stop) against `q4_rules.py` and the driver. Table: plan sentence, code location, test that covers it, verdict.
   Remember the coordinator's Rung 2 redefinition (top of `briefs/driver.md`, `DECISIONS.md`).
2. Budget arithmetic: caps 2.5 h and 2.7 USD from box CREATE time at 1.086559 USD/h; the 80 percent rule; crash chains cost time;
   what happens if the box clock and the laptop clock disagree; is any estimate wildly off.
3. Real-mode launch commands: the docker/launch command lines, environment variables (OPENBLAS/OMP/MKL threads, EULA flag etc.),
   the GPU gate before each launch (nvidia-smi through the entrypoint AND torch.cuda.is_available), the retry rules (exit 139 up to
   3, CUDA "No CUDA GPUs are available" under 5 s once), mounts, working directory, and what the container needs that the box
   will not have. Compare with `docs/arena_spike/q3/box_session.sh` line by line and list every difference with a verdict.
4. Upload after every variant, the R2 layout, resumability (`--resume`), the state file; simulate a kill in the middle of a variant.
5. The fake run: does it exercise the REAL writers, verdict code and upload (PLAN C7 says a mock that skips them does not count)?
   Find anything the fake bypasses.
6. Secrets: grep the new files for anything that reads `.env`, prints environment variables or config contents, or copies keys
   (report file:line; do not print any value if you find one). Confirm the box session mounts only the scoped rclone config.
7. Run `python3 docs/arena_spike/q4/q4_ladder_driver.py --mode fake ...` for two scenarios of your choice and read the resulting
   files with your own eyes (not just the test assertions); run `bash -n` and the `--dry-run` of the box session.

## Output format
`review_<part>.md`: first a ranked findings list (CRITICAL = would waste the box or give a wrong answer; HIGH; MEDIUM; LOW), each with
file:line, what is wrong, why it matters on the box, the smallest fix, and which agent owns it (`q4ctrl`, `q4phys`, `q4driver`).
Then the verdict tables above, then what you could NOT check. No praise padding; say plainly what is solid. The coordinator forwards
your CRITICAL and HIGH items to the owners and will re-run you on the fixes.
