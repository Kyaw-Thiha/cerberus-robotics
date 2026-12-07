# Q4 CONTRACT — rules, ownership, interfaces (coordinator-owned; agents append to the changelog only)

Read `PLAN.md` first (Kevin's plan, verbatim), then this file, then your brief in `briefs/<agent>.md`.
Everything is CPU-only. Nothing in this phase touches a GPU, a cloud API, or a box.

## 1. Rules for every agent (binding)

1. **Repo and branch.** Work only in `/home/kevin/Documents/Projects/cerberus-q2` on branch `s17-q3`. Never switch
   branch, merge, rebase, stash, reset, `git checkout <path>`, force anything, or push (there are no credentials; the
   coordinator gives Kevin the push command). Several agents share this worktree at the same time: touch only the
   paths you own (section 2). Never run `git add -A`, `git add .`, `git commit -a`, `git clean`, or `git stash`.
2. **Commit your own work only** (not `DECISIONS.md`, `SHARED_CHANGES.md`, `KEYLIKE.md`: see section 2), early and at
   every deliverable. If you have the eval `commit` helper (`d = await commit.draft(); await d.commit("s17 Q4 <agent>: ...")`),
   use it: it commits only the lines you wrote, and other agents' work in this worktree stays untouched. Plain git is fine
   only path-limited: `git add <your paths> && git commit -m "s17 Q4 <agent>: <what>" -- <your paths>`. If git reports an
   `index.lock`, wait 5 s and retry (another agent is committing). Do not touch other agents' files, even to fix them;
   write the problem into `docs/arena_spike/q4/status/<you>.md` under "Needs from others" and carry on.
3. **Secrets.** Never read, print, cat, grep-with-output, source, copy or commit any `.env` file, anything under
   `~/.ssh`, the contents of any `rclone.conf`, or any token or key. Do not run a command whose output could contain
   one. If you ever see something that looks like a key value, do not copy it anywhere; append one line
   `KEYLIKE: seen in <where, no value>` to `docs/arena_spike/q4/KEYLIKE.md` and continue.
4. **No spend, no box.** Do not create, delete, SSH into or query any cloud machine. Do not call
   `scripts/host/hyperstack_*`, runpod, vast, or `docker pull`/`docker run` of the multi-GB image. There is no Isaac
   Sim or Kit on this laptop: do not try to launch it. Network use is allowed only for tiny metadata or source-file
   fetches (git ls-remote, GitHub raw files, registry manifests), never multi-MB downloads.
5. **Honesty labels.** Every factual claim in a report is MEASURED (cite file:line or an evidence path), INFERRED
   (say from what) or NOT RUN. No numbers from memory: quote the source line. A test with a mock that skips the real
   writers, verdict code or upload function does not count as a test of them.
6. **Decisions log.** Wherever the plan leaves a choice open, take the cheaper, more reversible option and append one
   line to `docs/arena_spike/q4/DECISIONS.md`: `<UTC time> [<agent>] <decision> — <why this option>`.
7. **Shared code.** Existing code outside `docs/arena_spike/q4/` and `docs/arena_spike/q3/` is shared. Prefer wrapping
   or extending from new files in `docs/arena_spike/q4/`. If you must edit an existing file, make the smallest edit
   and append one line to `docs/arena_spike/q4/SHARED_CHANGES.md`: `<file>: <what changed> — <why>`.
   Do not edit `docs/arena_spike/q3/*` unless it is a real defect; if you do, log it there too.
8. **Unattended.** You never ask questions. If something blocks you, write it under "Blocked" in your status file, make
   the cheaper reversible choice, log it, and move on to the next item.
9. **Status file.** Keep `docs/arena_spike/q4/status/<you>.md` current at each milestone: Done / In progress /
   Blocked / Needs from others / How to verify (exact commands). It is how the coordinator tracks you. The coordinator
   reads it and the git log; keep both honest.
10. **Tests.** Put tests in `docs/arena_spike/q4/tests/test_<area>_*.py` with unique file names and **no `__init__.py`**
    (a `tests/__init__.py` collides with other packages; see commit 62a4f5b). Run with
    `python3 -m pytest docs/arena_spike/q4/tests/<your files> -q` and `ruff check <your files>` (config: `ruff.toml`).
    Run them after your LAST edit and say what you ran and the counts in your final message.
11. **Final message** (when your brief is done): what was delivered, commit hashes, test counts, what is NOT RUN,
    what the coordinator should look at first. No key values, ever.
12. **Plan wins.** If this contract, a brief and PLAN.md disagree, PLAN.md wins; log the conflict in `DECISIONS.md`.

## 2. Ownership (paths relative to the repo root; `Q4` = `docs/arena_spike/q4`)

| agent | owns | may edit with a SHARED_CHANGES line |
|---|---|---|
| `q4reads` | `Q4/cpu_findings/**`, `Q4/analysis/**`, `Q4/status/reads.md` | nothing |
| `q4ctrl` | `Q4/q4_run.py`, `Q4/q4_rigid.py`, `Q4/q4_hold.py`, `Q4/q4_kin.py`, `Q4/q4_trace.py`, `Q4/TRACE_SCHEMA.md`, `Q4/tests/test_ctrl_*.py`, `Q4/status/ctrl.md` | `policy/manipulation/go2_arx5_stack/waypoints.py` (+ its tests), `scripts/arena_mimic_go2_arx5.py` |
| `q4phys` | `Q4/q4_physics.py`, `Q4/q4_readback.py`, `Q4/q4_stills.py`, `Q4/q4_assets.py`, `Q4/ASSETS.md`, `Q4/tests/test_phys_*.py`, `Q4/status/phys.md` | `docs/arena_spike/q3/make_pad_box_asset.py`, `q3_readback.py`, `q3_arena_run.py`, `q3_contacts.py` |
| `q4driver` | `Q4/q4_ladder_driver.py`, `Q4/q4_specs.py`, `Q4/q4_rules.py`, `Q4/q4_budget.py`, `Q4/q4_fake_run.py`, `Q4/q4_box_session.sh`, `Q4/q4_preflight_attrs.py`, `Q4/BOX_HANDOFF_Q4.md`, `Q4/evidence/**`, `Q4/tests/test_driver_*.py`, `Q4/status/driver.md` | `docs/arena_spike/q3/verdicts.py`, `upload.py`, `q3_launch.py` |
| `q4trackb` | `Q4/trackb/**`, `Q4/status/trackb.md` | nothing |
| `q4trackc` (later) | `Q4/trackc/**`, `policy/il/**` or another new dir it creates, `Q4/status/trackc.md` | nothing |

The coordinator owns `PLAN.md`, `CONTRACT.md`, `briefs/**`, the final report and the box. `DECISIONS.md`, `SHARED_CHANGES.md` and
`KEYLIKE.md` are append-only files that every agent appends one line at a time to (use `printf '%s\n' "..." >> file`, never
rewrite them) and that NO agent commits: the coordinator commits them.

## 3. Interfaces between the agents

These are the seams. Change one only by appending to the changelog at the end of this file (what, why, who) and
mentioning it in your status file; the other agent reads the changelog before it relies on a name.

### 3.1 Variant spec (a JSON-serialisable dict; owner of the table of named variants: `q4driver`, in `Q4/q4_specs.py`)

Existing keys keep their meaning and names (implemented today by `docs/arena_spike/q3/q3_arena_run.py::apply_overrides`):
`asset` (`"patched"` default, `"padboxes"`), `dt`, `decimation`, `solver`, `drive_stiffness`, `drive_damping`,
`drive_effort`, `arm_drive_scale` (arm stiffness AND damping both x scale), `pad_friction`, `cube_friction`, `combine`,
`contact_offset`, `rest_offset`, `cube_mass`, `cube_mode` (`"none"`), `cube_edge_m`, `cube_base_edge_m`.

New Q4 keys (all optional; absent = today's behaviour):

| key | values | meaning | implemented by |
|---|---|---|---|
| `procedure` | `"rung1_rigid"` / `"pick_pipeline"` (default) | rung 1: no IK, no planner, absolute joint targets; otherwise the real Arena pick script with relative IK | `q4ctrl` |
| `rigid_gain_scale` | float, default 10.0 | arm stiffness and damping multiplier used only by `rung1_rigid` | `q4ctrl` (applies) + `q4phys` (verifies) |
| `cube_start` | `"spawn"` (default) / `"pad_midpoint"` | rung 1 teleports the cube to the pad midpoint, aligned with the closing axis, at rest | `q4ctrl` |
| `hold` | `"as_run"` (default) / `"zero_delta"` / `"closed_loop"` | the arm command during close/hold/lift in `pick_pipeline`. `as_run` = whatever the pipeline did in E4 (C1 audit decides what that is); `zero_delta` = literal zero command; `closed_loop` = plan C1 | `q4ctrl` |
| `close_ramp_s` | float or null | rung 1: ramp the finger joint position target from open to the close target over this many seconds | `q4ctrl` |
| `lift_height_m` | float, default 0.10 | rung 1 lift height | `q4ctrl` |
| `lift_speed_scale` | float, default 1.0 | 0.5 = half speed lift | `q4ctrl` |
| `settle_delay_s` | float, default 0.0 | wait this long between end of close and start of lift | `q4ctrl` |
| `pick_center_dz` | float, default 0.0 | the "commanded offset" of rung 3 (0, -0.012, -0.019); the existing recorder flag of the same name | `q4ctrl` |
| `mount_z_m` | float or null | arm base mount z (0.0 vs 0.07), rung 3; if it cannot be set in-process, `q4ctrl` documents NOT SUPPORTED and the driver marks the variant NOT RUN with that reason | `q4ctrl` |
| `pad_box_thickness_mm` | 5.0 (default) / 10.0 | with `asset="padboxes"`: box thickness. A different thickness is a different USD file, built on the laptop by `q4phys`, md5 recorded | `q4phys` |
| `ccd` | bool | continuous collision detection on the finger/cube bodies and scene | `q4phys` |
| `solver` | true | position 64 / velocity 16 applied to the articulation AND the scene, read back from the built env | `q4phys` |
| `trials` | int, default 3 (10 for acceptance) | number of attempts (in-process resets) | `q4driver` passes it as `--attempts` |
| `stills` | bool, default true | 3 stills per attempt (section 3.5) | `q4phys` (capture) + `q4ctrl` (calls at phase boundaries) |

Variant names are fixed by the plan: rung 1 `G0..G8` (plus leave-one-out `G8-minus-G1` ... `G8-minus-G7`), rung 2
`K0..K3` (plus at most two extras), rung 3 `R3_<...>`, rung 4 `ACCEPT10`, rung R `REF_LAB`. `q4driver` defines them.

### 3.2 Physics knob API (`Q4/q4_physics.py`, owner `q4phys`; consumer `q4ctrl`'s runner)

```python
def apply_physics_overrides(cfg, spec: dict) -> dict      # BEFORE gym.make. Calls q3_arena_run.apply_overrides for the
                                                          # legacy keys, then adds Q4 keys. Returns {key: what was set | "failed: ..."}.
def install_runtime_physics(env, spec: dict) -> dict      # AFTER gym.make/reset: anything only settable on the built
                                                          # stage/PhysX views (CCD flags, per-articulation solver counts,
                                                          # material binding, collider contact/rest offsets).
def observe_physics(env, stage, spec: dict) -> dict       # read-back FROM THE BUILT ENV / STAGE / PhysX views, never from cfg
def verify_physics(spec: dict, observed: dict) -> dict    # {"ok": bool, "checks": [...], "failures": [...]}; a requested knob that
                                                          # is not observed applied is a FAILURE, never a silent pass
def asset_for(spec: dict) -> str                          # USD path for this spec (patched / padboxes 5 mm / 10 mm), absolute
```
All five are pure Python importable on the laptop without Isaac (imports of `isaaclab`/`pxr`/`omni` happen inside the
function bodies or behind `try`), so they can be unit-tested with fakes. `q4_readback.py` holds the verify logic and
extends `docs/arena_spike/q3/q3_readback.py` (it imports it; it does not copy it).

### 3.3 Box-side runner (`Q4/q4_run.py`, owner `q4ctrl`; consumer: `q4driver`)

Runs inside the image, one variant per process, `cwd=/workspace/cerberus`:

```
/isaac-sim/python.sh docs/arena_spike/q4/q4_run.py --variant NAME --spec-json '<json>' --attempts N --out-dir DIR
```
It must be launchable through `docs/arena_spike/q3/q3_launch.py::launch_with_crash_retry` (read that function: artefacts
count only if written during the launch, and the startup-crash signature is matched in the log).

Writes into `DIR` (same names as the Q3 layout so the existing parsers and uploader keep working):
`trace.jsonl`, `report.json`, `physics_dump.json`, `readback.json` (the `verify_physics` document plus the spec),
`contact_normals.jsonl`, `arm_error.jsonl` (per control step arm joint error, IK action magnitude), `stills/*.png`,
`run.log`. **The runner never writes `summary.json`**: the driver derives it from the trace with the real verdict code.
Exit codes: 0 ok; 3 read-back failed (NOT RUN, and the reason is in `readback.json`); 4 build failed; anything else =
crash (the launcher decides about a retry).

### 3.4 Trace schema (owner `q4ctrl`, written to `Q4/TRACE_SCHEMA.md` FIRST, before the runner is finished)

One JSON row per control step, a SUPERSET of the existing recorder row: keep every existing key and meaning
(`attempt`, `step`, `phase`, `finger_m`, `eef_z`, `pick_z`, `pick_xy`, `pad_w`, `pad_q_xyzw`, `eef_quat_xyzw`,
`finger_vel_m_s`, `finger_applied_effort_nm`, `arm_joint_tracking_err_rad`, `pad_cube_contacts`, `cube_net_force_w`,
`control_step`) so `docs/arena_spike/q3/q3_arena_driver.py::parse_trace` and `verdicts.py` work unchanged. Additions
are additive keys only. The `rung1_rigid` procedure uses the phase names `settle`, `close`, `hold`, `lift`, `top`
(the existing names `close` and `lift` mean the same thing; `top` = the 1 s at the top that decides HELD). It must
also write the live cube position per row if the existing keys do not already carry it (check `pick_xy`/`pick_z`).
`TRACE_SCHEMA.md` lists every key, unit, frame, and which phases carry it.

### 3.5 Stills (`Q4/q4_stills.py`, owner `q4phys`; called by `q4ctrl`'s runner)

```python
class StillsRecorder:
    def __init__(self, env, out_dir, attempt: int, enabled: bool = True): ...
    def capture(self, label: str) -> dict   # label in {"pregrasp","close_end","lift_top"}; writes
                                            # out_dir/stills/attempt_XX_<label>.png; NEVER raises; returns {"ok": bool, "path"|"error": ...}
```
Hard rule: **stills must never cost a trial.** Any camera/render failure (including RTX out-of-memory, which already
happened on box 1204088) is caught, recorded in `report.json` as `stills_error`, and the physics run continues without
stills. Cameras are created only when `stills` is true.

### 3.6 Ladder driver (owner `q4driver`)

`Q4/q4_ladder_driver.py --mode real|fake|dry-run ...` runs the rungs and the plan's branch rules, persists
`ladder_state.json` after every variant (resumable with `--resume`), writes and uploads every variant's result as soon as
it finishes, enforces the budget from timestamps (`q4_budget.py`: ladder cap 2.5 h AND 2.7 USD from the box create
epoch, price 1.086559 USD/h, at 80% of either skip to rung 4 with the best known config or write the report), and ends
with a verdict file. It reuses (imports, does not copy) `q3_arena_driver.parse_trace`, `verdicts.py`, `upload.py`,
`q3_launch.launch_with_crash_retry`, `q3_readback` and `q3_contacts`. In `fake` mode `q4_fake_run.py` stands in for
`q4_run.py` and writes the SAME artefact names; the driver code path, writers, verdict logic and the rclone upload
(to a local directory remote named `r2`, as the Q3 gate does) are the REAL ones.

## 4. Where things are (verified by the coordinator)

* Lab source tree for citations: `/home/kevin/cerberus-q-scratch/lab/source` (git tag `v3.0.0`, commit `e3f7d9ff…`).
* Q3 results on the laptop: `~/cerberus-results/q3_e/{E4,E0,...}` (`trace.jsonl`, `summary.json`, `physics_dump.json`,
  `readback.json`; `contact_normals.jsonl` is 0 bytes everywhere: the probe failed, so normals are NOT RUN).
* Q3 code and docs: `docs/arena_spike/q3/` (`BOX_HANDOFF.md`, `report.md`, `status.md`, `spend.md` are the best intro).
* Pick state machine: `policy/manipulation/go2_arx5_stack/waypoints.py` (`ScriptedPickPlace`); the recorder that drives
  it on the Arena path: `scripts/arena_mimic_go2_arx5.py` (`record`, `run_attempt`).
* Existing controls: `docs/arena_spike/control_a_franka.py`, `lab_lift_check.py`, `control_plan.md`.
* Results of Q3 box runs and outputs: `~/cerberus-results/`, `outputs/s17_status/`.

## 5. COORDINATOR OBSERVATION to verify (not a conclusion)

While reading `waypoints.py::ScriptedPickPlace.step` the coordinator saw that every phase, including `CLOSE` (target =
the grasp pose) and `LIFT`, computes `err = target - eef` and returns `relative_ik_action(err, ...)`; the only zero
action is after the machine is finished. `arena_mimic_go2_arx5.py` calls `machine.step(eef, rot_err)` every step. If
that is what ran in E4, the plan's statement that the close "hold" is a zero command (`env.step(hold)`) is wrong for
the real pipeline (`hold` zeros are only used for pre-settle), and the "leading suspect" is already a closed-loop servo
at an effective commanded gain of `ik_scale` (0.5) per step. In the E4 trace the eef_z rises from 0.326 to 0.350 during
the close while the target is the grasp pose, i.e. the arm rises against a downward command. `q4reads` audits this
first (brief item 0); `q4ctrl` implements `hold="as_run"|"zero_delta"|"closed_loop"` so the ladder can test all three
and does not depend on the answer. Do not assume it either way until the audit has file:line evidence.

## Changelog (append only: `<UTC> [<agent>] <change> — <why>`)

2026-12-07 coordinator: initial contract.
2026-12-07 coordinator: hold audit (cpu_findings/c0_hold_audit.md) refutes the plan premise that the close hold is a zero command. Rung 2 variants redefined: K0=as_run (control), K0z=zero_delta (plan literal), K1=closed_loop, K2=closed_loop+gains x3, K3=as_run+gains x3, K3z=zero_delta+gains x3; rule text in briefs/driver.md COORDINATOR UPDATE.
