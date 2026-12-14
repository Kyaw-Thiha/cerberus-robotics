# Test and lint triage — s17 merge (`main` 4b6a81b vs `pre-s17-merge`)

Worktrees: `/tmp/r2/triage` (branch `s17-triage`, from `main` 4b6a81b) and `/tmp/r2/base`
(detached at tag `pre-s17-merge`, 170f5c5). Interpreter: MAIN's
`.pixi/envs/default/bin/python` 3.12.14. Commands run with cwd in each worktree:

```text
python -m pytest -q -rfE -p no:cacheprovider          # everything, no -x
python -m ruff check --statistics .
```

`TMPDIR` was pointed at the root filesystem for the pytest runs: the shared `/tmp` tmpfs hit
ENOSPC during the first triage attempt (79 spurious failures, discarded), and a rerun on the
root filesystem reproduced the expected asset/collision failures. Every number below is
**MEASURED** on this machine, not inferred from the brief.

## Suite counts (MEASURED)

| Tree | State | Failed | Errors | Passed | Skipped | Time |
|---|---|---:|---:|---:|---:|---:|
| `s17-triage` | before fixes, no `data/assets` | 22 | 3 | 2542 | 160 | 540.92 s |
| `s17-triage` | after fixes (assets symlinked, collision renamed, lint fixes) | 5 | 0 | 2666 | 135 | 548.65 s |
| `/tmp/r2/base` | `pre-s17-merge`, no assets | 6 | 0 | 2062 | 135 | 148.34 s |
| `/tmp/r2/base` | `pre-s17-merge`, assets symlinked | 5 | 0 | 2064 | 134 | 138.42 s |

The brief quoted 17 failed + 3 errors on current `main`; the measured clean-worktree baseline
is 22 + 3. The five extra failures are additional `test_ctrl_kin` cases whose only cause is the
same absent `go2_arx5.urdf`; all 13 pass after the asset symlink (see below).

After the fixes, the five remaining failures are exactly the five genuine pre-existing failures
on the rollback tag (with the same asset symlink): no merge regression remains.

## Every failing test / error, classified

Category meanings: **(a)** missing gitignored asset, **(b)** pre-existing on `pre-s17-merge`,
**(c)** basename collision, **(d)** real merge regression.

| Test id | Cause | Cat. |
|---|---|---|
| `common/cerberus_description/tests/test_identity_contract.py::test_one_perturbed_field_is_refused[<lambda>-USD hash]` | `canonical_contract()["usd_sha256"]` is `None` because `data/assets/go2_arx5/go2_arx5.usd` is absent (gitignored); the perturbation then cannot produce a "USD hash" problem. | a |
| `common/cerberus_eval/tests/test_robot_visibility.py::test_policy_holds_the_camera_at_a_doorway_throat` | `ChasePolicy` logs only `camera_switch`, never `doorway_hold`, in a 0.5 m corridor. Same failure on `pre-s17-merge` with assets. | b |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_chain_matches_the_spec_joint_order` | `FileNotFoundError: URDF not found: data/assets/go2_arx5/urdf/go2_arx5.urdf` (`q4_kin.DEFAULT_URDF` fallback, no asset tree). | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_at_zero_matches_the_measured_stow_pose` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_matches_an_independent_computation_at_random_poses[0]` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_matches_an_independent_computation_at_random_poses[1]` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_matches_an_independent_computation_at_random_poses[2]` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_matches_an_independent_computation_at_random_poses[7]` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_jacobian_matches_finite_differences[0]` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_jacobian_matches_finite_differences[4]` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_dls_step_matches_the_lab_formula` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_ik_converges_on_a_reachable_grasp_pose_and_respects_limits` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_ik_reports_failure_for_an_unreachable_target` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_lift_trajectory_is_monotone_and_reaches_the_height` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_check_against_live_flags_a_model_mismatch` | same missing URDF | a |
| `docs/arena_spike/q4/tests/test_phys_apply.py::test_full_spec_applies_every_layer` | `applied["asset"]["ok"]` is `False`: `go2_arx5_padboxes.usd`/`go2_arx5_patched.usd` are gitignored build outputs and absent. | a |
| `docs/arena_spike/q4/tests/test_phys_apply.py::test_asset_is_set_from_the_cfg_even_without_the_env_var` | asset override leaves `.../go2_arx5_patched.usd` because the padboxes file does not exist. | a |
| `docs/arena_spike/q4/tests/test_phys_apply.py::test_apply_then_verify_round_trips_on_a_synthetic_perfect_build` | read-back observes `go2_arx5_patched.usd` instead of the requested padboxes asset; same missing build output. | a |
| `scripts/host/tests/test_bag_trajectory.py::test_extracts_positions_in_order` | `RuntimeError: std::exception` from `rosbag2_py`; ROS class loader unavailable (`AMENT_PREFIX_PATH` unset). Same on `pre-s17-merge`. | b |
| `scripts/host/tests/test_streams_to_rosbag.py::test_conversion_populates_every_topic_and_reads_back` | same ROS/`rosbag2_py` environment failure | b |
| `scripts/host/tests/test_streams_to_rosbag.py::test_camera_less_streams_convert_without_a_camera_topic` | same ROS/`rosbag2_py` environment failure | b |
| `scripts/host/tests/test_streams_to_rosbag.py::test_velodyne_layout_has_intensity_and_time_fields` | same ROS/`rosbag2_py` environment failure | b |
| `ERROR docs/arena_spike/q4/tests/test_ctrl_rigid.py` | collection imports the module, which calls `kin.load_chain()` at module scope; missing URDF raises before any test runs. | a |
| `ERROR docs/arena_spike/q4/tests/test_ctrl_run.py` | same module-scope URDF load through `q4_kin` | a |
| `ERROR scripts/host/tests/test_driver_gate.py` | `import file mismatch`: `docs/arena_spike/q4/tests/test_driver_gate.py` was imported first with the same basename. | c |

### Category totals

| Category | Outcomes |
|---|---:|
| (a) missing gitignored asset | 19 (17 failures + 2 collection errors) |
| (b) pre-existing on the tag | 5 |
| (c) basename collision | 1 error |
| (d) real merge regression | 0 |

## Fixes applied

### (a) Gitignored assets

The assets exist at
`/home/kevin/Documents/Projects/cerberus-q2/data/assets/go2_arx5/` and match the committed
hashes in `q4_physics.ASSET_MD5` (MEASURED with `md5sum`). The worktree now has:

```text
data/assets/go2_arx5 -> /home/kevin/Documents/Projects/cerberus-q2/data/assets/go2_arx5
```

`data/` is in `.gitignore`; `git status` is clean of the symlink and of every asset. This
turns the 19 category-(a) outcomes green (targeted run: 119 passed across
`test_ctrl_kin`, `test_phys_apply`, `test_phys_assets_usd`, `test_ctrl_rigid`,
`test_ctrl_run`). No skipif helper was needed: every asset the failing tests ask for exists on
this machine, so nothing is left silently skipping for a missing asset. (`test_post_lerobot`
already skips its own absent Arena fixtures.)

### (c) Duplicate basename

Renamed `scripts/host/tests/test_driver_gate.py` → `scripts/host/tests/test_host_driver_gate.py`.
The two suites are unrelated (`driver_gate` host tiering vs the Q4 end-to-end ladder gate).
Proof: with the default prepend import mode restored in `pytest.ini`, collecting both files
now gives **62 tests collected, 0 errors**; the final full run has no import-mismatch error.
`--import-mode=importlib` was tried first and rejected: it broke unrelated sibling-module
imports (`test_registration`, `locomotion_policy`, compiler helpers), so the rename is the
least invasive fix here.

### (d) Real merge regressions

None. After the fixes the suite has exactly the five failures present on `pre-s17-merge` with
the same assets (one robot-visibility assertion plus four ROS/`rosbag2_py` environment
failures). The ROS failures are environment, not code: the CPU pixi env has no
`AMENT_PREFIX_PATH`/ROS overlay, and they fail identically on the tag.

## Lint delta (MEASURED)

| Tree | Errors | Delta vs base |
|---|---:|---:|
| `pre-s17-merge` | 76 | — |
| `s17-triage` before | 144 | +68 |
| `s17-triage` after safe fixes | 103 | +27 |

All **68** extra errors were in files touched by the merge
(`git diff --name-only pre-s17-merge main`); no untouched file gained or lost an error.

### The 68 extra errors before (by rule and file)

| Rule | Count | Files (count) |
|---|---:|---|
| I001 | 19 | `compiler/backends/plain_usd_backend` 1; `compiler/catalogue/build_catalogue` 1; `compiler/pipeline` 1; `compiler/publish` 1; `compiler/sources/__init__` 2; compiler tests (`cache_budget`, `pipeline`, `smoke_guards`, `package_completeness`, `publish_verify`) 1 each; `physics/batch` 1; `physics/core/shapes` 1; `physics/mass_overlay` 1; `physics/physics_audit` 1; `physics/support` 1; `tests/test_compiled_package_loading` 1; `scripts/host/compiler_smoke` 1; `scripts/host/s17v_phys_probe` 1 |
| F401 | 11 | `compiler/pipeline` 2; `compiler/stages/materials` 2; `physics/drop_test` 1; `scripts/host/compiler_contact_sheet` 1; `scripts/host/compiler_grid_diff` 1; `scripts/host/s17v_phys_probe` 2; `scripts/host/screen_scenes` 2 |
| F821 | 6 | `compiler/tests/synth` 1 (`stage`); `physics/drop_test` 5 (`_data_field`) |
| RUF046 | 6 | `scripts/host/s17v_phys_probe` 2; `scripts/host/s17v_stand_pose` 4 |
| RUF100 | 4 | `common/cerberus_compat/tests/test_physics` 2; `physics/drop_test` 1; `scripts/host/s17v_phys_probe` 1 |
| BLE001 | 3 | `compiler/stages/materials` 1; `physics/vendor/grscenes_preprocess` 1; `policy/locomotion/eval/scene_env` 1 |
| UP034 | 3 | `compiler/stages/report` 1; `physics/vendor/grscenes_preprocess` 2 |
| B006 | 2 | `physics/vendor/grscenes_preprocess` 2 |
| PERF102 | 2 | `docs/ref/isaacsim_skills/.../attach_lidar_imu.py` 1; `.../lidar_gmo_writer.py` 1 |
| PLR1722 | 2 | `physics/vendor/grscenes_preprocess` 2 |
| S112 | 2 | `physics/physics_audit` 1; `physics/readiness` 1 |
| EXE001 | 1 | `scripts/host/s17v_phys_probe` 1 |
| EXE002 | 1 | `physics/vendor/grscenes_preprocess` 1 |
| F811 | 1 | `scripts/host/compiler_grid_diff` 1 |
| FURB192 | 1 | `scripts/host/body6` 1 |
| ISC004 | 1 | `compiler/catalogue/build_catalogue` 1 |
| RET501 | 1 | `physics/vendor/grscenes_preprocess` 1 |
| RUF010 | 1 | `physics/vendor/grscenes_preprocess` 1 |
| SIM114 | 1 | `physics/physics_audit` 1 |
| **Total** | **68** | |

### Fixed mechanically

`ruff check --fix` was run **only** on the 206 Python files touched by the merge. It reported
42 fixed; one safe-fix chain (SIM114 → SIM101 in `physics/physics_audit.py`) was corrected by
hand to a single `isinstance(value, (list, dict))`. Net 41 errors removed:

| Rule | Fixed |
|---|---:|
| I001 | 19 |
| F401 | 11 |
| RUF100 | 4 |
| UP034 | 3 |
| F811, RET501, RUF010, SIM114 | 1 each |
| **Total** | **41** |

### Remaining 27 extra errors (not auto-fixable / judgement)

| Rule | Count | File(s) |
|---|---:|---|
| RUF046 | 6 | `scripts/host/s17v_phys_probe.py` 2; `scripts/host/s17v_stand_pose.py` 4 |
| F821 | 6 | `common/cerberus_worlds/compiler/tests/synth.py` 1; `common/cerberus_worlds/physics/drop_test.py` 5 |
| BLE001 | 3 | `common/cerberus_worlds/compiler/stages/materials.py`; `common/cerberus_worlds/physics/vendor/grscenes_preprocess.py`; `policy/locomotion/eval/scene_env.py` |
| B006 | 2 | `common/cerberus_worlds/physics/vendor/grscenes_preprocess.py` (mutable defaults) |
| PERF102 | 2 | `docs/ref/isaacsim_skills/isaac-sim-sensor/scripts/attach_lidar_imu.py`; `.../lidar_gmo_writer.py` |
| PLR1722 | 2 | `common/cerberus_worlds/physics/vendor/grscenes_preprocess.py` (bare `exit`) |
| S112 | 2 | `common/cerberus_worlds/physics/physics_audit.py`; `common/cerberus_worlds/physics/readiness.py` |
| EXE001 | 1 | `scripts/host/s17v_phys_probe.py` (shebang but not executable) |
| EXE002 | 1 | `common/cerberus_worlds/physics/vendor/grscenes_preprocess.py` (executable, no shebang) |
| FURB192 | 1 | `scripts/host/body6.py` (`sorted()` for min) |
| ISC004 | 1 | `common/cerberus_worlds/compiler/catalogue/build_catalogue.py` (implicit concatenation in a collection) |
| **Total** | **27** | |

The F821s are the two worth a human look before treating this as a pure lint cleanup:
`compiler/tests/synth.py` references `stage` and `physics/drop_test.py` references
`_data_field` five times. They are undefined names in merge-touched files, not style. The rest
are the expected P/RUF families (`int()` on an already-int value, vendored preprocessor style,
blind catches, shebang mode bits).

## Commands used for the final state

```text
# assets (gitignored, local only)
ln -s /home/kevin/Documents/Projects/cerberus-q2/data/assets/go2_arx5 data/assets/go2_arx5

# full suite (final)
TMPDIR=/home/kevin/tmp_r2_triage_final python -m pytest -q -rfE -p no:cacheprovider
# -> 5 failed, 2666 passed, 135 skipped, 0 errors

# lint (final)
python -m ruff check --statistics .
# -> 103 errors vs 76 on pre-s17-merge (+27)
```

The remaining five failures and their exact ids are the category-(b) rows above; they are
reproduced on `/tmp/r2/base` with the same assets (5 failed, 2064 passed, 134 skipped).
