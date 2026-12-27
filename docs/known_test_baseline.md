# Known test baseline (S18)

Source: coordinator baseline log `/tmp/s18_baseline.log` (run from `/home/kevin/Documents/Projects/cerberus-robotics`,
command header `Pixi task (test in default): pytest -q --no-header -p no:cacheprovider`).
Status: MEASURED (log read 2026-12-15; final summary line present).

## Totals (MEASURED)

```
11 failed, 2799 passed, 133 skipped, 2 warnings in 572.88s (0:09:32)
```

## Failing tests (MEASURED, 11)

- `common/cerberus_eval/tests/test_robot_visibility.py::test_policy_holds_the_camera_at_a_doorway_throat`
- `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_at_zero_matches_the_measured_stow_pose`
- `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_matches_an_independent_computation_at_random_poses[0]`
- `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_matches_an_independent_computation_at_random_poses[1]`
- `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_matches_an_independent_computation_at_random_poses[2]`
- `docs/arena_spike/q4/tests/test_ctrl_kin.py::test_fk_matches_an_independent_computation_at_random_poses[7]`
- `docs/arena_spike/q4/tests/test_ctrl_run.py::test_mount_z_equal_to_the_baked_value_is_accepted`
- `docs/arena_spike/q4/tests/test_ctrl_run.py::test_missing_urdf_is_exit_3_not_run`
- `docs/arena_spike/q4/tests/test_phys_apply.py::test_full_spec_applies_every_layer`
- `docs/arena_spike/q4/tests/test_phys_apply.py::test_asset_is_set_from_the_cfg_even_without_the_env_var`
- `docs/arena_spike/q4/tests/test_phys_apply.py::test_apply_then_verify_round_trips_on_a_synthetic_perfect_build`

## Match against the known 5

Known 5 = `test_robot_visibility` + four `rosbag2_py` tests that need `AMENT_PREFIX_PATH`.

- Matched (1): `common/cerberus_eval/tests/test_robot_visibility.py::test_policy_holds_the_camera_at_a_doorway_throat`
  — AssertionError `assert 'doorway_hold' in ['camera_switch']`.
- Not matched (10): all ten remaining failures are `docs/arena_spike/q4/tests/` tests failing on
  missing local data assets (`data/assets/go2_arx5/go2_arx5.urdf` and
  `data/assets/go2_arx5/go2_arx5_patched.usd` absent on this laptop), not the known 5.
- The four `rosbag2_py` / `AMENT_PREFIX_PATH` tests did not fail in this baseline run
  (no `rosbag2_py` failure appears in the log; the log reports 133 skipped, no AMENT_PREFIX_PATH
  error lines). MEASURED absence from the log.

## Known since S26 (2026-12-27)

- `policy/interfaces/tests/test_command_guard.py::test_all_skills_all_variants_and_50_counted_seeds_within_5mm`: a real script fault, not a test problem. The can grip was raised in S26, so some floor approach points lie 11 to 16 mm outside the command guard. Fix proposed (guard-aware approach), not applied yet.
- `policy/manipulation/skills/tests/test_registry.py::test_registry_import_does_not_pull_heavy_libs`: fails only when run after tests that import torch; passes alone.
