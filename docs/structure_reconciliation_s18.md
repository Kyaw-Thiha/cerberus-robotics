# Structure reconciliation — S18 (T0)

Compares `docs/project_structure.md` (intended target, revised 2026-12-14) with the
real tree on branch `s18-docs` (HEAD `dd3260e`, same tracked tree as `main`).
Every line below was verified by the commands noted in the Evidence section.
Repository files only (`git ls-files`); gitignored local directories are called
out separately.

## (a) Documented-but-missing (absent on disk)

These paths appear in the `Tree` block of `docs/project_structure.md`. Every one
is explicitly annotated in the doc as planned / not yet created, so the absence
is expected — listed here so the gap between doc and tree is complete.

- `perception/object_perception/` — doc says "(planned, not yet created)"; `ls` finds no such directory.
- `policy/manipulation/demo_collection/` — doc says "(planned, not yet created)"; absent.
- `policy/manipulation/algorithms/` — doc says "(planned, not yet created)"; absent.
- `policy/manipulation/continual_learning/` — doc says "(planned, not yet created)"; absent.
- `policy/manipulation/world_model/` — doc says "(planned, not yet created)"; absent.
- `policy/manipulation/eval/` — doc says "(planned, not yet created)"; absent.
- `policy/whole_body/` — doc says "(planned, not yet created)"; absent.
- `policy/manipulation_policy/` — doc says "(planned, not yet created)"; absent.
- `safety_filter/core/eval/` — doc header says "node and eval still planned"; only `safety_filter/core/lidar_limiter.py` + `core/tests/` exist.
- `safety_filter/cerberus_safety_filter/` — doc says "(planned ROS2 pkg)"; absent.
- `actuation/` and `actuation/cerberus_actuation/` — doc says "(planned, not yet created)"; absent.
- `system/scripts/` — doc says "(planned, not yet created)"; absent.
- `system/systemd/` — doc says "(planned, not yet created)"; absent.
- `docs/architecture.svg` — doc says "(planned, not yet created)"; absent.
- `policy/locomotion/checkpoints/*.pt` — doc's checkpoint-versioning section names candidate/robustified/final `.pt` files; the tracked tree has only `policy/locomotion/checkpoints/.gitkeep` (checkpoints are gitignored run artifacts).
- `third_party/`, `artifacts/`, `data/`, `build/`, `install/`, `log/` — documented as gitignored / colcon artifacts; none exist on this laptop worktree (`ls -A` shows no such top-level entries). Not defects.
- `common/cerberus_worlds/arena_assets/` "scene discovery" — doc comment promises "embodiments/backgrounds + scene discovery"; real directory has only `go2_arx5_embodiment.py`, `go2_embodiment.py`, `__init__.py`, and `tests/` (5 files total), no scene-discovery module.
- `scripts/host` "s14/s16/s17 run scripts" under `scripts/` scenario drivers — `git ls-files scripts` has no root-level `s17*` file; s17 run/queue scripts live in `scripts/host/` (where the doc separately lists them).

## (b) Present-but-undocumented (exists in real tree, not in the doc tree)

Top level:
- `plugins/jeplo/` — undocumented top-level package: `backend.py`, `pattern.py`, `sensor.py`, `LICENSE`, `__init__.py`, `tests/test_contract.py` (7 tracked files).
- `.env.example`, `.gitattributes`, `.gitignore`, `NOTES.md` — tracked top-level files absent from the tree block (`pytest.ini` is described in the Test layout prose but not drawn in the tree).
- `outputs/` — doc says "gitignored", but 41 files are tracked under `outputs/s12_status`, `s16_status` (4), `s17_status` (9), `scratch` (18), `videos` (9).
- `common/algorithm_registry.py` — tracked directly under `common/`, not shown.

`common/cerberus_description/`:
- `arm_hold_math.py`, `identity.py`, `urdf_patch.py`, `usd_checks.py` — tracked, not in tree.
- `sensors/` (`arm_camera_config.py`, `camera_proof.py`, `sensor_configs.py`, `sensor_suite.py`, `tests/`) — not in tree.
- `meshes/` (7 `.dae` files), `test_data/` (2 files), `tests/` (7 test files), `CMakeLists.txt`, `package.xml`, `LICENSE` — not in tree.

`common/cerberus_compat/`:
- Beyond the four named adapters, files `cfg_registry.py`, `contact_geometry.py`, `isaac_data.py`, `physics.py`, `reset.py`, `scene_overrides.py`, `urdf_converter.py`, `__init__.py`, plus `tests/` (10 non-test/extra files).

`common/cerberus_eval/`:
- `tests/` subdirectory (9 test modules + `__init__.py`) is tracked but not drawn.
- `test_cutaway.py` and `test_link_penetration.py` sit at module root, not under `tests/` (contradicts the doc's Test layout rule).

`common/cerberus_policies/`:
- `cards/` contains 9 YAMLs (`blind_ppo_flat`, `dawn`, `extreme_parkour`, `height_map_miki`, `heightscan_ppo`, `jeplo`, `null_loco`, `omni_perception`, `scripted_loco`) while `backends/` holds only 3 modules (`null_loco`, `scripted_loco`, `heightscan_ppo_onnx`); doc says "one YAML per backend".
- `tests/` (10 test modules) not drawn.

`common/cerberus_worlds/`:
- `compiler/` — whole undocumented subsystem in this doc: `cli.py`, `pipeline.py`, `publish.py`, `budget.py`, `cache.py`, `stream.py`, `types.py`, `repo_scripts.py`, `catalogue/`, `sources/`, `stages/` (12 stage modules), `tests/` (11 test modules), etc. (described in `docs/scene_compiler.md`, not here).
- `physics/` — whole undocumented subsystem in this doc: `adapters/`, `core/`, `tests/`, `vendor/`, `batch.py`, `drop_test.py`, `mass_overlay.py`, `physics_audit.py`, `readiness.py`, `recipes.py`, `support.py`, `README.md` (described in `docs/physics_binder.md`, not here).
- `tests/` directory (13 test modules) not drawn; `arena_assets/tests/` (2 tests), `backends/tests/test_backends_pure.py` exist.

`common/cerberus_msgs/` contents match the doc (5 msgs + CMakeLists/package.xml).

`perception/`:
- `terrain_perception/core/algorithms.py` and `core/tests/test_terrain_perception_algorithms.py`, plus `__init__.py` files — doc only says "candidate registries + tests only".

`planning/`:
- `README.md`, `metrics.py` (root-level) — not in tree.
- `global_planner/nav2_smac_wrapper.py` — not in tree.
- `global_planner/core/astar_circle.py`, `astar_se2_simple.py`, `__init__.py`, and `core/tests/` (2 test modules) — named loosely in header but not in core file list.
- `local_planner/core/algorithms.py`, `path_centring.py`, `__init__.py`, and `core/tests/` (5 test modules) — not in tree's core list.
- `planning/tests/` has 18 root test modules plus `contract/`, `harness/`, `data/` (doc says "contract + harness suites, plus ..." without count).

`policy/`:
- `cli_common.py`, `config_presets.py` — tracked at `policy/` root, not in tree.
- `locomotion/README.md`, `REFERENCES.md`, `play_terrain_showcase.py`, `play_training_progression.py` — not in tree.
- `locomotion/core/`: `arm_payload.py`, `best_checkpoint_runner.py`, `body_ids.py`, `checkpoint_meta.py`, `curriculum.py`, `policy_spec.py`, `script_utils.py`, `terrain_pinning.py`, `video_capture.py`, `configs/smoke_test.yaml`, `platforms/` (`go2/`, `go2_arx5/` modules + `tests/`), `tests/` (4 modules) — only summarized as "env cfgs, push events, tests".
- `locomotion/eval/`: `contract_check.py`, `make_parity_report.py`, `plot_push_recovery.py`, `policy_io.py`, `push_recovery_showcase.py`, `push_recovery_showcase_flat.py`, `scene_env.py`, `rough_push_recovery_curve.png`, `tests/` (4 modules) — beyond the single "push-recovery robustness curve" comment.
- `locomotion/adversarial_robustness/`: `attack_math.py`, `robustify_env.py`, `tests/` (2 modules), `eval/characterize_attack.py`, `eval/gate_check.py`, `eval/results/gate_eval_20261108T055128Z/gate_verdict.json` — beyond the 3 named entries.
- `locomotion_policy/locomotion_policy/observation_assembly.py` — not in tree.
- `manipulation/go2_arx5_stack/tests/` (2 test modules) not drawn.
- `manipulation/__init__.py`, `locomotion/__init__.py` package markers.

`configs/`:
- `configs/physics/manipulation.yaml`, `configs/physics/physics_catalog.yaml` — undocumented.
- `configs/planning/narrow_aisle_015.yaml` — undocumented.
- `configs/scene_profiles/go2_arx5_jeplo.yaml`, `configs/scenes/manip_MWF4WLIKTIFZIAABAAAAAEI8_usd.yaml` — undocumented.

`docker/`:
- `docker/slam/shared/` — extra subdirectory beyond "one SLAM backend image per subdirectory"; `remote_v6/` has `Dockerfile`, `build.sh`, `requirements.txt`, `start.sh`.

`scripts/`:
- `rehearsal/run_lite.sh` — undocumented subdirectory.
- 70 root-level scripts exist; doc names only ~10 plus "scenario drivers" and "scene_*", leaving many undocumented (e.g. `redact.py`, `pod_guard.py`, `analyze_ppo_diag.py`, `summarize_pickplace.py`, `compose_split_screen.py`, `record_scripted_demos_go2_arx5.py`, `validate_scenes.py`, …).
- `showcase/cerberus/` also holds `claims.yaml`, `film_copy.yaml`, `film_style.yaml` (duplicated in `configs/films/`); `showcase/engine/` has no file named `ffmpeg` (ffmpeg primitives live in `compose.py`; doc says "engine/ (cards, beats, strips, ffmpeg, QA)").
- `host/` has extra tools not listed (`hyperstack_api.py`, `hyperstack_heartbeat.sh`, `hyperstack_lib.sh`, `s17e_*`/`s17v*`/`s17d_*` scripts, `nvidia_key_env.sh`, …) and 48 files in `host/tests/`.

`slam/`:
- Extra modules/files beyond prose summary: `slam/slam/eval/` (`record_mission_bag.py`, `scene_env_cfg.py`, `score_with_evo.py`, `scripted_motion.py`, `showcase_camera_follow.py`, `showcase_camera_video.py`, `sim_env_cfg.py`, `sim_run_args.py`, `smoke_check.py`, `tests/`), `ground_truth/` (7 modules + 6 tests), `core/tests/`, per-backend configs/tests.

`docs/`:
- Top-level files present but not listed in the docs tree line: `arena_mimic_check.md`, `artifact_storage.md`, `backend_card.schema.yaml`, `cerberus_project_context.md`, `cleanup_candidates.md`, `cleanup_report_2026-11-21.md`, `dev_machine.md`, `embodiment_asset_composition.md`, `embodiment_split_plan.md`, `gpu_validation_s17.md`, `h1_report.md`–`h4_report.md`, `host_contract.md`, `isaac_lab_workflow.md`, `locomotion_architecture.md`, `manipulator.md`, `perception.md`, `physics_binder.md`, `planner_architecture.md`, `scene_catalogue.csv`, `scene_catalogue.md`, `scene_compiler.md`, `scene_package_commercial.md`, `showcase.md`, `storage.md`.
- Subdirectories `docs/arena_spike/` (339 tracked files: q3–q5 spike scripts/evidence/yaml/tests), `docs/ref/` (21 files: M_DECISIONS/M_REPORT, isaacsim MCP/status/tooling/skills), `docs/reports/` (35 files: reports, figures, occupancy data) — not shown in tree (only "status reports" mentioned).

Test-layout note:
- The doc says "Tests live in a `tests/` subdirectory of the thing they test"; real tree also contains tests/ dirs not named in the tree (`common/cerberus_description/tests`, `.../sensors/tests`, `common/cerberus_policies/tests`, `common/cerberus_worlds/tests`, `.../compiler/tests`, `.../physics/tests`, `.../arena_assets/tests`, `common/cerberus_compat/tests`, `common/tests`, `plugins/jeplo/tests`, `policy/locomotion/*/tests`, etc.).

## (c) Renamed / moved

No file-level rename or move was found among the 132 filename tokens in
`docs/project_structure.md`: every existing token resolves in `git ls-files`
except `architecture.svg` (planned), checkpoint `.pt` names (gitignored),
`.meta.json` (sidecar pattern), and `test_algorithms.py` (a generic rule
example). Location/placement mismatches found:

- `common/cerberus_eval/test_cutaway.py`, `common/cerberus_eval/test_link_penetration.py` — colocated at module root instead of `common/cerberus_eval/tests/` where the other 9 test modules live.
- `scripts/host/s17*` — the doc's `scripts/` section mentions "s14/s16/s17 run scripts" as scenario drivers, but s17 run scripts are in `scripts/host/`; only s14/s16 root scripts exist directly in `scripts/`.
- `scripts/showcase/engine/compose.py` — doc's "ffmpeg" label refers to ffmpeg primitives inside `compose.py`, not a separate module.
- `common/cerberus_worlds/arena_assets/` — doc's "scene discovery" is not a module there (discovery lives in `backends/arena_backend.py` / compiler).
- `docker/slam/shared/` — build-context shared dir, outside the documented "one image per backend" pattern.
- `outputs/` — doc places it under "gitignored" at the bottom of the tree, yet tracked S12/S16/S17 status/scratch/video files exist (41 files).

## (d) New S18 parts planned (other tracks) — PLANNED (other tracks)

None of these exist yet on this branch; they are additions planned by the S18
tracks (docs-only track records them).

- `policy/locomotion/tasks/flat_v1/` — PLANNED (other tracks)
- `policy/locomotion/tasks/arm_aware_v2/` — PLANNED (other tracks)
- `policy/locomotion/eval/` push + arm-motion stability additions — PLANNED (other tracks)
- `policy/locomotion/checkpoints/` (existing dir, new S18 checkpoints) — PLANNED (other tracks)
- `policy/interfaces/ee_pose_base_vel.py` — PLANNED (other tracks)
- `policy/interfaces/structured_arm_rollpitch.py` — PLANNED (other tracks)
- `policy/manipulation/skills/registry.py` — PLANNED (other tracks)
- `policy/manipulation/skills/_template/` — PLANNED (other tracks)
- `policy/manipulation/skills/pick_place/` — PLANNED (other tracks)
- `policy/manipulation/skills/articulated_open/` — PLANNED (other tracks)
- `policy/manipulation/demo_collection/sources/{scripted,rl_teacher,mimic,external}/` — PLANNED (other tracks)
- `policy/manipulation/datasets/` — PLANNED (other tracks)
- `policy/manipulation/algorithms/{bc,act,diffusion_policy,groot,ppo_teacher,dagger_student}/` — PLANNED (other tracks)
- `policy/manipulation/eval/` — PLANNED (other tracks)
- `common/cerberus_worlds/compiler/articulation_audit/` — PLANNED (other tracks)
- `common/cerberus_worlds/randomization/{off,light,full}.yaml` — PLANNED (other tracks)
- `docs/techniques.md` — PLANNED (other tracks)
- `docs/support_matrix.md` — PLANNED (other tracks)
- `docs/skills.md` — PLANNED (other tracks)

## Evidence (commands run from worktree root)

- `git branch --show-current` → `s18-docs`; `git log --oneline -3` → HEAD `dd3260e`.
- `git ls-files | cut -d/ -f1-3 | sort -u` → full tracked tree inventory.
- `git ls-files` filtered per directory (`common/cerberus_*`, `policy/`, `planning/`, `scripts/`, `docs/`, `configs/`, `slam/`, `plugins/`, `system/`, `docker/`).
- `ls -A` top-level → no `actuation/`, `data/`, `third_party/`, `artifacts/`, `build/`, `install/`, `log/`; `plugins/`, `NOTES.md`, `pytest.ini`, `.env.example`, `.gitattributes` present.
- For-loop existence checks for each documented-but-missing path → all `ABSENT`.
- `git ls-files outputs | wc -l` → 41; `cat .gitignore` ignores `outputs/` and `data/`.
- Token audit: `grep -oE '[A-Za-z0-9_./-]+\.(py|sh|md|yaml|yml|json|svg|pt|onnx|csv)' docs/project_structure.md` (132 tokens) cross-checked against `git ls-files` → only planned/gitignored/generic tokens unmatched.
