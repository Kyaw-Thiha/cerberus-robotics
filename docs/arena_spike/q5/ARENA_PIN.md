# Arena pin for the image and the camera recorder import

## Pin (ONE source of truth)

**IsaacLab-Arena commit `276d9731356e77e974173f6c47cf53d719a764a9`** (Arena `main`, 2026-10-24), the
Arena baked into Docker image `kevinkyawthiha/cerberus-remote-v6:v6-ga` (digest
`sha256:da1dc4cf73cb1955f062921d35147bf8fc7519d8c7bca26dbde790a16367b19c`) and pinned by
`docker/remote_v6/Dockerfile:70` (`ARG ARENA_REF=276d9731356e77e974173f6c47cf53d719a764a9`).

Why this pin and not `third_party/IsaacLab-Arena`:

- The image is what every box run executes. Its build-time Arena is `276d973...`, not the stale local W2a
  checkout `third_party/IsaacLab-Arena` at `311d0f0fc6724eb953313f04765f76d947982c40` (Sim 6.1 / Lab bb0c8e1b9 line).
- The image Arena **moves** `PreStepFlatCameraObservationsRecorderCfg` from
  `isaaclab_arena/utils/isaaclab_utils/recorders.py` (third_party `311d0f0`, path absent in the image) to
  `isaaclab_arena/terms/recorders.py` (present in the image; frontend code now imports only this path).
- Several symbols our code imports exist only in the image tree (`TaskTerminationCfg`, `CompletionCriteria`,
  `IsaacLabArenaManagerBasedRLMimicEnv`) or changed required API (`EmbodimentBase.registry_name`,
  `register_asset` requiring a class-body `registry_name`, `ArenaEnvBuilder.build_env_cfg`, progress tracking).
- Pinning one tree prevents a result produced on the image from being interpreted against the older
  third_party source. The earlier Q2 session's transient `release/0.4.0` (`880f5c1`) re-pin inside per-step
  containers is not part of the image; the Q5 session uses the image's build-time Arena unchanged.

### Provenance of the extracted comparison tree

The Docker image is not present in the local Docker daemon (`docker image inspect
kevinkyawthiha/cerberus-remote-v6:v6-ga` -> "No such image"). The image's Arena build commit
`276d9731356e77e974173f6c47cf53d719a764a9` was fetched from GitHub codeload into `/tmp/arena_img` (files
MEASURED from that commit; identity with the image layer INFERRED from the Dockerfile ARG plus the recorded
image config blob build args in `docs/arena_spike/q4/trackb/report.md:139-145` and
`docs/arena_integration_log.md:1176`). `/tmp/arena_img` now holds the `isaaclab_arena` and
`isaaclab_arena_environments` packages from that commit.

## Diff: image Arena `276d973` vs third_party Arena `311d0f0`

Command (ignoring `__pycache__`):

```bash
diff -rq --exclude='__pycache__' /tmp/arena_img/isaaclab_arena \
  third_party/IsaacLab-Arena/isaaclab_arena
```

Result (MEASURED): **342 diff lines** = **229 files differ**, **96 paths only in the image**, **17 paths only
in third_party** (for the `isaaclab_arena` package; the `isaaclab_arena_environments` package also differs,
with `example_environment_base.py` byte-identical).

### API drift touching symbols our code imports

Direct imports were collected with:

```bash
grep -rn "isaaclab_arena" scripts/ common/ docs/arena_spike/ --include='*.py'
```

| symbol | image path (276d973) | third_party path (311d0f0) | status / drift |
|---|---|---|---|
| `Background` | `isaaclab_arena/assets/background.py` | same path | File differs; internal import path move only (`utils.usd_prim_tree` -> `utils.usd.prim_tree`). API compatible. |
| `RootedObjectBase` | `isaaclab_arena/assets/object_base.py` | same path | File differs; adds `ObjectDisappearVariation` for rigid objects in `__init__`. API compatible; behavior adds a variation. |
| `ObjectType` | `isaaclab_arena/assets/object_type.py` | same path | File differs; adds `DEFORMABLE`. API compatible. |
| `register_asset` | `isaaclab_arena/assets/register.py` | same path | File differs; now asserts `registry_name` in the class body and registers by `registry_name` (was `name`). Our `@register_asset` classes set both `name` and `registry_name`. |
| `register_task` | `isaaclab_arena/assets/register.py` | same path | File differs only around the new asset factory; `register_task` logic unchanged (keys by class name). Compatible. |
| `AssetRegistry` | `isaaclab_arena/assets/registries.py` | same path | File differs; `get_asset_by_name` arg renamed `registry_name`, tag lookup uses `registry_name`, device cfg path changed. Our calls to `get_asset_by_name` / `register` are compatible. |
| `ArmMode` | `isaaclab_arena/embodiments/common/arm_mode.py` | same path | File identical. |
| `EmbodimentBase` | `isaaclab_arena/embodiments/embodiment_base.py` | same path | File differs; `name` replaced by `registry_name`, adds `gripper`/`spawn_cfg_addon`, `get_recorder_term_cfg(record_trajectories)`, removes `get_termination_cfg`. Our embodiment sets both names; uses base `__init__` and standard hooks. Compatible. |
| `build_arena_env_from_graph_spec` | `isaaclab_arena/environment_spec/arena_env_graph_conversion_utils.py` | same path | File differs; `placer_params` override, `env_cfg_callback`, `default_physics_backend`, asset `params` parsing (`name` instead of `instance_name`), `Pose.from_dict`. Call signature used in our scripts remains compatible. |
| `ArenaEnvGraphSpec` | `isaaclab_arena/environment_spec/arena_env_graph_spec.py` | same path | File differs; replaces `placement_validators` with `placer_params`, adds `env_cfg_override` / `default_physics_backend`; our pydantic specs do not set the removed field. Compatible. |
| `ArenaEnvBuilder` | `isaaclab_arena/environments/arena_env_builder.py` | same path | File differs; `compose_manager_cfg` -> `build_env_cfg`, builder now wires progress tracking / `TaskTerminationCfg` / `ArenaEnvRecorderManager`. Our calls to constructor, `build_registered`, `make_registered` exist in both; `generate_dataset.py` path relies on builder internals. Compatible for our call surface. |
| `ArenaEnvBuilderCfg` | `isaaclab_arena/environments/arena_env_builder_cfg.py` | same path | File differs; adds `record_trajectories`, `recorder_dataset_export_dir_path`, `recorder_dataset_filename`, `recorded_variation_samples_path`. Existing fields (`num_envs`, `solve_relations`, `device`, ...) unchanged. Compatible. |
| `IsaacLabArenaEnvironment` | `isaaclab_arena/environments/isaaclab_arena_environment.py` | same path | File differs; `__init__` adds trailing `default_physics_backend` (defaulted); adds `get_placement_assets`. Our keyword-argument calls are compatible. |
| `IsaacLabArenaManagerBasedRLEnv` | `isaaclab_arena/environments/isaaclab_arena_manager_based_env.py` | same path | File differs; adds progress tracker, episode-limit/active-mask API, `ArenaRecorderManager`, new `__init__` trailing arg. Base exists in both; our code inherits it only via the Mimic fallback and `Go2Arx5StackMimicEnv` methods still override. Compatible after image pin. |
| `IsaacLabArenaManagerBasedRLMimicEnv` | `isaaclab_arena/environments/isaaclab_arena_manager_based_env.py` | **absent** (only `IsaacLabArenaManagerBasedRLEnv`) | Image adds this class. Our `Go2Arx5Embodiment` tries it first and falls back to `RLEnv`; on the image the Mimic base is selected (`_arena_env_base_name`). Needed for image progress-tracking task success. |
| `SuccessRateMetric` | `isaaclab_arena/metrics/success_rate.py` | same path | File differs; removes `first_reset` special case. Metrics API unchanged; `SuccessRateMetric()` still usable. |
| `CompletionCriteria` | `isaaclab_arena/progress_tracking/completion_criteria.py` | **absent** | Image adds the class (used by `WaypointReachTask.get_termination_cfg`). Our code would fail to import this on third_party `311d0f0`; pinning image fixes. |
| `Scene` | `isaaclab_arena/scene/scene.py` | same path | File differs; removes `termination_cfg`/`get_termination_cfg`, relation queries use `PlaceableAsset`. Our `Scene(assets=[...])` usage and asset additions are compatible. |
| `PickAndPlaceTask` | `isaaclab_arena/tasks/pick_and_place_task.py` | same path | File differs; removes `TerminationsCfg` configclass, adds `placement_consecutive_steps` arg and progress-tracking termination (`TaskTerminationCfg`). Our keyword call passes only fields present in both. Compatible. |
| `PickPlaceMimicEnvCfg` | `isaaclab_arena/tasks/pick_and_place_task.py` | same path | File differs (same fields `arm_mode`, `pick_up_object_name`, `destination_location_name`); `__post_init__` unchanged for these fields. Compatible. |
| `TaskBase` | `isaaclab_arena/tasks/task_base.py` | same path | File differs; `get_progress_objectives` removed, adds `get_tracked_events` and `configure_for_embodiment`, `get_termination_cfg` annotated `TaskTerminationCfg`. Our `WaypointReachTask` implements `get_termination_cfg` returning image `TaskTerminationCfg` and extra removed method is harmless. Compatible. |
| `TaskTerminationCfg` | `isaaclab_arena/tasks/task_termination_cfg.py` | **absent** | Image adds the class; our `WaypointReachTask.get_termination_cfg` returns it. Needs image pin. |
| `reset_all_articulation_joints` | `isaaclab_arena/terms/events.py` | same path | File differs; adds deformable/root-velocity helpers and updates imports; `reset_all_articulation_joints` remains available and compatible. |
| `PreStepFlatCameraObservationsRecorderCfg` | `isaaclab_arena/terms/recorders.py` | `isaaclab_arena/utils/isaaclab_utils/recorders.py` | **MOVED**. Image path exists; `utils/isaaclab_utils/recorders.py` is only in third_party and image `terms/recorders.py` is only in image. Our recorder helper now imports only `isaaclab_arena.terms.recorders`. |
| `AxisAlignedBoundingBox` | `isaaclab_arena/utils/bounding_box.py` | same path | File differs; refactored under new `BoundingBox`/`OrientedBoundingBox` classes with extra SAT/transform methods. Constructor `AxisAlignedBoundingBox(min_point=..., max_point=...)` used by `ProceduralBoxObject` remains compatible. |
| `ArenaCameraCfg` | `isaaclab_arena/utils/cameras.py` | same path | File differs; `get_cfg`/`make_camera_observation_cfg` now dispatch `mdp.image_rgb`/`image_depth` etc. by data type instead of generic `mdp.image`, and adds `camera_motion_vectors`. Our `Go2Arx5CameraCfg(ArenaCameraCfg)` fields (`wrist_cam`, `global_cam`) and `get_cfg()` tiling are compatible; this is required on Lab 3.0 image. |
| `Pose` | `isaaclab_arena/utils/pose.py` | same path | File differs; adds `from_dict`/`to_dict`; constructor unchanged. Compatible. |
| `PoseRange` | `isaaclab_arena/utils/pose.py` | same path | File differs only in same module (typing/import + dict helpers); class unchanged. Compatible. |
| `ExampleEnvironmentBase` | `isaaclab_arena_environments/example_environment_base.py` | same path | File **identical**. |

## Consequence for the recorder import

`_camera_recorder_cfg_cls()` in `scripts/arena_mimic_go2_arx5.py` uses the single import path:

```python
from isaaclab_arena.terms.recorders import PreStepFlatCameraObservationsRecorderCfg
```

The dual-path try/except (which also tried the third_party-only `utils.isaaclab_utils.recorders`) is removed.
Any run on the image produces this term; a failure to import is an error, not a silent fallback to another
Arena.
