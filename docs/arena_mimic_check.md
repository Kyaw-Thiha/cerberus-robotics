# Arena + Mimic compatibility check, and the Phase 2 spike plan

Session 17, Track Q. Branch `s17-q`, worktree from `origin/main` at `009224a`.
This document is the tracked record (the `outputs/` copies are git-ignored); the run status is in
`outputs/s17_status/q.md`. The spike drafts are in `docs/arena_spike/`.

Every claim below says where it comes from: **documented** (a release note, README, docstring or
config file), **verified** (we ran it, here or earlier, and the report/JSON exists), or an
**estimate**. Clones were shallow and are cited by branch + commit; nothing was resolved from
memory or from a search-engine summary.

Reproduce the source evidence (≈340 MB, well under the 2 GB scratch budget):

```
git clone --depth 1 https://github.com/isaac-sim/IsaacLab-Arena.git arena
git clone --depth 1 https://github.com/isaac-sim/IsaacLab.git isaaclab
git clone --depth 1 https://github.com/huggingface/lerobot.git lerobot
git clone --depth 1 https://github.com/LightwheelAI/leisaac.git leisaac
```

Commits read: Arena `main` `4757d51` (2026-12-01) and branches `release/0.2.0` `14ebb7b`,
`release/0.2.1` `8b4a3a4`, `release/0.3.0` `8737b4c`, `release/0.3.1` `c7edf3a`, `release/0.4.0`
`880f5c1` (2026-11-30), plus `276d973` (our own Arena pin, 2026-10-24). Isaac Lab `v3.0.0` =
`e3f7d9ff` and the three Lab commits Arena pins (`e57379c6`, `af1bab4`, `91a0906f`). LeRobot `main`
`87e01cf` (2026-12-01, 0.7.1). LeIsaac `24d3bcd` (2026-11-15). Arena has **no git tags** — releases
are `release/*` branches (`git ls-remote --tags` returns nothing).

---

## 0. Headline

**Recommendation: option B — a Phase 2 image pinned to Isaac Sim 6.2.0 / Isaac Lab v3.0.0 GA /
Arena `release/0.4.0`, used only for kitchens, demo generation and evaluation.** It is not a
downgrade: that trio is exactly the combination Arena 0.4.0 supports, and it is already our stack.
The only change is the Arena ref (main `276d973` → `release/0.4.0` `880f5c1`), plus a tag so Phase 1
cannot be broken by Arena's churn — which is not hypothetical: Arena `main` deleted the base class
our environment factory subclasses within a month of `0.4.0`.

Q1's answer is therefore **not "none"**. The premise in the handoff ("the docs pinned Sim 5.1 /
Lab 2.3.2 and the upgrade was gated after the Arena spike") is stale in the other direction: the
repo moved to Sim 6.2 / Lab 3.0 GA on 2026-10-25 (`docker/remote_v6/Dockerfile:43,69`), and Arena
moved *onto* that same pair on 2026-11-30.

**Single biggest risk: the seed demonstrations, not the versions.** There is no teleoperation
hardware, XR teleop needs a headset and CloudXR, and keyboard/SpaceMouse teleop needs an operator at
a GUI window. The only seed-demo source we have is a scripted controller, and the one time it was
pointed at a Lightwheel kitchen it produced **0 successful demos in ~55 attempts** (W2b,
2026-10-05, `docs/arena_integration_log.md` "W2b"). Mimic, annotation and LeRobot conversion are
already measured working paths (W2a); the kitchen grasp is not.

---

## Q1. Version matrix

"Lab required" is the commit Arena's `submodules/IsaacLab` gitlink points at (read with
`git ls-tree <ref> submodules/`), and what that Lab commit itself pins for Isaac Sim. "Sim required"
is the Dockerfile base Arena ships (`docker/Dockerfile.isaaclab_arena`, `ARG BASE_IMAGE`) plus the
release-note statement where there is one. Python is Arena's `requires-python` (`pyproject.toml:12`
on 0.3.0+; `setup.py:38` on 0.2.x).

| Arena ref | date | Lab required | Sim required | Python | stated status | Mimic interop | LeRobot path |
|---|---|---|---|---|---|---|---|
| `release/0.2.0` `14ebb7b` | 2026-07-27 | submodule `e57379c6` (that commit's own extra pins `isaacsim[all,extscache]==5.1.0`) | `nvcr.io/nvidia/isaac-sim:6.0.0-dev2` | `>=3.10` | README: "Alpha Software — Not an Early Access or General Availability Release" | yes, but Arena's **own** `isaaclab_arena/scripts/imitation_learning/record_demos.py` | yes, 31 files under `isaaclab_arena_gr00t/lerobot/` |
| `release/0.2.1` `8b4a3a4` | 2026-07-27 | same `e57379c6` | same `6.0.0-dev2` | `>=3.10` | alpha (README) | same, Arena-owned scripts | yes, 32 files |
| `release/0.3.0` `8737b4c` | 2026-09-15 | submodule `af1bab4`; wheel option `isaaclab[isaacsim,all]==3.0.0b2` (`pyproject.toml:56`) | `isaac-sim:6.0.1` | `>=3.12,<3.13` | alpha (README), "APIs are unstable and will change" | **moved to Lab's scripts** via `--external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback` (release notes #960/#994/#1022) | yes (26 files) |
| `release/0.3.1` `c7edf3a` | 2026-10-08 | submodule `91a0906f` (pins `isaacsim[all,extscache]==6.1.0.0`) | `isaac-sim:6.1.0` | `>=3.12,<3.13` | alpha | same (Lab scripts + callback) | yes (26 files) |
| `release/0.4.0` `880f5c1` | 2026-11-30 | submodule **`e3f7d9ff` = Lab v3.0.0 GA**; release note: "Updated Arena to the Isaac Lab 3.0.0 release, Isaac Sim 6.2, and Newton 1.6.1, with a `uv`-based Docker installation (#1481)" | `isaac-sim:6.2.0` | `>=3.12,<3.13` | release branch of the alpha line; README still says "v0.3 … alpha" (version string not bumped: `pyproject.toml:9` says `0.3.0` on this branch too) | yes (Lab scripts + callback; 6 mimic-named files incl. `tasks/common/mimic_default_params.py`) | yes (26 files, writes **v2.1**) |
| `main` `4757d51` | 2026-12-01 | submodule **`e3f7d9ff`** | `isaac-sim:6.2.0` | `>=3.12,<3.13` | alpha | yes | yes (26 files) |
| **ours**: Arena `276d973` | 2026-10-24 | submodule **`e3f7d9ff`** | `isaac-sim:6.2.0` | n/a (we install Lab ourselves) | n/a | yes | yes |
| **ours**: `docker/remote_v6/Dockerfile` | on `origin/main` | `ARG ISAACLAB_REF=e3f7d9ff` (`:69`) = Lab **v3.0.0** (`VERSION` file is `3.0.0`; `pyproject.toml:181` pins `isaacsim[all,extscache]==6.2.0.0`) | `ARG ISAACSIM_VERSION=6.2.0` (`:43`, redeclared `:52`) | `3.12.*` (`pixi.toml:9`; Lab's `requires-python` is also `>=3.12,<3.13`) | n/a | installed with `ARG ISAACLAB_INSTALL_SPEC=all` (`:75`), which includes `isaaclab-mimic` | Arena installed editable, so the LeRobot module is present |

Notes on the 0.2.x rows: the submodule commit's `pyproject.toml` pins `isaacsim==5.1.0` while the
Dockerfile builds on a 6.0 dev image. That mismatch is in Arena's own tree at that commit; it was
not resolved here, it is recorded because it means the 0.2.x "Sim required" rows cannot be trusted
to one number.

**Conclusion.** Arena `release/0.4.0` (and `main`) require exactly Isaac Lab v3.0.0 GA
(`e3f7d9ff`) on Isaac Sim 6.2.0 — the same three pins this repo carries today. So an Arena version
**does** run on Sim 6.2 / Lab 3.0 as-is: `0.4.0` is *documented* to, and our own pin (`276d973`) is
on the same Lab/Sim pair, so nothing has to be ported for version reasons.

What would have to change if we insisted on Arena `main`: only the environment-factory base class.
`isaaclab_arena_environments/example_environment_base.py` exists on `release/0.4.0` and is **absent
on `main`**, replaced by `isaaclab_arena.environments.arena_environment_factory.ArenaEnvironmentFactory`
plus `@register_environment` (compare `isaaclab_arena_environments/lift_object_environment.py` on
`main`). Our `common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py` and
`scripts/arena_mimic_go2_arx5.py` both subclass `ExampleEnvironmentBase`, so `main` breaks them at
import. Every other Arena path we import still exists on both branches (checked one by one:
`isaaclab_arena/environments/isaaclab_arena_manager_based_env.py`,
`isaaclab_arena/assets/{object_base,object_type,register}.py`, `isaaclab_arena/utils/{bounding_box,pose}.py`,
`isaaclab_arena/embodiments/common/arm_mode.py`, `isaaclab_arena/environments/isaaclab_interop.py`).

Because the supported pair is our pair, the "if none" branch of the question does not apply: there
is no version we have to give up, and nothing is lost by pinning `0.4.0` versus `main` — the
post-`0.4.0` commits on `main` (agentic authoring, VLM policies, seeded variations, Newton 1.6)
are features we do not use.

---

## Q2. Options, costed

### A. Arena on our current stack (Sim 6.2 / Lab 3.0 GA)

What is known:
- The import surface is small and already isolated: 12 Python files mention `isaaclab_arena`
  (5,331 lines including tests), and an AST test forbids anything outside `common/cerberus_worlds/`
  from importing a backend directly (`docs/worlds_integration_spec.md` rule, enforced in
  `common/cerberus_worlds/backends/tests/test_backends_pure.py`).
- All Arena classes/methods our code imports exist on `release/0.4.0` (verified by path check above).
- The committed `go2_arx5` embodiment already ran under Arena on the Lab 3.0 line: W2a passed on
  the EA pin (10/10 source demos, 7/7 annotated, 20/20 generated) and 20 successes in 155 attempts
  (12.9%) on the pinned stack, both 2026-10-05.
- Baseline today: `scripts/tests/test_arena_mimic_go2_arx5.py`,
  `scripts/tests/test_fetch_arena.py` and `common/cerberus_worlds/arena_assets/tests` are green
  locally — 84 passed, 2 skipped (re-run for this document).

What is unknown: whether Arena 0.4.0's dependency set still matches what the image installed.
0.4.0's release note says cuRobo is now "included in every native `uv` and Docker install", so a
`pip install -e` bump inside the existing image may fail on a missing package. A rebuild is
`ARENA_REF=release/0.4.0 TAG=v6-ga-arena040 ./docker/remote_v6/build.sh` (35 GB image, ~1 h).

Estimated hours: **4–8 h** — pin bump, one kitchen env build, one scripted-pick attempt, and a
report. Plus 1–2 h of image build time if the dependency set moved.

Cheap test that settles the unknown: on a fresh pod, check out `release/0.4.0` in the editable
Arena clone and run `python -c "import isaaclab_arena, isaaclab_arena.environments.isaaclab_interop"`;
5 minutes, no build.

### B. A separate Phase 2 image pinned to what Arena supports

What crosses the boundary — and what does not:

| crosses | does not cross |
|---|---|
| the LeRobot dataset (parquet + videos + `meta/`), and its HDF5 source if we want provenance | the locomotion checkpoints and the rsl-rl 5.x training path (Phase 2 needs no policy training here beyond BC/robomimic) |
| policy checkpoints (robomimic `.pth`, later a LeRobot-format policy) | the ROS2 bridge (`sim-ros2` env) — Phase 2 is offline |
| the embodiment config (`common/cerberus_description/go2_arx5_*`: joint names, limits, stow pose, USD path) and the composed USD (gitignored `data/assets/go2_arx5/go2_arx5.usd`) | GRScenes assets and the `plain_usd` navigation path |
| the evaluation metric (success vs #demos) and the eval configs | Arena itself: Phase 1 never imports it |

Cost: the same code work as A (there is nothing to port), plus one image tag whose only difference
is `ARG ARENA_REF=880f5c1…`. Estimated **6–9 h** including the build and one verification session.
Known: the tag isolates churn (Arena `main` already deleted a class we subclass). Unknown: nothing
material beyond A's unknown.

Cheap test: build the tag and run `scripts/arena_spike_go2.py --scene lightwheel:1:1` in it; if
that passes with the committed embodiment, the boundary is real.

### C. Skip Arena: define the kitchen task directly in Isaac Lab

What is known: the kitchen USD downloaded from the Lightwheel SDK is a plain USD
(`…/robocasa-robocasakitchen-<layout>-<style>/scene.usd`), so our own `TerrainImporterCfg`
`terrain_type="usd"` path (the one that works for GRScenes through `plain_usd`) can spawn it. The
Mimic side already lives in Isaac Lab, and our `policy/manipulation/go2_arx5_stack/mimic_env.py` +
`mimic_env_cfg.py` implement it. What Arena contributes and we would have to replace: relation-based
object placement (`is_anchor`/`on`/`next_to`/`position_limits_box` from the YAML), mesh collision
authoring on the kitchen, camera rigs, episode recorders, and the shipped KitchenBench task
definitions.

Estimated: **2–4 days** — colliders and a spawn pose for one kitchen, two `RigidObject`s, one task,
a subtask config, and a working scripted recorder. Loses object-placement randomization across
scenes (Mimic's diversity comes partly from that) and the KitchenBench task catalogue.

Cheap test: spawn `scene.usd` with `plain_usd`, drop a cube on the counter prim
(`counter_main_main_group/top_geometry_right`) and check it settles. Half a day.

### Recommendation

**B.** A is strictly less isolated for the same code work (B *is* A plus a tag, and our stack is
already Arena's supported pair, so "pinning to what Arena supports" costs nothing). C is the
fallback, and the trigger for taking it is concrete: if the first W2 kitchen session (Q6) does not
produce at least one successful scripted pick, switch to C and keep Arena only as the asset
downloader. With A or B, the hours are dominated by the kitchen attempt, not by version work.

---

## Q3. Embodiment: fixed-base Go2 + ARX5

### What Arena requires (release/0.4.0)

`isaaclab_arena/embodiments/embodiment_base.py` — `EmbodimentBase(PlaceableAsset)`:

- `registry_name: str | None` (`:54`) and the `__init__` assert that it is not None. Registration is
  `@register_asset` on the class (`isaaclab_arena/assets/register.py`).
- `scene_config` with `robot: ArticulationCfg` and at least one `FrameTransformerCfg` — the
  end-effector frame. Franka calls it `ee_frame` and tracks three frames (hand + both fingers)
  (`franka.py`, `FrankaSceneCfg`).
- `action_config`: Franka ships two flavours — `DifferentialInverseKinematicsActionCfg`
  (relative pose + DLS IK) and `JointPositionActionCfg` — each paired with
  `BinaryJointPositionActionCfg` for the gripper. `get_command_body_name()` returns the body the IK
  commands (`FrankaIKEmbodiment` returns `action_config.arm_action.body_name`).
- `observation_config`: policy group with `actions`, `joint_pos`, `joint_vel`, `eef_pos`, `eef_quat`,
  `gripper_pos`.
- `camera_config`: must inherit `ArenaCameraCfg`; only composed when `enable_cameras=True`
  (`embodiment_base.py`, `get_observation_cfg`/`get_camera_cfg`).
- `mimic_env`: a `ManagerBasedRLMimicEnv` subclass (`get_mimic_env`).
- `gripper`: a `Gripper` protocol instance (position, opening width, closing error —
  `isaaclab_arena/embodiments/gripper.py`), used by Arena's gripper-state helpers.
- Optional hooks: `get_ee_frame_name(arm_mode)`, `get_ee_frame_transformer_names()` (default
  `["ee_frame"]`), `get_scene_key()` (`"robot"`), `get_xr_cfg()` and
  `get_teleop_target_frame_prim_path()` for XR, `get_recorder_term_cfg()` for trajectory recording.
- Placement hooks: `get_placement_geometry_source()` asserts the robot uses a **USD spawn**
  (`spawn.usd_path`) — ours does (the URDF-converted fused USD).

Existing embodiments shipped by 0.4.0: `agibot`, `droid`, `franka`, `g1`, `galbot`, `gr1t2`,
`kuka_allegro`, `no_embodiment`, plus `yam` on `main`. **No quadruped exists**, in any branch — the
handoff's statement is correct about upstream. It is not true of our repo: we already register two
(`go2`, `go2_arx5`) in `common/cerberus_worlds/arena_assets/`.

### What our Go2 + ARX5 already has

`common/cerberus_worlds/arena_assets/go2_arx5_embodiment.py` (894 lines, committed, W2a-tested):

| requirement | ours | evidence |
|---|---|---|
| `registry_name` | yes, `go2_arx5` (`:625`, plus `name` at `:623` for older Arena) | file |
| `scene_config.robot` | yes, `make_go2_arx5_cfg(fix_base=True)`, gravity disabled, at the env origin | `make_robot_cfg()` |
| ee frame transformer | yes, `ee_frame` on the fused USD's `eef_link` prim, via Lab's `make_ee_frame_cfg` | `make_ee_frame_cfg()` |
| task-space actions | yes, relative-pose differential IK on `joint1..joint6` | `make_arm_action_cfg()` |
| gripper action | yes, `BinaryJointPositionActionCfg` on `joint7/joint8`, 0…0.044 m | `make_gripper_action_cfg()`, `GRIPPER_ACTION_SPEC` |
| observations + subtask term | yes, incl. `subtask_terms.grasp_1` for automatic annotation | `make_observations_cfg()` |
| `mimic_env` | yes, `ArenaCompatibleGo2Arx5StackMimicEnv` = Arena's env services + our Mimic methods | `__init__` |
| Mimic method signatures | yes, Lab 3.0 `action_noise_dict` form | `policy/manipulation/go2_arx5_stack/mimic_env.py:62` |
| legs out of the action space | yes, no leg action term; legs held by the reset event writing the actuator target | `reset_go2_arx5_to_default` |
| fixed base | yes (`fix_base=True`) | `make_robot_cfg()` |

### Gap list

1. **No `camera_config`.** Neither our `go2` nor `go2_arx5` embodiment sets one
   (`grep camera` in both files returns only docstring hits). Consequence: `enable_cameras=True`
   silently yields no camera observations, so no visuomotor policy and no Arena camera variations.
   For a wrist camera the mount point does not exist yet — the arm occupies the Go2's back, and
   `docs/worlds_integration_spec.md` already flags the camera-rig conflict.
2. **No `self.gripper`.** Arena's `get_gripper()` asserts; anything that asks for gripper width
   (Arena's gripper-state observation helpers, some KitchenBench placement checks) will fail. Ours
   reports `gripper_pos` as raw finger positions instead. Small, but it is a missing protocol
   implementation, not a missing field.
3. **No teleop config.** `get_xr_cfg()` returns None and there is no retargeter; `--arena_teleop_device
   openxr` will not work. Keyboard/SpaceMouse (`isaaclab_arena/assets/device_library.py`) are
   embodiment-agnostic SE(3) devices, so they *would* drive our IK — but they need a GUI window and
   an operator, which is exactly what a rented headless VM does not have.
4. **`get_teleop_target_frame_prim_path()` not overridden** (returns None). Harmless headless,
   wrong for XR rebasing.
5. **No reward/termination/command configs.** Deliberate: Arena tasks supply them.

### The draft

`docs/arena_spike/go2_arx5_arena_embodiment.py` — the minimal registration for Arena 0.4.0:
fixed base, legs parked by actuator target, every joint addressed **by name**, and an explicit
`resolve_joint_indices()`. Its `--self-check` is verified locally (it prints `joint1_index: 8`,
`RL_calf_joint: 11`, `action_dim: 7`, `problems: []`). The reason it exists as a separate artifact:
the fused body's runtime joint order is four hips, four thighs, `joint1`, four calves,
`joint2..joint6`, then the fingers (`docs/showcase.md:216`) — the arm's `joint1` is the 9th joint
(index 8), between `RR_thigh_joint` and `FL_calf_joint`. Session 9's stow checker assumed "12 legs,
then joint1..6" and read `RL_calf_joint` as `joint1`, which is how a walking leg got reported as an
arm joint 1.80 rad off target. The draft refuses to index by position and asserts the mapping.

### What Mimic needs from the embodiment, and whether each is met

| Mimic requirement | where it comes from | met? |
|---|---|---|
| task-space (end-effector) actions, invertible: `target_eef_pose_to_action`, `action_to_target_eef_pose` | `isaaclab/isaaclab/envs/manager_based_rl_mimic_env.py:57,83` | **met** — relative-pose IK, and both directions implemented (`mimic_env.py:58,104`) |
| current eef pose in the controller's frame: `get_robot_eef_pose` | same file `:44` | **met** — from the `ee_frame` transformer; correct only because the base is fixed at the env origin (`ee_frame_pos` is world-minus-env-origin, no base rotation). This is a hard constraint on the embodiment, not a detail. |
| gripper actions separable: `actions_to_gripper_actions` | same file `:100` | **met** — last action dim (`mimic_env.py:148`) |
| object poses: `get_object_poses` → `RigidObject`s (Arena extends it to articulations) | same file `:113`; `isaaclab_arena/embodiments/common/mimic_utils.py` | **met** for RigidObjects. The kitchen background is static; pick/place objects must be Arena `Object`s (`dex_cube`, `bowl_ycb_robolab` in the draft YAML). Our W2a box was a `RootedObjectBase` (a `RigidObjectCfg`), which also satisfies it. |
| forward kinematics of the eef at every step | recorded into the HDF5 `obs/datagen_info/eef_pose` by Lab's recorder | **met** via the frame transformer (the same sensor the observation uses) |
| subtask signals for automatic annotation | `get_subtask_term_signals` (optional; `manager_based_rl_mimic_env.py`) | **met** for `grasp_1`; the final place subtask needs no term signal (`mimic_env.py:161`) |
| one arm, one eef name | `subtask_configs` key | **met** — `SINGLE_ARM`, one eef name |

---

## Q4. Kitchens and assets

**How they are obtained.** Lazily, at run time, from the Lightwheel SDK:
`isaaclab_arena/assets/sources/lightwheel.py:38` calls
`floorplan_loader.get_usd(scene="robocasakitchen", layout_id=…, style_id=…, backend="robocasa")`;
`isaaclab_arena/assets/background_library.py:154` is the background class; the SDK caches under
`~/.cache/lightwheel_sdk/floorplan/robocasa-robocasakitchen-<layout>-<style>/scene.usd`. Objects are
separate acquisitions (`object_loader.acquire_by_registry`), so a kitchen's props are **not** in the
kitchen download.

**Layouts and styles: 10 × 10 = 100.** `isaaclab_arena/assets/lightwheel_kitchen_factory.py:15-34`
enumerates them (OneWall, OneWallWithIsland, LShaped, LShapedWithIsland, Galley, UShaped,
UShapedWithIsland, GShaped, GShapedLarge, Wraparound × Coastal, Farmhouse1, Industrial, Mediterranean,
Modern1, Modern2, Rustic, Scandinavian, Traditional, Farmhouse2) and registers
`lightwheel_kitchen_<layout>_<style>` for every pair.

**Physics-ready content.** The floorplan USD is a static background; Arena authors mesh collision for
it (`collision_mode: mesh` in the kitchen YAMLs) and its own KitchenBench YAMLs address surfaces
inside it by prim path as `object_references` (`counter_main_main_group/top_geometry_right`,
`floor_room/geometry` in `kitchen_bench_lightwheel_pick_and_place.yaml`). Manipulables come from
Arena's object library (`dex_cube`, `bowl_ycb_robolab`, the HOPE/RoboLab assets) — those are the
`RigidObject`s Mimic needs. 42 KitchenBench task definitions exist for these kitchens
(`docs/pages/example_workflows/kitchen_bench_catalog.rst`), covering door/knob/button/single-,
multi-object and multi-level pick-and-place, stacking.

**License and gate.** Arena itself is Apache-2.0 (`README.md`, `LICENSE.md`). The *assets* are not
covered by that: `docs/pages/advanced/assets_management.rst:51` talks about uploading a "valid
license file" per asset, and the SDK docs say only "refer to the platform's license terms". So the
"Apache-2.0" label our docs put on the kitchens refers to the code, **not verified for the assets**.
No account is needed: the fetch below succeeded with no token (verified today, and on 2026-10-05).

**Sizes (verified 2026-12-01, off-pod, `lightwheel-sdk` 1.0.3):**

| kitchen | layout/style | `scene.usd` bytes | note |
|---|---|---|---|
| `one_wall_coastal` | 1 / 1 | 19,184,431 | cheapest; prim paths known from Arena's shipped YAML |
| `u_shaped_with_island_farmhouse2` | 7 / 10 | 55,187,130 | the layout most KitchenBench tasks use |
| `g_shaped_large_scandinavian` | 9 / 8 | 27,069,299 | appliance-heavy (fridge/microwave/oven tasks) |
| **total** | | **101,440,860 B ≈ 96.7 MiB** | the SDK cache for all three is **407 MB** (compressed packages retained) |

**Picked for the spike: those three, in that order.** 1/1 first because it is the only kitchen whose
counter/floor prim paths are known without an extra step and it is the cheapest to rebuild; 7/10
second because it is the layout whose shipped tasks are pick-and-place (the closest analogue to our
task); 9/8 third because its tasks are articulated-object interactions, which is a different Mimic
subtask shape and a good second test.

**Where they live.** R2 under `s17/q/kitchens/` plus the pod's `~/.cache/lightwheel_sdk/`; never the
laptop. 407 MB per three-kitchen set, and a kitchen rebuild re-downloads nothing once cached.

**Operational finding (verified 2026-12-01).** The SDK's default endpoint
`https://api.lightwheel.net` returns **HTTP 504 Gateway Time-out** (`/` and `/floorplan/v1/list`,
from two independent probes, plus the SDK's own error). `https://api-dev.lightwheel.net` responds,
and all three kitchens downloaded from it. Arena's own Dockerfile already sets
`ENV LW_API_ENDPOINT="https://api-dev.lightwheel.net"` (`docker/Dockerfile.isaaclab_arena:96` on
0.4.0, `:92` on main). A bare `pip install lightwheel-sdk` with no env var (what I did to measure)
fails today. Any spike command must export `LW_API_ENDPOINT`.

---

## Q5. The Mimic pipeline

### End to end, for our case

1. **Seed demos** → HDF5 in Isaac Lab's demo format (10 successful episodes).
2. **Annotate** → same HDF5 plus per-subtask boundary labels.
3. **Generate** → Mimic rewrites each subtask segment for new object placements and stitches them;
   only successful trials are written.
4. **HDF5 → LeRobot dataset** → training-ready parquet + videos + `meta/`.

Arena 0.4.0's own workflow (documented, `docs/pages/example_workflows/sequential_static_manipulation/`):

```
# record (XR teleop; Arena supplies the env through Lab's script)
python submodules/IsaacLab/scripts/tools/record_demos.py \
  --dataset_file $DATASET_DIR/x_recorded.hdf5 --num_demos 10 \
  --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
  --task put_item_in_fridge_and_close_door --object ranch_dressing_hope_robolab \
  --embodiment gr1_pink --arena_teleop_device openxr

# annotate
python submodules/IsaacLab/scripts/imitation_learning/isaaclab_mimic/annotate_demos.py \
  --input_file $DATASET_DIR/x_recorded.hdf5 --output_file $DATASET_DIR/x_annotated.hdf5 \
  --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
  --task … --object … --embodiment …

# generate
python submodules/IsaacLab/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py \
  --generation_num_trials 100 --num_envs 10 \
  --input_file $DATASET_DIR/x_annotated.hdf5 --output_file $DATASET_DIR/x_generated_100.hdf5 \
  --external_callback … --task … --object … --embodiment …
```

For our robot the equivalents already exist in this repo and are the commands the spike uses:
`scripts/arena_mimic_go2_arx5.py {smoke,record,annotate,generate}
--report data/reports/…json` (`COMMANDS` at `:84`), where `record` drives a scripted pick-and-place
instead of XR, `annotate` runs in-process (Lab's `annotate_demos.py` reads `args_cli.headless`, which
no longer exists on Lab 3.0), and `generate` shells out to Lab's `generate_dataset.py` with the
Arena callback.

### Seed demos with no teleoperation hardware

| option | available? | evidence |
|---|---|---|
| XR teleop (OpenXR/CloudXR) | **no** — needs a Quest/Vision Pro and a CloudXR session | Arena keys the whole workflow on `--arena_teleop_device openxr`; `docs/pages/example_workflows/*/step_2_teleoperation.rst` |
| Keyboard or SpaceMouse teleop | **no, in practice** — both are GUI devices (`Se3KeyboardCfg`, `Se3SpaceMouseCfg` in `isaaclab_arena/assets/device_library.py`); a headless pod has no window, and the SpaceMouse is physical hardware | device library + the fact that every pod run is `--headless` |
| **Scripted controller** | **yes** — this is what W2a used: 10 successes in 21 attempts, auto-annotation 7/10, Mimic 20/155 | `docs/arena_integration_log.md` "W2a"; `policy/manipulation/go2_arx5_stack/waypoints.py` (`ScriptedPickPlace`) |
| SkillGen (motion-planned demos) | not a replacement for seeds: it consumes annotated **human** segments and plans *between* them, and its annotation is manual only (`--annotate_subtask_start_signals`, no auto-annotation) | `docs/source/features/imitation-learning/skillgen.rst` (Lab v3.0.0) |
| cuRobo as a standalone planner to author a demo | possible — `isaaclab_mimic/motion_planners/curobo/` is a standalone interface (`test_curobo_planner_franka.py` shows usage) and Arena 0.4.0 ships cuRobo | same doc, "cuRobo Interface Features" |

The repo's Track D scripted pick-and-place is a viable seed source: it drives the same
differential-IK action space and writes successes through the env's recorder, and W2a already
proved that path to a generated dataset. What it has **not** done is succeed in a Lightwheel kitchen:
W2b was 0/55, failing at `descend_pick` (≈3.15 cm residual), then at `above_place` with `joint6`
saturated at its −1.57 rad limit. Two candidate causes were recorded and neither was tested: the
sweet potato is 125 × 52.7 mm against an 88 mm jaw so only a narrow yaw window grasps it, and the
reach scans assumed the arm mount at z = 0.07 m while the USD in use had it at 0.0. **There is no
measured pick success rate for the kitchen** — Track D's own summary says the ten attempts never ran
(their "hang" was Warp kernel JIT), and W2b's failures are the only kitchen numbers we have.

### HDF5 → LeRobot: options compared

| option | output format | what it needs | what breaks |
|---|---|---|---|
| **Arena's converter** (`isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py`, 0.4.0) | **v2.1** (`isaaclab_arena_gr00t/embodiments/g1/info.json:2` `"codebase_version": "v2.1"`) | a `Gr00tDatasetConfig` YAML per embodiment/robot (joint remapping, video keys, `hdf5_keys`), ffmpeg, `h5py`, `pandas` | current LeRobot (0.7.1, `main` `87e01cf`) **refuses v2.1**: `CODEBASE_VERSION = "v3.0"` (`src/lerobot/datasets/dataset_metadata.py:64`) and `check_version_compatibility` raises `BackwardCompatibilityError` for a lower major (`src/lerobot/datasets/utils.py:398-410`). Must run `lerobot/scripts/convert_dataset_v21_to_v30.py`. Its shipped configs are DROID/G1/GR1 — a Go2+ARX5 config does not exist and would have to be written. |
| **LeIsaac's converter** (`scripts/convert/isaaclab2lerobotv3.py`, `24d3bcd`) | **v3** | `lerobot==0.4.2`, `numpy==1.26.0` (its own docstring), and `env.cfg.build_lerobot_frame(...)` — a LeIsaac task hook | not reusable as-is: it imports `leisaac.enhance.datasets.lerobot_dataset_handler` and calls `env.cfg.build_lerobot_frame`, which no Arena/Lab task has. It also pins an old numpy, which fights the Sim 6.2 interpreter. Useful as a reference for the field layout, not as a dependency. |
| **LeRobot's own recorder** (`--use_lerobot_recorder` pattern, `LeRobotDataset.create` + `add_frame`/`save_episode`) | v3 directly | a LeRobot install compatible with the Sim interpreter, and a `features` dict we build from the env's obs/action shapes | the recorder runs *inside* the sim loop, so it records what the env exposes — the same information Mimic's HDF5 has, minus `datagen_info`. Writing our own converter (`h5py` → `LeRobotDataset.create` → `save_episode`) avoids both the v2.1 round trip and LeIsaac's coupling; ~150–250 lines. |

**Recommended:** write our own v3 writer (the third row), because we have neither a Gr00t config nor
LeIsaac's env hook, and because Arena's v2.1 path forces a second conversion step against a LeRobot
that now rejects v2.1 outright. Fields needed per frame: `observation.state` (joint positions, by
name), `observation.images.<camera>` if we ever add a camera, `action` (7-D: 6 pose deltas + gripper),
`task` (the subtask description string), plus per-episode `success`. Dataset metadata:
`fps`, `robot_type`, `features` with shapes/dtypes, and `meta/{info,episodes,tasks,stats}` — LeRobot
writes the metadata for us from `LeRobotDataset.create`.

**What breaks if we do nothing:** the HDF5 is not a dataset. Arena's converter output cannot be
loaded by current LeRobot. LeIsaac's converter cannot run on our task. So the conversion is real work
in every option, and the only question is which one we own.

### Rough sizing (estimates from the docs, plus our one measurement)

- Seed demos: **10** is the documented number for the whole tutorial (`teleop_imitation.rst`: "Collect
  10 successful demonstrations"; "1000 demonstrations have been shown to provide good training
  results"). Mimic requires at least one demo per subtask variant it must see.
- Generation success: **~40%** documented for the cube-stacking reference task
  (`teleop_imitation.rst`, "Expected Data Generation Success Rate and Time"); 40–70% for SkillGen on
  well-annotated data; the doc also warns it can be "<1%" for hard tasks. **Our measured value is
  12.9%** (20 successes / 155 attempts, fixed-base Go2+ARX5, table, cubes, 2026-10-05). The kitchen
  is unmeasured.
- GPU hours for **200 generated demos**: at 12.9%, that is ~1,550 attempts. The documented anchor is
  ~15 min for 1000 *state* demos at 40% (~2,500 attempts) on an RTX PRO 6000 Blackwell; SkillGen is
  90–120 min per 1000 on an RTX 6000 Ada. Scaling by attempt count and a 1.5–2× slower card gives
  **~0.5–2 h of generation** for 200 demos, plus annotation (minutes) and the seed-demo attempts.
  Treat the range as an estimate: only the 12.9% is measured.
- VRAM: SkillGen measures 9.3–9.6 GB per env, ~22 GB at 5 envs. An L40S (48 GB) fits 4–5 envs.

---

## Q6. Spike plan (W2)

The runnable plan is `docs/arena_spike/spike_w2_commands.sh` (each step carries its success
criterion) plus `docs/arena_spike/smoke_gpu_not_run.py`. Nothing has been run.

| # | step | command | success criterion |
|---|---|---|---|
| 1 | provision | `scripts/host/hyperstack_up.sh --name s17q-arena --flavor n3-L40x1-bigroot --hours 4` then `scripts/host/bootstrap_host.sh`, `scripts/host/vm_container.sh` (image `v6-ga`, driver 580, `CERBERUS_STARTUP_WINDOW_S=1500`) | container up, `nvidia-smi` shows the L40S, `python -c "import isaaclab"` works |
| 2 | stack check | `bash docs/arena_spike/spike_w2_commands.sh env` | Arena HEAD = `880f5c1…`, Lab HEAD = `e3f7d9ff…` |
| 3 | pin Arena | `bash … arena` | `import isaaclab_arena, isaaclab_arena.environments.isaaclab_interop` succeeds; if not, rebuild the image with `ARENA_REF=release/0.4.0` |
| 4 | kitchens | `bash … kitchen` | three `scene.usd` files, sizes within 5% of the table in Q4 |
| 5 | control env | `bash … control` | `arena_spike_go2.py --scene lightwheel:1:1` exits 0 with `passed: true` (standing check included) |
| 6 | draft env | `python docs/arena_spike/smoke_gpu_not_run.py --report …/draft_smoke.json` | `import`, `build_draft`, `step`, `render`, `mimic_annotate_start` all true; fixed base drift ≤ 0.01 m; action dim 7 |
| 7 | seed demos | `bash … record` | ≥ 1 successful scripted pick; target 10. **This is the go/no-go.** |
| 8 | annotate | `bash … annotate` | ≥ 7/10 annotated via the in-process engine |
| 9 | generate | `bash … generate` (200 trials) | ≥ 20 generated demos; record attempts/successes |
| 10 | LeRobot | `bash … lerobot` | `LeRobotDataset` constructs and reports the generated episode count |
| 11 | teardown | `bash … teardown` | R2 copy `rclone check` clean, VM gone from the Hyperstack list |

**Expected cost:** 4 h on `n3-L40x1-bigroot` at 1.087 USD/h ≈ **4.35 USD**, inside a 5 USD cap for
the session. Kit start and two env builds are ~20 min of that; the rest is demos and generation.
Image rebuild, if needed, is another ~1 h of build (CPU, same VM).

**Risks, in order:**
1. Step 7 fails (0 successful scripted picks), as in W2b. Mitigations already in the plan: a cube
   instead of a sweet potato, the mount at the spec z = 0.07, and a yaw that is actually fixed. If it
   still fails, that is the trigger to fall back to option C.
2. The draft embodiment builds but the IK cannot track (arm drift, joint-limit saturation). The smoke
   script measures arm drift and action dimension, so this shows up before the demo step.
3. Arena 0.4.0 needs a dependency the image lacks (cuRobo), forcing a 35 GB rebuild.
4. `api-dev.lightwheel.net` is a dev endpoint — if it goes down mid-run, step 4 blocks. Mitigation:
   cache three kitchens once, keep them for the session (they are 407 MB).
5. Newton vs PhysX: Arena 0.4.0 defaults some environments to Newton; our whole stack is pinned to
   PhysX (`common/cerberus_compat/physics.pin_physx()`), because the frozen policy tilts under
   Newton. Any Arena env built for the spike must report `PhysxCfg`.

---

## Stale statements in our existing docs

1. `docs/cerberus_project_context.md:55` — "New: Sim 6.1.0 / Python 3.12 … with a pinned Isaac Lab
   commit `bb0c8e1b9` (pkg 16.4.0, Arena main's pin) and a `v3.0.0-EA` build". Stale: the stack is
   Sim 6.2 / Lab v3.0.0 GA (`e3f7d9ff`), and Arena main's pin is now that same GA commit. The very
   next line (`:57`) states the current pin, so the paragraph contradicts itself.
2. `docs/cerberus_project_context.md:47` and `:152`, `docs/worlds.md:56`,
   `docs/worlds_integration_spec.md:13` — "Lightwheel RoboCasa/**LIBERO** kitchens … (Apache-2.0)".
   Two problems: (a) Arena has no LIBERO scene — the only occurrence of "libero" in Arena 0.4.0 is in
   `README.md`; the kitchen registry is `robocasakitchen` only. (b) Apache-2.0 is Arena's *code*
   licence; the downloaded assets' terms are unstated in Arena and in the SDK docs.
3. `docs/arena_integration_log.md:34` — "Versions pinned: Isaac Sim 5.1.0, Isaac Lab v2.3.2,
   rsl-rl-lib 3.1.2, unchanged" (W0 entry). Historically true, but it reads as the current pin unless
   the reader knows W0 was pre-upgrade. Same class of problem at `:164`, `:321`, `:371`.
4. `docs/arena_integration_log.md` "NEW 2026-10-06: Arena on Lab `release/3.0.0` … was NOT
   re-exercised" and "Arena main's own Lab pin (`28a386f0`) is not on `release/3.0.0`" — superseded:
   Arena main's pin is `e3f7d9ff` = Lab v3.0.0 GA, i.e. Arena and this repo now agree exactly.
5. `docs/worlds.md` "Arena stock scene (Galileo background): … On the pinned Sim 6.1 stack Gate A
   stock passed 16×200" — the Sim 6.1 stack is legacy; the current GA run of the same check fails the
   standing check (robot sinks, `robot_z_min_max [-0.73,-0.48]`). The line is not wrong about
   history, but the stack it names is no longer the one in use.
6. The handoff itself: `docs/arena_integration_handoff.md` **does not exist**. It was folded into
   `docs/arena_integration_log.md` and the other docs by commit `d32a74e` ("plans: turn the design
   handoffs into docs, delete the agent instructions"). Any cross-reference to it is dead.
7. The handoff's "our docs say no quadruped embodiment exists in Arena" is true of *upstream* Arena
   (verified: agibot, droid, franka, g1, galbot, gr1t2, kuka_allegro, no_embodiment, yam) but stale
   for this repo, which has registered `go2` and `go2_arx5` since 2026-10-05 (`docs/worlds.md`,
   "Status (2026-10-05…)" paragraph).

---

## The optional GPU smoke test

**Not run.** The shared ledger (`~/cerberus-results/hyperstack/ledger.jsonl`) has no line for
Track Q and no cap field, so the handoff's condition ("only if the ledger shows a line for Track Q of
at least 3 USD") is not met and nothing was rented. The test exists as
`docs/arena_spike/smoke_gpu_not_run.py`, labelled **NOT RUN** in its module docstring, and its
commands are steps 5–6 of `spike_w2_commands.sh`.

---

## Verified / unverified / not run

**Verified (ran here, today, or with a stored report):**
- Arena `release/0.4.0` pins Lab `e3f7d9ff` = Lab `v3.0.0` and bases on `isaac-sim:6.2.0`; our
  repo pins the same Lab commit and base image (`git ls-tree`, `git ls-remote --tags`,
  `docker/remote_v6/Dockerfile:43,69`).
- `ExampleEnvironmentBase` exists on `release/0.4.0` and is absent on `main`; all other Arena paths
  our code imports exist on both.
- No quadruped embodiment ships in any Arena branch (directory listings per branch).
- Kitchen acquisition works anonymously from `https://api-dev.lightwheel.net`; the default
  `https://api.lightwheel.net` returned HTTP 504 on two independent probes. Three kitchens fetched;
  `scene.usd` sizes 19,184,431 / 55,187,130 / 27,069,299 B; 407 MB SDK cache.
- 10 layouts × 10 styles = 100 registered kitchen backgrounds (factory source).
- LeRobot 0.7.1 is format v3.0 and refuses v2.1 (`dataset_metadata.py:64`,
  `utils.py:398-410`); Arena's converter writes v2.1 (`g1/info.json:2`).
- Lab v3.0.0's Mimic contract: five required methods, `action_noise_dict` signature with a
  deprecated-`noise` fallback (`waypoint.py:389-400`).
- Our repo: 84 passed, 2 skipped in the Arena-related tests; the draft embodiment's joint-name
  mapping self-check passes with `joint1` at index 8.
- `docs/arena_spike/` drafts pass `ruff`, `bash -n`, `py_compile`, and the YAML parses.

**Unverified (a source says it; nobody ran it here):**
- That Arena `release/0.4.0` builds and runs on our image without extra packages (cuRobo is now part
  of its install; the image was built against `276d973`).
- That the committed `go2_arx5` embodiment still builds under `0.4.0`. It built and ran under
  `34bb35a85` on Lab `release/3.0.0` (W2a) and under EA, not under `0.4.0`.
- The kitchen asset licence, and whether these kitchens are the same assets as UT Austin's RoboCasa.
- That `dex_cube` can be grasped by the 88 mm jaw in a kitchen workspace — never tried in a kitchen.
- Arena's `--generation_num_trials` semantics for our task (documented as "continues until the
  requested number succeeds"; not tried with our env).
- That any scripted controller can reach the counter in `one_wall_coastal` from the draft YAML's
  `next_to … distance_m: 0.55` — the arm's reach envelope in that kitchen is not measured.

**Not run (planned, documented, never executed):**
- The whole W2 kitchen spike (`docs/arena_spike/spike_w2_commands.sh`), every step.
- The optional GPU smoke test (`docs/arena_spike/smoke_gpu_not_run.py`).
- The draft embodiment against real Arena (`build()`); only its pure-Python self-check ran.
- The draft environment YAML against Arena's pydantic schema.
- Any LeRobot conversion of a Mimic HDF5 (neither Arena's nor LeIsaac's converter was executed).
- Interpretation of the Arena `main` migration (env factory) — read, not run.

---

# Part 2 — the W2 spike on Option B (2026-12-01, GPU session)

Job: `cerberus-de-coord/briefs/job-q2.md`. Cap 7.00 USD / 5.5 box hours (ledger line `cerberus-s17-q`).
Box: `cerberus-s17-q` id 1193761, `n3-L40x1-bigroot` (L40 48 GB), driver **580.196.11**, image
`cerberus-remote-v6:v6-ga`, CANADA-1, SSH restricted to the laptop's /32 at creation.

## What was pinned

- Arena checked out to `release/0.4.0` = **`880f5c1fe92c0ee0177d9fe05fa334ef4ee41704`** inside the image's
  editable install (re-pinned **inside every step**: each step is a fresh `--rm` container, so a checkout does not
  survive one step to the next — found by the `env` step reporting the image's build-time SHA `276d973`).
- Isaac Lab `e3f7d9ff` (= v3.0.0 GA; `git -C /workspace/isaaclab rev-parse HEAD`), Isaac Sim 6.2.0 container.
- Installed versions on the box: `isaaclab 28.0.0`, `isaaclab_mimic 2.0.12`, `isaaclab_arena 0.3.0` (0.4.0 branch's
  version string is not bumped), `lightwheel-sdk 1.0.3`, `torch 2.11.0+cu130`, `rsl-rl-lib 5.5.1`, **`lerobot` absent**.
  Image digest `sha256:da1dc4cf73cb1955f062921d35147bf8fc7519d8c7bca26dbde790a16367b19c`.

## Per-step results

| # | step | result |
|---|---|---|
| 1 | stack check | **PASS** after the per-step Arena re-pin (first attempt failed on the stale SHA, which is the finding above) |
| 2 | Arena pin | **PASS** — `import isaaclab_arena, isaaclab_arena.environments.isaaclab_interop` succeeds on 0.4.0 |
| 3 | kitchens | **PASS** — three kitchens fetched from `https://api-dev.lightwheel.net` and cached on the box: `scene.usd` **19,184,431 / 55,187,130 / 27,069,299 B** (identical to the off-pod measurement in part 1), SDK cache **425,771,729 B** |
| 4 | control env (committed `go2` embodiment, kitchen 1:1) | **PASS** — 4 envs × 100 steps, **93.0 ms/step** (p95 95.0), GPU physics confirmed, `PhysxCfg`, base z steady 0.399 → 0.419 m |
| 5 | draft embodiment smoke | **NOT COMPLETED** — `smoke_gpu_not_run.py` hung in `AppLauncher` with `enable_cameras=True` for >15 min (report left at `running`, all checks false); killed to protect the budget. The same container without cameras starts Kit in ~90 s, so the draft file remains **unexercised** |
| 6 | seed demos | **FAIL: 0 successes in 14 attempts** (plus 2 traced attempts). Every attempt is `done_without_success`: the waypoint machine runs all phases and ends, the success predicate (object on the destination) never fires |
| 7 | annotate / generate / LeRobot | **NOT RUN** — the brief stops steps 8-10 when step 7 has no success |

## Why step 7 failed — two hypotheses, with evidence

The recorder logs every attempt (`status`, `phase`, `steps`, `failure_reason`, and a `diagnostics` block with the
eef target, the rotation error, the pick object's pose and the arm joint state), and a per-step trace was added for
the last runs (`--trace`: phase, finger positions, pick-object z/xy, eef z, success per step).

**H1 — the grasp closes above the object; the fingers squeeze past it. (Supported.)**

- IK tracking is *not* the problem: at the end of an attempt the eef is **1.06 cm** and **0.05 rad** from its target.
- Fingers: open 0.0440 m → **stall at 0.0226–0.0250 m** during `close` (contact) → then continue to **0.0000 m** during
  `lift` (contact lost) → stay closed through `above_place`, `descend_place`, `open`.
- The pick object (Arena `dex_cube`) moves at most **+7 mm in z** (0.3240 → 0.3310 max) and is back at **0.3240 m** by
  the end of `lift`; horizontal position unchanged. It was nudged, not grasped, and never left the riser.
- The success term is `object_on_destination` (contact sensor), so with the cube still on the riser it can never fire.
- Test of the height hypothesis: a re-run with `--pick_center_dz 0.025` (TCP 2.5 cm lower) was attempted **twice and
  never got past Kit startup** (see "Kit startup is flaky" below), so **H1 is untested at the run level**; the
  finger/object trace above is the evidence it rests on.

**The four grasp configurations tested, and what each shows** (all `dex_cube`, 2 attempts each, per-step trace):

| configuration | fingers in `close` | fingers in `lift` | pick-object z | reading |
|---|---|---|---|---|
| default (TCP at the object root, yaw offset 90°) | 0.0394 → **0.0280** (contact) | → 0.0001 | 0.3240 → **0.3310** → 0.3240 | touches and nudges +7 mm, slides off |
| `--pick_center_dz 0.025` (TCP 2.5 cm higher) | 0.0268 → **0.0007** (no contact) | 0.0000 | 0.3240 | target above the object, closes on air |
| `--pick_center_dz -0.02` (2 cm lower) | **never closed**; `descend_pick` ran 410 steps | – | 0.3240 | target **not reachable**: descent stalls (the W2b "descend_pick timeout" signature) |
| `--riser_height_m 0.25` (object 5 cm lower) | 0.0395 → 0.0287 (contact) | → 0.0001 | 0.2740 constant | same contact-without-grip |
| `--grasp_yaw_deg 0` (finger axis rotated 90°) | (same shape) | 0.0223 → 0.0001 | 0.3240 constant | yaw is not the fix |

The reachable band is narrow (the +2.5 cm target is reachable, the −2 cm one is not), inside which the fingers touch
the cube and then close past it in every variant. That places the defect in **object-relative grasp geometry** — the
`eef_link` frame the IK commands is 0.145 m out from `link6` (spec), and the pads sit behind it, so a TCP-at-root
target puts the pads above the cube. Calibrating the TCP→pad offset (or commanding the pad centre) is the next test,
not a change of stack.

**H2 — the closing axis is wrong for the object's yaw. (Refuted for 0° and 90°.)**

- The recorded grasp yaw is object yaw + 90° (`grasp_yaw_deg 90`). A `dex_cube` is square, so a yaw error alone would
  not stop a 5 cm cube being caught by an 8.8 cm opening; the observed finger stall is consistent with contacting the
  cube's *top face* rather than its sides, which is H1 again.
- The evidence that would separate them is a side-on view; video capture was never obtained (see below).

**Two further failures that are stack-level, not controller-level, and their evidence:**

- Arena 0.4.0 imports `isaaclab_arena_curobo` unconditionally from `arena_env_builder.py:25`, and that module imports
  `curobo` at module level. The image was built against Arena `276d973` (no cuRobo), and the box has no `nvcc`
  (`which nvcc` empty), so the real package (Arena pins `NVlabs/curobo @ 78fd485f` as a git dependency) cannot be
  built here. `pip install nvidia-curobo` from PyPI yields a **1.0 kB placeholder** (checked). A labelled
  **import-only stub** was placed in the mounted data dir (`/workspace/cerberus-data/pylibs/curobo`, every symbol
  raises `NotImplementedError`) so Arena's import succeeds; nothing that needs real IK reachability can run.
- **Video capture never worked on this box.** With `enable_cameras=True` the RTX renderer fails with
  `VkResult: ERROR_OUT_OF_DEVICE_MEMORY` (18:41, `omni.rtx` "Pooled Buffer Memory" rule) and the draft smoke hung
  instead. Capture was therefore dropped (`CAPTURE=0`) to spend the budget on the pick itself. **No attempt videos
  exist** — the brief's "videos of at least five attempts" is not met, and the reason is recorded here.

## SkillGen with cuRobo (brief's fallback (a)): NOT RUN, and why

SkillGen needs cuRobo's `InverseKinematics`, which needs the real package (H above). Without `nvcc` on the box, the
only route is a 2–3 GB CUDA toolkit install plus a source build (~20–40 min of the remaining budget) and it would not
change the grasp result: SkillGen *consumes* annotated human segments and replans *between* them; it does not create
the first grasp, which is exactly what failed. Documented in `docs/source/features/imitation-learning/skillgen.rst`
(Lab v3.0.0) and left unrun rather than half-built.

## Track D's controller as a seed source (brief's fallback (b)): NOT RUN

`scripts/scene_pick_place.py` on `main` is a **joint-position** waypoint controller (pure-python `ArmModel` FK +
`differential_ik`, ten phases, criteria "lifts ≥ 0.05 m, lands within 0.05 m"), which is a genuinely different
control path from the differential-IK action term this spike used and is the right next test. It targets a
`plain_usd` GRScenes scene, not the Arena kitchen env, so it needs a port (env composition + surface discovery) that
did not fit the remaining budget. Track D's own caveat stands: **no measured pick success rate** — its ten attempts
never ran (the "hang" was a Warp CUDA kernel JIT compile).

## Kit startup is flaky on this box

Five launches of `scripts/arena_mimic_go2_arx5.py` (the script this spike uses for smoke and record) segfaulted in
`omniCoreStart`/`carb` within 1.2–18 s: 18:53, 18:59, 21:23 (twice, for the `--pick_center_dz` test) and the trace
run's predecessor. Each left a crash dump under `/isaac-sim/kit/data/Kit/IsaacLab/3.0/*.dmp.zip` and a report stuck
at `stage: "start"`. Successful launches on the same box and image: 18:33 (control), 21:03 (smoke), 21:05 (record).
The first crash we saw (18:22) shared the signature with `libomni.platforminfo.plugin.so` and carb version skew
(`carb::ujitso::IFactory v0.3 against v0.2`); clearing the host-mounted Kit/shader caches once did not remove it, and
it is intermittent rather than deterministic, so **about half of our launches died at startup**. That is a box/image
problem, not an Arena one (Arena runs, when Kit starts), and it is one reason the remaining budget went into retries.

## What did work, worth keeping

- **Arena 0.4.0 runs on Sim 6.2 / Lab v3.0.0 GA** with only the cuRobo import stub: the kitchen scene builds and steps,
  the committed Go2 embodiment passes, and the pick-and-place env composes and runs 14 attempts end to end.
- **Only Floorplan/kitchen and `dex_cube` assets were needed**; both fetched anonymously through the SDK.
- **`--pick_kind arena`** lets the env use an Arena library object (contact sensor included). The procedural box path
  (`--pick_kind box`) cannot host the success check's ContactSensor on Lab 3.0: `RigidBodyPropertiesCfg` has no
  `activate_contact_sensors` field there (verified by listing the dataclass fields on the box).

## LeRobot (brief item 5): not reached

Arena 0.4.0's converter writes **v2.1** (`isaaclab_arena_gr00t/embodiments/g1/info.json:2`); the LeRobot we will train
with (0.7.1) is **v3.0** and raises `BackwardCompatibilityError` on v2.1 (`src/lerobot/datasets/utils.py:398-410`).
Conversion is therefore required: `lerobot/scripts/convert_dataset_v21_to_v30.py`, or our own v3 writer
(`docs/arena_spike/lerobot_check.py`, HDF5 half verified locally on a synthetic Mimic file, write half needs
`lerobot` installed). **Not tested on real generated demos, because step 7 produced none.**

---

# Part 3 — CPU asset diff, root cause, smallest fix (2026-12-02, job-q3)

Question from Kevin: the W2a successes used the assembler-built fused USD (arm mount z = 0.0); every failure since
used the URDF-converted one (z = 0.07). Is the gripper asset the difference? Diagnosis is CPU-only, via
`docs/arena_spike/asset_diff.py` (usd-core) and `common/cerberus_description/usd_checks.py`.

## What is actually in the two files

| | assembler (W2a, `legacy/go2_arx5_assembler.usd`, 31.5 MB) | converted (current, `go2_arx5.usd`, 7.8 MB) |
|---|---|---|
| joints | 20 (18 revolute + `joint7`/`joint8` prismatic) | **identical**: same names, types, axes (`Y`), limits `0…0.044 m` |
| finger drives | stiffness 0, damping 0, max force 50 N, target 0 | **identical** |
| finger bodies | link7/link8, 0.0648 kg, inertia `[2e-5, 3e-5, 3e-5]`, CoM identical | **identical** |
| finger mimic/coupling | none | none |
| units / scale | metersPerUnit 1.0, upAxis Z | **identical** |
| articulation root | `/go2_arx5/base` | `/go2_arx5/Geometry/base` (known, spec'd) |
| **arm colliders** | **not present in the saved file** — `link*/collisions` scopes are empty; the prims lived in an anonymous session layer (`anon:…-session.usda`) that was never exported | **0 for all eight arm bodies**; the 17 colliders in the file are Go2 legs/trunk only (boxes, cylinders, spheres) |
| **mesh prims** | 0 resolved (meshes unresolved: the stage's only other layer is the empty session layer) | **0** — no visual or collision meshes for the arm at all |
| **TCP vs pad mid-point** | not measurable (no colliders; body origins give no pad centre) | **0.0636 m in +X** from the pad mid-point; pad gap at the default pose 0.0498 m |
| arm mount z | 0.0 (log `:450`) | 0.07 (spec) |

Everything that a grasp depends on *inside the gripper* — joint type, axis, limits, drive gains, max force, finger
mass and inertia, coupling, units — is **identical** between the two assets. The difference is that neither file has
usable arm geometry: the assembler one lost it into an unsaved session layer, and the converted one never got it
because its URDF points at `third_party/arx-model/X5/X5A/meshes/*.STL` (gitignored) and `UrdfConverter` skips a
missing mesh silently.

## Ranked by how well each explains "closes past the cube, slides off, never lifts"

1. **No colliders on `link1..link8` (decisive).** A gripper with no collision geometry cannot contact the cube:
   the fingers sweep through it, the joint reads its commanded position, and the object does not move. This matches
   every observation in Q part 2 — fingers travel 0.044 → 0.000 m, the cube moves ≤ 7 mm, IK tracks to 1 cm.
2. **TCP prim 0.0636 m beyond the pad mid-point (independent second defect).** Even with colliders, a grasp commanded
   at `eef_link` puts the pads 6.4 cm behind the object's centre; they would close on air. The X5A pads sit behind the
   frame the URDF patch calls `eef_link`.
3. **The W2a asset is not reproducible from disk** (session-layer loss). Explains why "it worked once and never
   again" cannot be tested by re-running the old file.
4. **Arm mount z = 0.0 vs 0.07 (secondary).** Changes posture and reach, not contact; the reach envelope measurements
   in Q part 2 (a −2 cm target already unreachable) are consistent with the higher mount, so it matters for *where*
   to grasp, not for whether a grasp is possible.
5. Nothing else differs.

## The smallest fix (no new robot, composition unchanged, joints by name)

Two changes, both inside the description/embodiment, both CPU-tested:

1. `common/cerberus_description/usd_checks.py` (new) — asks the question the pipeline never asked: does every arm
   body have a collider, and where is the TCP relative to the pad centres. Wired into
   `scripts/convert_go2_arx5_urdf_to_usd.py` twice: a **pre-conversion** check that refuses a URDF whose mesh files are
   absent (the actual root cause: an absolute path into a gitignored tree), and a **post-conversion** gate that fails
   when any of `link1..link8` has no collider. The asset that shipped on 2026-10-05 fails both.
2. `go2_arx5_spec.TCP_TO_PAD_MID_OFFSET_XYZ_M = (-0.0636, 0.0, -0.0002)` — applied to **both** the IK
   `body_offset` and the `ee_frame` transformer target in the embodiment, so the commanded frame, the observed frame,
   the recorder and Mimic all share one grasp point (the pad mid-point). One constant, two uses, one test that keeps
   them equal.

Tests (`common/cerberus_description/tests/test_usd_checks.py`, 7 tests; `scripts/tests/test_convert_go2_arx5_urdf_to_usd.py`
gains 2): a synthetic body with and without a collider; the TCP measured in metres and the 6 cm limit; the offset
constant's sign and magnitude; a **regression test that the shipped asset is broken** (8 arm bodies without colliders,
TCP 0.0636 m out) which starts failing, on purpose, the day the asset is rebuilt correctly; missing-mesh detection;
and the collider gate in `evaluate_checks`.

What this does **not** fix: the colliders themselves. The asset must be re-converted on a machine that has
`third_party/arx-model` (the pod, after rsyncing it), which is control (c2) of the GPU session.

---

# Part 4 — GPU session, job-q3 (2026-12-02)

Box `cerberus-s17-q2` id 1194447, `n3-L40x1-bigroot`, CANADA-1, driver upgraded 570.195.03 → **580.196.11** for the
image's cu130 torch. Laptop /32 at creation 138.51.68.172; box-side `systemd-run --on-active=250min systemctl
poweroff` armed at creation. Stack on the box: **Arena `release/0.4.0` = `208931f4`** (the branch moved since
2026-12-01's `880f5c1`; same Lab pin), Isaac Lab `e3f7d9ff` (v3.0.0 GA), Isaac Sim 6.2.0 container, `lerobot` absent.

## The asset proof (ties the CPU finding to what the failures actually loaded)

- Laptop, measured file: `data/assets/go2_arx5/go2_arx5.usd`, **sha256 `d679b97bcc10e85e13eb6149c31eaca811c638966819abb3082d0e590bcc8412`**, 7,805,106 B.
- Box, same copy: **identical sha256**, and the stack check *before any control run* reports
  `bodies_without_colliders: [base_link, link1 … link8, eef_link]`, `arm collider counts = 0` for every arm body, and
  `tcp_to_pad_mid_m = 0.06363`.
- The R2 `s17/q/box-session/` logs from the failed session do not contain an asset hash (I never recorded one), so the
  identity is established by re-running the same check on the same file that was rsynced by the same method, not by a
  retro-active hash. That is the gap, stated plainly.

## Can the converter fix it? No (measured)

`scripts/convert_go2_arx5_urdf_to_usd.py` was re-run on the box with `third_party/arx-model` present (18 MB, the
9 X5A STLs, URDF paths rewritten to `/workspace/cerberus/...`):

- Lab 3.0's `UrdfConverter` **drops `collider_type`** ("no such field") and, with the meshes present, its intermediate
  `go2_arx5.usda` still contains **0 Mesh prims** and the final asset still has **0 arm colliders**. The new
  post-conversion gate failed the build, as designed.
- So the armless asset is not a missing-file accident in the converter alone: on this stack the converter does not
  import URDF collision meshes at all. The pre-conversion mesh check and the post-conversion collider gate stay.

## The fix that did work, and what it changed

`docs/arena_spike/patch_arm_colliders.py` (CPU, usd-core) imports each arm link's URDF `<collision><mesh>` STL as a
USD Mesh under the matching body prim, at the URDF `<origin>` and scale, with
`physics:approximation = convexHull` and purpose `guide`. Same prims, same joints, same masses — only collision
geometry is added. Result on the box: colliders on `link1..link8` (1 each on the fingers), asset 13.0 MB,
`usd_checks` passes on colliders.

| run | asset | attempts | outcome | trace evidence |
|---|---|---|---|---|
| Q part 2 (2026-12-01) | shipped, no arm colliders | 16 | 0 successes | fingers 0.044→0.023→0.000, cube moves ≤ 7 mm, `descend_pick` times out or closes on air |
| this session, control (c) | shipped, no arm colliders | stack check only | — | — |
| this session, control (c2), **patched asset** | convex-hull colliders added after conversion, TCP offset 0 | 10 | **0 successes** | `descend_pick` now **completes** (45 frames, eef 0.327), fingers stall at 0.0273 on contact, cube rises **+6.5 mm**, then the fingers close to 0.000 and it drops |

So the collider defect is real and fixed: before, the gripper could not touch anything and the descent stalled; after,
the robot reaches, touches and nudges the cube. The remaining failure is the **second** defect: with the TCP at the
object root the pads sit 6.36 cm beyond it, so they close around air on the far side.

## The offset experiment (failed, reverted, and why)

Applying the measured offset `(-0.0636, 0, 0)` to the IK `body_offset` *and* the `ee_frame` target made every
`descend_pick` stall at `eef_z = 0.3853` against an object at `0.3240` — exactly 6.1 cm, the offset's magnitude. The
IK moved but the observation did not, so the controller was chasing a target it could never reach. Reverted the
constant to `(0, 0, 0)` with the measurement kept in the spec comment and in a test; the frame convention
(offset in which frame, and whether the ee_frame target offset is applied to the source or target) must be verified
before it is used again.

### The controller-level offset, both signs (labelled "patched asset", not "fixed conversion")

All these runs use the **patched asset** (colliders added after conversion from the URDF's own meshes); the
composition is unchanged and the joints are still addressed by name. `--grasp_forward_offset_m` shifts every target
along the robot→object direction, which moves the pad plane without touching the frames:

| offset | attempts | result | trace |
|---|---|---|---|
| 0 (pads 6.36 cm beyond the TCP) | 10 | 0 successes | contact, cube +6.5 mm, then closes past it |
| +0.0636 (targets 6.36 cm nearer the robot) | 6 | 0 successes | `close` goes 0.0268 → 0.0000 with **no stall**: the pads close in front of the cube |
| −0.0636 (targets 6.36 cm further out) | — | **never started** | Kit startup crash (128 `crashreporter` lines) |
| +0.030 (between the two, the bracket's midpoint) | — | **never started** | same crash again; three consecutive launches died at startup, so the session stopped here |

Read together with the zero case, the two signs bracket the cube: with the TCP at the object root the pads are past
it, with the target pulled back they are in front of it. That says the pad offset is between the two and needs a
**measured pad-face position in the grasp pose**, not a single default-pose measurement plus a sign guess. That is
the next test, and it is a calibration, not a redesign.

## Videos: not obtained (third failure mode recorded)

Three attempts, no clip: (i) 1280×720 with two rigs → `omni.rtx VkResult: ERROR_OUT_OF_DEVICE_MEMORY` (Q part 2);
(ii) 640×360 single camera, this session → the app never starts: `carb.windowing-glfw.plugin` fails to start,
`GLFW initialization failed`, followed by the same carb version-skew warning as the segfaults; (iii) the retry
wrapper reports `never_started`. The attempt traces are the evidence instead.

## Controls not run, and why that is acceptable

- **(a) Arena-native robot**: not run; the budget went to the collider A/B, which answers the same question more
  directly for this defect (with colliders the robot makes contact; without them it cannot). Arena's own
  pick-and-place task remains the right control if the *next* failure needs a stack verdict.
- **(b) the W2a assembler asset**: impossible by construction — its geometry lived in an anonymous session layer that
  was never exported, so the saved file has no meshes and no colliders (`docs/arena_spike/control_plan.md`).
- **Mimic / LeRobot (step 3 of the brief)**: not run — no configuration of our robot produced a single pick, so the
  brief's stop rule applies and the remaining budget was kept unspent. Arena writes LeRobot **v2.1**; LeRobot 0.7.1
  is **v3.0** and refuses v2.1 (part 1); the conversion is still untested on real data.
