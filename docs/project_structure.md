# Cerberus — Project Structure

Reference doc for how the repo is organized and why. Mirrors the pattern used by
Artemis (self-driving perception stack) and Autoware Universe: top-level folders
are **stack components**, not code-type buckets. Repo root doubles as the colcon
workspace — no separate `ros2_ws/`.

## Guiding rules

1. **One directory per stack component**, matching the architecture diagram
   exactly (Perception, SLAM, Planning, Policy, Safety filter, Actuation).
   If the tree stops matching the diagram, the diagram is the source of truth —
   fix the tree, not the other way around.
2. **Research code and ROS2 nodes live side by side within the owning
   component**, not split into parallel `research/` and `ros2_ws/` trees.
   Isaac Lab training code (plain Python, no `package.xml`) sits next to the
   ROS2 package that consumes its output (a frozen checkpoint). colcon simply
   skips anything without a `package.xml`, so there's no build-system conflict.
3. **No `cerberus_` prefix by default.** Package names describe what they do
   (`terrain_perception`, `global_planner`), not what project they belong to —
   matches both Artemis and Autoware Universe convention. Prefix only:
   - `cerberus_msgs`, `cerberus_description` — generic names that would collide
     with other packages if unprefixed, and the kind of thing that might get
     reused standalone later.
   - `cerberus_bringup` — `xxx_bringup` is the actual ROS convention, kept for
     recognizability, not collision-avoidance.
4. **`eval/` is nested per module**, next to the code that produces the
   artifact, not centralized at root. Matches Artemis's `prediction/eval/`
   pattern. A module that both *trains something* and *evaluates something*
   (e.g. an adversarial robustness gate, which trains a small adversary policy
   as part of producing its eval artifact) gets its own subdirectory with its
   own nested `eval/`, sibling to — not nested under — the module's other
   `eval/` directories, since it's a materially different artifact produced by
   a materially different process (see `policy/locomotion/adversarial_robustness/`
   below).
5. **Split a component into multiple packages when the sub-parts are runtime
   peers** (e.g. `terrain_perception` vs `object_perception` — different
   nodes, different jobs). **Keep sub-parts nested under one package when
   one is hierarchically composed inside the other** (locomotion is a frozen
   low-level controller under the manipulation/navigation policy — not a
   peer, so it nests under `policy/`, not promoted to root).
6. **Embodiment identity is a config, never a hardcoded assumption**, so the
   quadruped and/or arm can be swapped later without restructuring this tree
   or rewriting `train.py`, the ROS2 inference nodes, or the safety filter.
   See "Embodiment configuration pattern" below for the concrete practices.

## Embodiment configuration pattern (for cross-platform modularity)

The current combo is Go2 (legs) + ARX5 (arm), but the codebase should not
assume this combo is permanent — retraining on a swap is expected and fine,
rewriting the codebase on a swap is not. Three practices make that true,
following the pattern LeggedManip_Lab already demonstrates across its 7
supported platform combos (one `train.py`, a `--task` string selects the
platform):

1. **Compose embodiment configs, don't write one monolithic robot config.**
   `common/cerberus_description/` defines separable `UNITREE_GO2_CFG` (legs)
   and `ARX5_CFG` (arm) objects and composes them into `GO2_ARX5_CFG`. (Status
   2026-11-06: only `GO2_ARX5_CFG` / `GO2_ARX5_FIXED_BASE_CFG` exist as named symbols;
   `UNITREE_GO2_CFG` is imported from `isaaclab_assets` and `ARX5_CFG` does not exist yet,
   so the split is planned, not done.) A
   future arm swap edits only the arm sub-config; a future leg-platform swap
   (e.g. to ANYmal, the likely candidate if an inspection/intervention
   mission is added later) edits only the leg sub-config.
2. **Index joints by name, never by array position**, in both the RL
   observation/action space (`policy/locomotion/`, `policy/manipulation/`)
   and the ROS2 inference nodes (`policy/locomotion_policy/`,
   `policy/manipulation_policy/`). Isaac Lab's `ArticulationCfg` supports
   this natively — it costs nothing to do now and is a real refactor to
   retrofit later.
3. **ROS2 inference nodes stay generic**: `sensor_msgs/JointState` keyed by
   name, joint list loaded from a launch-time YAML/URDF param rather than
   hardcoded in node source. `safety_filter/core/`'s CBF constants (joint
   limits, self-collision geometry, torque limits) are likewise loaded from
   the embodiment config rather than inlined — the CBF/QP *formulation* code
   survives a swap even though its numeric parameters don't.

URDF/xacro is the canonical embodiment description, feeding both ROS and
sim: `common/cerberus_description/urdf/go2.urdf.xacro` (with its `sim`
argument) is merged with the arm by `scripts/build_go2_arx5_urdf.py` and
converted to USD with Isaac Lab `UrdfConverter`. See
`docs/embodiment_asset_composition.md`.

Checkpoint naming follows the same principle: prefix with the embodiment id
(`go2_arx5_...`, not just `go2_...`) once the arm is in the loop, so a future
combo's checkpoints don't collide with or shadow this one's (see "Checkpoint
versioning" below for the current, legs-only-so-far naming).

## Tree

```
cerberus/
├── pixi.toml                      # single root env: colcon, ruff, pytest, plotting libs
├── pixi.lock
├── colcon_defaults.yaml           # colcon build args: symlink-install, base-paths limited to dirs with package.xml
├── ruff.toml                      # minimal lint config (baseline-ignored rules listed inline)
├── .github/workflows/ci.yml       # lint + test on push/PR (no GPU, no Docker)
├── build/ install/ log/           # colcon artifacts — gitignored
│
├── common/                        # shared, dependency-only, no standalone behavior
│   ├── cerberus_msgs/               # custom msgs: TaggedMap + LocoCommand/ArmCommand/BodyCommand (B1/B2/B3) + HeightScan
│   ├── cerberus_description/        # UNITREE_GO2_CFG + ARX5_CFG, composed into GO2_ARX5_CFG — see
│   │   │                               # embodiment config pattern above. Today only GO2_ARX5_CFG is a named
│   │   │                               # symbol
│   │   ├── embodiment.py              # EmbodimentCfg (lazy entry point, joint_groups by name)
│   │   │                                 # + compose_embodiments(); pure python
│   │   ├── go2_arx5_cfg.py / go2_arx5_spec.py  # GO2_ARX5_CFG, GO2_ARX5_FIXED_BASE_CFG, joint-name specs
│   │   ├── urdf/go2.urdf.xacro        # Go2 description; `sim` arg (default false = ROS; true =
│   │   │                                 # root link `base`, no rotors/sensors/gazebo, for sim)
│   │   └── xacro_expand.py            # expands xacro without an ament index; pure python
│   │
│   ├── cerberus_worlds/             # world-backend abstraction — see docs/worlds.md
│   │   ├── base.py                    # WorldBackend: list_scenes, load_scene,
│   │   │                                 # register_embodiment, build_env
│   │   ├── registry.py                # get_backend(): explicit arg > WORLD_BACKEND env > error,
│   │   │                                 # no silent default; lazy "module:Class" registration
│   │   ├── admission.py               # scene admission manifest (pass/fail + validated spawn poses)
│   │   ├── worlds.py                  # world-spec loader (configs/worlds/*.yaml)
│   │   ├── wall_structure.py          # wall / door structure extracted from a USD stage
│   │   ├── obstacle_course.py         # obstacle-course spec, builder and evaluator
│   │   ├── scene_geometry.py          # geometry helpers (floor-mesh scan, plane floor proxy)
│   │   ├── configs/worlds/            # world specs (e.g. commercial_shop.yaml)
│   │   ├── arena_assets/              # out-of-tree Arena embodiments/backgrounds + scene discovery
│   │   ├── backends/                    # never imported outside registry
│   │   │   ├── arena_backend.py         # Isaac Lab Arena (Lightwheel kitchens etc.)
│   │   │   └── plain_usd_backend.py     # generic USD scenes (GRScenes-100), configurable preprocess
│   │   └── tests/                       # spec, obstacle-course, floor-proxy and AST-scan tests
│   │
│   ├── cerberus_eval/               # rendered/logged-run evaluation helpers (pure python + numpy/ffmpeg)
│   │   ├── robot_identity.py / robot_visibility.py / robot_mask.py  # hard-gate checks on a rendered clip
│   │   ├── link_penetration.py / scene_assertions.py  # per-link wall penetration audit + scene assertions
│   │   ├── camera_rig.py / cutaway.py # capture rig and cutaway camera
│   │   ├── observations.py            # dict-observation flattening for policy envs
│   │   ├── nav_loop.py / nav_metrics.py / scripted_path.py  # nav loop, metrics, scripted paths
│   │   └── video_clips.py / atomic_io.py / kinematics.py
│   │
│   ├── cerberus_policies/           # policy-backend abstraction (B1/B2/B3) — see docs/interfaces.md
│   │   ├── base.py                    # PolicyBackend ABC + Boundary/Role enums + command-dict checks
│   │   ├── registry.py                # LOCO_BACKEND / ARM_BACKEND / BODY_BACKEND; lazy, no silent default
│   │   ├── backend_card.py            # validated YAML cards + support levels L0-L3 (cumulative)
│   │   ├── validate_config.py         # one producer/consumer per boundary; sensors ⊆ rig
│   │   ├── command_limiter.py         # B1 slew limiter + clamp (pure Python)
│   │   ├── config/command_limiter.yaml # limiter values -- placeholders, untested
│   │   ├── contracts/                 # observation/action/control contracts (heightscan_ppo_v1)
│   │   ├── backends/                    # never imported outside registry (null_loco, scripted_loco,
│   │   │                                #  heightscan_ppo_onnx)
│   │   └── cards/                       # one YAML per backend; feeds docs/backend_support.md
│   │
│   └── cerberus_compat/             # Isaac Lab 2.x <-> 3.0 adapters (quat, Warp data, rsl-rl, launcher);
│                                       # all Isaac-touching code goes through these
│
├── perception/                      # no package.xml yet (candidate registries + tests only)
│   ├── terrain_perception/          # planned ROS2 pkg: terrain/obstacle perception for nav
│   └── object_perception/           # (planned, not yet created) planned ROS2 pkg: object detection + 6D pose
│
├── slam/                            # ROS2 pkg (package.xml here)
│   └── slam/                        # name placeholder, approach not yet decided
│       ├── core/                      # algorithm registry + sensor requirements
│       ├── backends/                  # 6 adapters (fast_lio2, bievr_lio, orb_slam3, multicam_slam,
│       │                                 # fast_livo2, gs_livo) + common_adapter.py; algorithms are external
│       ├── ground_truth/              # sim ground-truth pose/sensor bridge (zmq IPC to the Sim interpreter)
│       └── eval/                      # mission-bag scoring with evo, remote eval drivers
│
├── planning/                        # no package.xml yet (pure python)
│   ├── occupancy.py                   # scene USD -> ground-truth occupancy grid (+ inflation), config in config/
│   ├── sources.py                     # PoseSource / MapSource seams (ground truth now, SLAM in H4c)
│   ├── sampling.py                    # seeded reachable start-goal pairs on the inflated grid
│   ├── footprint.py                   # footprint geometry shared by planners and the local follower
│   ├── props.py                       # scene prop placement, driven by the scene + config
│   ├── zones.py                       # named room/zone geometry on the grid
│   ├── skills.py                      # discrete skills used by the mission/tour layer
│   ├── tour.py / sim_tour.py           # house-tour route and the simulator tour driver (policy in the loop)
│   ├── kinematic_sim.py / kinematic_mission.py  # closed-loop unicycle tests: A* + pure pursuit (upper bound)
│   ├── viz.py                         # grid / path PNGs
│   ├── config/occupancy.yaml          # every occupancy parameter (band, radius, resolution)
│   ├── interfaces/                    # types, protocols, capabilities, registry (name -> backend), doors, map sources
│   ├── global_planner/                # backends chosen by name (lattice_hull, astar_se2_simple, astar_circle baseline)
│   │   ├── core/astar.py              # S8-15 circle A* (OccupancyGrid-bound; kept)
│   │   ├── core/lattice_hull.py ...   # footprint-aware state lattice; node.py = thin ROS2 node
│   │   ├── core/route_stops.py        # tour stop merging (shallow corners are drive-throughs)
│   │   └── core/{door_templates,footprints,primitives,algorithms}.py
│   ├── local_planner/                 # follower + command shaper + stuck recovery; node.py = thin ROS2 node
│   │   ├── core/pure_pursuit.py       # pose+path -> (vx, vy, wz) via CommandRateLimiter
│   │   └── core/{follower,chain,hull_path,command_shaper,stuck_recovery,speed_cap,...}.py
│   ├── task_orchestrator/             # ordered-step state machine (core/state_machine.py, core/mission.py);
│   │   │                                # node.py = action client
│   │   └── core/tests/                 # state-machine / mission tests
│   ├── launch/planning.launch.py      # ROS2 launch for the planner, local planner and orchestrator nodes
│   ├── eval/                          # harness comparison table (HARNESS, NOT SIMULATOR) + planner/sim metrics
│   └── tests/                         # contract + harness suites, plus tests/{contract,harness}/ and data/
│
├── policy/
│   ├── locomotion/                  # Phase 0 (+ Phase 1 velocity-command composition)
│   │   ├── train.py / play.py         # Isaac Lab, plain python — NOT a colcon package
│   │   ├── core/                      # platform registry (core/platforms), env cfgs, push events, tests
│   │   ├── eval/                      # push-recovery robustness curve (standard tests)
│   │   ├── runs/                      # RUN_*.md notes; clips/events are gitignored
│   │   ├── adversarial_robustness/    # Phase 0.5 gate — sibling to eval/ (method: docs/adversarial_gate_method.md)
│   │   │   ├── train_adversary.py       # trains adversary policy vs. frozen candidate checkpoint
│   │   │   ├── attack_env.py            # wrapper env: frozen locomotion policy in the loop
│   │   │   └── eval/                    # adversarial vulnerability report, robustify/reattack results
│   │   └── checkpoints/               # candidate → robustified → final, versioned (gitignored)
│   ├── manipulation/                # Phase 2, owns the Phase 4 training loop
│   │   ├── go2_arx5_stack/            # env cfg, Mimic env, layout, waypoints, registration
│   │   ├── demo_collection/           # (planned, not yet created) Isaac Lab Mimic
│   │   ├── algorithms/                # (planned, not yet created) BC, Diffusion Policy, ACT
│   │   ├── continual_learning/        # (planned, not yet created) Phase 4: naive fine-tune vs LoRA/adapter
│   │   ├── world_model/               # (planned, not yet created) Phase 4: diffusion world model
│   │   └── eval/                      # (planned, not yet created) demo-efficiency, forgetting curve, refinement
│   ├── whole_body/                  # (planned, not yet created) T2 whole-body controller; composes
│   │                                   # locomotion + manipulation (see docs/modular_stack_options.md)
│   ├── locomotion_policy/           # ROS2 pkg: inference node (thin rclpy wrapper + pure core.py),
│   │                                   # frozen (final) checkpoint
│   └── manipulation_policy/         # (planned, not yet created) planned ROS2 pkg: inference node
│
├── safety_filter/                   # S16: core/lidar_limiter.py exists; node and eval still planned
│   ├── core/                        # CBF/shielding math, plain python, pytest-testable (lidar_limiter.py)
│   │   └── eval/                      # safety filter ablation table (filter on vs off);
│   │                                   # reuses policy/locomotion/adversarial_robustness/
│   │                                   # infra, retargeted at policy+filter, see Phase 3 notes
│   └── cerberus_safety_filter/      # planned ROS2 pkg: thin node wrapper around core/
│
├── actuation/                       # (planned, not yet created)
│   └── cerberus_actuation/          # planned ROS2 pkg: low-level joint cmd interface
│
├── system/                          # deployment composition, not a stack stage
│   ├── cerberus_bringup/              # ROS2 pkg: launch files, sensor profiles, sensor-suite validator
│   ├── scripts/                       # (planned, not yet created)
│   └── systemd/                       # (planned, not yet created)
│
├── docs/                             # this file, interfaces.md,
│                                       # backend_support.md (generated), worlds.md, arena_integration_log.md, status reports,
│                                       # modular_stack_options.md, platform_config.md, sensor_setup.md, slam_design.md,
│                                       # worlds_integration_spec.md, adversarial_gate_method.md, archive.md (removed paths +
│                                       # restore commands), storage_audit.md; architecture.svg (planned, not yet created)
├── docker/
│   ├── remote_v6/                    # ACTIVE stack image (Sim 6.2 / Lab v3.0.0 GA / Py 3.12 + Arena main
│   │                                    # + pixi sim-ros2 + rclone 1.75.1)
│   └── slam/                         # one SLAM backend image per subdirectory
├── third_party/                      # vendored external source (SLAM backends, Arena, ARX model) — gitignored
├── artifacts/                        # local artifact staging (see docs/artifact_storage.md)
├── scripts/                          # cross-cutting ops tooling, not owned by one stack component
│   ├── sync_to_r2.py                   # permanent artifact storage — see docs/artifact_storage.md
│   ├── gen_backend_table.py            # cards -> docs/backend_support.md (pixi run backend-table)
│   ├── build_go2_arx5_urdf.py          # merge sim Go2 + patched X5A arm -> go2_arx5 URDF (offline)
│   ├── convert_go2_arx5_urdf_to_usd.py # UrdfConverter -> flattened USD + checks (pod)
│   ├── compare_go2_urdf_to_usd.py      # URDF vs USD mass/CoM/inertia/limits (offline)
│   ├── preflight_local.sh              # local checks before paying for a GPU host
│   ├── run_tour.py                     # planner/tour entry point (harness and simulator)
│   ├── scenario drivers                # house_tour.py, jeplo_nav.py, scene_*.py, s14/s16/s17 run scripts
│   ├── showcase/                       # film pipeline package: engine/ (cards, beats, strips, ffmpeg,
│   │                                      # QA) + cerberus/ (readers, copy/style/claims) + demo/ + tests/;
│   │                                      # see scripts/showcase/README.md and docs/showcase.md
│   ├── host/                           # provider-neutral host tooling (docs/host_contract.md)
│   │   ├── host_doctor.py              # PASS/FAIL per contract item, fix hints, JSON report
│   │   ├── driver_gate.py|.sh, driver_allowlist.json  # reject drivers that crash Isaac Sim 6
│   │   ├── launch_probe.py|.sh, kit_retry.py|.sh, kit_logs.py, launch_gate.py
│   │   ├── run_resilient.sh, job_attempt_log.py, launch_hygiene.sh
│   │   ├── session_lib.sh              # paths, env, gate, run_isaac watchdog, rclone helpers
│   │   ├── bootstrap_host.sh           # caches, image, scene, checkpoint (idempotent)
│   │   ├── run_session.sh              # stand/demo/smoke/nav/replay, judged by artifacts
│   │   ├── run_stack_check.sh, run_scene_admission.sh, run_scene_eval.sh, run_slam_eval.sh
│   │   ├── hyperstack_{up,down,kill,status,ssh}.sh  # caps, kill switch, ownership guard
│   │   ├── scene tooling               # catalogue/check/extract/crop/screen scene scripts
│   │   ├── add_physics_to_scene.py     # collider/mass/friction/joint authoring for scene props
│   │   ├── scene_asset_report.py, scene_prims_near.py  # inspect what a scene actually contains
│   │   ├── s16b_queue.sh, s17d_queue*.sh, s17b_*.py  # per-session detached job queues and film builds (record)
│   │   └── tests/                      # colocated tests (mocked system output only)
│   └── tests/                          # colocated tests for the other scripts
├── configs/                          # stack config kept out of component packages
│   ├── capabilities/                  # planning capability configs: jeplo, jeplo_adapted, jeplo_slow, ppo
│   ├── planning/default.yaml          # planning stack defaults (backend choice, door fallback)
│   └── films/                         # showcase film plan, copy and style
├── data/                             # gitignored — demos, trajectories, scenes, reports
├── outputs/                          # gitignored — checkpoints, logs, videos, wandb runs
└── README.md
```

## Test layout

Tests live in a `tests/` subdirectory of the thing they test — one directory,
not a repo-wide `tests/` tree. `common/cerberus_worlds/backends/tests/`,
`slam/slam/eval/tests/`, `scripts/tests/`, and so on. ROS2/ament packages keep
`<pkg>/test/` instead, because colcon and `setup.py` already expect that name.

Rules that keep this working without `__init__.py` files or a plugin:

- **Test module basenames must be unique repo-wide.** `pytest`'s default
  `prepend` import mode keys modules by basename, so two `test_algorithms.py`
  files collide. This is why the per-package ones are named
  `test_<package>_algorithms.py`.
- **`scripts/showcase/`** is the film pipeline as a package (`engine/` = film engine, `cerberus/` = log
  reader + copy/style/claims, `demo/`, `tests/`); the session-17 `scripts/host/s17b_*.py` scripts are the record of how
  the recut2-recut5 films were made.

- **`pytest.ini` sets `pythonpath = . scripts scripts/host`**, so `from common.x import y`
  (repo root) and `import build_lidar_proxy` (bare script imports) both resolve
  regardless of the current directory.
- **Moving a test one level deeper changes its `__file__` anchors.** Every
  `Path(__file__).parents[n]` and `Path(__file__).parent` used to reach repo
  root, the package, or a sibling module needs `n + 1` / `.parent.parent`.
- `policy/locomotion_policy/conftest.py` is intentionally empty: it exists only
  to put that package on `sys.path` for its `locomotion_policy.*` imports. Do
  not switch pytest to `--import-mode=importlib` without replacing it.

## Why `locomotion` and `manipulation` nest under `policy/` instead of root

The architecture diagram draws **one** box — "Policy layer: RL locomotion + IL
manipulation" — not two. Phase 1 explicitly composes the Phase 0(.5) locomotion
policy as a frozen low-level controller under a high-level policy that outputs
velocity commands; that's hierarchical composition, not two independent
systems. Promoting them to root-level siblings of `perception/`, `planning/`,
`safety_filter/` would break the one rule the whole tree is organized around:
component boundary = directory boundary, diagram = source of truth.

The Phase 4 training loop (continual learning + world model) nests under
`manipulation/` specifically, not generically under `policy/`, because the
project doc ties it to manipulation only — the world model trains on Phase 2's
collected manipulation trajectories, and continual learning is scoped to new
terrains/objects for that same policy. Locomotion has no training-loop
counterpart in the current doc, other than the adversarial robustness gate
described next.

## Why `adversarial_robustness/` lives under `policy/locomotion/`, and why it's not just another `eval/` entry

Phase 0.5's adversarial robustness gate is not a pure evaluation — it *trains*
a small adversary policy against the frozen-candidate locomotion checkpoint,
then evaluates against it, and may trigger a robustify/reattack loop that
retrains the locomotion policy itself. That's meaningfully more than what
lives in a bare `eval/` directory elsewhere in this tree (which just runs a
trained artifact and produces plots/tables). It's kept as a sibling directory
to `eval/`, nested under `locomotion/` rather than promoted anywhere else,
because:

- It is tightly coupled to `locomotion/`'s own frozen checkpoint and physics
  setup — the wrapper environment (`attack_env.py`) internally runs the
  frozen locomotion policy as part of its step function, so it has no
  meaningful existence independent of this module.
- It happens strictly *before* the Phase 1 freeze-and-compose step, which is
  the entire reason for its existence (see `cerberus_project_context.md`) —
  keeping it under `locomotion/` rather than under a new top-level directory
  keeps that "gate before freeze" relationship visible in the tree itself.
- Its infra is reused later, unmodified in kind, by `safety_filter/core/eval/`
  (same adversary-training method, retargeted at policy+filter instead of the
  bare policy) — noted at that location too, so the reuse relationship is
  discoverable from either side.

## Checkpoint versioning within `policy/locomotion/checkpoints/`

Introduced alongside the Phase 0.5 gate, since freezing now happens after a
possible robustify loop rather than immediately after Phase 0 training:

- `go2_locomotion_v1_candidate.pt` — output of Phase 0 training, not yet
  gated.
- `go2_locomotion_v1_robustified.pt` — only exists if the Phase 0.5 gate
  failed on the candidate and a robustify/reattack pass was run. Numbering
  increments (`_v2_candidate`, etc.) if more than one robustify pass is
  needed.
- `go2_locomotion_final.pt` — the checkpoint that passed the Phase 0.5 gate.
  This, and only this, is what Phase 1's ROS2 `locomotion_policy` inference
  node and any composed high-level policy are ever built against.

This naming is legs-only and stays that way through Phase 0.5, since the arm
isn't in the loop yet. Once Phase 2 attaches ARX5, the manipulation-phase
checkpoints under `policy/manipulation/` switch to an embodiment-prefixed
scheme (`go2_arx5_...`) per the "Embodiment configuration pattern" section
above, so a future arm or platform swap gets its own checkpoint lineage
rather than colliding with this one's.

### The `_ga_` tag (checkpoints retrained on Isaac Lab 3.0 GA)

`go2_locomotion_ga_v1_candidate.{pt,onnx,meta.json}` is a **stack-identified** checkpoint: the same Go2
rough recipe as RUN_002, retrained on Isaac Sim 6.2 / Isaac Lab 3.0 GA / rsl-rl 5.x with PhysX pinned
explicitly. It exists because a `.pt` records weights, not a physics engine — the September files were
produced on the retired 2.3.2 stack and are a different artifact class, not an older version of the
same thing. Rules:

- `_ga_` marks **which stack produced the weights**; `v1`/`v2` and `candidate`/`robustified`/`final`
  keep their Phase 0.5 meaning unchanged. Combined: `go2_locomotion_ga_v1_candidate` → gate →
  `go2_locomotion_final`.
- September files keep their names and bytes forever: they are the parity reference
  (`docs/reports/phase0_ga_parity.md`). Never rename, overwrite or convert them in place.
- The tag appears only where a stack distinction matters. The promoted checkpoint stays
  `go2_locomotion_final.pt` (no `_ga_`) because its sidecar records the stack and the gate verdict;
  Phase 1 freezes one artifact, and that artifact is identified by its sidecar, not its filename.
- Every `_ga_` checkpoint ships its `.meta.json` (`policy/locomotion/core/checkpoint_meta.py`): git
  hash, task id, resolved physics backend, iterations, seed, num_envs, config hash, wall clock, final
  reward, terrain-level stats. A checkpoint without a sidecar is not a candidate.

## Rule 7: world backends are pluggable

Scene source and sim-env composition sit behind `common/cerberus_worlds/`. Policy, perception
and safety code never import a backend directly, so a new scene library or env framework is a
new file in `backends/`, not a rewrite. Scene assets are fetched to gitignored `data/scenes/`.
Nobody imports `common.cerberus_worlds.backends.*` directly; everything goes through
`registry.get_backend`, and an AST-scan test enforces it. OmniGibson was evaluated and dropped
(see `docs/worlds.md`).

## Rule 8: policy backends are pluggable

Locomotion, arm and whole-body paradigms sit behind `common/cerberus_policies/` and the three command
boundaries B1/B2/B3 (`docs/interfaces.md`). Same conventions as rule 7: lazy `module:Class` registry,
selection by `LOCO_BACKEND` / `ARM_BACKEND` / `BODY_BACKEND`, no silent default, nobody imports a
backend module directly (AST-scan test). Each backend has a card under `common/cerberus_policies/cards/`
with a support level (L0-L3); `docs/backend_support.md` is generated from the cards. `policy/whole_body/`
(T2 whole-body controller) is planned, not yet created.

## Rule 11: a study is a user of Cerberus, not a part of it

Added Dec 23, 2026. Code that only serves one research study (cell configs, run lists, analysis,
plots) lives in `experiments/<study>/`. Anything reusable goes in its owning component as usual (a small
exception to rule 2). Studies may import Cerberus; Cerberus never imports a study, and core never imports
an optional plugin directly. Conditions that a study compares share one code path and differ only by
config. A study can later move to its own repo, pinned to a Cerberus release. Create the folder only
when a study needs it.

## Open item

`slam/slam/` keeps a placeholder name: six backend adapters exist (`slam/slam/backends/`), but the final
selection is still an ablation, not a lock. Rename the package once an approach is chosen.

## S18 additions (planned)

All paths below are planned (other tracks), not present on this branch yet. Diff of the
current doc vs the real tree: `docs/structure_reconciliation_s18.md`.

```
policy/
  locomotion/{tasks/(flat_v1, arm_aware_v2), eval/(push + arm-motion stability), checkpoints/}
  interfaces/{ee_pose_base_vel.py, structured_arm_rollpitch.py}
  manipulation/
    skills/{registry.py, _template/, pick_place/, articulated_open/}   # skill.yaml, success.py, randomization.yaml, env_cfg.py, experts/
    demo_collection/sources/{scripted, rl_teacher, mimic, external}
    datasets/   algorithms/{bc, act, diffusion_policy, groot, ppo_teacher, dagger_student}   eval/
common/cerberus_worlds/{compiler/articulation_audit/, randomization/{off,light,full}.yaml}
docs/{techniques.md, support_matrix.md (generated), skills.md}
```
