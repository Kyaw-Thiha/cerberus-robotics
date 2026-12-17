# Cerberus Robotics

Cerberus is an end-to-end, learning-based robotics stack for a quadruped loco-manipulator, built and evaluated entirely in
simulation on Isaac Sim / Isaac Lab. It is a **platform**: locomotion, manipulation, whole-body and sensor-rig paradigms plug
in as swappable backends behind three command boundaries, and every backend carries an evidence-backed support level.

[![Watch the video](https://img.youtube.com/vi/aW3Vi1F8XTM/maxresdefault.jpg)](https://www.youtube.com/watch?v=aW3Vi1F8XTM)

**Caveat: simulation only.** There is no real hardware. "Real-world demo" here means a well-instrumented simulation demo, not
a claim of physical deployment.

## Status (2026-11-24)

> Superseded: ray directions were wrong in Lab 3.0 (quaternion order); not comparable to current runs; re-run pending.

The released **JEPLO** checkpoint runs inside this pipeline: our LiDAR simulation (the authors' 25x60 spherical
pattern, 2 m range, 10 Hz) feeds their unchanged ONNX pair, and the policy walks the scene-1 tour. It reached the
first seeded goal in 25.8 s (0.30 m error, net 11.33 m, no fall, path efficiency 0.955). The PPO Go2 height-scan
baseline, with the same seed, goal, planner and controller, falls at 5.3 s; the arm-robot checkpoint does not
translate in the scene. Details and numbers: `docs/reports/jeplo_spike.md` and `docs/showcase.md`.

The tour pipeline (record-once npz -> data panels / replay) and the clip gate (Gate v2: luminance band 60-240,
luminance std >= 25, hue diversity, data-half checks) are in `scripts/`. RTX CHASE/EGO halves for the *current* runs
are blocked by a renderer/GPU-context issue after a crash storm (see `docs/showcase.md`); the data halves and the
film are delivered and gated, and the film reuses session-3 RTX renders of the same home for the visual chapters.

## Platform

- **Robot:** Unitree Go2 (legs) + ARX5 / X5A (6-DoF arm + motorised gripper), fused into a 20-DoF embodiment
  (`common/cerberus_description/`, see `docs/embodiment_asset_composition.md`).
- **Middleware:** ROS2 Jazzy nodes on a pixi + colcon workspace (the repo root is the colcon workspace).
- **Sim stack:** Isaac Sim 6.2 / Isaac Lab 3.0 GA on `docker/remote_v6`.

## Missions and scenes

Primary mission: household activities (navigate, pick, place; cabinet/drawer opening as a secondary primitive). Retail,
restaurant and office come from GRScenes' commercial scenes. Scenes sit behind `common/cerberus_worlds/` (`docs/worlds.md`):

- **GRScenes-100** (69 home + 30 commercial, plain USD) through the `plain_usd` backend, for navigation.
- **Lightwheel RoboCasa/LIBERO kitchens** through Isaac Lab Arena (`arena` backend), for manipulation and Mimic demos.

Scene assets are pod-only: they are downloaded, preprocessed and read on the pod, never on a laptop (tens of GB per house; the scene scripts require `CERBERUS_ON_POD=1`).

## Phase status (2026-11-09)

| Phase | What | Status |
|---|---|---|
| 0 | Go2 locomotion RL (PPO, push curriculum) | **Trained on the GA stack** (Isaac Sim 6.2 / Isaac Lab 3.0): parity vs the September checkpoint, mean push-recovery 79.3% → 75.7% (Sept-on-GA) → **74.4%** (GA retrain) over 18 cells |
| 0.5 | Adversarial robustness gate | **Run — gate FAIL.** The learned attack breaks the candidate at **0.568×** the trained push range (51% falls) by dithering the velocity command at its clamp (~3.4 sign flips/s), not by force (~3 N RMS). Not robustified by decision; `go2_locomotion_final.pt` was not created |
| 1 | Navigation: SLAM, planner, composed policy | **In progress — ground-truth pose and map, simulator-provided height scan.** A* global planner and pure-pursuit controller implemented and tested (kinematic upper bound); the frozen locomotion policy is composed into GRScenes homes. SLAM-derived pose/map (H4c) not started |
| 2 | Manipulation (IL, Mimic) | Partial: Go2+ARX5 Mimic env; fixed-base W2a passes, Lightwheel-kitchen W2b not passed |
| 3 | Safety filter (CBF/shielding) | Not started |
| 4 | Continual learning + world model | Not started |

Interface layer (`LocoCommand` / `ArmCommand` / `BodyCommand` messages, `PolicyBackend` in `common/cerberus_policies/`): `docs/interfaces.md`.
Full audit: `docs/reports/status_report_2026-11-06.md`.

**Honest claims:** locomotion uses a simulator-provided, noisy height scan (235-D observation: 48 proprioceptive/command + 187 scan cells); an estimated-map variant is a planned ablation. The flat policy is blind (48-D). Neither policy is claimed robust: the candidate failed the Phase 0.5 gate, and the report records the cause.

## Borrowed vs novel

Borrowed, not invented: the locomotion recipe (Isaac Lab PPO, Rudin et al. 2022), the Go2+ARX5 combination (LeggedManip_Lab,
ODYSSEY precedent), the scene libraries (GRScenes, Lightwheel/RoboCasa via Arena), and the manipulation and perception
algorithms. The contribution is the integration (RL locomotion, IL manipulation, a safety filter and continual learning on one
platform in a household setting, as far as we can tell not published elsewhere) plus evaluation artifacts: a push-recovery
robustness curve, an adversarial vulnerability report (FAIL at 0.568× the trained push range,
`docs/reports/phase05_adversarial_report.md`), and a safety-filter ablation (planned).

## Supported backends

Each backend has a card and a support level; we do not train everything.

| Level | Meaning | Evidence required |
|---|---|---|
| L0 | Documented | Backend card only, no code |
| L1 | Integrated | Adapter exists and passes contract tests |
| L2 | Evaluated | Run on our scenes or shared evals (released weights or no training); numbers recorded |
| L3 | Trained by us | Trained and evaluated by us; result recorded in a report |

Levels are cumulative: L2 and L3 also need the L1 evidence (an adapter plus a passing contract test).
A backend with training numbers but no adapter stays at L0.

Backends are **modular** (consume a map or other module output) or **fused** (raw sensor streams, encoder trained inside the
policy, e.g. JEPLO, DAWN, Omni-Perception); both plug in at the same boundary.

Current backends, levels and targets: [`docs/backend_support.md`](docs/backend_support.md) (generated from
`common/cerberus_policies/cards/`; interfaces in [`docs/interfaces.md`](docs/interfaces.md)).

## Requirements

Isaac Sim needs an RT-core GPU (**A100/H100 are unsupported**), at least 16 GB VRAM and 32 GB RAM, Ubuntu 22.04/24.04
(22.04 is deprecated by NVIDIA), Docker with the NVIDIA Container Toolkit, and a compliant driver (580.95.05+ or
exactly 595.58.03; the 595 line shipped builds that crash at startup). Budget 200 GB of disk. Check any machine with:

```bash
python3 scripts/host/host_doctor.py --env-file .env
```

Sources, the evidence behind the driver rule, and what our own runs verified: [`docs/host_contract.md`](docs/host_contract.md).

## Run on your own hardware or any cloud

```bash
scripts/host/bootstrap_host.sh --data-dir ~/cerberus-data --env-file .env   # image, scene, checkpoint
scripts/host/run_session.sh --scene MV7J6NIKTKJZ2AABAAAAADQ8_usd            # stand, demo, nav, replay
```

Two routes to a compliant machine (your own workstation, an AWS worked example) and the Hyperstack plain-SSH
route are in [`docs/dev_machine.md`](docs/dev_machine.md). The provider wrappers in `scripts/host/hyperstack_*.sh`
enforce a 1.50 USD/h price cap, a 3.5 h wall clock (a systemd kill timer armed before the instance exists), at most
four creations and one live instance, and they only touch instances they created.

## Key docs

- `docs/cerberus_project_context.md`: motivation, mission, phases, open decisions
- `docs/platform_config.md`, `docs/interfaces.md`: platform and embodiment selection, the three command boundaries
- `docs/project_structure.md`: repo layout and conventions
- `docs/interfaces.md`, `docs/backend_support.md`: the three command boundaries and per-backend support levels
- `docs/modular_stack_options.md`: locomotion / manipulation / whole-body options and the three boundaries
- `docs/worlds.md`, `docs/arena_integration_log.md`: scene sources and the Arena gate log
- `docs/isaac_lab_workflow.md`, `docs/artifact_storage.md`: local/remote split and permanent artifact storage
- `docs/sensor_setup.md`, `docs/slam_design.md`, `docs/worlds_integration_spec.md`, `docs/adversarial_gate_method.md`: rigs, SLAM, scenes, the robustness gate
- `docs/archive.md`: what was removed, which tag holds it, how to restore it

## Showcase

> Superseded: ray directions were wrong in Lab 3.0 (quaternion order); not comparable to current runs; re-run pending.

What the stack can show today, what each clip is (physics or kinematic, policy or scripted) and what is still

missing: `docs/showcase.md`. Kit launch reliability on the current host class, with numbers and the relaunch rule:
`docs/reports/kit_reliability.md`.

## Git workflow

- Work that needs a GPU host runs on a short-lived branch cut from a fresh `origin/main` clone, so the host never drifts from `main`.
- Start every session with `git fetch && git pull --ff-only`; stop and report if it cannot fast-forward.
- Each commit passes `pixi run pytest -q`, `pixi run lint` and the backend-table freshness check.
- Never force-push, never rewrite history.

## Quick start

```bash
pixi run lint     # ruff
pixi run test     # pytest (no Isaac needed; Isaac-only tests skip locally)
pixi run build    # colcon build --symlink-install
```
