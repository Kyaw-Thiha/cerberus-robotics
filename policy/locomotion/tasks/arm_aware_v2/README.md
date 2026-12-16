# arm_aware_v2 — shared JEPLO-route helpers vs WITHDRAWN blind-PPO fallback

Round-3 clarification (session 18). This directory contains **two kinds of files**:

1. **Shared pure parts** reused by the primary JEPLO Lab 3.0 route
   (`policy/locomotion/plugins/jeplo_lab3/**`, core layout `policy/locomotion/jeplo_layout/**`).
2. The **WITHDRAWN blind-PPO fallback**: *"blind, arm-aware, not JEPLO"*. It is kept on disk
   for history / possible fallback but **must not be started or treated as the primary route**
   without Kevin's explicit agreement (see rule at the bottom). Nothing here was deleted.

The route decision and its history are in `docs/locomotion_v2_recipe.md` (§4) and the JEPLO
Lab 3.0 port docs under `docs/jeplo_lab3_port/`.

## Shared pure parts (reused by the JEPLO route; do not remove)

These files are non-JEPLO pure helpers (numpy/python or torch helper modules with lazy imports)
consumed by the JEPLO plugin env/eval/train port:

| file | role | consumed by JEPLO route |
|---|---|---|
| `arm_kinematics.py` | ARX5 FK + geometric Jacobian, joint limits by name | `reachable_pose_set.py`, `torch_ops.py`; reference for the arm-aware env DCPC/IK |
| `dcpc.py` | 5-D DCPC arm-to-base message `[goal-cur(3), norm, manipulability]` | `reachable_pose_set`/tests, mirror of the env's DCPC block |
| `rewards.py` | HIT graded manipulability penalty + optional tilt penalty (pure numpy reference; form INFERRED) | weights/constants consumed via config; torch mirror in `torch_ops.py`/`env_terms.py` |
| `reachable_pose_set.py` | reachable arm pose-set sampler (`npz` + manifest) | `plugins/jeplo_lab3/env/tasks/go2_loco_arm_aware.py` goal events and box setup |
| `torch_ops.py` | torch FK/Jacobian/DCPC/manipulability/IK/quaternion helpers | `plugins/jeplo_lab3/env/tasks/go2_loco_arm_aware.py` (arm obs, DCPC, IK, reward) |
| `config.py` + `configs/arm_aware_v2.yaml` | config loader / constants (action arms/IK scale, observation arm scales, rewards, reachable-pose-set paths) | `plugins/jeplo_lab3/env/tasks/go2_loco_arm_aware.py` (uses the action/obs/reward/reachable blocks; note `validate_config` still carries the fallback training-schedule checks) |
| `throughput_logging.py` | first-window env-steps/s JSON logger (schema `cerberus.arm_aware_v2.throughput/1`) | `plugins/jeplo_lab3/rl/train_jeplo_lab3.py`, `rl/runner.py`, eval helpers |
| `throughput_projection.py` | wall-clock projection / schedule shortening from throughput JSON | runbook/eval consumption of throughput JSON |
| `gpu_contact_check.py` | GPU-only reachable-pose-set generator with contact-rejection hook | generates the `outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz` consumed by the JEPLO arm-aware env |
| `env_terms.py` | manager-term helpers; the JEPLO route reuses `ensure_arm_goal_buffers` + `resample_arm_goal` (goal npz sampling/FK) | `plugins/jeplo_lab3/env/tasks/go2_loco_arm_aware.py` |

Shared tests that protect those parts (pure/CPU) live in `tests/` and stay:
`test_arm_kinematics.py`, `test_dcpc.py`, `test_rewards.py`, `test_reachable_pose_set.py`,
`test_torch_ops.py`, `test_throughput_projection.py`, `test_arm_aware_v2_config.py` (also covers
the YAML blocks). `test_v2_wiring.py` covers the fallback wiring but also pure config/throughput;
do not delete it while the files remain.

## WITHDRAWN blind-PPO fallback — "blind, arm-aware, not JEPLO"

These files are the Path B RSL-RL PPO recipe for a 252-D × 5-history blind arm-aware policy
(`docs/locomotion_v2_recipe.md` §3–4; **not the JEPLO perceptive CTS route**). They are
**WITHDRAWN as the primary route**: the JEPLO Lab 3.0 port is the primary path now. Do not
launch, claim as JEPLO, or run these jobs without Kevin's agreement.

| file | status |
|---|---|
| `env_cfg.py` | WITHDRAWN blind-PPO fallback (235-D v1 + 17-D arm × history 5 = 1260-D ManagerBasedRLEnv cfg) |
| `env_runtime.py` | WITHDRAWN blind-PPO fallback env subclass (`ArmAwareGo2Arx5Env`, 12-D leg action + internal arm) |
| `agent_cfg.py` | WITHDRAWN blind-PPO fallback RSL-RL PPO runner cfg |
| `register.py` | WITHDRAWN blind-PPO fallback task registration (`Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-v2` / `...Play-v2`) |
| `train_v2.py` | WITHDRAWN blind-PPO fallback training entry |
| `env_terms.py` (remainder) | The observation/reward term functions (`arm_joint_pos_obs`, `arm_joint_vel_obs`, `arm_dcpc_obs`, `manipulability_penalty_reward`, `base_tilt_penalty_reward`) are the fallback env's Manager terms; only `ensure_arm_goal_buffers` / `resample_arm_goal` are reused by the JEPLO route. |
| `configs/arm_aware_v2.yaml` (fallback blocks) | Shared config file: its `training` / `runbook` / `eval` blocks describe the withdrawn blind-PPO schedule (4096/24/3000, 1260-D). The JEPLO route reads the action/observation/rewards/reachable blocks and its own `plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml`; do not use `train_v2.py` from this directory for JEPLO training. |
| `tests/test_v2_wiring.py` (fallback wiring assertions) | Keeps CPU coverage of the fallback files while they remain; not a claim that the fallback is active. |

The JEPLO route's own equivalent lives under `policy/locomotion/plugins/jeplo_lab3/`:
`env/tasks/go2_loco_env.py`, `env/tasks/go2_loco_arm_aware.py`, `rl/train_jeplo_lab3.py`,
`rl/eval/eval_jeplo_lab3.py`, `rl/eval/measure_capability.py`, `rl/export_untrained_v2.py`.

## Rule for starting the fallback

- **The fallback starts only after Kevin agrees.** No agent, script, runbook, or automatic
  retry may launch `train_v2.py` / the fallback tasks or present a fallback checkpoint as a
  successful JEPLO arm-aware policy without Kevin's explicit go-ahead.
- Default: keep the JEPLO port as the primary route, keep the fallback files unchanged and
  unlaunched, and do not delete them.
- If Kevin agrees to activate the fallback, record the decision (date, scope, reason) in
  `docs/locomotion_v2_recipe.md` / status notes and label every result as "blind, arm-aware,
  not JEPLO" (and the failure branch label "arm-blind base" per the recipe).
