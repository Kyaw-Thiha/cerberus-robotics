# Locomotion v2 GPU box runbook (Box A smoke, Box B train/eval)

Status: **UNTESTED IN SIMULATOR; NOT RUN.** The simulator-facing code exists (task leg2), but no command below
was executed on a GPU in this CPU-only session. Decision context and the fixed gate:
`docs/locomotion_v2_recipe.md` §4 and `policy/locomotion/eval/arm_motion_stability_spec.{py,yaml}`.

New v2 scripts referenced below:
- `policy/locomotion/tasks/arm_aware_v2/env_cfg.py` — task `Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-v2`
  (+ `...-Play-v2`), registered via `policy/locomotion/core/platforms/registry.py`;
- `policy/locomotion/tasks/arm_aware_v2/train_v2.py` — training/smoke/throughput entry point;
- `policy/locomotion/tasks/arm_aware_v2/gpu_contact_check.py` — pose-set generation with the contact hook;
- `policy/locomotion/eval/arm_motion_stability_eval.py` — stability eval runner + gate verdict.

The existing launch wrappers this runbook uses are:
- `scripts/host/vm_container.sh` — starts the `v6-ga` image with repo/data/cache mounts
  (usage comment lines 1-9; `CERBERUS_GPUS`, `CERBERUS_CACHE_SUFFIX` lines 15-25; image line 11);
- `scripts/host/kit_retry.sh` — retries the ~1-in-3 Kit startup SIGSEGV (wraps `scripts/host/kit_retry.py`);
- `scripts/host/train_arm_retrain.sh` — artifact-based relaunch loop around the v1/v0
  `policy/locomotion/train.py` (usage lines 9-13; loop lines 47-73; exact train command lines 65-69);
- existing evals: `policy/locomotion/eval/push_recovery_eval.py` and `scripts/host/s12b_ppo_finalize.sh`
  (push-recovery sweep commands at `scripts/host/s12b_ppo_finalize.sh:56-62`;
  reproduce block at `docs/reports/phase0_ga_parity.md:98-114`).

## 0. Laptop preconditions (CPU, before paying for a box)

```bash
cd /home/kevin/Documents/Projects/cerberus-s18-leg
PY=/home/kevin/Documents/Projects/cerberus-robotics/.pixi/envs/default/bin/python
$PY -m pytest policy/locomotion/tasks/arm_aware_v2 policy/locomotion/eval/tests/test_arm_eval_core.py policy/locomotion/eval/tests/test_arm_motion_stability_spec.py -q
$PY -m ruff check policy/locomotion/tasks/arm_aware_v2 policy/locomotion/eval/arm_eval_core.py policy/locomotion/eval/arm_motion_stability_eval.py policy/locomotion/eval/arm_motion_stability_spec.py
# optional reachable-set artifact (contact hook is GPU-side; null hook records contact_check: NOT RUN)
$PY policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py \
    --config policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml \
    --out-dir outputs/arm_aware_v2/reachable_pose_set
```

## 1. Box provisioning and host checks

Use the existing provisioner; the exact VM create / SSH / delete commands are documented in
`docs/dev_machine.md` §3 (`scripts/host/hyperstack_up.sh`, `scripts/host/hyperstack_status.sh`,
`scripts/host/hyperstack_ssh.sh`, `scripts/host/hyperstack_down.sh`), and the driver/provisioning caveats are
in `docs/gpu_validation_s17.md` §"Provisioning note". If a provisioning argument is not known here:
`FILL FROM docs/dev_machine.md §3`.

On the VM, from the repo checkout (exact host bootstrap command from `docs/dev_machine.md:109`):

```bash
python3 scripts/host/host_doctor.py --env-file .env --json doctor.json
scripts/host/bootstrap_host.sh --data-dir /workspace/cerberus-data --env-file .env
```

Check the image stack before spending GPU minutes (exact existing stack check shape:
`scripts/host/run_stack_check.sh:88-100`; its exact `--platform go2_arx5` variant is
`FILL FROM docs/reports/arm_bringup.md:6-15` and `policy/locomotion/core/platforms/go2_arx5/platform.py:16-32`):

```bash
# same env-report command as scripts/host/run_stack_check.sh:54-58 (PY from scripts/host/session_lib.sh:25-28)
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && /workspace/isaaclab/_isaac_sim/python.sh scripts/env_report.py --output outputs/env_report.json'
```

(The env report is a stack probe, not a training command; v2 registration is
`policy/locomotion/tasks/arm_aware_v2/register.py`, triggered by importing `policy.locomotion` as usual.)

## 2. Box A — smoke (small env count, few updates)

All commands run from the repo root inside the v6-ga container. `P="/workspace/isaaclab/isaaclab.sh -p"`.
The existing container launcher wrapper is `scripts/host/vm_container.sh` (usage lines 1-9; GPU/cache env vars
lines 15-25; image line 11). Isaac Lab 3.0 has no `--enable_cameras` CLI flag on this image; the new v2 scripts
set `enable_cameras=True` on their parsed args themselves (same workaround as
`policy/locomotion/eval/push_recovery_eval.py:126-129`).

### 2.1 Generate the reachable pose set WITH the contact check hook (before any v2 env creation)

The v2 env reads `reachable_pose_set.npz_path` from the YAML
(`policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`, currently
`outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz`). Generate it with the GPU contact hook:

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && /workspace/isaaclab/isaaclab.sh -p policy/locomotion/tasks/arm_aware_v2/gpu_contact_check.py --config policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml --out-dir outputs/arm_aware_v2/reachable_pose_set --headless'
```

This runs `reachable_pose_set.build_reachable_pose_set` with a callable `contact_check(q_batch)` built from the
Play env's `contact_forces` sensor (rejects arm-link contact force > 1.0 N, threshold from YAML). The manifest
written next to the npz must report `"contact_check": "RUN"` and the kept counts. A CPU-only local preview (no
contact hook; manifest `contact_check: NOT RUN`) is also available:

```bash
PY=/home/kevin/Documents/Projects/cerberus-robotics/.pixi/envs/default/bin/python
$PY policy/locomotion/tasks/arm_aware_v2/reachable_pose_set.py \
  --config policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml \
  --out-dir outputs/arm_aware_v2/reachable_pose_set
```

### 2.2 Env-creation smoke: 16 envs for 200 steps

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && /workspace/isaaclab/isaaclab.sh -p policy/locomotion/tasks/arm_aware_v2/train_v2.py --task Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-v2 --num_envs 16 --smoke_steps 200 --seed 42 --headless'
```

`train_v2.py` creates the registered v2 env, steps zero policy actions for 200 env steps through
`RslRlVecEnvWrapper`, and prints `obs_shape`/`action_shape`. Pass conditions (check the log, not just exit 0 —
Kit exits 0 after a loader crash):
- task resolves to `policy.locomotion.tasks.arm_aware_v2.env_cfg:UnitreeGo2Arx5ArmAwareFlatCerberusEnvCfg`
  (Play entry point would be `..._PLAY`);
- policy observation width is **1260** (= 252 per frame × 5 history: v1 235 + arm pos 6 + arm vel 6 + DCPC 5)
  and policy action width is **12** (leg joints; the internal arm action is appended by
  `env_runtime.ArmAwareGo2Arx5Env`);
- the reachable pose set npz exists (if not, the reset event raises `FileNotFoundError` naming the expected path);
- no `assert`, `Traceback`, shape mismatch, or NaN in the log.

### 2.3 Throughput measurement (first 5-minute window)

The window length is `runbook.measure_throughput_minutes` (5) in the YAML; during real training `train_v2.py`
writes `env_steps_per_second` to `training.throughput_json` as soon as the first window elapses. For a
standalone Box A probe without full training:

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && /workspace/isaaclab/isaaclab.sh -p policy/locomotion/tasks/arm_aware_v2/train_v2.py --task Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-v2 --num_envs 4096 --throughput_probe_s 300 --throughput_json outputs/arm_aware_v2/throughput.json --headless'
```

The JSON (written atomically, `label: "MEASURED"`) has `env_steps_per_second`; project it with the prepared pure
script:

```bash
python3 policy/locomotion/tasks/arm_aware_v2/throughput_projection.py \
  --sps "$(python3 -c 'import json; print(json.load(open("outputs/arm_aware_v2/throughput.json"))["env_steps_per_second"])')" \
  --total-steps 294912000 --cap-hours 6.0 --setup-hours 0.3 --eval-hours 0.5
```

Record the measured `sps` and `steps_that_fit`; use `--max_iterations` = `steps_that_fit // (4096*24)` below if it
is below 3000. Existing wrapper `scripts/host/train_arm_retrain.sh` is only for `policy/locomotion/train.py`
(v1/v0); the v2 entry point is the standalone `train_v2.py` above.

## 3. Box B — train and evaluate the v2 policy

### 3.1 Train

```bash
# target: 3000 updates * 24 steps * 4096 envs = 294,912,000 env steps (or <UPDATES_THAT_FIT> from §2.3)
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && /workspace/isaaclab/isaaclab.sh -p policy/locomotion/tasks/arm_aware_v2/train_v2.py --task Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-v2 --num_envs 4096 --max_iterations <UPDATES_THAT_FIT> --seed 42 --run_name s18_arm_aware_v2 --throughput_json outputs/arm_aware_v2/throughput.json --headless'
```

`train_v2.py` reads every number from `configs/arm_aware_v2.yaml` (4096 envs, 24 steps, 3000 iters, 512/256/128 ELU,
init std 1.0). **Learning-rate schedule note (documented, not silent):** rsl-rl 5.5.1 PPO supports only
`adaptive`/`fixed` (upstream docs/source), so `lr_initial=3e-4` is used with `schedule=fixed`; the requested linear
decay to `lr_final=1e-6` is written to `params/train_v2_note.txt` as **NOT APPLIED**. The throughput JSON is
written automatically at the first >=5-minute window; checkpoints land under
`policy/locomotion/checkpoints/arm_aware_v2/<timestamp>_s18_arm_aware_v2/model_<iter>.pt` (0-based iterations, as in
`scripts/host/train_arm_retrain.sh:38-45`).

### 3.2 Eval (same-eval baseline + v2 + arm-blind v1 + joint-target interface)

First produce the required baseline JSON (it is **required**; the runner refuses without it). It must come from a
Phase 0 arm-stowed run on the SAME eval protocol; the minimum schema is documented in
`policy/locomotion/eval/arm_motion_stability_spec.yaml`:

```json
{
  "eval_protocol": "arm_motion_stability_v2",
  "velocity_tracking_error": <PHASE0_ARM_STOWED_VELOCITY_ERROR>,
  "push_recovery_curve": {"0N@levelflat": <value>, "...": <value>},
  "arm_stowed_v1": {"no_fall_rate": <value>, "velocity_tracking_error": <value>, "env_episodes": <int>}
}
```

The push-recovery curve is produced by the existing sweep, never rewritten here (`policy/locomotion/eval/push_recovery_eval.py`;
same grid as `docs/reports/phase0_ga_parity.md:98-114`):

```bash
P="/workspace/isaaclab/isaaclab.sh -p"
$P policy/locomotion/eval/push_recovery_eval.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2 \
    --checkpoint <V2_CKPT.pt> --headless \
    --magnitudes 0,40,80,120,160,200 --trials_per_cell 100 \
    --output outputs/arm_aware_v2/eval/v2_push_recovery.csv

$P policy/locomotion/eval/push_recovery_eval.py \
    --task Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2 \
    --checkpoint <V1_ARM_STOWED_CKPT.pt> --headless \
    --magnitudes 0,40,80,120,160,200 --trials_per_cell 100 \
    --output outputs/arm_aware_v2/eval/phase0_push_recovery.csv
```

Joint-target-interface variant (arm joint targets + base velocity, >= 256 env-episodes; the runner rejects fewer):

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && /workspace/isaaclab/isaaclab.sh -p policy/locomotion/eval/arm_motion_stability_eval.py --task Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2 --checkpoint <V2_CKPT.pt> --policy-mode v2 --joint-target-interface --num-episodes 256 --baseline-json outputs/arm_aware_v2/baseline.json --eval-protocol arm_motion_stability_v2 --seed 42 --output outputs/arm_aware_v2/eval/v2_joint_target_interface.json --headless'
```

Main v2 eval (4096 env-episodes; random arm motion from the pose-set events every 3-6 s; random velocity commands
inside `configs/capabilities/jeplo_adapted.yaml`; feeds `verdict()`):

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && /workspace/isaaclab/isaaclab.sh -p policy/locomotion/eval/arm_motion_stability_eval.py --task Isaac-Velocity-Flat-Unitree-Go2-Arx5-ArmAware-Cerberus-Play-v2 --checkpoint <V2_CKPT.pt> --policy-mode v2 --num-episodes 4096 --capability-config configs/capabilities/jeplo_adapted.yaml --baseline-json outputs/arm_aware_v2/baseline.json --eval-protocol arm_motion_stability_v2 --push-recovery-csv outputs/arm_aware_v2/eval/v2_push_recovery.csv --joint-target-json outputs/arm_aware_v2/eval/v2_joint_target_interface.json --arm-stowed-json <V1_ARM_STOWED_EVAL_JSON> --output outputs/arm_aware_v2/eval/v2_arm_motion.json --headless'
```

For the arm-blind v1 comparison under the same random arm motion, run the same runner with
`--policy-mode v1 --checkpoint <V1_ARM_STOWED_CKPT.pt>` (this strips the 17-D arm observation block and its
history, keeping the v1 235-D contract while the arm event/controller still moves); pass that output as
`--arm-stowed-json`. The output JSON has `no_fall`, `velocity_tracking_error`, `push_recovery_hook` (exact reuse
command), `push_recovery_curve` (from the CSV if supplied), `joint_target_interface`, and `verdict` with
`adversarial_gate: "NOT RUN"`. `verdict()` raises if the baseline lacks required fields or has a different
`eval_protocol` — that is the anti-gate-moving rule.

### 3.3 One-retry rule

After a failed gate, **exactly one** retry is allowed, with **one** documented change — choose ONE, never both:

1. **longer schedule**: re-run the same command with a larger `--iterations` (only if the box cap and the
   throughput projection allow it), **or**
2. **tilt term**: set `base_tilt_tolerance.enabled: true` in
   `policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml` and its `weight` from the config
   (currently `0.0`, `tolerance_rad: 0.25`), and re-run.

Record which one was changed (config diff + new run name) in the run note. If the retry still fails the gate:

```text
FAIL BRANCH — label "arm-blind base":
  ship/report the arm-stowed v1 (arm-blind) policy as "arm-blind base";
  do NOT claim a learned arm-aware v2 policy passed the gate.
```

### 3.4 Honest result labels

Report every number with MEASURED / INFERRED / NOT RUN and its setting (sim, harness, scripted vs learned).
The adversarial gate is **NOT RUN** (label it exactly). Do not present a v1 connection smoke as a v2 result.
