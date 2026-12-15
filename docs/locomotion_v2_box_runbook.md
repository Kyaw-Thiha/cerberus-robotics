# Locomotion v2 GPU box runbook (Box A smoke, Box B train/eval)

Status: **CPU-prep only, NOT RUN.** No command below was executed on a GPU by session 18 track T1.
Where a v2-specific wrapper does not exist yet, the line says `FILL FROM <path>` instead of inventing syntax.
Decision context and the fixed gate: `docs/locomotion_v2_recipe.md` §4 and
`policy/locomotion/eval/arm_motion_stability_spec.{py,yaml}`.

The existing launch wrappers this runbook uses are:
- `scripts/host/vm_container.sh` — starts the `v6-ga` image with repo/data/cache mounts
  (usage comment lines 1-9; `CERBERUS_GPUS`, `CERBERUS_CACHE_SUFFIX` lines 15-25; image line 11);
- `scripts/host/kit_retry.sh` — retries the ~1-in-3 Kit startup SIGSEGV (wraps `scripts/host/kit_retry.py`);
- `scripts/host/train_arm_retrain.sh` — artifact-based relaunch loop around
  `policy/locomotion/train.py` (usage lines 9-13; loop lines 47-73; exact train command lines 65-69);
- existing evals: `policy/locomotion/eval/push_recovery_eval.py` and `scripts/host/s12b_ppo_finalize.sh`
  (push-recovery sweep commands at `scripts/host/s12b_ppo_finalize.sh:56-62`;
  reproduce block at `docs/reports/phase0_ga_parity.md:98-114`).

## 0. Laptop preconditions (CPU, before paying for a box)

```bash
cd /home/kevin/Documents/Projects/cerberus-s18-leg
PY=/home/kevin/Documents/Projects/cerberus-robotics/.pixi/envs/default/bin/python
$PY -m pytest policy/locomotion/tasks/arm_aware_v2 policy/locomotion/eval/tests/test_arm_motion_stability_spec.py -q
$PY -m ruff check policy/locomotion/tasks/arm_aware_v2 policy/locomotion/eval/arm_motion_stability_spec.py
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

(The env report is a stack probe, not a training command; for v2 environment registration use
`FILL FROM docs/locomotion_v2_recipe.md §4` — no v2 task entry point is committed by the CPU-prep task.)

## 2. Box A — smoke (small env count, few updates)

### 2.1 Fused-body v1 contract smoke (existing task; catches the known fused-body pitfalls)

This is the exact existing smoke command shape from `scripts/host/s12b_b3_try.sh:13-18` and the existing
`train_arm_retrain.sh` wrapper (`scripts/host/train_arm_retrain.sh:65-69`). `CERBERUS_ARM_EVENTS=0` is the
documented workaround for the torch-index assert in the arm offset event
(`scripts/host/s12b_b3_try.sh:19-20`; `outputs/s12_status/b.md:75-88`; `go2_arx5/env_cfg.py:86-91`).
`CERBERUS_PAYLOAD_EVENTS=0` disables the extra payload draw if needed (`go2_arx5/env_cfg.py:99-107`).

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export REPO_ROOT=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab TERM=xterm PYTHONPATH=/workspace/cerberus CERBERUS_ON_POD=1 CERBERUS_STARTED_MARKER="Learning iteration" PYTHONUNBUFFERED=1 CERBERUS_ARM_EVENTS=0 CERBERUS_PAYLOAD_EVENTS=0 && bash scripts/host/train_arm_retrain.sh --platform go2_arx5 --iterations 3 --envs 64 --seed 42 --run-name s18_v2_smoke'
```

Verify the **artifact**, not the exit code (Kit exits 0 after a loader crash — `NOTES.md` "Session 17"
and `scripts/host/train_arm_retrain.sh:2-7`):

```bash
find policy/locomotion/checkpoints -path '*_s18_v2_smoke/*' -name 'model_*.pt' -size +0 -print
```

Pass: a non-empty `model_*.pt` in the timestamped run dir and a `Mean reward`/`Learning iteration` line in the
log with no `assert`/`Traceback`/`shape mismatch`.

### 2.2 Arm-aware v2 smoke (obs width 1260 = 252 × 5, arm block 17, 12-D leg action)

The v2 task/env registration and agent config (4096/24/3000, lr 3e-4→1e-6, history 5, MLP 512/256/128 ELU)
are defined by `policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`; the v2 env/agent module
entry point is **not committed by this CPU-prep task**:

```text
FILL FROM docs/locomotion_v2_recipe.md §4 + policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml
```

Until that wiring exists, run the same wrapper shape with the v2 task once wired (do not claim the v1 smoke
above as a v2 GPU result):

```bash
# FILL FROM docs/locomotion_v2_recipe.md §4 for the --task / --config v2 names.
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export REPO_ROOT=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab TERM=xterm PYTHONPATH=/workspace/cerberus CERBERUS_ON_POD=1 CERBERUS_STARTED_MARKER="Learning iteration" PYTHONUNBUFFERED=1 CERBERUS_ARM_EVENTS=0 && bash scripts/host/train_arm_retrain.sh --platform go2_arx5 --iterations 3 --envs 64 --seed 42 --run-name s18_v2_arm_aware_smoke'
```

Smoke checks the GPU run must print/assert (from `docs/locomotion_v2_recipe.md` §4):
- 12-D leg-only action layout; arm joint names resolved **by name**, not position
  (`common/cerberus_description/go2_arx5_spec.py:36`; `go2_arx5/env_cfg.py:41-83`);
- observation width 1260 with the 17-D arm block appended per frame (6 arm joint pos + 6 arm joint vel + 5 DCPC)
  and history newest-first;
- one checkpoint written, reward curve present, no NaN/assert;
- `CERBERUS_ARM_EVENTS` status logged (0 or the fixed name-resolved event).

### 2.3 Throughput probe (5 minutes) and schedule fit

Measure `env_steps_per_second` during a ~5-minute run of the v2 task (same wrapper; the exact v2 run name is
`FILL FROM policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml:runbook`). Then project with the
prepared pure script (`measure_throughput_minutes: 5` and `box_b_cap_hours: 6.0` from the config):

```bash
# on the laptop: $PY = /home/kevin/Documents/Projects/cerberus-robotics/.pixi/envs/default/bin/python
# on the box: python3 (this module is pure python; no Isaac import)
python3 policy/locomotion/tasks/arm_aware_v2/throughput_projection.py \
    --sps <MEASURED_SPS> --total-steps 294912000 --cap-hours 6.0 --setup-hours 0.3 --eval-hours 0.5
```

Record the measured `sps` and the `steps_that_fit` in the run note; if `steps_that_fit` is below the full
`294,912,000` env steps, shorten the schedule via the box command (`--iterations` = `steps_that_fit //
(4096*24)`, path `FILL FROM docs/...` if the v2 preset does not expose it).

## 3. Box B — train and evaluate the v2 policy

### 3.1 Train

Use the existing `train_arm_retrain.sh` wrapper with the v2 config (same wrapper command pattern as
`scripts/host/s12b_ppo.sh:24-30`, but the v2 env/agent entry point is
`FILL FROM docs/locomotion_v2_recipe.md §4 + policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml`):

```bash
# Target schedule: 3000 updates * 24 steps * 4096 envs = 294,912,000 env steps
# (or the shortened iterations from §2.3 that fit the 6.0 h box cap).
# v2 task/config wiring: FILL FROM docs/locomotion_v2_recipe.md §4 (do not invent --task value here).
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh \
  'cd /workspace/cerberus && export REPO_ROOT=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab TERM=xterm PYTHONPATH=/workspace/cerberus CERBERUS_ON_POD=1 CERBERUS_STARTED_MARKER="Learning iteration" PYTHONUNBUFFERED=1 CERBERUS_ARM_EVENTS=0 && bash scripts/host/train_arm_retrain.sh --platform go2_arx5 --iterations <UPDATES_THAT_FIT> --envs 4096 --seed 42 --run-name s18_arm_aware_v2'
```

The wrapper's own artifact marker is `model_<ITERATIONS>.pt` or `model_<ITERATIONS-1>.pt` in
`policy/locomotion/checkpoints/.../*_<run-name>/` (`scripts/host/train_arm_retrain.sh:38-45`).
If the throughput probe or a crash leaves you short of the cap, stop and use the shortened iterations from §2.3;
do not silently exceed `box_b_cap_hours: 6.0`.

### 3.2 Eval (same-eval baseline + v2 + arm-blind v1 + joint-target interface)

Run the eval pieces on the SAME eval protocol id (`arm_motion_stability_spec.yaml` criterion (b) refuses a
different protocol). The push-recovery curve command shape is the existing one
(`docs/reports/phase0_ga_parity.md:98-114`; `scripts/host/s12b_ppo_finalize.sh:56-62`):

```bash
P="/workspace/isaaclab/isaaclab.sh -p"
# (a)-(c) push-recovery sweep for v2 (and the same sweep for the Phase 0 arm-stowed v1 baseline on the same grid)
$P policy/locomotion/eval/push_recovery_eval.py \
    --platform go2_arx5 --terrain rough --checkpoint <V2_CKPT.pt> --headless \
    --magnitudes 0,40,80,120,160,200 --terrain_levels 0,4,8 --trials_per_cell 100 \
    --output <report>/v2_push_recovery.csv

$P policy/locomotion/eval/push_recovery_eval.py \
    --platform go2_arx5 --terrain rough --checkpoint <V1_ARM_STOWED_CKPT.pt> --headless \
    --magnitudes 0,40,80,120,160,200 --terrain_levels 0,4,8 --trials_per_cell 100 \
    --output <report>/phase0_push_recovery.csv
```

Contract check before trusting the sweep: pass `--contract_reference <v2_run_dir>` on the v2 eval
(flag exists in `policy/locomotion/eval/push_recovery_eval.py:104-112`;
reproduce block `docs/reports/phase0_ga_parity.md:104`). For the arm-motion stability eval (random arm motion,
4096 env-episodes no-fall, velocity-tracking error, arm-blind v1 comparison, 256-episode joint-target interface),
the harness script is **not committed by this CPU-prep task**:

```text
FILL FROM policy/locomotion/eval/arm_motion_stability_spec.py + policy/locomotion/eval/arm_motion_stability_spec.yaml
```

Gate verdict (CPU python; no sim needed once `measured.json` + `baseline.json` exist):

```python
from policy.locomotion.eval.arm_motion_stability_spec import verdict, load_spec
out = verdict(measured, baseline, spec=load_spec())
print(out["pass"], out["criteria"], out["adversarial_gate"])   # adversarial_gate is always "NOT RUN"
```

`verdict` RAISES if `baseline` lacks `eval_protocol`, `velocity_tracking_error`, or `push_recovery_curve`, or if
`eval_protocol` differs from `measured` — that is the anti-gate-moving rule.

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
The adversarial gate is **NOT RUN** (label it exactly). Do not present the v1 smoke in §2.1 as a v2 result.
