# Box G runbook — one L40S box, IL training/evals + probes + drawer chain

Status: **CPU-tested scripts; UNTESTED IN SIMULATOR / NOT RUN** (nothing here ran on a GPU).
Everything runs on ONE L40S VM host with the shared container image; container paths are
`/workspace/cerberus` (repo) and `/workspace/cerberus-data` (DATA). All scripts take
`--dry-run`/`--help` and never print secrets. Results upload to R2 under `s19/box_g/`.

## 0. Bootstrap (operator laptop → VM host)

```bash
# Laptop: package the exact commit + assets to R2 (same helper as Box A/B); verify the remote.
cd /home/kevin/Documents/Projects/cerberus-robotics
git rev-parse HEAD                                  # FULL_SHA to package
scripts/box_a/package_code.sh --commit "$(git rev-parse HEAD)"

# VM host (ubuntu): copy helpers and the four R2 variables (mode 600, never .env on the box)
VM_IP=<floating IP>; KEY="$HOME/.ssh/s18q-key"
scp -i "$KEY" -o IdentitiesOnly=yes scripts/box_a/r2_transfer.py scripts/box_a/bootstrap_box.sh \
  "ubuntu@$VM_IP:cerberus-tools/"
umask 077
ssh -i "$KEY" -o IdentitiesOnly=yes "ubuntu@$VM_IP" 'umask 077; cat > ~/.r2env' \
  < <(grep -E '^R2_(ACCOUNT_ID|ACCESS_KEY_ID|SECRET_ACCESS_KEY|BUCKET)=' .env)

# VM host: boot from the R2 package (fetches assets; repo -> ~/cerberus-robotics, data -> ~/cerberus-data)
source ~/.r2env
python3 ~/cerberus-tools/bootstrap_box.sh --commit <FULL_SHA> --box a \
  --repo-dir ~/cerberus-robotics --data-dir ~/cerberus-data
# (Do NOT use --box b; Box G does not need Box A's reachable-pose-set fetch.)

# VM host: persistent env + GPU protocol
export CERBERUS_HOST_REPO=$HOME/cerberus-robotics CERBERUS_HOST_DATA=$HOME/cerberus-data
export CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-g CERBERUS_STARTUP_WINDOW_S=1500
export PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps
export ISAACLAB_PATH=/workspace/isaaclab JEPLO_V2_MODELS=/workspace/cerberus-data/s12b/jeplo/adapted_onnx
```

Before any heavy container process the orchestrator checks `nvidia-smi` memory used < 60 % and
fewer than 3 heavy processes. R2 uploads run every 30 min: `s19/box_g/status` (small results/logs).

## 1. Run the Box G orchestrator (G1 → G2 → G5, resumable, detached)

```bash
cd ~/cerberus-robotics
bash scripts/box_g/run_box_g.sh --dry-run                  # prints the full plan, no side effects
nohup bash scripts/box_g/run_box_g.sh --detach >/dev/null 2>&1 &   # detached; logs on disk
tail -f outputs/s19_status/boxg/logs/run_box_g.log
cat outputs/s19_status/boxg/state/G1.json outputs/s19_status/boxg/state/G2.json \
    outputs/s19_status/boxg/state/G5.json                  # phase state (skip ok unless --force)
```

Phases (each resumable via `outputs/s19_status/boxg/state/<phase>.json`):

- **G1** host fetches `s18/box_d/demos/pick_place_scripted/pick_place_scripted.hdf5` (+ manifest)
  to `~/cerberus-data/box_g/demos/pick_place_scripted/`; container runs
  `scripts/box_g/il_phase.py g1` → `convert_pick_place_vision.py` vision (`pick_place_scripted_vision`)
  and privileged (`pick_place_scripted_privileged`) under `/workspace/cerberus-data/box_g/lerobot/`
  with episode lists 25/50/100/200 → `dataset_check.py` contact sheet + variation JSON.
- **G2** `il_phase.py smoke` (J1 200-step `lerobot-train`, measures steps/s) → `plan-steps`
  (100000 steps unless projection > 4.5 h → fit 3.5 h, floor 40000, deviation logged in
  `step_decision.json`) → `il_phase.py train --variant j1|j2 --steps N` (ACT from
  `act/j1_vision.yaml` / `act/j2_privileged.yaml`; `--dataset.episodes=[0..99]`; save_freq 10000;
  online evals at 30k/60k, 16 episodes each).
- **G5** `il_phase.py g5 --steps N`: `scripted_expert` 50-episode baseline (shared seed_base 1000)
  then J1/J2 final 50-episode evals.

Useful knobs: `--phase G1|G2|G5`, `--force`, `--steps N` (override, logged deviation),
`--upload-minutes 30`, `--data-dir`, `--work-dir`. Manual R2 sync:
`python3 scripts/box_a/r2_transfer.py upload outputs/s19_status/boxg s19/box_g/status --check`.

## 2. Same phases directly in the container (if not using the orchestrator)

```bash
CTR="cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=1500"
D=/workspace/cerberus-data/box_g; W=$D/il
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-g CERBERUS_HOST_DATA=$HOME/cerberus-data bash scripts/host/vm_container.sh \
  "$CTR && /workspace/isaaclab/isaaclab.sh -p scripts/box_g/il_phase.py g1 --data-dir $D --work-dir $W"
# ... smoke / plan-steps / train --variant j1 --steps N / train --variant j2 --steps N / g5 --steps N
```

On the VM host, fetch first: `python3 scripts/box_a/r2_transfer.py fetch
s18/box_d/demos/pick_place_scripted/pick_place_scripted.hdf5
$HOME/cerberus-data/box_g/demos/pick_place_scripted/pick_place_scripted.hdf5 --file`.

## 3. Probes P2 / P3 / P4 (all CPU-dry-runnable; sim path UNTESTED IN SIMULATOR)

```bash
PY=.pixi/envs/default/bin/python
# P2: v1 checkpoint under Play-v2 random arm motion (measurement-only --no-gate; baseline optional),
# 1024 eps seed 42 -> 4096 only if <10 min
$PY scripts/box_g/probe_p2_v1_arm_motion.py --checkpoint ckpt.pt \
  --out-dir /tmp/p2 --dry-run
# P3: bridge isolation A-F, 128 envs, 600 steps, base free, untrained Gaussian arm std 1.0
$PY scripts/box_g/probe_p3_bridge_isolation.py --leg_models /path/onnx --out_dir /tmp/p3 --dry-run
# P4: v2 on replayed demo arm joint trajectories, cond1 no force / cond2 20 N 2 s (256 eps each) and
# cond3_gaussian_arm: training env no bridge, random Gaussian arm targets std 1.0, 128 eps, 600 steps, no force
$PY scripts/box_g/probe_p4_v2_demo_trajectory.py --checkpoint ckpt.pt --hdf5 demos.hdf5 \
  --out_dir /tmp/p4 --dry-run
# Select one condition (e.g. cond3 only; does not read the HDF5 trajectories):
$PY scripts/box_g/probe_p4_v2_demo_trajectory.py --checkpoint ckpt.pt --hdf5 demos.hdf5 \
  --out_dir /tmp/p4_cond3 --conditions cond3_gaussian_arm --dry-run
```

GPU launch in the container (Kit launch wrapped with `kit_retry.sh`; P3/P4 need
`--headless`/`--enable_cameras` launcher args as shown by the eval runner):

```bash
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-g CERBERUS_HOST_DATA=$HOME/cerberus-data bash scripts/host/vm_container.sh \
  "$CTR && timeout 3600 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p \
   scripts/box_g/probe_p2_v1_arm_motion.py --checkpoint /workspace/cerberus-data/.../model.pt \
   --baseline-json outputs/s18_status/box_a/phase0_baseline.json --out-dir outputs/s19_status/boxg/probes/p2"
```

P2 evidence: S18 eval script is `policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py`
(`outputs/s18_status/box_c_run.md:24-28`: v2 0.9790, v1 arm-stowed 0.9888); the probe reuses the
twin runner `arm_motion_stability_eval.py --policy-mode v1 --no-gate` (measurement-only; no baseline
protocol check/gate verdict -> verdict `NOT COMPUTED (probe)`; for JEPLO Play-v2 tasks the runner
slices the 1051-D arm-aware obs to the 845-D v1 layout while arm motion events stay active). P3 conditions A–F are in `scripts/box_g/boxg_common.py::P3_CONDITIONS`:
A = legacy_bridge as S18 with untrained Gaussian arm moving std 1.0; B = A with the arm action
(first 6 joint targets) zeroed; C = B + leg_rate_50hz; D = arm moving + leg_rate_50hz +
fix_dcpc_order; E = D + arm_lidar_mask; F = E + arm_target_rate_limit with the remaining two
fixes on (all fixes). Each condition run is 128 envs, 600 steps, base free (temporary teacher.yaml
copy, never edited) with Wilson CI. P4 arm joint indices `(8,13,14,15,16,17)`
from `obs/joint_pos`; force applied to the EE body via `set_external_force_and_torque`.
`cond3_gaussian_arm` (label `training env, no bridge`) runs 128 envs, 600 steps, no force, and
overwrites the same Play-v2 JointTargets env's `arm_goal_q` every control step with untrained
Gaussian absolute arm joint targets (std 1.0, same RNG draw as P3's first 6 arm action columns),
while the v2 policy still commands base velocity and gripper. Purpose: if bridge condition F still
falls >=5%, this isolates env vs bridge (>=0.95 hold -> bridge difference; else v2 OOD for motions).

## 4. G4 drawer chain (L0..L3 lab-recipe variants, eval every 50 iterations)

```bash
$PY scripts/box_g/run_drawer_chain.py --out_dir outputs/s19_status/boxg/drawer_chain --dry-run
# L3 opt-in (only when P1/audit evidence says the gripper cannot hold the handle):
#   add --enable_l3 --l3_evidence <p1_or_audit.json>
# inside the container (spawns isaaclab.sh -p train/eval/rollout subprocesses):
CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-g CERBERUS_HOST_DATA=$HOME/cerberus-data bash scripts/host/vm_container.sh \
  "$CTR && /workspace/isaaclab/isaaclab.sh -p scripts/box_g/run_drawer_chain.py \
   --out_dir /workspace/cerberus-data/box_g/drawer_chain --num_envs 1024 --max_iterations 3000 --leg_models $JEPLO_V2_MODELS"
```

Variants: `L0_lab` (recipe lab, all switches off), `L1_staged_reset` (L0 + staged_reset_buffer),
`L2_start_open` (L1 + start_open_curriculum: training starts 0.10 m open; eval and rollouts still
start closed using a separate `_eval_closed.yaml`), `L3_hook_zero_friction` (L2 + push_or_hook/hook
and zero handle friction). L3 is opt-in (`--enable_l3`) and runs only if `--l3_evidence` is a
P1/audit JSON with `gripper_cannot_hold_handle: true` (or verdict `cannot_hold`); otherwise L3 is
skipped by default and logged in `l3_status`. success_termination and stage_gating stay off.
Each variant has a 45-min box; deterministic `eval_teacher.py` runs on every new checkpoint
(every 50 iterations); the chain stops when `success_rate_33 >= 0.50` and then records 500 teacher
rollouts via `scripts/box_g/record_teacher_rollouts.py` (`<out_dir>/rollouts/<variant>_500.hdf5`).
L3 zero handle friction edits only the loaded env cfg event `cabinet_physics_material` friction
ranges to (0, 0) in `teacher_variant_entry.py`/`record_teacher_rollouts.py`; teacher.yaml is untouched.
