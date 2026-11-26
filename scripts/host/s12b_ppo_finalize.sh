#!/usr/bin/env bash
# TRACK B, session 12 — B1 deliverable packaging, run INSIDE vm_container.sh after the PPO run finishes.
#
#   1. obs-spec JSON from the live env (play.py --dump-spec): joint names in policy order, obs term order,
#      scales/clip/history, action scale, default pose, command ranges, and the base mass read back from physics
#   2. ONNX export + the checkpoint sidecar (finalize_ga_checkpoint.py)
#   3. push-recovery sweep WITHOUT and WITH the arm payload, same seed, same cells
#
# Usage (on the VM host):
#   CERBERUS_GPUS=device=0 bash scripts/host/vm_container.sh 'bash scripts/host/s12b_ppo_finalize.sh \
#       /workspace/cerberus/policy/locomotion/checkpoints/unitree_go2_rough/<run> <git-hash>'
set -uo pipefail
RUN_DIR="${1:?usage: s12b_ppo_finalize.sh RUN_DIR GIT_HASH}"
GIT_HASH="${2:-unknown}"
cd /workspace/cerberus || exit 1
export TERM=xterm ISAACLAB_PATH=/workspace/isaaclab PYTHONPATH=/workspace/cerberus
OUT=/workspace/cerberus-data/s12b/ppo
mkdir -p "$OUT"
P="/workspace/isaaclab/isaaclab.sh -p"
CKPT="$(ls -1 "$RUN_DIR"/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)"
echo "[finalize] run dir $RUN_DIR"
echo "[finalize] checkpoint $CKPT"
printf '%s\n' "$GIT_HASH" > /workspace/cerberus/.sync_commit

echo "[finalize] 1/3 obs spec from the live env"
$P policy/locomotion/play.py --platform go2 --terrain rough --num_envs 8 --seed 42 \
    --checkpoint "$CKPT" --arm-payload 1.2 2.2 --headless \
    --dump-spec "$OUT/obs_spec.json" 2>&1 | grep -E "arm payload|policy spec|Error|Traceback" || true

echo "[finalize] 2/3 ONNX export + sidecar"
$P scripts/finalize_ga_checkpoint.py --run-dir "$RUN_DIR" --checkpoint "$CKPT" \
    --name go2_ppo_payload_v1_candidate --out-dir "$OUT" --git-hash "$GIT_HASH" 2>&1 \
    | grep -E "finalize|Error|Traceback" || true

echo "[finalize] 3/3 push recovery, no payload"
$P policy/locomotion/eval/push_recovery_eval.py --platform go2 --terrain rough \
    --terrain_levels 0,5,8 --magnitudes 0,80,160 --trials_per_cell 50 --seed 42 \
    --checkpoint "$CKPT" --headless \
    --output "$OUT/push_recovery_no_payload.csv" 2>&1 | tail -25

echo "[finalize] 3/3 push recovery, arm payload 1.624 kg"
$P policy/locomotion/eval/push_recovery_eval.py --platform go2 --terrain rough \
    --terrain_levels 0,5,8 --magnitudes 0,80,160 --trials_per_cell 50 --seed 42 \
    --checkpoint "$CKPT" --arm-payload 1.624 1.624 --headless \
    --output "$OUT/push_recovery_with_payload.csv" 2>&1 | tail -25

echo "[finalize] done; artifacts in $OUT"
ls -l "$OUT"
