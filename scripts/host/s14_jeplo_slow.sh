#!/usr/bin/env bash
# Session 14 item 4b: continue the ADAPTED JEPLO checkpoint with continuous planar commands [-1, 1] m/s.
#
#   bash scripts/host/s14_jeplo_slow.sh <adapted_checkpoint.pt> <max_total_iterations> [run_name]
#
# Same trainer, env, reward and settings as the adapted run (their own stack); the only change is the direct-mode
# command range, widened to include 0.1-0.5 m/s (see jeplo_slow_train.py). Labelled for the clips as
# "JEPLO fine-tuned in our simulation with the arm mass randomised and slow commands added".
set -uo pipefail
CKPT="${1:?usage: s14_jeplo_slow.sh CHECKPOINT MAX_TOTAL [RUN_NAME]}"
TOTAL="${2:?}"
RUN="${3:-s14_jeplo_slow}"
VENV="${JEPLO_VENV:-/workspace/cerberus-data/venv-jeplo}/bin/python"
TRAINING=/workspace/cerberus/third_party/jeplo/training
cd "$TRAINING" || exit 1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/workspace/cerberus PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export CERBERUS_STARTED_MARKER="Learning iteration"
exec "$VENV" /workspace/cerberus/scripts/host/jeplo_slow_train.py \
    --payload-range "${JEPLO_PAYLOAD_LO:-1.0}" "${JEPLO_PAYLOAD_HI:-2.5}" \
    --run-name "$RUN" --num_envs "${JEPLO_ENVS:-2048}" --max-total-iterations "$TOTAL" \
    --student-env-ratio 0.25 --warmup-iters 0 0 --learning-rate "${JEPLO_LR:-2e-4}" \
    --widen-commands --save-interval 100 --resume-checkpoint "$CKPT"
