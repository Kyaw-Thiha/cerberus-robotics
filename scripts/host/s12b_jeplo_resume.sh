#!/usr/bin/env bash
# TRACK B, session 12 — resume the arm-payload continuation from a mid-run checkpoint.
#
#   bash scripts/host/s12b_jeplo_resume.sh <checkpoint.pt> <max_total_iterations> [run_name]
#
# Same trainer as s12b_jeplo_train.sh (their env/agent/runner, payload events re-pointed), but the resume path and
# the total iteration target are explicit, so a run interrupted by a container restart continues where it stopped.
set -uo pipefail
CKPT="${1:?usage: s12b_jeplo_resume.sh CHECKPOINT MAX_TOTAL [RUN_NAME]}"
TOTAL="${2:?usage: s12b_jeplo_resume.sh CHECKPOINT MAX_TOTAL [RUN_NAME]}"
RUN="${3:-s12b_arm_payload_v2}"
VENV="${JEPLO_VENV:-/workspace/cerberus-data/venv-jeplo}/bin/python"
TRAINING=/workspace/cerberus/third_party/jeplo/training
cd "$TRAINING" || exit 1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/workspace/cerberus PYTHONUNBUFFERED=1 WANDB_MODE=disabled
exec "$VENV" /workspace/cerberus/scripts/host/jeplo_arm_payload_train.py \
    --payload-range "${JEPLO_PAYLOAD_LO:-1.0}" "${JEPLO_PAYLOAD_HI:-2.5}" \
    --run-name "$RUN" --num_envs "${JEPLO_ENVS:-4096}" --max-total-iterations "$TOTAL" \
    --student-env-ratio 0.25 --warmup-iters 0 0 --learning-rate "${JEPLO_LR:-3e-4}" \
    --resume-checkpoint "$CKPT"
