#!/usr/bin/env bash
# TRACK B, session 12 — export the ADAPTED JEPLO student ONNX pair (drop-in for our adapter).
#
# Our plugin consumes the authors' *deployed* pair (policy.onnx + sensor_estimator.onnx), which is the CTS
# student, not the teacher. After the payload continuation, their own play.py exports the student pair plus
# reference test cases; nothing about the export path changes, so the exported network keeps the released
# input/output contract.
#
#   bash scripts/host/s12b_jeplo_export.sh <run-dir-name> <checkpoint-file>
set -uo pipefail
RUN="${1:?usage: s12b_jeplo_export.sh RUN_DIR_NAME CHECKPOINT}"
CKPT="${2:?usage: s12b_jeplo_export.sh RUN_DIR_NAME CHECKPOINT}"
VENV="${JEPLO_VENV:-/workspace/cerberus-data/venv-jeplo}/bin/python"
TRAINING=/workspace/cerberus/third_party/jeplo/training
OUT=/workspace/cerberus-data/s12b/jeplo/adapted_onnx
cd "$TRAINING" || exit 1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/workspace/cerberus PYTHONUNBUFFERED=1 WANDB_MODE=disabled
mkdir -p "$OUT"
"$VENV" scripts/play.py --student --num_envs 8 --load_run "$RUN" --checkpoint "$CKPT" \
    --onnx_test_samples 10 2>&1 | tail -40
SRC="$TRAINING/logs/rsl_rl/go2_loco/$RUN/exported"
if [[ -d "$SRC" ]]; then
    cp -v "$SRC"/*.onnx "$OUT"/ 2>/dev/null || true
    cp -rv "$SRC"/test_cases "$OUT"/ 2>/dev/null || true
    ls -l "$OUT"
else
    echo "[export] no exported/ directory at $SRC" >&2
    exit 1
fi
