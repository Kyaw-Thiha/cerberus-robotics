#!/usr/bin/env bash
# TRACK B, session 12 — evaluate a JEPLO checkpoint in the authors' env with the arm on and off.
#
#   bash scripts/host/s12b_jeplo_eval.sh <checkpoint.pt> <label-tag>
#
# Writes <out>/<tag>_<payload>.json/.npz for payload 0 and 1.624 kg, the same two conditions and the same seed as
# the released-checkpoint mass test, so released vs adapted is a like-for-like comparison.
set -uo pipefail
CKPT="${1:?usage: s12b_jeplo_eval.sh CHECKPOINT TAG}"
TAG="${2:?usage: s12b_jeplo_eval.sh CHECKPOINT TAG}"
VENV="${JEPLO_VENV:-/workspace/cerberus-data/venv-jeplo}/bin/python"
TRAINING=/workspace/cerberus/third_party/jeplo/training
OUT=/workspace/cerberus-data/s12b/jeplo
mkdir -p "$OUT"
cd "$TRAINING" || exit 1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/workspace/cerberus PYTHONUNBUFFERED=1
for payload in 0 1.624; do
    echo "=== $TAG payload ${payload} kg at $(date -u +%H:%M:%S)"
    "$VENV" /workspace/cerberus/scripts/host/jeplo_mass_test.py \
        --num_envs "${JEPLO_EVAL_ENVS:-64}" --steps "${JEPLO_EVAL_STEPS:-1000}" --payload "$payload" \
        --label "$TAG, arm payload ${payload} kg" --seed 1 --checkpoint-path "$CKPT" \
        --out "$OUT/${TAG}_${payload}.json" 2>&1 | grep -E "mass-test|falls|tracking|band_energy|Error|Traceback" | tail -20
done
echo "=== $TAG done"
