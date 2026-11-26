#!/usr/bin/env bash
# TRACK B, session 12 — B2 stage 1: the arm-mass test, twice, in the authors' own env.
#
# Runs INSIDE vm_container.sh with the JEPLO venv (see s12b_jeplo_env.sh). Payload 0 is the control (the released
# checkpoint on the plain 12-joint Go2 it was trained for); 1.624 kg is our measured runtime arm delta at the
# identity mount, 0.07 m above the base origin. Same seed, same environments, same commands.
set -uo pipefail
VENV="${JEPLO_VENV:-/workspace/cerberus-data/venv-jeplo}/bin/python"
OUT=/workspace/cerberus-data/s12b/jeplo
mkdir -p "$OUT"
TRAINING=/workspace/cerberus/third_party/jeplo/training
cd "$TRAINING" || exit 1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/workspace/cerberus
for payload in 0 1.624; do
    echo "=== payload ${payload} kg at $(date -u +%H:%M:%S)"
    "$VENV" /workspace/cerberus/scripts/host/jeplo_mass_test.py \
        --num_envs "${MASS_TEST_ENVS:-64}" --steps "${MASS_TEST_STEPS:-1000}" --payload "$payload" \
        --label "released checkpoint, arm payload ${payload} kg" --seed 1 \
        --checkpoint-path "$TRAINING/logs/rsl_rl/go2_loco/pretrained/model_15000.pt" \
        --out "$OUT/mass_${payload}.json" 2>&1 | tail -40
done
echo "=== mass test done"
