#!/usr/bin/env bash
# TRACK B, session 12 — B3 probe: which input kills the FUSED-BODY rough env?
#
# Session 11 recorded a PhysX "GpuRigidBodyView device-side assert" on go2_arx5 --terrain rough at 64, 256,
# 1024 and 4096 envs. This probe re-tests three points in ~15 min, one Kit launch each, with kit_retry handling
# this image's ~1-in-3 loader crash (marker + unbuffered output set below):
#   (1) 64 envs,  arm events OFF     (2) 256 envs, arm events OFF     (3) 64 envs, arm events ON
# The verdict is per point: iterations printed = the env built and stepped; a crash/assert = reproduced.
set -uo pipefail
cd /workspace/cerberus || exit 1
export TERM=xterm PYTHONPATH=/workspace/cerberus CERBERUS_ON_POD=1 \
       CERBERUS_STARTED_MARKER="Learning iteration" PYTHONUNBUFFERED=1 CERBERUS_MAX_LAUNCHES=5
run() {  # run <label> <num_envs> <arm_events 0|1>
    local label="$1" envs="$2" arm="$3"
    echo "=== $label (num_envs=$envs, CERBERUS_ARM_EVENTS=$arm) at $(date -u +%H:%M:%S)"
    CERBERUS_ARM_EVENTS="$arm" bash scripts/host/kit_retry.sh -- \
        /workspace/isaaclab/isaaclab.sh -p policy/locomotion/train.py --platform go2_arx5 --terrain rough \
        --num_envs "$envs" --max_iterations 3 --seed 42 --logger tensorboard --headless \
        --run_name "$label" 2>&1 | grep -E "kit_retry|Learning iteration|assert|Assertion|Error|Traceback" \
        | head -8 | cut -c1-160
    echo "=== $label done at $(date -u +%H:%M:%S)"
}
run s12b_b3_64_envs60 64 0
run s12b_b3_256_envs60 256 0
run s12b_b3_64_armon 64 1
echo "=== probe finished"
