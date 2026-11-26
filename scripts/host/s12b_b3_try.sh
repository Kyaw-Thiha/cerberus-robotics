#!/usr/bin/env bash
# TRACK B, session 12 — B3 second half: arm events ON at 64 envs, then a bounded FUSED-BODY PPO attempt.
#
# 1. 64 envs with the arm events enabled (the bisect point the first probe could not resolve because every launch
#    died at Kit's loader).
# 2. 4096 envs, 200 iterations, rough terrain, arm events ON (the real 20-joint body carries the arm; the extra
#    payload event is off so the arm's own mass is the only load). Session 11 recorded a PhysX device-side assert
#    here; if it trains, a fused-body PPO exists and Track A can tour with it.
set -uo pipefail
cd /workspace/cerberus || exit 1
export TERM=xterm PYTHONPATH=/workspace/cerberus CERBERUS_ON_POD=1 \
       CERBERUS_STARTED_MARKER="Learning iteration" PYTHONUNBUFFERED=1 CERBERUS_MAX_LAUNCHES=5
run() { local label="$1"; shift; echo "=== $label at $(date -u +%H:%M:%S)";
    bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/train.py "$@" 2>&1 \
      | grep -E "kit_retry|Learning iteration|assert|Assertion|Error|Traceback|Mean reward" | head -12 | cut -c1-160
    echo "=== $label done at $(date -u +%H:%M:%S)"; }
run s12b_b3_64_armon --platform go2_arx5 --terrain rough --num_envs 64 --max_iterations 3 --seed 42 \
    --logger tensorboard --headless --run_name s12b_b3_64_armon
CERBERUS_PAYLOAD_EVENTS=0 run s12b_b3_fused4096 --platform go2_arx5 --terrain rough --num_envs 4096 \
    --max_iterations 200 --seed 42 --logger tensorboard --headless --run_name s12b_fused_ppo_v1
echo "=== b3 try finished"
