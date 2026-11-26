#!/usr/bin/env bash
# TRACK B, session 12 — B1: legs-only Go2 PPO with the stowed ARX5 arm as a randomised base payload.
#
# Runs INSIDE vm_container.sh (Isaac Lab 3.0 + Isaac Sim 6 at /workspace/isaaclab). Relaunch on failure is
# artifact-based (Kit exits 0 after a crash), so this execs train_arm_retrain.sh, which owns that loop.
#
#   CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a bash scripts/host/vm_container.sh 'bash scripts/host/s12b_ppo.sh'
#
# Payload: 1.2-2.2 kg on the base link, CoM shifted to the arm mount (policy/locomotion/core/arm_payload.py).
# Observations, actions, rewards, PPO hyperparameters and the push curriculum are the repo's rough-terrain
# baseline untouched, so the only difference from the September push-recovery checkpoint is the payload.
set -uo pipefail
cd /workspace/cerberus || exit 1
# train_arm_retrain.sh defaults REPO_ROOT to the host path; inside the container it is /workspace/cerberus.
export REPO_ROOT=/workspace/cerberus
export TERM=xterm ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/isaaclab}"
# kit_retry kills a launch that never reaches its startup marker. On this stack the Kit log never says
# "Simulation App Startup Complete" in a headless training run, so launches were being killed mid-training at
# the 300 s cap (openPMD: attempt 3 was healthy, last line "ETA: 0:43:35"). rsl_rl's first line is the marker.
export CERBERUS_STARTED_MARKER="${CERBERUS_STARTED_MARKER:-Learning iteration}"
# Unbuffered child output: kit_retry watches the launch's stdout for that marker, and a piped Python blocks
# its output in 8 KB chunks -- the marker never arrived and healthy launches were killed at the 300 s cap.
export PYTHONUNBUFFERED=1
exec bash scripts/host/train_arm_retrain.sh \
    --platform go2 \
    --arm-payload 1.2 2.2 \
    --iterations "${CERBERUS_PPO_ITERS:-1500}" \
    --envs "${CERBERUS_PPO_ENVS:-4096}" \
    --seed "${CERBERUS_PPO_SEED:-42}" \
    --run-name "${CERBERUS_PPO_RUN:-go2_ppo_payload_v1}"
