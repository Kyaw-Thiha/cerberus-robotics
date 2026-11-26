#!/usr/bin/env bash
# TRACK B, session 12 — wait for the PPO run's final checkpoint, then package the whole B1 deliverable.
#
# Runs on the VM HOST (not in a container): it polls the run tree for model_1499/1500 of the payload run, then
# launches one container on GPU 0 that dumps the obs spec, exports ONNX, and runs the with/without-payload
# push-recovery sweeps (s12b_ppo_finalize.sh). Exists so packaging does not depend on a human or an agent poll.
#
#   nohup setsid bash scripts/host/s12b_watch_finalize.sh <git-hash> > ~/finalize.log 2>&1 &
set -uo pipefail
GIT="${1:-unknown}"
cd "$HOME/cerberus-robotics" || exit 1
LOG_DIR=~/cerberus-data/s12b
mkdir -p "$LOG_DIR"
DEADLINE=$(( $(date +%s) + 5400 ))   # give up after 90 min
while :; do
    RUN="$(ls -dt policy/locomotion/checkpoints/unitree_go2_rough/*_go2_ppo_payload_v1/ 2>/dev/null | head -1)"
    if [[ -n "$RUN" ]]; then
        for want in model_1499.pt model_1500.pt model_1450.pt; do
            if [[ -f "$RUN/$want" ]]; then
                echo "[watch] found $RUN/$want at $(date -u +%H:%M:%S)"
                echo "$RUN" > "$LOG_DIR/ppo_run_dir.txt"
                # the run dir is absolute on the host; the container sees the repo at /workspace/cerberus
                RUN_IN_CONTAINER="/workspace/cerberus/${RUN#"$HOME/cerberus-robotics/"}"
                export TERM=xterm CERBERUS_GPUS=device=0 CERBERUS_CACHE_SUFFIX=-a
                bash scripts/host/vm_container.sh \
                    "bash scripts/host/s12b_ppo_finalize.sh $RUN_IN_CONTAINER $GIT" \
                    > "$LOG_DIR/ppo_finalize.log" 2>&1
                echo "[watch] finalize exited $? at $(date -u +%H:%M:%S)"
                exit 0
            fi
        done
    fi
    if (( $(date +%s) > DEADLINE )); then
        echo "[watch] gave up at $(date -u +%H:%M:%S); newest run ${RUN:-none}" >&2
        exit 1
    fi
    sleep 45
done
