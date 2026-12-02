#!/usr/bin/env bash
# Job Q3 (B): our kitchen with sim.use_newton_actuators = False, same controller as before.
# Runs Go2 patched-asset baseline (offset 0, dz 0, 200-frame close) 10 attempts, then Franka control (a) 10 attempts.
# api-dev for the Arena parts. One container, one file per step.
set -uo pipefail
DATA=${DATA:-/workspace/cerberus-data/s17/q/q8}
IMG=kevinkyawthiha/cerberus-remote-v6:v6-ga
BOX=${BOX:-$HOME/cerberus-robotics}
inner() {
  cd /workspace/cerberus || exit 2
  export CERBERUS_DRIVER=warp PYTHONPATH=. PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES
  export LW_API_ENDPOINT="${LW_API_ENDPOINT:-https://api-dev.lightwheel.net}"
  export CERBERUS_FUSED_USD=/workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd
  export CERBERUS_NEWTON_ACTUATORS=off
  /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --pick_kind arena --pick_object dex_cube \
    --grasp_forward_offset_m 0.0 --pick_center_dz 0.0 --close_pause_steps 200 \
    --num_demos 1 --max_attempts 10 --report "$DATA/go2_newton_off.json" \
    --trace "$DATA/trace_go2_newton_off.jsonl" --trace-attempts 10 \
    > "$DATA/go2_newton_off.log" 2>&1
  echo "go2 exit $?"
  /isaac-sim/python.sh docs/arena_spike/control_a_franka.py --attempts 10 --report "$DATA/franka_newton_off.json" \
    > "$DATA/franka_newton_off.log" 2>&1
  echo "franka exit $?"
}
export DATA
docker run --rm --gpus all --ipc=host --entrypoint bash -e DATA \
  -v "$BOX":/workspace/cerberus -v "$HOME/cerberus-data":/workspace/cerberus-data \
  "$IMG" -lc "$(declare -f inner); inner" 2>&1 | tail -20
