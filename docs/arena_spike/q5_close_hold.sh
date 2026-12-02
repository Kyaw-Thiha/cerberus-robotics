#!/usr/bin/env bash
# Job Q3 follow-up: is the close window too short? Baseline offset 0, dz 0, on the counter, with the close
# phase held for 200 frames instead of 40, so the fingers can reach the cube before the lift starts.
# One container; logs fingers/effort per frame; a pick counts only if the cube is >5 cm above its start at the end.
set -uo pipefail
DATA=${DATA:-/workspace/cerberus-data/s17/q}
IMG=kevinkyawthiha/cerberus-remote-v6:v6-ga
BOX=${BOX:-$HOME/cerberus-robotics}
inner() {
  cd /workspace/cerberus || exit 2
  export CERBERUS_DRIVER=warp PYTHONPATH=. PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES
  export LW_API_ENDPOINT="${LW_API_ENDPOINT:-https://api-dev.lightwheel.net}"
  export CERBERUS_FUSED_USD=/workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd
  /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --pick_kind arena --pick_object dex_cube \
    --grasp_forward_offset_m 0.0 --pick_center_dz 0.0 --close_pause_steps 200 \
    --num_demos 1 --max_attempts 4 --report "$DATA/record_q5_hold.json" \
    --output "$DATA/hdf5_q5_hold.hdf5" --trace "$DATA/trace_q5_hold.jsonl" --trace-attempts 4 \
    > "$DATA/record_q5_hold.log" 2>&1
  echo "hold exit $?"
}
export DATA
docker run --rm --gpus all --ipc=host --entrypoint bash -e DATA \
  -v "$BOX":/workspace/cerberus -v "$HOME/cerberus-data":/workspace/cerberus-data \
  "$IMG" -lc "$(declare -f inner); inner" 2>&1 | tail -20
