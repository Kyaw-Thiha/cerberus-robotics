#!/usr/bin/env bash
# Job Q3: GA stack, Go2 patched asset, our kitchen. 5 attempts each: (A) baseline with the contact readout,
# (B) explicit pad friction 2.0 + combine max on pad and cube. Plus the cube rigid-body probe once.
set -uo pipefail
DATA=${DATA:-/workspace/cerberus-data/s17/q/q10}
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
BOX=${BOX:-$HOME/cerberus-robotics}
mkdir -p "$HOME/cerberus-data/s17/q/q10"
inner() {
  cd /workspace/cerberus || exit 2
  export PYTHONPATH=. PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES CERBERUS_DRIVER=warp
  export LW_API_ENDPOINT="${LW_API_ENDPOINT:-https://api-dev.lightwheel.net}"
  export CERBERUS_FUSED_USD=/workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd
  common="--headless --overwrite --pick_kind arena --pick_object dex_cube --grasp_forward_offset_m 0.0 --pick_center_dz 0.0 --close_pause_steps 200 --num_demos 1 --max_attempts 5"
  echo "== A baseline (contact readout on)"
  /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record $common \
    --report "$DATA/A_baseline.json" --trace "$DATA/A_trace.jsonl" --trace-attempts 5 > "$DATA/A.log" 2>&1
  echo "A exit $?"
  echo "== B pad friction 2.0, combine max"
  CERBERUS_PAD_FRICTION=2.0 CERBERUS_FRICTION_COMBINE=max \
  /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record $common \
    --report "$DATA/B_friction.json" --trace "$DATA/B_trace.jsonl" --trace-attempts 5 > "$DATA/B.log" 2>&1
  echo "B exit $?"
  echo "== cube probe"
  /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --overwrite --pick_kind arena \
    --pick_object dex_cube --probe_object --report "$DATA/probe.json" > "$DATA/probe.log" 2>&1
  echo "probe exit $?"
  echo "== versions"
  /isaac-sim/python.sh -m pip show isaacsim 2>/dev/null | head -2
  /isaac-sim/python.sh -m pip show isaaclab 2>/dev/null | head -2
}
export DATA
docker run --rm --gpus all --ipc=host --entrypoint bash -e DATA \
  -v "$BOX":/workspace/cerberus -v "$HOME/cerberus-data":/workspace/cerberus-data "$IMG" -lc "$(declare -f inner); inner"
