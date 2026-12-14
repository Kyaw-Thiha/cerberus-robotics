#!/usr/bin/env bash
# THREAD 2: GA stack, Go2 patched asset, 200-frame hold close. one container per step, per-config files.
set -uo pipefail
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
DATA=${DATA:-/workspace/cerberus-data/s17/q/q12}
BOX=${BOX:-$HOME/cerberus-robotics}
mkdir -p "$HOME/cerberus-data/s17/q/q12"
run() { docker run --rm --gpus all --ipc=host --entrypoint bash -e DATA -e CERBERUS_DRIVER -e LW_API_ENDPOINT \
    -e OMNI_KIT_ACCEPT_EULA -e CERBERUS_FUSED_USD -e CERBERUS_REQUIRE_CONTACT \
    -v "$BOX":/workspace/cerberus -v "$HOME/cerberus-data":/workspace/cerberus-data "$IMG" -lc "$2" \
    > "$HOME/cerberus-data/s17/q/q12/$1.log" 2>&1; echo "$1 exit $?"; }
export CERBERUS_DRIVER=warp OMNI_KIT_ACCEPT_EULA=YES LW_API_ENDPOINT=https://api-dev.lightwheel.net
export CERBERUS_FUSED_USD=/workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd CERBERUS_REQUIRE_CONTACT=1
common="--headless --overwrite --pick_kind arena --pick_object dex_cube --grasp_forward_offset_m 0.0 --pick_center_dz 0.0 --close_pause_steps 200 --num_demos 1"
run smoke "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record $common --max_attempts 1 --report \"\$DATA/smoke.json\" --trace \"\$DATA/smoke_trace.jsonl\" --trace-attempts 1"
run baseline "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record $common --max_attempts 5 --report \"\$DATA/baseline.json\" --trace \"\$DATA/baseline_trace.jsonl\" --trace-attempts 5 --capture-dir \"\$DATA/caps\" --capture-attempts 1 --capture-fps 12"
run probe "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --overwrite --probe_object --pick_kind arena --pick_object dex_cube --report \"\$DATA/probe.json\""
CERBERUS_PAD_FRICTION=2.0 CERBERUS_FRICTION_COMBINE=max run friction "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record $common --max_attempts 5 --report \"\$DATA/friction.json\" --trace \"\$DATA/friction_trace.jsonl\" --trace-attempts 5"
