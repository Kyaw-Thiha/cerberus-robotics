#!/usr/bin/env bash
# Final session: GA on-demand box. Each step uploads its own files the moment it ends (reclaim loses one step).
set -uo pipefail
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
DATA=${DATA:-/workspace/cerberus-data/s17/q/q14}
BOX=${BOX:-$HOME/cerberus-robotics}
mkdir -p "$HOME/cerberus-data/s17/q/q14"
push() { # upload this step's files to R2 via a throwaway container (rclone + repo .env)
  docker run --rm --entrypoint bash -v "$BOX":/workspace/cerberus -v "$HOME/cerberus-data":/workspace/cerberus-data "$IMG" -lc \
    "set -a; . /workspace/cerberus/.env >/dev/null 2>&1; set +a; export RCLONE_CONFIG_CR2_TYPE=s3 RCLONE_CONFIG_CR2_PROVIDER=Cloudflare RCLONE_CONFIG_CR2_ACCESS_KEY_ID=\"\$R2_ACCESS_KEY_ID\" RCLONE_CONFIG_CR2_SECRET_ACCESS_KEY=\"\$R2_SECRET_ACCESS_KEY\" RCLONE_CONFIG_CR2_ENDPOINT=\"https://\${R2_ACCOUNT_ID}.r2.cloudflarestorage.com\"; rclone copy /workspace/cerberus-data/s17/q/q14 CR2:\${R2_BUCKET}/s17/q/box-q14 --s3-no-check-bucket" >/dev/null 2>&1
  rsync -az -e "ssh -i $HOME/.ssh/cerberus_hyperstack -o IdentitiesOnly=yes" "$HOME/cerberus-data/s17/q/q14/" "$(hostname)-q14/" 2>/dev/null || true
  echo "pushed $1"
}
run() { docker run --rm --gpus all --ipc=host --entrypoint bash -e DATA -e CERBERUS_DRIVER -e LW_API_ENDPOINT \
    -e OMNI_KIT_ACCEPT_EULA -e CERBERUS_FUSED_USD \
    -v "$BOX":/workspace/cerberus -v "$HOME/cerberus-data":/workspace/cerberus-data "$IMG" -lc "$2" \
    > "$HOME/cerberus-data/s17/q/q14/$1.log" 2>&1; echo "$1 exit $?"; push "$1"; }
export CERBERUS_DRIVER=warp OMNI_KIT_ACCEPT_EULA=YES LW_API_ENDPOINT=https://api-dev.lightwheel.net
export CERBERUS_FUSED_USD=/workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd
common="--headless --overwrite --pick_kind arena --pick_object dex_cube --grasp_forward_offset_m 0.0 --pick_center_dz 0.0 --close_pause_steps 200 --num_demos 1"
run smoke "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record $common --max_attempts 1 --report \"\$DATA/smoke.json\" --trace \"\$DATA/smoke_trace.jsonl\" --trace-attempts 1"
run baseline "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record $common --max_attempts 3 --report \"\$DATA/baseline.json\" --trace \"\$DATA/baseline_trace.jsonl\" --trace-attempts 3 --capture-dir \"\$DATA/caps\" --capture-attempts 1 --capture-fps 12"
CERBERUS_PAD_FRICTION=2.0 CERBERUS_FRICTION_COMBINE=max run friction "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record $common --max_attempts 3 --report \"\$DATA/friction.json\" --trace \"\$DATA/friction_trace.jsonl\" --trace-attempts 3"
run probe "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --overwrite --probe_object --pick_kind arena --pick_object dex_cube --report \"\$DATA/probe.json\""
