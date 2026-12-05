#!/usr/bin/env bash
# Track Q3 continuation runner, ON THE VM. Q2's Arena path only; no hand-built env.
#   RCLONE_CONF=~/.rclone-q3.conf Q3_R2_TARGET="CR2:<bucket>/s17/q3" bash q3_box_run2.sh [control|variants|sweep]
# Hard stop rules: if the control cannot build an env, save logs and stop (a box problem, not a Lab hunt).
set -uo pipefail
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
BOX=${BOX:-$HOME/cerberus-q3}
DATA=${DATA:-$HOME/cerberus-data/s17/q3}
RCLONE_CONF=${RCLONE_CONF:-$HOME/.rclone-q3.conf}
: "${Q3_R2_TARGET:?set Q3_R2_TARGET=CR2:<bucket>/s17/q3}"
mkdir -p "$DATA"
say() { echo "[box $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$DATA/session2.log"; }

run() {
  local name="$1" cmd="$2"
  say "step $name start"
  docker run --rm --gpus all --ipc=host --entrypoint bash \
    -e OMNI_KIT_ACCEPT_EULA -e CERBERUS_DRIVER -e LW_API_ENDPOINT -e CERBERUS_FUSED_USD -e CERBERUS_GO2_ARX5_USD \
    -e RCLONE_CONFIG=/run/secrets/q3-rclone.conf -e Q3_R2_TARGET \
    -v "$BOX":/workspace/cerberus -v "$DATA":/workspace/cerberus-data/s17/q3 \
    -v "$RCLONE_CONF":/run/secrets/q3-rclone.conf:ro \
    "$IMG" -lc "$cmd" > "$DATA/$name.log" 2>&1
  local rc=$?
  say "step $name rc=$rc"
  docker run --rm -e RCLONE_CONFIG=/run/secrets/q3-rclone.conf \
    -v "$DATA":/data -v "$RCLONE_CONF":/run/secrets/q3-rclone.conf:ro --entrypoint bash "$IMG" -lc \
    "rclone copy /data \"CR2:${Q3_R2_TARGET#CR2:}\" --s3-no-check-bucket --quiet" >/dev/null 2>&1 || true
  return $rc
}
export OMNI_KIT_ACCEPT_EULA=YES CERBERUS_DRIVER=warp LW_API_ENDPOINT=https://api-dev.lightwheel.net

step_control() {  # Q2's known-good one-attempt smoke, on the patched asset, no overrides
  run control "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh \
docs/arena_spike/q3/q3_arena_run.py --variant CONTROL --overrides '{}' --attempts 1 \
--out-dir /workspace/cerberus-data/s17/q3/control --trace /workspace/cerberus-data/s17/q3/control/trace.jsonl \
--asset /workspace/cerberus/data/assets/go2_arx5/go2_arx5_patched.usd"
}

step_variants() {
  run variants "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh \
docs/arena_spike/q3/q3_arena_driver.py --mode real --out /workspace/cerberus-data/s17/q3/arena \
--asset-dir /workspace/cerberus/data/assets/go2_arx5 --attempts 3"
}

case "${1:-control}" in
  control) step_control ;;
  variants) step_variants ;;
  *) echo "unknown step $1 (control|variants)" >&2; exit 2 ;;
esac
