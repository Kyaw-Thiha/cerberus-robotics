#!/usr/bin/env bash
# Track Q3 box runner. Runs ON THE VM (not the laptop, not inside the image).
#
#   RCLONE_CONF=$HOME/.rclone-q3.conf Q3_R2_TARGET="CR2:<bucket>/s17/q3" \
#       bash docs/arena_spike/q3/q3_box_run.sh [step]
#
# Steps: driver (default), sweep.
#
# Security: the VM never holds the repo .env. The only credential is a bucket-scoped rclone config (mode 600 on the
# host) mounted read-only at /run/secrets/q3-rclone.conf; nothing secret is printed. No Lightwheel/Hyperstack/
# RunPod/Vast/W&B key exists here, and no scene is fetched (S1 needs none).
set -uo pipefail
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
BOX=${BOX:-$HOME/cerberus-q3}
DATA=${DATA:-$HOME/cerberus-data/s17/q3}
RCLONE_CONF=${RCLONE_CONF:-$HOME/.rclone-q3.conf}
: "${Q3_R2_TARGET:?set Q3_R2_TARGET=CR2:<bucket>/s17/q3}"
BUCKET_TARGET=${Q3_R2_TARGET#CR2:}      # rclone path without the remote name
mkdir -p "$DATA"
say() { echo "[box $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$DATA/session.log"; }

run() { # run <step-name> <shell command inside the container>
  local name="$1" cmd="$2"
  say "step $name start"
  docker run --rm --gpus all --ipc=host --entrypoint bash \
    -e OMNI_KIT_ACCEPT_EULA -e CERBERUS_DRIVER -e LW_API_ENDPOINT \
    -e RCLONE_CONFIG=/run/secrets/q3-rclone.conf -e Q3_R2_TARGET \
    -v "$BOX":/workspace/cerberus \
    -v "$DATA":/workspace/cerberus-data/s17/q3 \
    -v "$RCLONE_CONF":/run/secrets/q3-rclone.conf:ro \
    "$IMG" -lc "$cmd" > "$DATA/$name.log" 2>&1
  local rc=$?
  say "step $name rc=$rc"
  # Upload whatever this step produced, even on failure (a crash still leaves evidence).
  docker run --rm -e RCLONE_CONFIG=/run/secrets/q3-rclone.conf \
    -v "$DATA":/data -v "$RCLONE_CONF":/run/secrets/q3-rclone.conf:ro \
    --entrypoint bash "$IMG" -lc \
    "rclone copy /data CR2:${BUCKET_TARGET} --s3-no-check-bucket --quiet" >/dev/null 2>&1 || true
  return $rc
}

export OMNI_KIT_ACCEPT_EULA=YES CERBERUS_DRIVER=warp LW_API_ENDPOINT=https://api-dev.lightwheel.net

step_driver() {
  run driver "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh \
docs/arena_spike/q3/driver.py --mode real --out /workspace/cerberus-data/s17/q3 \
--harness '/isaac-sim/python.sh /workspace/cerberus/docs/arena_spike/q3/s1_harness.py --headless --device cuda:0' \
--asset-dir /workspace/cerberus/data/assets/go2_arx5"
}

step_sweep() {
  run sweep "cd /workspace/cerberus && rclone copy /workspace/cerberus-data/s17/q3 \
CR2:${BUCKET_TARGET} --s3-no-check-bucket --quiet && echo swept"
}

case "${1:-driver}" in
  driver) step_driver ;;
  sweep) step_sweep ;;
  *) echo "unknown step $1 (driver|sweep)" >&2; exit 2 ;;
esac
