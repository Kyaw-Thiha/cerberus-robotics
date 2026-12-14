#!/usr/bin/env bash
# Track Q3 E-series box entry point. Runs ON THE BOX, from the repo checkout:
#
#   bash docs/arena_spike/q3/box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> [BUDGET_H=0.7]
#
# Example (session start = the Hyperstack create time in epoch seconds):
#   bash docs/arena_spike/q3/box_session.sh my-bucket s17/q/e-series $(date -d '2026-12-07T12:00:00Z' +%s) 0.7
#
# R2 access is ONLY the rclone remote `r2` from ~/.config/rclone/rclone.conf (installed by the coordinator, mode 600).
# No other credential exists on the box; nothing secret is printed. The driver takes the session start and budget and
# checks them itself before every variant and before the video. Each variant writes and uploads its own files before
# the next starts, so a crash loses one variant at most. The video is a SEPARATE docker run after all uploads.
#
# Launch environment: the image's OpenBLAS thread-shutdown/fork path crashes Kit at startup (box 1204007, exit 139,
# libscipy_openblas64_ blas_thread_shutdown_ -> __libc_fork -> libomni.platforminfo). The repo's remedy is already in
# scripts/host/kit_retry.py:218 and scripts/host/s17d_queue.sh:27; this script now passes the same three variables.
#
# Steps: prep -> experiments -> sweep -> video (only if >= 0.15 h of the session remains) -> sweep.
set -uo pipefail

BUCKET=${1:-}
PREFIX=${2:-}
SESSION_START=${3:-}
BUDGET_H=${4:-0.7}
if [ -z "$BUCKET" ] || [ -z "$PREFIX" ] || [ -z "$SESSION_START" ]; then
  echo "usage: bash docs/arena_spike/q3/box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> [BUDGET_H]" >&2
  exit 2
fi

REPO=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "not in a git checkout" >&2; exit 2; }
cd "$REPO" || exit 2
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
DATA=${DATA:-$HOME/cerberus-data/s17/q3}
RCLONE_CONF=${RCLONE_CONF:-$HOME/.config/rclone/rclone.conf}
BUDGET_H=${BUDGET_H:-0.7}
export Q3_R2_TARGET="r2:${BUCKET}/${PREFIX}"
export RCLONE_CONFIG=/run/secrets/q3-rclone.conf
mkdir -p "$DATA"
say() { echo "[box $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$DATA/session.log"; }
remaining_h() { python3 -c "import time,sys; print(max(0.0, float('$BUDGET_H') - (time.time()-float('$SESSION_START'))/3600.0))"; }

[ -f "$RCLONE_CONF" ] || { say "missing $RCLONE_CONF (the scoped r2 config)"; exit 2; }

run() {  # run <step> <shell command inside the image>
  local name="$1" cmd="$2"
  say "step $name start (remaining $(remaining_h) h)"
  docker run --rm --gpus all --ipc=host --entrypoint bash \
    -e OMNI_KIT_ACCEPT_EULA=YES -e CERBERUS_DRIVER=warp -e LW_API_ENDPOINT=https://api-dev.lightwheel.net \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONFAULTHANDLER=1 \
    -e RCLONE_CONFIG=/run/secrets/q3-rclone.conf -e Q3_R2_TARGET \
    -v "$REPO":/workspace/cerberus \
    -v "$DATA":/workspace/cerberus-data/s17/q3 \
    -v "$RCLONE_CONF":/run/secrets/q3-rclone.conf:ro \
    "$IMG" -lc "$cmd" > "$DATA/$name.log" 2>&1
  local rc=$?
  say "step $name rc=$rc"
  sweep
  return $rc
}

sweep() {
  docker run --rm -e RCLONE_CONFIG=/run/secrets/q3-rclone.conf --entrypoint bash \
    -v "$DATA":/data -v "$RCLONE_CONF":/run/secrets/q3-rclone.conf:ro "$IMG" -lc \
    "rclone copy /data \"$Q3_R2_TARGET\" --s3-no-check-bucket --quiet" >/dev/null 2>&1
}

step_prep() {
  run prep "cd /workspace/cerberus && /isaac-sim/python.sh - <<'PY'
import hashlib, pathlib, sys
fatal = False
warnings = []
for name in ('go2_arx5_patched.usd', 'go2_arx5_padboxes.usd', 'go2_arx5.urdf'):
    p = pathlib.Path('data/assets/go2_arx5') / name
    if not p.is_file():
        print('MISSING', p); fatal = True; continue
    print('asset', name, p.stat().st_size, hashlib.md5(p.read_bytes()).hexdigest()[:12])
try:
    import torch
    cuda = torch.cuda.is_available()
    print('torch cuda', cuda, torch.cuda.get_device_name(0) if cuda else '')
    if not cuda:
        fatal = True
except Exception as exc:
    print('torch check failed', exc); fatal = True
# The read-back gate needs pxr.Usd/UsdPhysics; PhysxSchema is only registered by the omni.physx extension at Kit
# startup, so its absence in this bare interpreter is a warning, not a failure (box 1204007 printed it yet launched).
try:
    from pxr import Usd, UsdPhysics  # noqa: F401
    print('pxr.Usd/UsdPhysics import ok')
except Exception as exc:
    print('pxr.Usd/UsdPhysics import FAILED', exc); fatal = True
try:
    from pxr import PhysxSchema  # noqa: F401
    print('PhysxSchema present (bare interpreter)')
except Exception as exc:
    warnings.append('PhysxSchema absent in this bare interpreter: ' + str(exc))
if fatal:
    print('PREP_FAILED')
    sys.exit(1)
for w in warnings:
    print('WARN', w)
if warnings:
    print('PREP_OK_WITH_WARNINGS (assets+torch+Usd ok; PhysxSchema unverified outside Kit)')
else:
    print('PREP_OK')
sys.exit(0)
PY"
}

step_experiments() {
  run experiments "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh \
docs/arena_spike/q3/q3_arena_driver.py --mode real --stage e \
--out /workspace/cerberus-data/s17/q3 --asset-dir /workspace/cerberus/data/assets/go2_arx5 \
--attempts 3 --r2-target \"$Q3_R2_TARGET\" \
--session-start $SESSION_START --session-budget-h $BUDGET_H --timeout 600"
}

step_video_one() {  # one recording per process: Kit launches once
  local name="$1" single="${2:-}"
  local extra=""
  [ "$single" = "single" ] && extra="--single-camera --width 480 --height 270"
  run "video_$name$([ -n "$single" ] && echo _single)" "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh \
docs/arena_spike/q3/q3_video.py --plan /workspace/cerberus-data/s17/q3/video_plan.json --name $name \
--out-dir /workspace/cerberus-data/s17/q3/video/$name \
--asset-dir /workspace/cerberus/data/assets/go2_arx5 --r2-target \"$Q3_R2_TARGET\" $extra"
}

step_video() {
  if [ ! -f "$DATA/video_plan.json" ]; then say "no video_plan.json; skipping video"; return 0; fi
  local rem names name rc
  rem=$(remaining_h)
  if python3 -c "import sys; sys.exit(0 if float('$rem') < 0.15 else 1)"; then
    say "video skipped: remaining ${rem} h < 0.15 h"
    return 0
  fi
  names=$(python3 -c "import json; d=json.load(open('$DATA/video_plan.json')); print(' '.join(e['name'] for e in d.get('entries') or []) if d.get('run') else '')")
  for name in $names; do
    if python3 -c "import sys; sys.exit(0 if float('$(remaining_h)') < 0.15 else 1)"; then
      say "video budget exhausted before $name"
      break
    fi
    step_video_one "$name" || { say "video $name failed; retrying once at 640x360 single camera"; step_video_one "$name" single || say "video $name failed twice (stills, if any, were uploaded)"; }
  done
  # stopped copies are made in q3_video.py with ffmpeg; nothing else to do here.
}

say "session start $SESSION_START, budget ${BUDGET_H} h, R2 target $Q3_R2_TARGET"
step_prep || { say "prep failed: assets or GPU missing; stopping"; exit 3; }
step_experiments
rc=$?
say "experiments rc=$rc"
step_video
step_final=$?
say "video step rc=$step_final"
sweep
say "done (experiments rc=$rc, video rc=$step_final)"
exit $rc
