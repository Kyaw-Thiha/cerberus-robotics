#!/usr/bin/env bash
# Q4 ladder box entry point. Runs ON THE BOX, from the repo checkout:
#
#   bash docs/arena_spike/q4/q4_box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> <CAP_H> <CAP_USD>
#   bash docs/arena_spike/q4/q4_box_session.sh ... --dry-run     # print every command, run none
#
# Example (session start = the Hyperstack box CREATE time, epoch seconds):
#   bash docs/arena_spike/q4/q4_box_session.sh my-bucket s17/q4/ladder \
#       $(date -d '2026-12-07T12:00:00Z' +%s) 2.5 2.7
#
# R2 access is ONLY the scoped rclone config mounted read-only at /run/secrets/q4-rclone.conf; no other credential
# exists on the box and nothing secret is printed. Steps: prep -> gate -> ladder -> sweep after every step ->
# video (separate launches, only if >= 0.15 h remain and every upload is done). The host data dir is outside the
# container, so a container failure leaves the logs on the host and the next sweep uploads them.
#
# The driver enforces the ladder budget itself (2.5 h AND 2.7 USD from the create epoch, price 1.086559 USD/h).
# This script does not create, power off or delete the box.
set -uo pipefail

DRY=0
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    *) ARGS+=("$arg") ;;
  esac
done
set -- "${ARGS[@]}"

BUCKET=${1:-}
PREFIX=${2:-}
SESSION_START=${3:-}
CAP_H=${4:-}
CAP_USD=${5:-}
if [ -z "$BUCKET" ] || [ -z "$PREFIX" ] || [ -z "$SESSION_START" ] || [ -z "$CAP_H" ] || [ -z "$CAP_USD" ]; then
  echo "usage: bash docs/arena_spike/q4/q4_box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> <CAP_H> <CAP_USD> [--dry-run]" >&2
  exit 2
fi

REPO=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "not in a git checkout" >&2; exit 2; }
cd "$REPO" || exit 2
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
DATA=${DATA:-$HOME/cerberus-data/s17/q4}
RCLONE_CONF=${RCLONE_CONF:-$HOME/.config/rclone/rclone.conf}
MOUNT_CONF=/run/secrets/q4-rclone.conf
export Q4_R2_TARGET="r2:${BUCKET}/${PREFIX}"
export RCLONE_CONFIG="$MOUNT_CONF"

if [ "$DRY" = 0 ]; then
  mkdir -p "$DATA"
  [ -f "$RCLONE_CONF" ] || { echo "missing $RCLONE_CONF (the scoped r2 config)" >&2; exit 2; }
fi

say() {
  if [ "$DRY" = 1 ]; then echo "[dry-run] $*"; else echo "[box $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$DATA/session.log"; fi
}
remaining_h() { python3 -c "import time; print(round(max(0.0, float('$CAP_H') - (time.time()-float('$SESSION_START'))/3600.0), 4))"; }
remaining_usd() { python3 -c "import time; print(round(max(0.0, float('$CAP_USD') - (time.time()-float('$SESSION_START'))/3600.0*1.086559), 4))"; }

CONTAINER_ARGV=()
container_argv() {  # container_argv <shell command inside the image> -> fills CONTAINER_ARGV
  CONTAINER_ARGV=(docker run --rm --gpus all --ipc=host --entrypoint bash
    -e OMNI_KIT_ACCEPT_EULA=YES -e CERBERUS_DRIVER=warp -e LW_API_ENDPOINT=https://api-dev.lightwheel.net
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONFAULTHANDLER=1
    -e "RCLONE_CONFIG=$MOUNT_CONF" -e "Q4_R2_TARGET=$Q4_R2_TARGET"
    -v "$REPO:/workspace/cerberus" -v "$DATA:/workspace/cerberus-data/s17/q4"
    -v "$RCLONE_CONF:$MOUNT_CONF:ro" "$IMG" -lc "$1")
}

container_cmd() {  # printable form, for --dry-run
  container_argv "$1"
  printf '%q ' "${CONTAINER_ARGV[@]}"
  echo
}

sweep() {
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] docker run --rm -e RCLONE_CONFIG=$MOUNT_CONF --entrypoint bash -v $DATA:/data -v $RCLONE_CONF:$MOUNT_CONF:ro $IMG -lc \"timeout 180 rclone copy /data $Q4_R2_TARGET --s3-no-check-bucket --quiet\""
    return 0
  fi
  docker run --rm -e RCLONE_CONFIG="$MOUNT_CONF" --entrypoint bash \
    -v "$DATA":/data -v "$RCLONE_CONF":"$MOUNT_CONF":ro "$IMG" -lc \
    "timeout 180 rclone copy /data \"$Q4_R2_TARGET\" --s3-no-check-bucket --quiet" >/dev/null 2>&1
}

run() {  # run <step> <command inside the image>
  local name="$1" cmd="$2"
  say "step $name start (remaining $(remaining_h) h / \$$(remaining_usd))"
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] $(container_cmd "$cmd")"
    sweep
    return 0
  fi
  container_argv "$cmd"
  "${CONTAINER_ARGV[@]}" > "$DATA/$name.log" 2>&1
  local rc=$?
  say "step $name rc=$rc"
  sweep
  return $rc
}

step_prep() {
  local prep
  prep=$(cat <<'PY'
import hashlib, pathlib, sys
fatal = False
warnings = []
required = ('go2_arx5_patched.usd', 'go2_arx5_padboxes.usd', 'go2_arx5.urdf')
optional = ('go2_arx5_padboxes10.usd',)
base = pathlib.Path('data/assets/go2_arx5')
for name in required + optional:
    p = base / name
    if not p.is_file():
        if name in optional:
            warnings.append('optional asset missing: ' + name + ' (G2_10mm would be NOT RUN)')
        else:
            print('MISSING', p); fatal = True
        continue
    print('asset', name, p.stat().st_size, hashlib.md5(p.read_bytes()).hexdigest())
print('assets_present', sorted(x.name for x in base.glob('*.usd')))
try:
    import torch
    cuda = torch.cuda.is_available()
    print('torch cuda', cuda, torch.cuda.get_device_name(0) if cuda else '')
    if not cuda:
        fatal = True
except Exception as exc:
    print('torch check failed', exc); fatal = True
try:
    from pxr import Usd, UsdPhysics  # noqa: F401
    print('pxr.Usd/UsdPhysics import ok')
except Exception as exc:
    print('pxr.Usd/UsdPhysics import FAILED', exc); fatal = True
try:
    from pxr import PhysxSchema  # noqa: F401
    print('PhysxSchema present (bare interpreter)')
except Exception:
    warnings.append('PhysxSchema absent in this bare interpreter (expected outside Kit)')
try:
    import sys as _s
    _s.path.insert(0, 'docs/arena_spike/q4')
    import q4_physics
    print('q4_physics import ok')
except Exception as exc:
    warnings.append('q4_physics import failed: ' + str(exc))
if fatal:
    print('PREP_FAILED')
    sys.exit(1)
for w in warnings:
    print('WARN', w)
print('PREP_OK_WITH_WARNINGS' if warnings else 'PREP_OK')
PY
)
  run prep "cd /workspace/cerberus && /isaac-sim/python.sh - <<'PY'
$prep
PY"
}

step_gate() {
  say "step gate start"
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] docker run --rm --gpus all --entrypoint nvidia-smi $IMG -L"
    echo "[dry-run] docker run --rm --gpus all --entrypoint /isaac-sim/python.sh $IMG -c \"import torch;print(torch.cuda.is_available())\""
    return 0
  fi
  local nv torch trc nrc
  nv=$(docker run --rm --gpus all --entrypoint nvidia-smi "$IMG" -L 2>&1); nrc=$?
  torch=$(docker run --rm --gpus all --entrypoint /isaac-sim/python.sh "$IMG" -c \
    "import torch;print(torch.cuda.is_available())" 2>&1); trc=$?
  printf '%s\n' "$nv" > "$DATA/gate_nvidia_smi.log"
  printf '%s\n' "$torch" > "$DATA/gate_torch.log"
  say "gate nvidia-smi rc=$nrc: $(printf '%s' "$nv" | head -2 | tr '\n' ' ')"
  say "gate torch rc=$trc: $(printf '%s' "$torch" | tail -1)"
  sweep
  if [ $nrc -ne 0 ]; then say "GATE_FAILED nvidia-smi (rc=$nrc): do not launch"; return 3; fi
  if ! printf '%s' "$torch" | grep -q 'True'; then
    say "GATE_FAILED torch says CUDA unavailable while nvidia-smi is healthy (box 1204088 failure): stop"
    return 4
  fi
  say "GATE_OK"
  return 0
}

step_ladder() {
  local resume=""
  [ -f "$DATA/ladder_state.json" ] && resume="--resume"
  [ -n "$resume" ] && say "ladder_state.json found: passing --resume"
  run ladder "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh docs/arena_spike/q4/q4_ladder_driver.py \
--mode real --out /workspace/cerberus-data/s17/q4 --r2-target \"$Q4_R2_TARGET\" \
--session-start-epoch $SESSION_START --cap-h $CAP_H --cap-usd $CAP_USD --no-stills $resume ${Q4_DRIVER_EXTRA:-}"
}

step_video_one() {  # one recording per process: Kit launches once
  local name="$1" single="${2:-}"
  local extra=""
  [ "$single" = "single" ] && extra="--single-camera --width 480 --height 270"
  run "video_$name$([ -n "$single" ] && echo _single)" "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh \
docs/arena_spike/q4/q4_video.py --plan /workspace/cerberus-data/s17/q4/video_plan.json --name $name \
--out-dir /workspace/cerberus-data/s17/q4/video/$name --r2-target \"$Q4_R2_TARGET\" $extra"
}

step_video() {
  if [ "$DRY" = 1 ]; then
    say "video step: plan file $DATA/video_plan.json, one launch per entry, only if >= 0.15 h remain after uploads"
    step_video_one K0
    return 0
  fi
  if [ ! -f "$DATA/video_plan.json" ]; then say "no video_plan.json; skipping video"; return 0; fi
  if python3 -c "import sys; sys.exit(0 if float('$(remaining_h)') < 0.15 else 1)"; then
    say "video skipped: remaining $(remaining_h) h < 0.15 h"
    return 0
  fi
  local names name
  names=$(python3 -c "import json; d=json.load(open('$DATA/video_plan.json')); print(' '.join(e['name'] for e in d.get('entries') or []) if d.get('run') else '')")
  [ -z "$names" ] && { say "video plan says run=false; skipping"; return 0; }
  for name in $names; do
    if python3 -c "import sys; sys.exit(0 if float('$(remaining_h)') < 0.15 else 1)"; then
      say "video budget exhausted before $name"; break
    fi
    if step_video_one "$name"; then
      continue
    else
      video_rc=$?
    fi
    # N4: q4_video.py's own contract is rc 4 = RTX OOM (retry allowed) and rc 5 = no capture support (do not
    # retry). The raw signature is only a fallback for a launcher that lost the exit code.
    if [ "$video_rc" -eq 4 ] || grep -qE "NO VIDEO: RTX OOM signature|OUT_OF_DEVICE_MEMORY|vkAllocateMemory" \
        "$DATA/video_$name.log" 2>/dev/null; then
      say "video $name: RTX OOM (rc=$video_rc); retrying once at 480x270 single camera"
      step_video_one "$name" single || say "video $name failed twice at the OOM path (stills, if any, were uploaded)"
    else
      say "video $name NOT AVAILABLE (rc=$video_rc: the runner reported no capture): not retrying"
      say "video step NOT AVAILABLE (the experiment data and stills are unaffected)"
      break
    fi
  done
}

say "session start $SESSION_START, caps ${CAP_H} h / \$${CAP_USD}, R2 target $Q4_R2_TARGET"
step_prep || { say "prep failed: assets or GPU missing; stopping"; exit 3; }
step_gate || { say "gate failed; stopping before any launch"; exit 3; }
step_ladder
ladder_rc=$?
say "ladder rc=$ladder_rc"
if [ "${Q4_SKIP_VIDEO:-0}" = 1 ]; then say "video skipped (Q4_SKIP_VIDEO=1)"; video_rc=0; else step_video; video_rc=$?; fi
say "video step rc=$video_rc"
sweep
say "done (ladder rc=$ladder_rc, video rc=$video_rc, remaining $(remaining_h) h / \$$(remaining_usd))"
exit "$ladder_rc"
