#!/usr/bin/env bash
# Q5 camera session entry point. Runs ON THE BOX, from the repo checkout:
#
#   bash docs/arena_spike/q5/cam_box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> [CAP_H] [CAP_USD]
#   bash docs/arena_spike/q5/cam_box_session.sh ... --dry-run     # print every command, run none
#
# Example (session start = the Hyperstack box CREATE time, epoch seconds):
#   bash docs/arena_spike/q5/cam_box_session.sh my-bucket s17/q5/cam \
#       $(date -d '2026-12-14T09:00:00Z' +%s)
#
# Caps: 2.5 h / 2.8 USD at 1.09 USD/h (docs/arena_spike/q5/SPEND.md). No new run starts after 2.0 h elapsed from
# the create epoch; that writes STOPPED_AT_2H and the session reports instead. Steps: prep -> gate ->
# (1) camera proof fixed -> (2) camera proof body -> (3) four place tests -> sweep after every step.
# R2 access is ONLY the scoped rclone config mounted read-only at /run/secrets/q5-rclone.conf; nothing secret is
# printed. The host data dir is outside the container, so a container failure leaves logs for the next sweep.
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
CAP_H=${4:-2.5}
CAP_USD=${5:-2.8}
STOP_H=${STOP_H:-2.0}
RATE_USD_PER_H=${RATE_USD_PER_H:-1.09}
if [ -z "$BUCKET" ] || [ -z "$PREFIX" ] || [ -z "$SESSION_START" ]; then
  echo "usage: bash docs/arena_spike/q5/cam_box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> [CAP_H=2.5] [CAP_USD=2.8] [--dry-run]" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../../.." && pwd) || { echo "cannot locate the repo root" >&2; exit 2; }
cd "$REPO" || exit 2
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
DATA=${DATA:-$HOME/cerberus-data/s17/q5}
CONTAINER_DATA=/workspace/cerberus-data/s17/q5
RCLONE_CONF=${RCLONE_CONF:-$HOME/.config/rclone/rclone.conf}
MOUNT_CONF=/run/secrets/q5-rclone.conf
SPEC_TOOL=$REPO/docs/arena_spike/q5/q5_spec.py
PLACE_CHECK=$REPO/docs/arena_spike/q5/q5_place_check.py
export Q5_R2_TARGET="r2:${BUCKET}/${PREFIX}"
export RCLONE_CONFIG="$MOUNT_CONF"

if [ "$DRY" = 0 ]; then
  mkdir -p "$DATA" || exit 2
  [ -f "$RCLONE_CONF" ] || { echo "missing $RCLONE_CONF (the scoped r2 config)" >&2; exit 2; }
fi

say() {
  if [ "$DRY" = 1 ]; then echo "[dry-run] $*"; else echo "[box $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$DATA/session.log"; fi
}
elapsed_h() { python3 -c "import time; print(round(max(0.0, (time.time()-float('$SESSION_START'))/3600.0), 4))"; }
remaining_h() { python3 -c "import time; print(round(max(0.0, float('$CAP_H') - (time.time()-float('$SESSION_START'))/3600.0), 4))"; }
remaining_usd() { python3 -c "import time; print(round(max(0.0, float('$CAP_USD') - (time.time()-float('$SESSION_START'))/3600.0*float('$RATE_USD_PER_H')), 4))"; }
cap_elapsed_h() { python3 -c "print(round(min(float('$CAP_H'), float('$CAP_USD')/float('$RATE_USD_PER_H')), 4))"; }
# Seconds any single experiment container may run: the remaining session budget minus a 60 s sweep
# margin. A hung Kit run then dies at the cap instead of outliving the approved spend.
budget_timeout_s() {
  python3 -c "import time
cap = min(float('$CAP_H'), float('$CAP_USD') / float('$RATE_USD_PER_H'))
left = cap - (time.time() - float('$SESSION_START')) / 3600.0
print(int(max(30.0, left * 3600.0 - 60.0)))"
}

# stop_new: no new run after STOP_H elapsed. Writes the marker once and returns 1 (caller skips the launch).
STOPPED=0
stop_new() {
  if python3 -c "import sys; sys.exit(0 if (float('$(elapsed_h)') >= min(float('$STOP_H'), float('$(cap_elapsed_h)'))) else 1)"; then
    if [ "$STOPPED" = 0 ]; then
      STOPPED=1
      if [ "$DRY" = 1 ]; then
        echo "[dry-run] STOPPED_AT_2H marker -> $DATA/STOPPED_AT_2H"
      else
        touch "$DATA/STOPPED_AT_2H"
        say "STOPPED_AT_2H: elapsed $(elapsed_h) h >= $STOP_H h; no new run launched"
      fi
    fi
    return 1
  fi
  return 0
}

CONTAINER_ARGV=()
container_argv() {  # container_argv <shell command inside the image> -> fills CONTAINER_ARGV
  CONTAINER_ARGV=(docker run --rm --gpus all --ipc=host --entrypoint bash
    -e OMNI_KIT_ACCEPT_EULA=YES -e CERBERUS_DRIVER=warp -e LW_API_ENDPOINT=https://api-dev.lightwheel.net
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONFAULTHANDLER=1
    -e "RCLONE_CONFIG=$MOUNT_CONF" -e "Q5_R2_TARGET=$Q5_R2_TARGET"
    -v "$REPO:/workspace/cerberus" -v "$DATA:/workspace/cerberus-data/s17/q5"
    -v "$RCLONE_CONF:$MOUNT_CONF:ro" "$IMG" -lc "$1")
}

container_cmd() {  # printable form, for --dry-run
  container_argv "$1"
  printf '%q ' "${CONTAINER_ARGV[@]}"
  echo
}

sweep() {
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] docker run --rm -e RCLONE_CONFIG=$MOUNT_CONF --entrypoint bash -v $DATA:/data -v $RCLONE_CONF:$MOUNT_CONF:ro $IMG -lc \"timeout 180 rclone copy /data $Q5_R2_TARGET --s3-no-check-bucket --quiet\""
    return 0
  fi
  docker run --rm -e RCLONE_CONFIG="$MOUNT_CONF" --entrypoint bash \
    -v "$DATA":/data -v "$RCLONE_CONF":"$MOUNT_CONF":ro "$IMG" -lc \
    "timeout 180 rclone copy /data \"$Q5_R2_TARGET\" --s3-no-check-bucket --quiet" >/dev/null 2>&1
}

run() {  # run <step> <command inside the image>
  local name="$1" cmd="$2"
  stop_new || return 0
  say "step $name start (elapsed $(elapsed_h) h, remaining $(remaining_h) h / \$$(remaining_usd))"
  local timeout_s
  timeout_s=$(budget_timeout_s)
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] timeout ${timeout_s}s $(container_cmd "$cmd")"
    sweep
    return 0
  fi
  container_argv "$cmd"
  timeout "$timeout_s" "${CONTAINER_ARGV[@]}" > "$DATA/$name.log" 2>&1
  local rc=$?
  if [ "$rc" -eq 124 ]; then
    say "step $name CAPPED by the remaining budget (timeout ${timeout_s}s); still sweeping"
  fi
  say "step $name rc=$rc"
  sweep
  return $rc
}

make_spec() { python3 "$SPEC_TOOL" "$@"; }

run_pick() {  # run_pick <name> <spec json>
  local name="$1" spec="$2"
  run "$name" "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh docs/arena_spike/q4/q4_run.py \
--variant $name --attempts 1 --out-dir $CONTAINER_DATA/$name --spec-json '$spec'"
}

is_oom() {  # is_oom <step>
  [ -f "$DATA/$1.log" ] && grep -qE 'OUT_OF_DEVICE_MEMORY|RTX OOM|vkAllocateMemory|CUDA out of memory|OutOfMemory' "$DATA/$1.log" 2>/dev/null
}

step_prep() {
  local prep
  prep=$(cat <<'PY'
import hashlib, pathlib, sys
fatal = False
warnings = []
required = ('go2_arx5_patched.usd', 'go2_arx5_padboxes.usd')
base = pathlib.Path('data/assets/go2_arx5')
for name in required:
    p = base / name
    if not p.is_file():
        print('MISSING', p); fatal = True
        continue
    print('asset', name, p.stat().st_size, hashlib.md5(p.read_bytes()).hexdigest())
# Mirror q4_kin.DEFAULT_URDF: the box may ship a top-level copy, a plain checkout has urdf/.
urdf = base / 'go2_arx5.urdf'
if not urdf.is_file():
    urdf = base / 'urdf' / 'go2_arx5.urdf'
if urdf.is_file():
    print('asset urdf', urdf, urdf.stat().st_size, hashlib.md5(urdf.read_bytes()).hexdigest())
else:
    print('MISSING URDF', urdf); fatal = True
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
    sys.path.insert(0, 'docs/arena_spike/q5')
    import q5_spec
    print('q5_spec import ok', sorted(q5_spec.committed_config().items()))
except Exception as exc:
    warnings.append('q5_spec import failed: ' + str(exc))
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
    sweep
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
    say "GATE_FAILED torch says CUDA unavailable while nvidia-smi is healthy: stop"
    return 4
  fi
  say "GATE_OK"
  return 0
}

# (1) camera proof, fixed global camera, from the working pick config. RTX OOM ladder: 224 -> 128 -> --no-stills.
step_camera_fixed() {
  local spec224 spec128 specnostills
  spec224=$(make_spec --camera-mode fixed --camera-resolution 224 \
    --camera-proof-dir "$CONTAINER_DATA/cam_fixed/proof")
  spec128=$(make_spec --camera-mode fixed --camera-resolution 128 \
    --camera-proof-dir "$CONTAINER_DATA/cam_fixed_128/proof")
  specnostills=$(make_spec --camera-mode fixed --camera-resolution 128 --no-stills)
  if [ "$DRY" = 1 ]; then
    say "camera proof fixed: one env, 224x224, pad boxes G2, hold as_run"
    run_pick cam_fixed "$spec224"
    say "camera proof fixed: ONLY IF RTX OOM -> 128x128"
    run_pick cam_fixed_128 "$spec128"
    say "camera proof fixed: ONLY IF the 128 OOMs again -> --no-stills (missing evidence is a result, not a retry)"
    run_pick cam_fixed_nostills "$specnostills"
    return 0
  fi
  run_pick cam_fixed "$spec224"
  local rc=$?
  if [ "$rc" -ne 0 ] && is_oom cam_fixed; then
    say "cam_fixed: RTX OOM signature; retrying at 128x128"
    run_pick cam_fixed_128 "$spec128"
    rc=$?
    if [ "$rc" -ne 0 ] && is_oom cam_fixed_128; then
      say "cam_fixed_128: RTX OOM again; retrying with --no-stills"
      run_pick cam_fixed_nostills "$specnostills"
      rc=$?
    fi
  fi
  say "camera proof fixed: rc=$rc"
  return "$rc"
}

# (2) same one attempt with the Go2 body front camera, to decide the default per task.
step_camera_body() {
  local spec
  spec=$(make_spec --camera-mode body --camera-resolution 224 \
    --camera-proof-dir "$CONTAINER_DATA/cam_body/proof")
  say "camera proof body: one env, 224x224, body front camera"
  run_pick cam_body "$spec"
}

# (2b) diagnostic: does the HDF5 recorder store camera_obs when an episode is exported (EXPORT_ALL)? One attempt.
step_camera_hdf5() {
  local spec
  spec=$(make_spec --camera-mode fixed --camera-resolution 128 --export-all \
    --camera-proof-dir "$CONTAINER_DATA/cam_hdf5/proof")
  say "camera hdf5 check: fixed 128x128, --export_all (diagnostic only)"
  run_pick cam_hdf5 "$spec"
}

# (3) place tests, cameras off, same pick command; one attempt each.
place_case() {  # place_case <name> <q5_spec args...>
  local name="$1"; shift
  local spec
  spec=$(make_spec "$@")
  run_pick "place_$name" "$spec"
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] python3 $PLACE_CHECK $DATA/place_$name/trace.jsonl $DATA/place_$name/report.json $DATA/place_results.jsonl"
    return 0
  fi
  python3 "$PLACE_CHECK" "$DATA/place_$name/trace.jsonl" "$DATA/place_$name/report.json" \
    "$DATA/place_results.jsonl" >> "$DATA/place_$name.verdict.log" 2>&1 || true
  say "place_$name verdict: $(python3 "$PLACE_CHECK" "$DATA/place_$name/trace.jsonl" "$DATA/place_$name/report.json" 2>/dev/null | tail -1)"
}

say "session start $SESSION_START, caps ${CAP_H} h / \$${CAP_USD}, rate ${RATE_USD_PER_H} USD/h, stop new launches at ${STOP_H} h"
say "R2 target $Q5_R2_TARGET"
step_prep || { say "prep failed: assets or GPU missing; stopping"; exit 3; }
step_gate || { say "gate failed; stopping before any launch"; exit 3; }

# Q5_STEPS (default: everything) selects steps for a re-run on the same box, e.g. Q5_STEPS="cam" or "place".
STEPS=${Q5_STEPS:-cam place}
case " $STEPS " in *" cam "*)
step_camera_fixed
say "camera proof fixed rc=$?"
step_camera_body
say "camera proof body rc=$?"
;; esac

case " $STEPS " in *" hdf5 "*)
step_camera_hdf5
say "camera hdf5 rc=$?"
;; esac

case " $STEPS " in *" place "*)
place_case baseline
place_case hold --place-hold-steps 40
place_case slow --descend-place-speed-scale 0.5
place_case fwd --grasp-forward-offset-m 0.0636
;; esac

sweep
say "done (elapsed $(elapsed_h) h, remaining $(remaining_h) h / \$$(remaining_usd)); STOPPED_AT_2H=$STOPPED"
exit 0
