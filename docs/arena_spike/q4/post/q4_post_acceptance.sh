#!/usr/bin/env bash
# Q4 post-acceptance entry point: seed demos -> annotate -> generate -> save HDF5 -> convert -> upload.
# Runs ON THE BOX, from the repo checkout, ONLY after the ladder wrote committed_config.json with passed=true.
#
#   bash docs/arena_spike/q4/post/q4_post_acceptance.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> \
#       <CAP_H> <CAP_USD> <COMMITTED_CONFIG_JSON>
#   bash docs/arena_spike/q4/post/q4_post_acceptance.sh ... --dry-run     # print every command, run none
#
# Example (session start = the Hyperstack box CREATE epoch; the ladder's own session, so the cap is shared):
#   bash docs/arena_spike/q4/post/q4_post_acceptance.sh my-bucket s17/q4 \
#       $(date -d '2026-12-07T12:00:00Z' +%s) 2.5 2.7 \
#       /workspace/cerberus-data/s17/q4/committed_config.json
#
# Conventions are q4_box_session.sh's: one image, the repo and the session data dir mounted, R2 access ONLY through
# the scoped rclone config mounted read-only at /run/secrets/q4-rclone.conf (no repo .env, no other keys), threads
# pinned, GPU gate before every launch, Kit startup-crash retry through q3_launch, upload after every step.
#
# Artefacts (host $DATA, uploaded to <PREFIX>/post/...):
#   committed_config.json  copy of the ladder's accepted config (provenance)
#   version/               lerobot_version.json   (v2.1 vs the trainer's v3.0)
#   seed/                  demos.hdf5 (+ trace.jsonl, report.json), step.json, launch.json, run.log
#   annotated/             demos.hdf5, report.json
#   generated/             demos.hdf5 (the Mimic output), report.json
#   lerobot/               v3.0 dataset (meta/, data/, meta/episodes/)
#   convert/, session.log, POST_DONE | POST_FAILED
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
CONFIG=${6:-}
if [ -z "$BUCKET" ] || [ -z "$PREFIX" ] || [ -z "$SESSION_START" ] || [ -z "$CAP_H" ] || [ -z "$CAP_USD" ] \
   || [ -z "$CONFIG" ]; then
  echo "usage: bash docs/arena_spike/q4/post/q4_post_acceptance.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> <CAP_H> <CAP_USD> <COMMITTED_CONFIG_JSON> [--dry-run]" >&2
  exit 2
fi

REPO=$(git rev-parse --show-toplevel 2>/dev/null) || { echo "not in a git checkout" >&2; exit 2; }
cd "$REPO" || exit 2
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
DATA_HOME=${DATA_HOME:-$HOME/cerberus-data/s17/q4}
DATA=$DATA_HOME/post
RCLONE_CONF=${RCLONE_CONF:-$HOME/.config/rclone/rclone.conf}
MOUNT_CONF=/run/secrets/q4-rclone.conf
IN_HOME=/workspace/cerberus-data/s17/q4
IN_POST=$IN_HOME/post
export Q4_R2_TARGET="r2:${BUCKET}/${PREFIX}/post"
export RCLONE_CONFIG="$MOUNT_CONF"
export ARENA_ROOT=${ARENA_ROOT:-}

if [ "$DRY" = 0 ]; then
  mkdir -p "$DATA"
  [ -f "$RCLONE_CONF" ] || { echo "missing $RCLONE_CONF (the scoped r2 config)" >&2; exit 2; }
fi

# The config may be given as a host path or a container path; both are accepted.
if [ "$DRY" = 0 ] && [ ! -f "$CONFIG" ] && [ -f "$DATA_HOME/$(basename "$CONFIG")" ]; then
  CONFIG="$DATA_HOME/$(basename "$CONFIG")"
fi
IN_CONFIG=$CONFIG
case "$CONFIG" in
  "$DATA_HOME"/*) IN_CONFIG="$IN_HOME/${CONFIG#"$DATA_HOME"/}" ;;
  /workspace/*) IN_CONFIG="$CONFIG" ;;
esac

say() {
  if [ "$DRY" = 1 ]; then echo "[dry-run] $*"; else echo "[post $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$DATA/session.log"; fi
}
# Same arithmetic as q4_box_session.sh; the authority is q4_budget.Budget (price 1.086559 USD/h).
remaining_h() { [ "$DRY" = 1 ] && { echo NA; return; }; python3 -c "import time; print(round(max(0.0, float('$CAP_H') - (time.time()-float('$SESSION_START'))/3600.0), 4))"; }
remaining_usd() { [ "$DRY" = 1 ] && { echo NA; return; }; python3 -c "import time; print(round(max(0.0, float('$CAP_USD') - (time.time()-float('$SESSION_START'))/3600.0*1.086559), 4))"; }

CONTAINER_ARGV=()
container_argv() {  # container_argv <shell command inside the image> -> fills CONTAINER_ARGV
  CONTAINER_ARGV=(docker run --rm --gpus all --ipc=host --entrypoint bash
    -e OMNI_KIT_ACCEPT_EULA=YES -e CERBERUS_DRIVER=warp -e LW_API_ENDPOINT=https://api-dev.lightwheel.net
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONFAULTHANDLER=1
    -e "RCLONE_CONFIG=$MOUNT_CONF" -e "Q4_R2_TARGET=$Q4_R2_TARGET" -e "ARENA_ROOT=$ARENA_ROOT"
    -v "$REPO:/workspace/cerberus" -v "$DATA_HOME:$IN_HOME"
    -v "$RCLONE_CONF:$MOUNT_CONF:ro" "$IMG" -lc "$1")
}

container_cmd() {  # printable form, for --dry-run
  container_argv "$1"
  printf '%q ' "${CONTAINER_ARGV[@]}"
  echo
}

sweep() {
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] docker run --rm -e RCLONE_CONFIG=$MOUNT_CONF --entrypoint bash -v $DATA:/data -v $RCLONE_CONF:$MOUNT_CONF:ro $IMG -lc \"timeout 300 rclone copy /data $Q4_R2_TARGET --s3-no-check-bucket --quiet\""
    return 0
  fi
  docker run --rm -e RCLONE_CONFIG="$MOUNT_CONF" --entrypoint bash \
    -v "$DATA":/data -v "$RCLONE_CONF":"$MOUNT_CONF":ro "$IMG" -lc \
    "timeout 300 rclone copy /data \"$Q4_R2_TARGET\" --s3-no-check-bucket --quiet" >/dev/null 2>&1
}

budget_ok() {  # budget_ok <step> <estimate_h>; refuses a launch that cannot fit under both caps
  local step="$1" est="$2"
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] budget gate $step: q4_budget.Budget($SESSION_START, $CAP_H, $CAP_USD).can_start($est)"
    return 0
  fi
  PYTHONPATH="$REPO/docs/arena_spike/q4:." python3 - "$SESSION_START" "$CAP_H" "$CAP_USD" "$est" <<'PY'
import sys
from q4_budget import Budget
b = Budget(float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
print("[post] budget", b.describe())
sys.exit(0 if b.can_start(float(sys.argv[4])) else 1)
PY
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

finish_fail() {
  local step="$1" why="$2"
  say "FAILED at $step: $why; uploading what exists"
  [ "$DRY" = 0 ] && printf '%s\n%s\n' "$step" "$why" > "$DATA/POST_FAILED"
  sweep
  exit 3
}

prep_py() {
  cat <<'PY'
import json, os, pathlib, sys
cfg = os.environ.get('POST_CONFIG', '')
fatal, warnings = False, []
try:
    doc = json.loads(pathlib.Path(cfg).read_text())
    print('committed_config', cfg, 'passed', doc.get('passed'), 'held', doc.get('held'), 'trials', doc.get('trials'))
    print('spec', json.dumps(doc.get('spec', {})))
    if not doc.get('passed'):
        print('COMMITTED_CONFIG_NOT_PASSED'); fatal = True
except Exception as exc:
    print('committed_config unreadable:', type(exc).__name__, exc); fatal = True
base = pathlib.Path('data/assets/go2_arx5')
for name in ('go2_arx5_patched.usd', 'go2_arx5.urdf'):
    if not (base / name).is_file():
        print('MISSING asset', base / name); fatal = True
    else:
        print('asset', name, (base / name).stat().st_size)
try:
    import torch
    cuda = torch.cuda.is_available()
    print('torch cuda', cuda, torch.cuda.get_device_name(0) if cuda else '')
    fatal = fatal or not cuda
except Exception as exc:
    print('torch check failed', exc); fatal = True
for module in ('h5py', 'numpy', 'pyarrow'):
    try:
        mod = __import__(module); print(module, getattr(mod, '__version__', '?'))
    except Exception as exc:
        print(module, 'MISSING', exc); fatal = True
try:
    import pandas; print('pandas', pandas.__version__)
except Exception:
    warnings.append('pandas absent: the direct LeRobot writer does not need it; a pandas reader would')
try:
    import lerobot  # noqa: F401
    print('lerobot importable (the real writer/loader can be used)')
except Exception:
    warnings.append('lerobot absent (expected on this image): conversion uses the direct v3.0 writer')
sys.path.insert(0, 'docs/arena_spike/q4'); sys.path.insert(0, 'docs/arena_spike/q4/post')
for module in ('q4_run', 'q4_post_run', 'hdf5_to_lerobot', 'lerobot_version'):
    try:
        __import__(module); print('import', module, 'ok')
    except Exception as exc:
        print('import', module, 'FAILED', type(exc).__name__, exc); fatal = True
script = pathlib.Path('submodules/IsaacLab/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py')
candidates = [os.environ.get('ARENA_ROOT', ''), 'third_party/IsaacLab-Arena', '/workspace/IsaacLab-Arena',
              '/workspace/arena', '/opt/IsaacLab-Arena', '/isaac-sim/IsaacLab-Arena']
found = None
for cand in candidates:
    if cand and (pathlib.Path(cand) / script).is_file():
        found = cand; break
print('ARENA_ROOT', found if found else 'MISSING (set --arena-root or ARENA_ROOT; generate cannot run without it)')
if not found:
    warnings.append('Arena checkout with the Lab mimic scripts not found: generate will be NOT RUN')
if fatal:
    print('PREP_FAILED'); sys.exit(1)
for w in warnings:
    print('WARN', w)
print('PREP_OK_WITH_WARNINGS' if warnings else 'PREP_OK')
PY
}

step_prep() {
  local prep
  prep=$(prep_py)
  run prep "cd /workspace/cerberus && POST_CONFIG='$IN_CONFIG' /isaac-sim/python.sh - <<'PY'
$prep
PY"
  local rc=$?
  if [ "$DRY" = 0 ] && [ $rc -ne 0 ]; then return 1; fi
  if [ "$DRY" = 0 ]; then
    local found
    found=$(grep -m1 '^ARENA_ROOT ' "$DATA/prep.log" | awk '{print $2}')
    if [ -n "$found" ] && [ "$found" != "MISSING" ]; then
      ARENA_ROOT="$found"
      say "arena root discovered: $ARENA_ROOT"
    fi
  fi
  return 0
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
  [ $nrc -ne 0 ] && { say "GATE_FAILED nvidia-smi (rc=$nrc): do not launch"; return 3; }
  if ! printf '%s' "$torch" | grep -q 'True'; then
    say "GATE_FAILED torch says CUDA unavailable while nvidia-smi is healthy: stop"
    return 4
  fi
  say "GATE_OK"
  return 0
}

post_cmd() {  # post_cmd <step> -> command line inside the image
  local step="$1"
  echo "cd /workspace/cerberus && PYTHONPATH=.:docs/arena_spike/q4:docs/arena_spike/q4/post /isaac-sim/python.sh \
docs/arena_spike/q4/post/q4_post_run.py --step $step --config '$IN_CONFIG' --data-dir '$IN_POST' \
--attempts 10 --generation-trials 20 --arena-root '${ARENA_ROOT}' --session-start-epoch $SESSION_START \
--cap-h $CAP_H --cap-usd $CAP_USD --lerobot-clone ''"
}

step_version()   { budget_ok version 0.01 || return 75; run version   "$(post_cmd version)"; }
step_seed()      { budget_ok seed 0.25     || return 75; run seed      "$(post_cmd seed)"; }
step_annotate()  { budget_ok annotate 0.25 || return 75; run annotate  "$(post_cmd annotate)"; }
step_generate()  { budget_ok generate 0.60 || return 75; run generate  "$(post_cmd generate)"; }
step_convert()   { budget_ok convert 0.03  || return 75; run convert   "$(post_cmd convert)"; }

check_config_host() {
  # Refuse a failed acceptance before spending a container launch; the image repeats the check in prep.
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] host check: committed_config.json exists and passed=true"
    return 0
  fi
  if [ ! -f "$CONFIG" ]; then
    say "WARN committed config $CONFIG is not visible on the host; prep will validate it inside the image"
    return 0
  fi
  python3 - "$CONFIG" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
print('committed_config passed', doc.get('passed'), 'held', doc.get('held'), 'trials', doc.get('trials'))
sys.exit(0 if doc.get('passed') else 1)
PY
}

step_copy_config() {
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] cp $CONFIG $DATA/committed_config.json"
    return 0
  fi
  cp "$CONFIG" "$DATA/committed_config.json" || { say "cannot copy $CONFIG into $DATA"; return 2; }
  say "committed config copied: $(md5sum "$DATA/committed_config.json" | awk '{print $1}')"
}

say "post-acceptance start: session $SESSION_START, caps $CAP_H h / \$$CAP_USD, R2 target $Q4_R2_TARGET"
say "data dir $DATA, committed config $IN_CONFIG (host $CONFIG)"
check_config_host || { say "REFUSED: committed_config.json does not say passed=true (acceptance has not passed)"; exit 2; }
step_copy_config || exit 2
sweep

step_prep || finish_fail prep "prep failed (config, assets, CUDA, modules or Arena root)"
step_gate || finish_fail gate "GPU gate failed; nothing launched"

if ! step_version; then
  rc=$?
  [ "$rc" -eq 75 ] && finish_fail budget "cannot afford the version check"
  # Advisory, not a gate: with neither lerobot nor a clone on the box the probe cannot confirm v3.0, and the
  # conversion still writes v3.0 (three independent sources; POST_ACCEPTANCE.md section 5). The failure is logged.
  say "WARN lerobot version probe could not confirm the target (rc=$rc); conversion still targets v3.0"
fi
step_seed || { rc=$?; [ $rc -eq 75 ] && finish_fail budget "cannot afford the seed step"; finish_fail seed "seed demos failed (see $DATA/seed/run.log)"; }
step_annotate || { rc=$?; [ $rc -eq 75 ] && finish_fail budget "cannot afford annotate"; finish_fail annotate "annotate failed (see $DATA/annotate/run.log)"; }
step_generate || { rc=$?; [ $rc -eq 75 ] && finish_fail budget "cannot afford generate"; finish_fail generate "generate did not reach 20 demos (see $DATA/generated/report.json)"; }
step_convert || { rc=$?; [ $rc -eq 75 ] && finish_fail budget "cannot afford the conversion"; finish_fail convert "HDF5 -> LeRobot failed (see $DATA/convert/step.json)"; }

if [ "$DRY" = 0 ]; then
  printf '%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ) seed+annotate+generate+convert done" > "$DATA/POST_DONE"
fi
sweep
say "done: remaining $(remaining_h) h / \$$(remaining_usd)"
exit 0
