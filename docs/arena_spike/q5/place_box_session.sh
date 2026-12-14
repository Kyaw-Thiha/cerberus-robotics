#!/usr/bin/env bash
# Place-diagnosis session entry point. Runs ON THE BOX, from the repo checkout:
#
#   bash docs/arena_spike/q5/place_box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> [CAP_H] [CAP_USD]
#   bash docs/arena_spike/q5/place_box_session.sh ... --dry-run     # print every command, run none
#
# Caps: CAP_H=1.5 h / CAP_USD=1.7 USD at 1.09 USD/h (effective cap 1.5 h). No NEW run starts after 80% of the cap
# (1.2 h); that writes STOPPED_AT_80PCT and the session reports instead. Every camera step uses one env, fixed global
# camera, tiled cameras at 224x224 (RTX OOM ladder 224 -> 128 -> --no-stills), the same default seed (1) per arm, and
# writes the side-by-side clip + overlay + stills for every arm. After every step the trace is scored with
# place_score.py, videos are copied to a flat videos/ dir, results are swept to R2, and one summary line is logged.
# R2 access is ONLY the scoped rclone config mounted read-only at /run/secrets/q5-rclone.conf; nothing secret is
# printed. Final step r2check runs `rclone check` (not size totals) and writes its result to the log.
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
CAP_H=${4:-1.5}
CAP_USD=${5:-1.7}
STOP_FRACTION=${STOP_FRACTION:-0.80}
STOP_H=${STOP_H:-1.2}
RATE_USD_PER_H=${RATE_USD_PER_H:-1.09}
if [ -z "$BUCKET" ] || [ -z "$PREFIX" ] || [ -z "$SESSION_START" ]; then
  echo "usage: bash docs/arena_spike/q5/place_box_session.sh <R2_BUCKET> <R2_PREFIX> <SESSION_START_EPOCH> [CAP_H=1.5] [CAP_USD=1.7] [--dry-run]" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$SCRIPT_DIR/../../.." && pwd) || { echo "cannot locate the repo root" >&2; exit 2; }
cd "$REPO" || exit 2
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:v6-ga}
DATA=${DATA:-$HOME/cerberus-data/s17/q5_place}
CONTAINER_DATA=/workspace/cerberus-data/s17/q5_place
RCLONE_CONF=${RCLONE_CONF:-$HOME/.config/rclone/rclone.conf}
MOUNT_CONF=/run/secrets/q5-rclone.conf
PLACE_SCORE=$REPO/docs/arena_spike/q5/place_score.py
RESULTS_JSONL=$DATA/place_results.jsonl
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
stop_at_h() { python3 -c "print(round(min(float('$STOP_H'), float('$STOP_FRACTION')*min(float('$CAP_H'), float('$CAP_USD')/float('$RATE_USD_PER_H'))), 4))"; }
budget_timeout_s() {
  python3 -c "import time
cap = min(float('$CAP_H'), float('$CAP_USD') / float('$RATE_USD_PER_H'))
left = cap - (time.time() - float('$SESSION_START')) / 3600.0
print(int(max(30.0, left * 3600.0 - 60.0)))"
}

# stop_new: no NEW run after 80% of the cap (1.2 h). Writes the marker once and returns 1 (caller skips the launch).
STOPPED=0
stop_new() {
  local limit
  limit=$(stop_at_h)
  if python3 -c "import sys; sys.exit(0 if float('$(elapsed_h)') >= float('$limit') else 1)"; then
    if [ "$STOPPED" = 0 ]; then
      STOPPED=1
      if [ "$DRY" = 1 ]; then
        echo "[dry-run] STOPPED_AT_80PCT marker -> $DATA/STOPPED_AT_80PCT"
      else
        touch "$DATA/STOPPED_AT_80PCT"
        say "STOPPED_AT_80PCT: elapsed $(elapsed_h) h >= $limit h (80% of cap); no new run launched"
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
    -v "$REPO:/workspace/cerberus" -v "$DATA:/workspace/cerberus-data/s17/q5_place"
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

RUN_SKIPPED=0
run() {  # run <step> <command inside the image>
  local name="$1" cmd="$2"
  RUN_SKIPPED=0
  if ! stop_new; then
    RUN_SKIPPED=1
    return 0
  fi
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

make_place_spec() {  # make_place_spec <resolution> <proof_dir> <no_stills 0|1> <overrides json>
  local res="$1" proof="$2" no_stills="$3" overrides="$4"
  python3 - "$res" "$proof" "$no_stills" "$overrides" <<'PY'
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path.cwd() / "docs" / "arena_spike" / "q5"))
import q5_spec
res = int(sys.argv[1])
proof = sys.argv[2]
no_stills = sys.argv[3] == "1"
overrides = json.loads(sys.argv[4] or "{}")
spec = q5_spec.pick_spec(
    camera_mode="fixed",
    camera_resolution=res,
    camera_proof_dir=proof,
    no_stills=no_stills,
)
spec.update(overrides)
spec["enable_cameras"] = True
spec["camera_mode"] = "fixed"
spec["camera_resolution"] = res
spec["camera_proof_dir"] = proof
spec["stills"] = False
spec.setdefault("seed", 1)
print(json.dumps(spec, sort_keys=True))
PY
}

q4_cmd() {  # q4_cmd <variant> <attempts> <out_rel> <spec json>
  local variant="$1" attempts="$2" out_rel="$3" spec="$4"
  echo "cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh docs/arena_spike/q4/q4_run.py --variant $variant --attempts $attempts --out-dir $CONTAINER_DATA/$out_rel --spec-json '$spec'"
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
    import sys as _sys
    _sys.path.insert(0, 'docs/arena_spike/q5')
    import q5_spec
    print('q5_spec import ok', sorted(q5_spec.committed_config().items()))
except Exception as exc:
    warnings.append('q5_spec import failed: ' + str(exc))
try:
    import sys as _sys
    _sys.path.insert(0, 'docs/arena_spike/q5')
    import place_score
    print('place_score import ok')
except Exception as exc:
    warnings.append('place_score import failed: ' + str(exc))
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

score_and_finalize() {  # score_and_finalize <arm> <param> <out_rel>
  local arm="$1" param="$2" out_rel="$3"
  local result_dir="$DATA/$out_rel"
  [ "$DRY" = 1 ] || sudo chown -R "$(id -u):$(id -g)" "$DATA" 2>/dev/null || true  # container wrote as root
  local score_json="$result_dir/score.json"
  local trace="$result_dir/trace.jsonl"
  local report="$result_dir/report.json"
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] python3 $PLACE_SCORE score $trace $report --arm $arm --param $param --json-out $score_json --jsonl-out $RESULTS_JSONL --summary"
    echo "[dry-run] cp $result_dir/proof/attempt_*/side_by_side.mp4 $DATA/videos/${arm}_${param}_attempt<k>.mp4"
    echo "[dry-run] python3 $PLACE_SCORE aggregate $RESULTS_JSONL --json-out $DATA/aggregate.json --markdown-out $DATA/aggregate.md --quiet"
    sweep
    return 0
  fi
  mkdir -p "$DATA/videos"
  # Copy the side-by-side clip of every attempt to a flat videos/ dir for the R2 upload.
  local v adir raw k
  shopt -s nullglob
  for v in "$result_dir"/proof/attempt_*/side_by_side.mp4; do
    adir=$(dirname "$v")
    raw=$(basename "$adir")
    raw=${raw#attempt_}
    k=$((10#$raw))
    cp "$v" "$DATA/videos/${arm}_${param}_attempt${k}.mp4" || true
  done
  shopt -u nullglob
  local summary=""
  if [ -f "$trace" ]; then
    summary=$(python3 "$PLACE_SCORE" score "$trace" "$report" --arm "$arm" --param "$param" \
      --json-out "$score_json" --jsonl-out "$RESULTS_JSONL" --summary 2>> "$DATA/place_score.err" || true)
  else
    echo "[box $(date -u +%Y-%m-%dT%H:%M:%SZ)] score missing trace $trace" | tee -a "$DATA/session.log"
  fi
  if [ -f "$RESULTS_JSONL" ]; then
    python3 "$PLACE_SCORE" aggregate "$RESULTS_JSONL" --json-out "$DATA/aggregate.json" \
      --markdown-out "$DATA/aggregate.md" --quiet >/dev/null 2>&1 || true
  fi
  if [ -n "$summary" ]; then say "$summary"; fi
  if [ "$arm" = "strict" ] && [ -f "$score_json" ]; then
    local strict_line
    strict_line=$(python3 - "$score_json" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
attempts = doc.get("attempts") or []
strict_n = sum(1 for a in attempts if a.get("strict_pick_pass") is True)
old_n = sum(1 for a in attempts if a.get("old_held_at_end_of_lift") is True)
print(f"strict_vs_old attempts={len(attempts)} strict_pick_pass={strict_n} old_held_at_end_of_lift={old_n}")
PY
)
    if [ -n "$strict_line" ]; then say "$strict_line"; fi
  fi
  sweep
}

maybe_release_check() {  # maybe_release_check <arm> <param> <out_rel>
  local arm="$1" param="$2" out_rel="$3"
  case "$arm" in
    arm*) ;;
    *) return 0 ;;
  esac
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] release/open check after $arm/$param: if >=2 of 3 attempts held_descent_and_reached -> score cube_on_plate_after_release and skip remaining lower-priority arms except armA"
    return 0
  fi
  local score_json="$DATA/$out_rel/score.json"
  if [ ! -f "$score_json" ]; then return 0; fi
  local rel_json="$DATA/release_check_${arm}_${param}.json"
  local trigger line
  trigger=$(python3 "$PLACE_SCORE" release-check "$score_json" --json-out "$rel_json" --print-trigger 2>/dev/null || echo 0)
  line=$(python3 "$PLACE_SCORE" release-check "$score_json" 2>/dev/null || true)
  if [ -n "$line" ]; then say "$line"; fi
  if [ "$trigger" = "1" ]; then
    SKIP_LOWER=1
    say "RELEASE_TRIGGERED $arm/$param: held through descent AND reached place waypoint in >=2/3 attempts; release/open check scored; skipping remaining lower-priority arms except armA"
  fi
}

SKIP_LOWER=0
skip_if_lower() {  # skip_if_lower <arm> <param> ; returns 0 (skip) or 1 (run)
  if [ "$SKIP_LOWER" = "1" ] && [ "$1" != "armA" ]; then
    say "skip $1/$2: lower-priority arm after release trigger (only armA is still run)"
    return 0
  fi
  return 1
}

run_camera_step() {  # run_camera_step <arm> <param> <attempts> <overrides json>
  local arm="$1" param="$2" attempts="$3" overrides="$4"
  local step="${arm}_${param}"
  local out_rel="$arm/$param"
  local proof="$CONTAINER_DATA/$out_rel/proof"
  local proof128="$CONTAINER_DATA/$arm/${param}_128/proof"
  local proof_nostills="$CONTAINER_DATA/$arm/${param}_nostills/proof"
  local spec224 spec128 spec_nostills
  spec224=$(make_place_spec 224 "$proof" 0 "$overrides")
  spec128=$(make_place_spec 128 "$proof128" 0 "$overrides")
  spec_nostills=$(make_place_spec 128 "$proof_nostills" 1 "$overrides")
  if [ "$DRY" = 1 ]; then
    say "step $step plan: q4_run --attempts=$attempts -> recorder --max_attempts=$attempts --num_demos=$attempts; one env fixed global tiled 224x224 seed=1 overrides=$overrides"
    run "$step" "$(q4_cmd "$arm" "$attempts" "$out_rel" "$spec224")"
    say "step ${step}_128 ONLY IF RTX OOM -> 128x128 (attempts=$attempts)"
    run "${step}_128" "$(q4_cmd "$arm" "$attempts" "${arm}/${param}_128" "$spec128")"
    say "step ${step}_nostills ONLY IF the 128 OOMs again -> --no-stills"
    run "${step}_nostills" "$(q4_cmd "$arm" "$attempts" "${arm}/${param}_nostills" "$spec_nostills")"
    if [ "$STOPPED" = 0 ]; then
      score_and_finalize "$arm" "$param" "$out_rel"
      maybe_release_check "$arm" "$param" "$out_rel"
    fi
    return 0
  fi
  local used_rel="$out_rel"
  run "$step" "$(q4_cmd "$arm" "$attempts" "$out_rel" "$spec224")"
  local rc=$?
  if [ "$RUN_SKIPPED" = 1 ]; then return 0; fi
  if [ "$rc" -ne 0 ] && is_oom "$step"; then
    say "$step: RTX OOM signature; retrying at 128x128"
    used_rel="${arm}/${param}_128"
    run "${step}_128" "$(q4_cmd "$arm" "$attempts" "$used_rel" "$spec128")"
    rc=$?
    if [ "$RUN_SKIPPED" = 1 ]; then return 0; fi
    if [ "$rc" -ne 0 ] && is_oom "${step}_128"; then
      say "${step}_128: RTX OOM again; retrying with --no-stills"
      used_rel="${arm}/${param}_nostills"
      run "${step}_nostills" "$(q4_cmd "$arm" "$attempts" "$used_rel" "$spec_nostills")"
      rc=$?
    fi
  fi
  if [ "$RUN_SKIPPED" = 1 ]; then return 0; fi
  score_and_finalize "$arm" "$param" "$used_rel"
  maybe_release_check "$arm" "$param" "$used_rel"
  return "$rc"
}

step_r2check() {
  say "step r2check start"
  if [ "$DRY" = 1 ]; then
    echo "[dry-run] docker run --rm -e RCLONE_CONFIG=$MOUNT_CONF --entrypoint bash -v $DATA:/data -v $RCLONE_CONF:$MOUNT_CONF:ro $IMG -lc \"timeout 180 rclone check /data $Q5_R2_TARGET --s3-no-check-bucket\""
    return 0
  fi
  sweep
  docker run --rm -e RCLONE_CONFIG="$MOUNT_CONF" --entrypoint bash \
    -v "$DATA":/data -v "$RCLONE_CONF":"$MOUNT_CONF":ro "$IMG" -lc \
    "timeout 180 rclone check /data \"$Q5_R2_TARGET\" --s3-no-check-bucket" > "$DATA/r2check.log" 2>&1
  local rc=$?
  say "step r2check rc=$rc: $(tail -n 3 "$DATA/r2check.log" 2>/dev/null | tr '\n' ' ')"
  return "$rc"
}

say "session start $SESSION_START, caps ${CAP_H} h / \$${CAP_USD}, rate ${RATE_USD_PER_H} USD/h, stop new launches at 80% ($(stop_at_h) h)"
say "R2 target $Q5_R2_TARGET"
step_prep || { say "prep failed: assets or GPU missing; stopping"; exit 3; }
step_gate || { say "gate failed; stopping before any launch"; exit 3; }

# Order: run1, strict, armP, armB, armD, armA, armC (highest prior first).
# Every step: one launch, same seed (1), fixed global 224x224 tiled cameras, proof clip+overlay+stills.
say "run1: instrumented baseline (close-up camera run separately: it OOMed the RTX pool together with two 224 cameras on the first launch), 3 attempts"
run_camera_step run1 baseline 3 '{}'

# highest prior first: the Q5 trace shows the place target at the reach limit
if skip_if_lower armP p0p02; then :; else run_camera_step armP p0p02 3 '{"place_forward_offset_m": 0.02}'; fi
if skip_if_lower armP p0p04; then :; else run_camera_step armP p0p04 3 '{"place_forward_offset_m": 0.04}'; fi
if skip_if_lower armP p0p06; then :; else run_camera_step armP p0p06 3 '{"place_forward_offset_m": 0.06}'; fi

say "strict: old pick acceptance re-run, baseline config, 6 attempts"
run_camera_step strict baseline 6 '{}'

if skip_if_lower armB stiff2000_eff100; then :; else run_camera_step armB stiff2000_eff100 3 '{"drive_stiffness": 2000.0, "drive_effort": 100.0}'; fi

if skip_if_lower armD s0p5; then :; else run_camera_step armD s0p5 3 '{"descend_place_speed_scale": 0.5}'; fi

say "run1 close-up (debug-only, 256x256): one attempt"
run_camera_step run1c closeup256 1 '{"debug_closeup_camera": true, "debug_closeup_resolution": 256}'

if skip_if_lower armD s0p25; then :; else run_camera_step armD s0p25 3 '{"descend_place_speed_scale": 0.25}'; fi

# armA is never skipped by the release rule (except the "except armA" clause).
run_camera_step armA f1p0_max 3 '{"pad_friction": 1.0, "cube_friction": 1.0, "combine": "max"}'
run_camera_step armA f2p0_max 3 '{"pad_friction": 2.0, "cube_friction": 2.0, "combine": "max"}'

if skip_if_lower armC fwd0p02_z-0p01; then :; else run_camera_step armC fwd0p02_z-0p01 3 '{"grasp_forward_offset_m": 0.02, "grasp_z_offset": -0.01}'; fi
if skip_if_lower armC fwd0p035_z-0p01; then :; else run_camera_step armC fwd0p035_z-0p01 3 '{"grasp_forward_offset_m": 0.035, "grasp_z_offset": -0.01}'; fi
if skip_if_lower armC fwd0p05_z-0p01; then :; else run_camera_step armC fwd0p05_z-0p01 3 '{"grasp_forward_offset_m": 0.05, "grasp_z_offset": -0.01}'; fi

step_r2check
say "done (elapsed $(elapsed_h) h, remaining $(remaining_h) h / \$$(remaining_usd)); STOPPED_AT_80PCT=$STOPPED"
exit 0
