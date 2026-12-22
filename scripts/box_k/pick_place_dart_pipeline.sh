#!/usr/bin/env bash
# Box K pick-place DART pipeline: noise check -> record 200 -> convert -> J2/J1 ACT train+eval.
# Usage: pick_place_dart_pipeline.sh [--dry-run] [--detach] [--stage noise|record|convert|train_j2|eval_j2|train_j1|eval_j1|smoke]
#   [--noise-levels 0.002,0.005,0.01] [--noise-check-episodes 30]
#   [--layout-jitter-cube 0.03] [--layout-jitter-plate 0.03] [--seed 1] [--n-demos 200]
#   [--episodes 50] [--seed-base 1000] [--parallel-envs 8] [--max-episode-steps 600]
#   [--work-dir DIR] [--data-dir HOST_DATA] [--demos-dir DIR] [--smoke-dir DIR]
#   [--noise-check-dir DIR] [--datasets-dir DIR] [--train-dir DIR]
#   [--r2-prefix s20/box_k/pp] [--commit SHA] [--train-timeout-s N] [--eval-timeout-s N]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HELPER="$REPO_ROOT/scripts/box_k/pick_place_dart_pipeline.py"
R2_HELPER="$REPO_ROOT/scripts/box_a/r2_transfer.py"
SELF_PATH="$REPO_ROOT/scripts/box_k/pick_place_dart_pipeline.sh"
cd "$REPO_ROOT" || exit 2

DRY=0
DETACH=0
NOISE_LEVELS="0.002,0.005,0.01"
NOISE_CHECK_EPISODES=30
LAYOUT_JITTER_CUBE="0.03"
LAYOUT_JITTER_PLATE="0.03"
SEED=1
N_DEMOS=200
EPISODES=50
SEED_BASE=1000
PARALLEL_ENVS=8
MAX_EPISODE_STEPS=600
HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
DATA_CONT="/workspace/cerberus-data"
WORK_DIR="outputs/s20_status/box_k/pp"
DEMOS_DIR="$DATA_CONT/box_k/demos/pick_place_dart"
SMOKE_DIR="$DATA_CONT/box_k/demos/pick_place_dart_smoke"
NOISE_CHECK_DIR="$DATA_CONT/box_k/demos/pick_place_dart_noise_check"
DATASETS_DIR="$DATA_CONT/box_k/lerobot"
TRAIN_DIR="$DATA_CONT/box_k/pp/train"
R2_PREFIX="s20/box_k/pp"
COMMIT="${BOX_K_PACKAGE_COMMIT:-unknown}"
NOISE_TIMEOUT_S="${BOX_K_NOISE_TIMEOUT_S:-7200}"
RECORD_TIMEOUT_S="${BOX_K_RECORD_TIMEOUT_S:-14400}"
CONVERT_TIMEOUT_S="${BOX_K_CONVERT_TIMEOUT_S:-7200}"
TRAIN_TIMEOUT_S="${BOX_K_TRAIN_TIMEOUT_S:-43200}"
EVAL_TIMEOUT_S="${BOX_K_EVAL_TIMEOUT_S:-7200}"
STAGES_CSV=""

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --detach) DETACH=1; shift ;;
    --smoke) STAGES_CSV="${STAGES_CSV:+$STAGES_CSV,}smoke"; shift ;;
    --stage) STAGES_CSV="${STAGES_CSV:+$STAGES_CSV,}${2:-}"; shift 2 ;;
    --noise-levels) NOISE_LEVELS="${2:-}"; shift 2 ;;
    --noise-check-episodes) NOISE_CHECK_EPISODES="${2:-}"; shift 2 ;;
    --layout-jitter-cube) LAYOUT_JITTER_CUBE="${2:-}"; shift 2 ;;
    --layout-jitter-plate) LAYOUT_JITTER_PLATE="${2:-}"; shift 2 ;;
    --seed) SEED="${2:-}"; shift 2 ;;
    --n-demos) N_DEMOS="${2:-}"; shift 2 ;;
    --episodes) EPISODES="${2:-}"; shift 2 ;;
    --seed-base) SEED_BASE="${2:-}"; shift 2 ;;
    --parallel-envs) PARALLEL_ENVS="${2:-}"; shift 2 ;;
    --max-episode-steps) MAX_EPISODE_STEPS="${2:-}"; shift 2 ;;
    --work-dir) WORK_DIR="${2:-}"; shift 2 ;;
    --data-dir) HOST_DATA="${2:-}"; shift 2 ;;
    --demos-dir) DEMOS_DIR="${2:-}"; shift 2 ;;
    --smoke-dir) SMOKE_DIR="${2:-}"; shift 2 ;;
    --noise-check-dir) NOISE_CHECK_DIR="${2:-}"; shift 2 ;;
    --datasets-dir) DATASETS_DIR="${2:-}"; shift 2 ;;
    --train-dir) TRAIN_DIR="${2:-}"; shift 2 ;;
    --r2-prefix) R2_PREFIX="${2:-}"; shift 2 ;;
    --commit) COMMIT="${2:-}"; shift 2 ;;
    --noise-timeout-s) NOISE_TIMEOUT_S="${2:-}"; shift 2 ;;
    --record-timeout-s) RECORD_TIMEOUT_S="${2:-}"; shift 2 ;;
    --convert-timeout-s) CONVERT_TIMEOUT_S="${2:-}"; shift 2 ;;
    --train-timeout-s) TRAIN_TIMEOUT_S="${2:-}"; shift 2 ;;
    --eval-timeout-s) EVAL_TIMEOUT_S="${2:-}"; shift 2 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "pick_place_dart_pipeline: unknown argument $1" >&2; exit 2 ;;
  esac
done

R2_PREFIX="${R2_PREFIX%/}"
if [[ -z "$STAGES_CSV" ]]; then
  STAGES_CSV="noise,record,convert,train_j2,eval_j2,train_j1,eval_j1"
fi
IFS=',' read -r -a STAGES <<< "$STAGES_CSV"
for stage in "${STAGES[@]}"; do
  case "$stage" in
    noise|record|convert|train_j2|eval_j2|train_j1|eval_j1|smoke) ;;
    *) echo "pick_place_dart_pipeline: unknown --stage '$stage'" >&2; exit 2 ;;
  esac
done

# Validate numeric ranges with a short Python check (same rules as the helper).
python3 - "$NOISE_LEVELS" "$NOISE_CHECK_EPISODES" "$LAYOUT_JITTER_CUBE" "$LAYOUT_JITTER_PLATE" \
  "$SEED" "$N_DEMOS" "$EPISODES" "$SEED_BASE" "$PARALLEL_ENVS" "$MAX_EPISODE_STEPS" <<'PY' || exit 2
import sys
levels, n_chk, jc, jp, seed, nd, ep, sb, pe, ms = sys.argv[1:11]
try:
    vals = [float(x) for x in levels.split(",") if x.strip()]
except ValueError as exc:
    raise SystemExit(f"bad --noise-levels: {exc}")
if not vals or any(v < 0 for v in vals):
    raise SystemExit("--noise-levels must be positive finite numbers")
if int(n_chk) < 1 or int(seed) < 0 or int(nd) < 1 or int(ep) < 1 or int(sb) < 0 or int(pe) < 1 or int(ms) < 2:
    raise SystemExit("invalid numeric pipeline argument")
if float(jc) < 0.03 or float(jp) < 0.03:
    raise SystemExit("layout jitter must be >= 0.03 m for both cube and plate")
PY

PLAN_ARGS=(plan
  --work-dir "$WORK_DIR" --demos-dir "$DEMOS_DIR" --smoke-dir "$SMOKE_DIR"
  --noise-check-dir "$NOISE_CHECK_DIR" --datasets-parent "$DATASETS_DIR" --train-dir "$TRAIN_DIR"
  --host-data "$HOST_DATA" --repo-root "$REPO_ROOT" --r2-prefix "$R2_PREFIX"
  --noise-levels "$NOISE_LEVELS" --noise-check-episodes "$NOISE_CHECK_EPISODES"
  --layout-jitter-cube "$LAYOUT_JITTER_CUBE" --layout-jitter-plate "$LAYOUT_JITTER_PLATE"
  --seed "$SEED" --n-demos "$N_DEMOS" --episodes "$EPISODES" --seed-base "$SEED_BASE"
  --parallel-envs "$PARALLEL_ENVS" --max-episode-steps "$MAX_EPISODE_STEPS"
  --commit "$COMMIT" --noise-timeout-s "$NOISE_TIMEOUT_S" --record-timeout-s "$RECORD_TIMEOUT_S"
  --convert-timeout-s "$CONVERT_TIMEOUT_S" --train-timeout-s "$TRAIN_TIMEOUT_S"
  --eval-timeout-s "$EVAL_TIMEOUT_S" --stages "$STAGES_CSV")

if [[ $DRY -eq 1 ]]; then
  python3 "$HELPER" "${PLAN_ARGS[@]}" --dry-run || exit 2
  exit 0
fi

PLAN_JSON="$(python3 "$HELPER" "${PLAN_ARGS[@]}")" || exit 2

plan_get() {
  python3 -c 'import json,sys
d=json.load(sys.stdin); cur=d
for k in sys.argv[1].split("."):
    cur = cur[int(k)] if isinstance(cur, list) else cur[k]
print(cur)' "$1" <<<"$PLAN_JSON"
}

WORK_HOST="$(plan_get paths.work_dir_host)"
MAIN_LOG="$WORK_HOST/pick_place_dart_pipeline.log"
PID_FILE="$WORK_HOST/pick_place_dart_pipeline.pid"
LOGS_DIR="$WORK_HOST/logs"

if [[ $DETACH -eq 1 && "${PICK_PLACE_DART_PIPELINE_DETACHED:-0}" != "1" ]]; then
  mkdir -p "$WORK_HOST" "$LOGS_DIR" || exit 2
  NEW_ARGS=()
  for a in "${ORIG_ARGS[@]}"; do [[ "$a" == "--detach" ]] || NEW_ARGS+=("$a"); done
  PICK_PLACE_DART_PIPELINE_DETACHED=1 nohup bash "$SELF_PATH" "${NEW_ARGS[@]}" >>"$MAIN_LOG" 2>&1 &
  echo $! > "$PID_FILE"
  echo "[pick_place_dart] detached pid $(cat "$PID_FILE") log $MAIN_LOG"
  exit 0
fi

mkdir -p "$WORK_HOST" "$LOGS_DIR" "$WORK_HOST/stages" || exit 2
printf '%s\n' "$PLAN_JSON" > "$WORK_HOST/plan.json"
if [[ -f "${HOME}/.r2env" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "${HOME}/.r2env"
  set +a
fi

log() { printf '[pick_place_dart %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

log_traceback_since() {
  python3 - "$1" "$2" <<'PY'
import sys
path, offset = sys.argv[1], int(sys.argv[2])
with open(path, "rb") as fh:
    fh.seek(offset)
    sys.exit(0 if b"Traceback (most recent call last)" in fh.read() else 1)
PY
}

refresh_plan() {
  PLAN_JSON="$(python3 "$HELPER" "${PLAN_ARGS[@]}")" || return 1
  printf '%s\n' "$PLAN_JSON" > "$WORK_HOST/plan.json"
}

write_stage_state() {
  local stage="$1" rc="$2"
  python3 - "$WORK_HOST/stages/$stage.json" "$stage" "$rc" <<'PY'
import json, sys, time
path, stage, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
open(path, "w", encoding="utf-8").write(json.dumps({
    "stage": stage, "rc": rc, "status": "ok" if rc == 0 else "failed", "updated_epoch": time.time(),
}, indent=2, sort_keys=True) + "\n")
PY
}

run_container() {  # run_container LOG TIMEOUT_S INNER (no Kit lock: training/convert)
  local logf="$1" tmo="$2" inner="$3" rc=0 start_sz
  mkdir -p "$(dirname "$logf")"
  echo "[argv] $inner" >> "$logf"
  start_sz="$(stat -c %s "$logf" 2>/dev/null || echo 0)"
  timeout --kill-after=30s "${tmo}s" bash "$REPO_ROOT/scripts/host/vm_container.sh" "$inner" >>"$logf" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]] && log_traceback_since "$logf" "$start_sz"; then
    log "ERROR: traceback detected in $logf despite rc=0"
    rc=1
  fi
  return $rc
}

run_kit() {  # run_kit LOG TIMEOUT_S INNER (serialized across pipeline instances by host flock)
  local logf="$1" tmo="$2" inner="$3" rc=0 start_sz lockf
  lockf="$(plan_get paths.kit_lock_host)"
  mkdir -p "$(dirname "$logf")" "$(dirname "$lockf")"
  echo "[argv] $inner" >> "$logf"
  start_sz="$(stat -c %s "$logf" 2>/dev/null || echo 0)"
  ( flock 9; timeout --kill-after=30s "${tmo}s" bash "$REPO_ROOT/scripts/host/vm_container.sh" "$inner" ) \
    9>"$lockf" >>"$logf" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]] && log_traceback_since "$logf" "$start_sz"; then
    log "ERROR: traceback detected in $logf despite rc=0"
    rc=1
  fi
  return $rc
}

UPLOAD_RC=0
upload_stage() {
  local stage="$1" count i name local_path remote rc=0
  count="$(python3 -c 'import json,sys; print(len(json.load(sys.stdin)["uploads"].get(sys.argv[1], [])))' "$stage" <<<"$PLAN_JSON")"
  for ((i = 0; i < count; i++)); do
    name="$(plan_get "uploads.$stage.$i.name")"
    local_path="$(plan_get "uploads.$stage.$i.local_host")"
    remote="$(plan_get "uploads.$stage.$i.remote")"
    if [[ ! -e "$local_path" ]]; then
      log "ERROR: upload source missing for $name: $local_path"
      UPLOAD_RC=1
      continue
    fi
    rc=0
    python3 "$R2_HELPER" upload "$local_path" "$remote" --check >> "$MAIN_LOG" 2>&1 || rc=$?
    if [[ $rc -eq 0 ]]; then
      log "uploaded+checked $name: $local_path -> $remote"
    else
      log "WARNING: R2 upload failed ($name rc=$rc; see $MAIN_LOG; no secret printed)"
      UPLOAD_RC=1
    fi
  done
}

chosen_noise_arg() {
  python3 - "$WORK_HOST/noise_selection.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"{float(d.get('chosen_noise_std', 0.0)):g}")
PY
}

stage_smoke() {
  local cmd logf tmo expected rc=0
  cmd="$(plan_get stages.smoke.command)"; logf="$(plan_get stages.smoke.log)"
  tmo="$(plan_get stages.smoke.timeout_s)"; expected="$(plan_get stages.smoke.expected_host)"
  log "smoke record 2 demos -> $expected"
  run_kit "$logf" "$tmo" "$cmd" || rc=$?
  if [[ $rc -ne 0 ]]; then log "ERROR: smoke failed rc=$rc (log $logf)"; return "$rc"; fi
  if [[ ! -f "$expected" ]]; then log "ERROR: smoke HDF5 missing: $expected"; return 1; fi
  upload_stage smoke
}

stage_noise() {
  local n i noise logf tmo cmd rc=0
  n="$(python3 -c 'import json,sys; print(len(json.load(sys.stdin)["stages"]["noise"]["checks"]))' <<<"$PLAN_JSON")"
  for ((i = 0; i < n; i++)); do
    noise="$(plan_get "stages.noise.checks.$i.noise_std")"
    logf="$(plan_get "stages.noise.checks.$i.log")"
    tmo="$(plan_get "stages.noise.checks.$i.timeout_s")"
    cmd="$(plan_get "stages.noise.checks.$i.command")"
    log "noise check noise_std=$noise n=$NOISE_CHECK_EPISODES jitter=$LAYOUT_JITTER_CUBE/$LAYOUT_JITTER_PLATE seed=$SEED"
    run_kit "$logf" "$tmo" "$cmd" || { rc=$?; log "ERROR: noise check $noise failed rc=$rc"; return "$rc"; }
  done
  python3 "$HELPER" select-noise \
    --check-root-host "$(plan_get paths.noise_check_dir_host)" --levels "$NOISE_LEVELS" \
    --n-episodes "$NOISE_CHECK_EPISODES" --seed "$SEED" --threshold 0.9 \
    --out "$WORK_HOST/noise_selection.json" > "$WORK_HOST/noise_selection.log" 2>&1 || {
      log "ERROR: select-noise failed (see $WORK_HOST/noise_selection.log)"; return 1; }
  local chosen fallback
  chosen="$(chosen_noise_arg)"
  fallback="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["fallback_noise_zero"])' "$WORK_HOST/noise_selection.json")"
  log "noise selection: chosen=$chosen fallback_noise_zero=$fallback ($WORK_HOST/noise_selection.json)"
  refresh_plan || return 1
  upload_stage noise
}

stage_record() {
  local cmd logf tmo expected rc=0
  if [[ ! -f "$WORK_HOST/noise_selection.json" ]]; then
    log "ERROR: noise_selection.json missing; run --stage noise first"
    return 2
  fi
  refresh_plan || return 1
  cmd="$(plan_get stages.record.command)"; logf="$(plan_get stages.record.log)"
  tmo="$(plan_get stages.record.timeout_s)"; expected="$(plan_get stages.record.expected_host)"
  log "record $N_DEMOS demos noise=$(chosen_noise_arg) -> $expected"
  run_kit "$logf" "$tmo" "$cmd" || rc=$?
  if [[ $rc -ne 0 ]]; then log "ERROR: record failed rc=$rc (log $logf)"; return "$rc"; fi
  if [[ ! -f "$expected" ]]; then log "ERROR: recorded HDF5 missing: $expected"; return 1; fi
  upload_stage record
}

stage_convert() {
  local n i name cmd logf tmo expected rc=0
  refresh_plan || return 1
  n="$(python3 -c 'import json,sys; print(len(json.load(sys.stdin)["stages"]["convert"]["commands"]))' <<<"$PLAN_JSON")"
  for ((i = 0; i < n; i++)); do
    name="$(plan_get "stages.convert.commands.$i.name")"
    cmd="$(plan_get "stages.convert.commands.$i.command")"
    logf="$(plan_get "stages.convert.commands.$i.log")"
    tmo="$(plan_get "stages.convert.commands.$i.timeout_s")"
    expected="$(plan_get "stages.convert.commands.$i.expected_host")"
    log "convert $name (libx264) -> $expected"
    run_container "$logf" "$tmo" "$cmd" || { rc=$?; log "ERROR: convert $name failed rc=$rc"; return "$rc"; }
    if [[ ! -f "$expected" ]]; then log "ERROR: converted dataset missing: $expected"; return 1; fi
  done
  upload_stage convert
}

stage_train() {  # stage_train STAGE_NAME
  local stage="$1" cmd logf tmo expected rc=0
  refresh_plan || return 1
  cmd="$(plan_get "stages.$stage.command")"; logf="$(plan_get "stages.$stage.log")"
  tmo="$(plan_get "stages.$stage.timeout_s")"; expected="$(plan_get "stages.$stage.expected_host")"
  if [[ -f "$expected" ]]; then
    log "$stage: skip training (last checkpoint exists: $expected)"
  else
    log "$stage: training 100000 steps -> $expected"
    run_container "$logf" "$tmo" "$cmd" || rc=$?
    if [[ $rc -ne 0 ]]; then log "ERROR: $stage failed rc=$rc (log $logf)"; return "$rc"; fi
    if [[ ! -f "$expected" ]]; then log "ERROR: $stage produced no checkpoint config: $expected"; return 1; fi
  fi
  upload_stage "$stage"
}

stage_eval() {  # stage_eval eval_j2|eval_j1
  local stage="$1" cmd logf tmo ckpt cell rc=0 noise
  refresh_plan || return 1
  cmd="$(plan_get "stages.$stage.command")"; logf="$(plan_get "stages.$stage.log")"
  tmo="$(plan_get "stages.$stage.timeout_s")"; ckpt="$(plan_get "stages.$stage.checkpoint_host")"
  cell="$(plan_get "stages.$stage.cell_id")"
  if [[ ! -f "$ckpt" ]]; then log "ERROR: checkpoint missing for $stage: $ckpt"; return 1; fi
  noise="$(chosen_noise_arg)"
  log "$stage: eval $cell 50 eps seed-base 1000 checkpoint $(dirname "$ckpt")"
  run_kit "$logf" "$tmo" "$cmd" || rc=$?
  if [[ $rc -ne 0 ]]; then log "ERROR: $stage failed rc=$rc (log $logf)"; return "$rc"; fi
  python3 "$HELPER" append-row \
    --eval-root-host "$(plan_get paths.eval_root_host)" --cell-id "$cell" \
    --results-csv "$WORK_HOST/results.csv" --noise-std "$noise" \
    --layout-jitter-cube "$LAYOUT_JITTER_CUBE" --layout-jitter-plate "$LAYOUT_JITTER_PLATE" \
    >> "$MAIN_LOG" 2>&1 || { rc=$?; log "ERROR: append results.csv row failed rc=$rc"; return "$rc"; }
  log "$stage: row appended to $WORK_HOST/results.csv"
  upload_stage "$stage"
}

log "=== pick_place_dart pipeline start stages=$STAGES_CSV work=$WORK_HOST r2=$R2_PREFIX ==="
FINAL_RC=0
for stage in "${STAGES[@]}"; do
  log "--- stage $stage ---"
  stage_rc=0
  case "$stage" in
    smoke) stage_smoke || stage_rc=$? ;;
    noise) stage_noise || stage_rc=$? ;;
    record) stage_record || stage_rc=$? ;;
    convert) stage_convert || stage_rc=$? ;;
    train_j2) stage_train train_j2 || stage_rc=$? ;;
    eval_j2) stage_eval eval_j2 || stage_rc=$? ;;
    train_j1) stage_train train_j1 || stage_rc=$? ;;
    eval_j1) stage_eval eval_j1 || stage_rc=$? ;;
  esac
  write_stage_state "$stage" "$stage_rc"
  if [[ $stage_rc -ne 0 ]]; then
    log "ERROR: stage $stage failed rc=$stage_rc; stopping (resume with --stage $stage)"
    FINAL_RC="$stage_rc"
    break
  fi
done

python3 - "$WORK_HOST/run_summary.json" "$WORK_HOST" "$R2_PREFIX" "$STAGES_CSV" "$FINAL_RC" "$UPLOAD_RC" <<'PY'
import json, sys, time
out, work, r2, stages, final_rc, upload_rc = sys.argv[1:7]
state = {}
for stage in stages.split(","):
    p = f"{work}/stages/{stage}.json"
    try:
        state[stage] = json.load(open(p, encoding="utf-8"))
    except OSError:
        state[stage] = {"stage": stage, "status": "not_run", "rc": None}
noise = None
try:
    noise = json.load(open(f"{work}/noise_selection.json", encoding="utf-8"))
except OSError:
    pass
open(out, "w", encoding="utf-8").write(json.dumps({
    "work_dir": work, "r2_prefix": r2, "stages": state,
    "chosen_noise_std": None if noise is None else noise.get("chosen_noise_std"),
    "fallback_noise_zero": None if noise is None else noise.get("fallback_noise_zero"),
    "final_rc": int(final_rc), "upload_rc": int(upload_rc),
    "updated_epoch": time.time(),
}, indent=2, sort_keys=True) + "\n")
PY

# Keep the final work-dir snapshot (including run_summary.json) uploaded even when a stage stopped early.
if [[ -d "$WORK_HOST" ]]; then
  if python3 "$R2_HELPER" upload "$WORK_HOST" "$R2_PREFIX/results" --check >> "$MAIN_LOG" 2>&1; then
    log "uploaded+checked final work dir -> $R2_PREFIX/results"
  else
    log "WARNING: final work-dir upload failed (see $MAIN_LOG; no secret printed)"
    UPLOAD_RC=1
  fi
fi
if [[ $UPLOAD_RC -ne 0 && $FINAL_RC -eq 0 ]]; then FINAL_RC=1; fi
log "=== DONE rc=$FINAL_RC upload_rc=$UPLOAD_RC work=$WORK_HOST ==="
exit "$FINAL_RC"
