#!/usr/bin/env bash
# Box K drawer vision student retrain + pinned/free eval launcher (ACT default, --variant dp, --rollouts N).
# Usage: train_drawer_student.sh [--dry-run] [--detach] [--variant act|dp] [--rollouts N]
#   [--dataset DIR] [--output-dir DIR] [--work-dir DIR] [--leg-models DIR] [--episodes N]
#   [--seed-base N] [--parallel-envs N] [--max-episode-steps N] [--device cuda:0]
#   [--commit SHA] [--r2-prefix s20/box_k/il] [--data-dir HOST_DATA]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HELPER="$REPO_ROOT/scripts/box_k/drawer_student.py"
R2_HELPER="$REPO_ROOT/scripts/box_a/r2_transfer.py"
SELF_PATH="$REPO_ROOT/scripts/box_k/train_drawer_student.sh"
cd "$REPO_ROOT" || exit 2

DRY=0
DETACH=0
VARIANT="act"
ROLLOUTS=200
HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
DATA_CONT="/workspace/cerberus-data"
DATASET="$DATA_CONT/box_k/lerobot/drawer_rl_teacher"
OUTPUT_DIR=""
WORK_DIR="$REPO_ROOT/outputs/s20_status/box_k/il_drawer"
LEG_MODELS="$DATA_CONT/box_k/leg_v2/onnx"
EPISODES=50
SEED_BASE=1000
PARALLEL_ENVS=8
MAX_EPISODE_STEPS=600
DEVICE="cuda:0"
COMMIT="${BOX_K_PACKAGE_COMMIT:-unknown}"
R2_PREFIX="s20/box_k/il"
TRAIN_TIMEOUT_S="${BOX_K_TRAIN_TIMEOUT_S:-43200}"
EVAL_TIMEOUT_S="${BOX_K_EVAL_TIMEOUT_S:-7200}"

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --detach) DETACH=1; shift ;;
    --variant) VARIANT="${2:-}"; shift 2 ;;
    --rollouts) ROLLOUTS="${2:-}"; shift 2 ;;
    --dataset) DATASET="${2:-}"; shift 2 ;;
    --output-dir) OUTPUT_DIR="${2:-}"; shift 2 ;;
    --work-dir) WORK_DIR="${2:-}"; shift 2 ;;
    --leg-models) LEG_MODELS="${2:-}"; shift 2 ;;
    --episodes) EPISODES="${2:-}"; shift 2 ;;
    --seed-base) SEED_BASE="${2:-}"; shift 2 ;;
    --parallel-envs) PARALLEL_ENVS="${2:-}"; shift 2 ;;
    --max-episode-steps) MAX_EPISODE_STEPS="${2:-}"; shift 2 ;;
    --device) DEVICE="${2:-}"; shift 2 ;;
    --commit) COMMIT="${2:-}"; shift 2 ;;
    --r2-prefix) R2_PREFIX="${2:-}"; shift 2 ;;
    --data-dir) HOST_DATA="${2:-}"; shift 2 ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "train_drawer_student: unknown argument $1" >&2; exit 2 ;;
  esac
done

if [[ "$VARIANT" != "act" && "$VARIANT" != "dp" ]]; then
  echo "train_drawer_student: --variant must be act or dp, got '$VARIANT'" >&2
  exit 2
fi
if ! [[ "$ROLLOUTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "train_drawer_student: --rollouts must be a positive integer, got '$ROLLOUTS'" >&2
  exit 2
fi
if ! [[ "$EPISODES" =~ ^[1-9][0-9]*$ ]]; then
  echo "train_drawer_student: --episodes must be a positive integer, got '$EPISODES'" >&2
  exit 2
fi
R2_PREFIX="${R2_PREFIX%/}"
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="$DATA_CONT/box_k/il/drawer_${VARIANT}_t300"
  if [[ "$ROLLOUTS" != "200" ]]; then OUTPUT_DIR="${OUTPUT_DIR}_r${ROLLOUTS}"; fi
fi

PLAN_ARGS=(plan
  --variant "$VARIANT" --rollouts "$ROLLOUTS" --dataset "$DATASET" --output-dir "$OUTPUT_DIR"
  --work-dir "$WORK_DIR" --leg-models "$LEG_MODELS" --host-data "$HOST_DATA" --repo-root "$REPO_ROOT"
  --episodes "$EPISODES" --seed-base "$SEED_BASE" --parallel-envs "$PARALLEL_ENVS"
  --max-episode-steps "$MAX_EPISODE_STEPS" --device "$DEVICE" --commit "$COMMIT"
  --r2-prefix "$R2_PREFIX")
[[ $DRY -eq 1 ]] && PLAN_ARGS+=(--dry-run)
PLAN_JSON="$(python3 "$HELPER" "${PLAN_ARGS[@]}")" || exit 2

if [[ $DRY -eq 1 ]]; then
  printf '%s\n' "$PLAN_JSON"
  exit 0
fi

plan_get() {
  python3 -c 'import json,sys
d=json.load(sys.stdin); cur=d
for k in sys.argv[1].split("."): cur=cur[k]
print(cur)' "$1" <<<"$PLAN_JSON"
}

RUN_NAME="$(plan_get run_name)"
DATASET_HOST="$(plan_get dataset_host)"
DATASET_CONT="$(plan_get dataset_container)"
OUTPUT_HOST="$(plan_get output_host)"
OUTPUT_CONT="$(plan_get output_container)"
WORK_DIR_HOST="$(plan_get work_dir_host)"
WORK_DIR_CONT="$(plan_get work_dir_container)"
CHECKPOINT_HOST="$(plan_get checkpoint_host)"
CHECKPOINT_CONT="$(plan_get checkpoint_container)"
EVAL_ROOT_HOST="$(plan_get eval_root_host.pinned)"
TRAIN_LOG_HOST="$(plan_get train_log_host)"
TRAIN_INNER="$(plan_get train_command_container)"
EVAL_PINNED_INNER="$(plan_get eval_commands_container.pinned)"
EVAL_FREE_INNER="$(plan_get eval_commands_container.free)"
CELL_PINNED="$(plan_get cell_ids.pinned)"
CELL_FREE="$(plan_get cell_ids.free)"
LOGS_DIR="$WORK_DIR_HOST/logs"
MAIN_LOG="$WORK_DIR_HOST/train_drawer_student.log"
PID_FILE="$WORK_DIR_HOST/train_drawer_student.pid"

if [[ $DETACH -eq 1 && "${TRAIN_DRAWER_STUDENT_DETACHED:-0}" != "1" ]]; then
  mkdir -p "$WORK_DIR_HOST" "$LOGS_DIR" || exit 2
  NEW_ARGS=()
  for a in "${ORIG_ARGS[@]}"; do [[ "$a" == "--detach" ]] || NEW_ARGS+=("$a"); done
  TRAIN_DRAWER_STUDENT_DETACHED=1 nohup bash "$SELF_PATH" "${NEW_ARGS[@]}" >>"$MAIN_LOG" 2>&1 &
  echo $! > "$PID_FILE"
  echo "[drawer_student] detached pid $(cat "$PID_FILE") log $MAIN_LOG"
  exit 0
fi

mkdir -p "$WORK_DIR_HOST" "$LOGS_DIR" "$(dirname "$OUTPUT_HOST")" || exit 2
printf '%s\n' "$PLAN_JSON" > "$WORK_DIR_HOST/plan.json"
if [[ -f "${HOME}/.r2env" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "${HOME}/.r2env"
  set +a
fi

log() { printf '[drawer_student %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

log_traceback_since() {  # log_traceback_since LOG START_BYTE
  python3 - "$1" "$2" <<'PY'
import sys
path, offset = sys.argv[1], int(sys.argv[2])
with open(path, "rb") as fh:
    fh.seek(offset)
    sys.exit(0 if b"Traceback (most recent call last)" in fh.read() else 1)
PY
}

if [[ ! -d "$DATASET_HOST" ]]; then
  log "ERROR: dataset missing: $DATASET_HOST (expected K1.4: $DATASET_CONT)"
  exit 2
fi
python3 - "$DATASET_HOST/meta/info.json" "$ROLLOUTS" <<'PY' || exit 2
import json, sys
p, want = sys.argv[1], int(sys.argv[2])
d = json.load(open(p, encoding="utf-8"))
total = int(d.get("total_episodes", 0))
if total < want:
    raise SystemExit(f"drawer_student: dataset total_episodes={total} < rollouts={want} ({p})")
print(f"dataset total_episodes={total} rollouts={want}")
PY
LEG_HOST="$(plan_get leg_models_host)"
if [[ ! -f "$LEG_HOST/policy.onnx" || ! -f "$LEG_HOST/sensor_estimator.onnx" ]]; then
  log "ERROR: free-base leg models missing: $LEG_HOST/policy.onnx + sensor_estimator.onnx"
  exit 2
fi

train_rc=0
if [[ -f "$CHECKPOINT_HOST/config.json" ]]; then
  log "skip training: explicit last checkpoint exists at $CHECKPOINT_HOST"
else
  log "training $RUN_NAME variant=$VARIANT rollouts=$ROLLOUTS -> $OUTPUT_CONT"
  echo "[argv] $TRAIN_INNER" >> "$TRAIN_LOG_HOST"
  start_sz="$(stat -c %s "$TRAIN_LOG_HOST" 2>/dev/null || echo 0)"
  timeout --kill-after=30s "${TRAIN_TIMEOUT_S}s" bash "$REPO_ROOT/scripts/host/vm_container.sh" \
    "$TRAIN_INNER" >> "$TRAIN_LOG_HOST" 2>&1
  train_rc=$?
  if [[ $train_rc -eq 0 ]] && log_traceback_since "$TRAIN_LOG_HOST" "$start_sz"; then
    log "ERROR: traceback in training log despite rc=0"
    train_rc=1
  fi
  if [[ $train_rc -ne 0 ]]; then
    log "ERROR: training failed rc=$train_rc (log $TRAIN_LOG_HOST)"
    exit "$train_rc"
  fi
  if [[ ! -f "$CHECKPOINT_HOST/config.json" ]]; then
    log "ERROR: training finished without last checkpoint $CHECKPOINT_HOST"
    exit 1
  fi
  log "training done; last checkpoint $CHECKPOINT_CONT"
fi

upload_dir() {  # upload_dir NAME LOCAL_DIR REMOTE_PREFIX
  local name="$1" local_dir="$2" remote="$3" rc=0
  if [[ ! -d "$local_dir" ]]; then
    log "ERROR: upload source missing: $local_dir"
    return 1
  fi
  python3 "$R2_HELPER" upload "$local_dir" "$remote" --check >> "$MAIN_LOG" 2>&1 || rc=$?
  if [[ $rc -eq 0 ]]; then
    log "uploaded+checked $name: $local_dir -> $remote"
  else
    log "WARNING: R2 upload failed ($name rc=$rc; see $MAIN_LOG; no secret printed)"
  fi
  return $rc
}

upload_rc=0
upload_dir "checkpoints" "$OUTPUT_HOST" "$R2_PREFIX/$RUN_NAME/checkpoints" || upload_rc=1

run_eval() {  # run_eval BASE_MODE CELL_ID INNER
  local base_mode="$1" cell_id="$2" inner="$3" rc=0
  local logf="$LOGS_DIR/eval_${base_mode}.log"
  local start_sz
  log "eval $base_mode ($cell_id): Kit process starts only after prior process exits"
  echo "[argv] $inner" >> "$logf"
  start_sz="$(stat -c %s "$logf" 2>/dev/null || echo 0)"
  timeout --kill-after=30s "${EVAL_TIMEOUT_S}s" bash "$REPO_ROOT/scripts/host/vm_container.sh" \
    "$inner" >> "$logf" 2>&1
  rc=$?
  if [[ $rc -eq 0 ]] && log_traceback_since "$logf" "$start_sz"; then
    log "ERROR: traceback in eval $base_mode log despite rc=0"
    rc=1
  fi
  if [[ $rc -ne 0 ]]; then
    log "ERROR: eval $base_mode failed rc=$rc (log $logf)"
    return "$rc"
  fi
  python3 "$HELPER" append-row \
    --eval-root-host "$EVAL_ROOT_HOST" --cell-id "$cell_id" \
    --results-csv "$WORK_DIR_HOST/results.csv" --variant "$VARIANT" \
    --rollouts "$ROLLOUTS" --steps 100000 --base-mode "$base_mode" --commit "$COMMIT" \
    >> "$MAIN_LOG" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    log "ERROR: append results.csv row failed for $cell_id rc=$rc"
    return "$rc"
  fi
  log "eval $base_mode done + row appended: $WORK_DIR_HOST/results.csv"
  return 0
}

eval_rc=0
run_eval pinned "$CELL_PINNED" "$EVAL_PINNED_INNER" || eval_rc=1
run_eval free "$CELL_FREE" "$EVAL_FREE_INNER" || eval_rc=1
upload_dir "results" "$WORK_DIR_HOST" "$R2_PREFIX/$RUN_NAME/results" || upload_rc=1
upload_dir "checkpoints_final" "$OUTPUT_HOST" "$R2_PREFIX/$RUN_NAME/checkpoints" || upload_rc=1

final_rc=0
if [[ $train_rc -ne 0 || $eval_rc -ne 0 || $upload_rc -ne 0 ]]; then final_rc=1; fi
python3 - "$WORK_DIR_HOST/run_summary.json" "$RUN_NAME" "$VARIANT" "$ROLLOUTS" "$EPISODES" \
  "$WORK_DIR_HOST/results.csv" "$OUTPUT_HOST" "$train_rc" "$eval_rc" "$upload_rc" "$final_rc" "$R2_PREFIX/$RUN_NAME" <<'PY'
import json, sys, time
out, run, variant, rollouts, episodes, csv_path, ckpt, trc, erc, urc, rc, remote = sys.argv[1:13]
open(out, "w", encoding="utf-8").write(json.dumps({
    "run_name": run, "variant": variant, "rollouts": int(rollouts), "episodes": int(episodes),
    "results_csv": csv_path, "checkpoint_root": ckpt,
    "train_rc": int(trc), "eval_rc": int(erc), "upload_rc": int(urc), "rc": int(rc),
    "r2_prefix": remote, "updated_epoch": time.time(),
}, indent=2, sort_keys=True) + "\n")
PY
log "DONE $RUN_NAME rc=$final_rc train_rc=$train_rc eval_rc=$eval_rc upload_rc=$upload_rc"
exit "$final_rc"
