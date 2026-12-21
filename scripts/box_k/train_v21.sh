#!/usr/bin/env bash
# Box K leg-policy v2.1 retrain launcher (warm start v2 model_18965, widened sampler, deadline-sized).
# Usage: train_v21.sh [--dry-run] [--detach] [--deadline-hours H] [--save-interval N]
#                     [--upload-minutes M] [--measure-minutes M] [--eval-reserve-minutes M]
#                     [--num-envs N] [--data-dir DIR] [--work-dir DIR] [--warm-start FILE] [--hdf5 FILE]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 2

DRY=0
DETACH=0
DEADLINE_HOURS=6.5
EVAL_RESERVE_MINUTES=20
MEASURE_MINUTES=5
RESTART_RESERVE_S=180
SAVE_INTERVAL=100
UPLOAD_MINUTES=30
NUM_ENVS=4096
HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
DATA_CONT="/workspace/cerberus-data"
BOXK_DATA_CONT="$DATA_CONT/box_k"
TASK_ID="Isaac-Go2-Arx5-JeploLab3-ArmAware-v2"
PLAY_TASK_ID="Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2"
TRAIN_CFG="policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml"
SAMPLER_SRC="$REPO_ROOT/policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2_1.yaml"
WARM_START="$HOST_DATA/box_k/leg_v2/model_18965.pt"
HDF5="$HOST_DATA/box_g/demos/pick_place_scripted/pick_place_scripted.hdf5"
REACHABLE="$REPO_ROOT/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
WORK_DIR="${TRAIN_V21_WORK_DIR:-$REPO_ROOT/outputs/s20_status/box_k/v21}"
OUTPUT_NAME="go2_arx5_locomotion_v2_1_candidate"
PROBE_RUN_NAME="${OUTPUT_NAME}_probe"
CKPT_ROOT="$REPO_ROOT/policy/locomotion/checkpoints/jeplo_lab3/jeplo_lab3"
R2_PREFIX="s20/box_k/v21"
R2_HELPER="$REPO_ROOT/scripts/box_a/r2_transfer.py"
SCHEDULE_HELPER="$REPO_ROOT/scripts/box_k/v21_schedule.py"
PROBE_MAX_ITERS=1000000
GPU_MAX_FRACTION="${BOX_K_GPU_MAX_FRACTION:-0.60}"
HEAVY_MAX="${BOX_K_HEAVY_MAX:-3}"
STARTUP_WINDOW="${CERBERUS_STARTUP_WINDOW_S:-1500}"

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --detach) DETACH=1; shift ;;
    --deadline-hours) DEADLINE_HOURS="${2:-}"; shift 2 ;;
    --eval-reserve-minutes) EVAL_RESERVE_MINUTES="${2:-}"; shift 2 ;;
    --measure-minutes) MEASURE_MINUTES="${2:-}"; shift 2 ;;
    --restart-reserve-seconds) RESTART_RESERVE_S="${2:-}"; shift 2 ;;
    --save-interval) SAVE_INTERVAL="${2:-}"; shift 2 ;;
    --upload-minutes) UPLOAD_MINUTES="${2:-}"; shift 2 ;;
    --num-envs) NUM_ENVS="${2:-}"; shift 2 ;;
    --data-dir) HOST_DATA="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --warm-start) WARM_START="$2"; shift 2 ;;
    --hdf5) HDF5="$2"; shift 2 ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    *) echo "train_v21: unknown argument $1" >&2; exit 2 ;;
  esac
done

is_pos_number() { [[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v x="$1" 'BEGIN{exit !(x>0)}'; }
is_nonneg_number() { [[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]]; }
is_pos_int() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
for pair in "deadline-hours:$DEADLINE_HOURS:pos" "measure-minutes:$MEASURE_MINUTES:pos" \
            "upload-minutes:$UPLOAD_MINUTES:pos"; do
  IFS=: read -r name val kind <<<"$pair"
  if [[ "$kind" == pos ]] && ! is_pos_number "$val"; then echo "train_v21: --$name must be > 0, got '$val'" >&2; exit 2; fi
done
is_nonneg_number "$EVAL_RESERVE_MINUTES" || { echo "train_v21: --eval-reserve-minutes must be >= 0" >&2; exit 2; }
is_nonneg_number "$RESTART_RESERVE_S" || { echo "train_v21: --restart-reserve-seconds must be >= 0" >&2; exit 2; }
is_pos_int "$SAVE_INTERVAL" || { echo "train_v21: --save-interval must be a positive integer" >&2; exit 2; }
is_pos_int "$NUM_ENVS" || { echo "train_v21: --num-envs must be a positive integer" >&2; exit 2; }

to_container_path() {
  local p="$1"
  if [[ "$p" == "$HOST_DATA"/* ]]; then printf '%s' "/workspace/cerberus-data/${p#$HOST_DATA/}"
  elif [[ "$p" == "$REPO_ROOT"/* ]]; then printf '%s' "/workspace/cerberus/${p#$REPO_ROOT/}"
  else printf '%s' "$p"; fi
}

WARM_START_CONT="$(to_container_path "$WARM_START")"
HDF5_CONT="$(to_container_path "$HDF5")"
REACHABLE_CONT="$(to_container_path "$REACHABLE")"
WORK_CONT_DIR="$(to_container_path "$WORK_DIR")"
LOG_DIR="$WORK_DIR/logs"
MAIN_LOG="$WORK_DIR/train_v21.log"
RUNTIME_SAMPLER_HOST="$WORK_DIR/sampler_runtime.yaml"
RUNTIME_SAMPLER_CONT="$WORK_CONT_DIR/sampler_runtime.yaml"
PROBE_THROUGHPUT_HOST="$WORK_DIR/throughput_probe.json"
PROBE_THROUGHPUT_CONT="$WORK_CONT_DIR/throughput_probe.json"
SIZING_JSON="$WORK_DIR/train_sizing.json"
TRAIN_THROUGHPUT_CONT="$WORK_CONT_DIR/train_throughput.json"
EVAL_DIR="$WORK_DIR/eval"
EVAL_DIR_CONT="$WORK_CONT_DIR/eval"
BASELINE_HOST="$EVAL_DIR/${OUTPUT_NAME}_phase0_baseline.json"
BASELINE_CONT="$EVAL_DIR_CONT/${OUTPUT_NAME}_phase0_baseline.json"
P3B_DIR_CONT="$EVAL_DIR_CONT/p3b"
RANDOM_EVAL_JSON="$EVAL_DIR/${OUTPUT_NAME}_random_arm_no_fall_4096.json"
RANDOM_EVAL_JSON_CONT="$EVAL_DIR_CONT/${OUTPUT_NAME}_random_arm_no_fall_4096.json"
CANDIDATE_DIR="$WORK_DIR/$OUTPUT_NAME"
NUM_STEPS_PER_ENV="$(awk '/^[[:space:]]*num_steps_per_env:/{print $2; exit}' "$REPO_ROOT/$TRAIN_CFG" 2>/dev/null || true)"
[[ "$NUM_STEPS_PER_ENV" =~ ^[1-9][0-9]*$ ]] || NUM_STEPS_PER_ENV=24

CONTAINER_ENV="cd /workspace/cerberus && export TERM=xterm HEADLESS=1 MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=$STARTUP_WINDOW CERBERUS_STARTED_MARKER='[train_jeplo_lab3]' PYTHONUNBUFFERED=1 CERBERUS_ARM_SAMPLER=v21 CERBERUS_V21_SAMPLER_CONFIG=$RUNTIME_SAMPLER_CONT"

log() { printf '[train_v21 %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

write_runtime_sampler() {
  if ! grep -q 'hdf5_path: data/demos/pick_place_scripted/pick_place_scripted.hdf5' "$SAMPLER_SRC"; then
    log "ERROR: expected pick_place_scripted HDF5 path not found in $SAMPLER_SRC"
    return 1
  fi
  sed "s#hdf5_path: data/demos/pick_place_scripted/pick_place_scripted.hdf5#hdf5_path: ${HDF5_CONT}#" \
    "$SAMPLER_SRC" > "$RUNTIME_SAMPLER_HOST"
}

probe_inner() {
  printf '%s && exec bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --task %s --config %s --num-envs %s --resume-checkpoint %s --iterations %s --max-minutes %s --seed 42 --run-name %s --save-interval %s --throughput-json %s --logger tensorboard --headless' \
    "$CONTAINER_ENV" "$TASK_ID" "$TRAIN_CFG" "$NUM_ENVS" "$WARM_START_CONT" "$PROBE_MAX_ITERS" "$MEASURE_MINUTES" \
    "$PROBE_RUN_NAME" "$SAVE_INTERVAL" "$PROBE_THROUGHPUT_CONT"
}

train_inner() {  # train_inner ITERS MAX_MINUTES RESUME_CKPT
  printf '%s && exec bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --task %s --config %s --num-envs %s --resume-checkpoint %s --iterations %s --max-minutes %s --seed 42 --run-name %s --save-interval %s --throughput-json %s --logger tensorboard --headless' \
    "$CONTAINER_ENV" "$TASK_ID" "$TRAIN_CFG" "$NUM_ENVS" "$3" "$1" "$2" \
    "$OUTPUT_NAME" "$SAVE_INTERVAL" "$TRAIN_THROUGHPUT_CONT"
}

p3b_inner() {  # p3b_inner CHECKPOINT_CONT
  printf '%s && exec bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/p3b_training_env_eval.py --checkpoint %s --hdf5 %s --out_dir %s --num-episodes 256 --steps 600 --seed 42 --conditions cond1_scripted_joint_targets cond2_random_arm_commands --headless' \
    "cd /workspace/cerberus && export TERM=xterm HEADLESS=1 PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps PYTHONUNBUFFERED=1" \
    "$1" "$HDF5_CONT" "$P3B_DIR_CONT"
}

eval4096_inner() {  # eval4096_inner CHECKPOINT_CONT BASELINE_CONT OUTPUT_CONT
  printf '%s && exec bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py --checkpoint %s --baseline-json %s --task %s --num-episodes 4096 --seed 42 --output %s --device cuda:0 --headless' \
    "cd /workspace/cerberus && export TERM=xterm HEADLESS=1 PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps PYTHONUNBUFFERED=1" \
    "$1" "$2" "$PLAY_TASK_ID" "$3"
}

run_container_cmd() {  # run_container_cmd LABEL TIMEOUT_S INNER
  local label="$1" timeout_s="$2" inner="$3"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] container[$label] timeout=${timeout_s}s: bash scripts/host/vm_container.sh \"$inner\""
    return 0
  fi
  local logf="$LOG_DIR/${label}.log"
  mkdir -p "$LOG_DIR"
  echo "[train_v21] starting container[$label] timeout=${timeout_s}s at $(date -u +%FT%TZ)" >>"$logf"
  timeout --kill-after=30s "${timeout_s}s" bash "$REPO_ROOT/scripts/host/vm_container.sh" "$inner" >>"$logf" 2>&1
  local rc=$?
  echo "[train_v21] container[$label] exited rc=$rc at $(date -u +%FT%TZ)" >>"$logf"
  return $rc
}

upload_v21() {  # upload_v21 LABEL [--check]
  local label="$1" check="${2:-}"
  [[ -d "$WORK_DIR" ]] || return 0
  python3 "$R2_HELPER" upload "$WORK_DIR" "$R2_PREFIX/logs" $check >>"$MAIN_LOG" 2>&1 \
    && log "uploaded $WORK_DIR -> $R2_PREFIX/logs ($label)" \
    || log "WARNING: R2 upload logs failed ($label; see $MAIN_LOG; no secret printed)"
  local dir base
  for dir in "$CKPT_ROOT"/*_"$OUTPUT_NAME"*; do
    [[ -d "$dir" ]] || continue
    base="$(basename "$dir")"
    python3 "$R2_HELPER" upload "$dir" "$R2_PREFIX/checkpoints/$base" $check >>"$MAIN_LOG" 2>&1 \
      && log "uploaded $dir -> $R2_PREFIX/checkpoints/$base ($label)" \
      || log "WARNING: R2 upload checkpoints failed ($label; $base; no secret printed)"
  done
  if [[ -d "$CANDIDATE_DIR" ]]; then
    python3 "$R2_HELPER" upload "$CANDIDATE_DIR" "$R2_PREFIX/$OUTPUT_NAME" $check >>"$MAIN_LOG" 2>&1 \
      && log "uploaded $CANDIDATE_DIR -> $R2_PREFIX/$OUTPUT_NAME ($label)" \
      || log "WARNING: R2 upload candidate failed ($label; no secret printed)"
  fi
}

uploader_loop() {
  local interval=$(( UPLOAD_MINUTES * 60 ))
  while true; do
    sleep "$interval"
    upload_v21 "periodic ${UPLOAD_MINUTES}m"
  done
}

plan() {
  cat <<PLAN
[dry-run] train_v21 (no commands executed; container via scripts/host/vm_container.sh + scripts/host/kit_retry.sh)
  output_name=$OUTPUT_NAME (candidate; never final)
  deadline_hours=$DEADLINE_HOURS eval_reserve_minutes=$EVAL_RESERVE_MINUTES measure_minutes=$MEASURE_MINUTES restart_reserve_s=$RESTART_RESERVE_S
  save_interval=$SAVE_INTERVAL upload_interval=${UPLOAD_MINUTES}m num_envs=$NUM_ENVS task=$TASK_ID
  warm_start=$WARM_START (container $WARM_START_CONT; R2 s18/leg/box_b/final_ckpt/model_18965.pt)
  sampler_config=$SAMPLER_SRC (widened_sampler.py + arm_aware_v2_1.yaml incl. carry; CERBERUS_ARM_SAMPLER=v21)
  hdf5=$HDF5 (container $HDF5_CONT; runtime sampler copy $RUNTIME_SAMPLER_HOST)
  work_dir=$WORK_DIR logs=$LOG_DIR r2_prefix=$R2_PREFIX
  container_env: CERBERUS_ARM_SAMPLER=v21 CERBERUS_V21_SAMPLER_CONFIG=$RUNTIME_SAMPLER_CONT
  stage 0: sed replace pick_place_scripted hdf5_path -> $HDF5_CONT in $RUNTIME_SAMPLER_HOST
  stage 1 throughput probe: first $MEASURE_MINUTES minutes (max-minutes $MEASURE_MINUTES), writes $PROBE_THROUGHPUT_CONT
  stage 2 sizing: python3 scripts/box_k/v21_schedule.py --throughput-json $PROBE_THROUGHPUT_HOST --deadline-hours $DEADLINE_HOURS --eval-reserve-minutes $EVAL_RESERVE_MINUTES --elapsed-s <elapsed> --num-steps-per-env $NUM_STEPS_PER_ENV --restart-reserve-s $RESTART_RESERVE_S --out-json $SIZING_JSON
    formula: iterations = floor(env_steps_per_second / (num_envs * num_steps_per_env) * (deadline_hours*3600 - eval_reserve_minutes*60 - elapsed_s - restart_reserve_s)); max_minutes = remaining_budget_s/60
    then resume the probe's last model_<it>.pt with --iterations <sized> --max-minutes <sized>
  stage 3 uploader: every ${UPLOAD_MINUTES}m python3 scripts/box_a/r2_transfer.py upload $WORK_DIR $R2_PREFIX/logs and checkpoints -> $R2_PREFIX/checkpoints/<run>
  stage 4 post-training evals: scripts/p3b_training_env_eval.py (256 eps, both conditions) and policy/locomotion/plugins/jeplo_lab3/rl/eval/eval_jeplo_lab3.py (4096 eps, random-arm no-fall)
  detached log: $MAIN_LOG pid $WORK_DIR/train_v21.pid
PLAN
  echo "[cmd] host[setup]: sed hdf5_path in $SAMPLER_SRC -> $HDF5_CONT > $RUNTIME_SAMPLER_HOST"
  echo "[cmd] container[probe] timeout=3600s: bash scripts/host/vm_container.sh \"$(probe_inner)\""
  echo "[cmd] host[sizing]: python3 scripts/box_k/v21_schedule.py --throughput-json $PROBE_THROUGHPUT_HOST --deadline-hours $DEADLINE_HOURS --eval-reserve-minutes $EVAL_RESERVE_MINUTES --elapsed-s <elapsed> --num-steps-per-env $NUM_STEPS_PER_ENV --restart-reserve-s $RESTART_RESERVE_S --out-json $SIZING_JSON"
  echo "[cmd] container[train] timeout=<deadline>s: bash scripts/host/vm_container.sh \"$(train_inner '<sized-iterations>' '<sized-max-minutes>' '<probe-last-checkpoint>')\""
  echo "[cmd] host[baseline]: python3 scripts/box_a/make_phase0_baseline.py --out $BASELINE_HOST"
  echo "[cmd] container[eval_p3b] timeout=14400s: bash scripts/host/vm_container.sh \"$(p3b_inner '<train-last-checkpoint>')\""
  echo "[cmd] container[eval_4096] timeout=21600s: bash scripts/host/vm_container.sh \"$(eval4096_inner '<train-last-checkpoint>' "$BASELINE_CONT" "$RANDOM_EVAL_JSON_CONT")\""
  echo "[cmd] host[upload-periodic]: every ${UPLOAD_MINUTES}m python3 scripts/box_a/r2_transfer.py upload $WORK_DIR $R2_PREFIX/logs ; checkpoints -> $R2_PREFIX/checkpoints/<run> ; candidate -> $R2_PREFIX/$OUTPUT_NAME"
  echo "[cmd] host[upload-end]: python3 scripts/box_a/r2_transfer.py upload $WORK_DIR $R2_PREFIX/logs --check ; checkpoints --check"
  echo "[cmd] host[candidate]: copy last checkpoint + exported ONNX to $CANDIDATE_DIR and write manifest name=$OUTPUT_NAME"
}

if [[ $DRY -eq 1 ]]; then
  plan
  exit 0
fi

if [[ $DETACH -eq 1 && "${TRAIN_V21_DETACHED:-}" != "1" ]]; then
  mkdir -p "$WORK_DIR" "$LOG_DIR"
  NEW_ARGS=()
  for a in "${ORIG_ARGS[@]}"; do [[ "$a" == "--detach" ]] || NEW_ARGS+=("$a"); done
  TRAIN_V21_DETACHED=1 nohup bash "$0" "${NEW_ARGS[@]}" >>"$MAIN_LOG" 2>&1 &
  echo $! > "$WORK_DIR/train_v21.pid"
  echo "[train_v21] detached pid $(cat "$WORK_DIR/train_v21.pid") log $MAIN_LOG"
  exit 0
fi

mkdir -p "$WORK_DIR" "$LOG_DIR" "$EVAL_DIR" "$WORK_DIR/state"
if [[ -f "${HOME}/.r2env" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "${HOME}/.r2env"
  set +a
fi
export CERBERUS_HOST_REPO="$REPO_ROOT"
export CERBERUS_HOST_DATA="$HOST_DATA"
export CERBERUS_GPUS="${CERBERUS_GPUS:-device=0}"
export CERBERUS_CACHE_SUFFIX="${CERBERUS_CACHE_SUFFIX:--k}"
export CERBERUS_STARTUP_WINDOW_S="$STARTUP_WINDOW"
export CERBERUS_ALLOW_BAD_DRIVER_RENDER="${CERBERUS_ALLOW_BAD_DRIVER_RENDER:-1}"

START_EPOCH="$(date +%s)"
log "starting v2.1 candidate=$OUTPUT_NAME deadline_hours=$DEADLINE_HOURS warm_start=$WARM_START hdf5=$HDF5"
for f in "$WARM_START" "$HDF5" "$REACHABLE" "$SAMPLER_SRC"; do
  [[ -s "$f" ]] || { log "ERROR: required input missing: $f (fetch via scripts/box_k/run_box_k.sh --phase K0/K0c/K0b)"; exit 2; }
done

write_runtime_sampler || exit 2

uploader_loop &
UPLOADER_PID=$!
trap 'kill $UPLOADER_PID 2>/dev/null || true' EXIT

if [[ "${BOX_K_SKIP_PROBE:-0}" == 1 && -s "$PROBE_THROUGHPUT_HOST" ]]; then
  log "stage 1 skipped: reusing $PROBE_THROUGHPUT_HOST"
else
  log "stage 1 throughput probe (${MEASURE_MINUTES}m)"
  run_container_cmd probe 3600 "$(probe_inner)" || { log "ERROR: throughput probe failed"; upload_v21 probe-failed; exit 3; }
fi
[[ -s "$PROBE_THROUGHPUT_HOST" ]] || { log "ERROR: throughput probe did not write $PROBE_THROUGHPUT_HOST"; upload_v21 probe-failed; exit 3; }

probe_dir="$(find "$CKPT_ROOT" -maxdepth 1 -type d -name "*_${PROBE_RUN_NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"
probe_ckpt=""
if [[ -n "$probe_dir" && -d "$probe_dir" ]]; then
  probe_ckpt="$(find "$probe_dir" -maxdepth 1 -type f -name 'model_*.pt' 2>/dev/null | sort -V | tail -1 || true)"
fi
[[ -s "$probe_ckpt" ]] || { log "ERROR: no probe checkpoint found under $CKPT_ROOT/*_${PROBE_RUN_NAME}"; upload_v21 probe-failed; exit 3; }
PROBE_CKPT_CONT="$(to_container_path "$probe_ckpt")"

ELAPSED_S=$(( $(date +%s) - START_EPOCH ))
sizing_out="$(python3 "$SCHEDULE_HELPER" --throughput-json "$PROBE_THROUGHPUT_HOST" --deadline-hours "$DEADLINE_HOURS" --eval-reserve-minutes "$EVAL_RESERVE_MINUTES" --elapsed-s "$ELAPSED_S" --num-steps-per-env "$NUM_STEPS_PER_ENV" --restart-reserve-s "$RESTART_RESERVE_S" --out-json "$SIZING_JSON" 2>>"$MAIN_LOG")" || { log "ERROR: schedule sizing failed (see $MAIN_LOG)"; upload_v21 sizing-failed; exit 3; }
read -r TRAIN_ITERS TRAIN_MAX_MINUTES <<<"$sizing_out"
[[ -n "$TRAIN_ITERS" && -n "$TRAIN_MAX_MINUTES" ]] || { log "ERROR: empty sizing result"; upload_v21 sizing-failed; exit 3; }
log "stage 2 training: resume=$PROBE_CKPT_CONT iterations=$TRAIN_ITERS max_minutes=$TRAIN_MAX_MINUTES"

train_timeout_s="$(awk -v h="$DEADLINE_HOURS" 'BEGIN{printf "%d", h*3600 + 1800}')"
run_container_cmd train "$train_timeout_s" "$(train_inner "$TRAIN_ITERS" "$TRAIN_MAX_MINUTES" "$PROBE_CKPT_CONT")" || { log "ERROR: training failed"; upload_v21 train-failed; exit 4; }

train_dir="$(find "$CKPT_ROOT" -maxdepth 1 -type d -name "*_${OUTPUT_NAME}" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)"
last_ckpt=""
if [[ -n "$train_dir" && -d "$train_dir" ]]; then
  last_ckpt="$(find "$train_dir" -maxdepth 1 -type f -name 'model_*.pt' 2>/dev/null | sort -V | tail -1 || true)"
fi
[[ -s "$last_ckpt" ]] || { log "ERROR: no training checkpoint found under $CKPT_ROOT/*_${OUTPUT_NAME}"; upload_v21 train-failed; exit 4; }
[[ -s "$train_dir/exported/policy.onnx" && -s "$train_dir/exported/sensor_estimator.onnx" ]] || { log "ERROR: exported ONNX pair missing in $train_dir/exported"; upload_v21 export-failed; exit 4; }
LAST_CKPT_CONT="$(to_container_path "$last_ckpt")"

mkdir -p "$CANDIDATE_DIR/checkpoint"
cp -f "$last_ckpt" "$CANDIDATE_DIR/checkpoint/$(basename "$last_ckpt")"
rm -rf "$CANDIDATE_DIR/exported"
cp -a "$train_dir/exported" "$CANDIDATE_DIR/exported"
python3 - "$CANDIDATE_DIR/manifest.json" "$OUTPUT_NAME" "$last_ckpt" "$LAST_CKPT_CONT" "$train_dir" "$TRAIN_ITERS" "$TRAIN_MAX_MINUTES" "$SIZING_JSON" <<'PY'
import json, sys, time
from pathlib import Path
out, name, ckpt_host, ckpt_cont, run_dir, iters, max_min, sizing = sys.argv[1:9]
Path(out).write_text(json.dumps({
    "schema": "cerberus.box_k.v21_candidate/1",
    "name": name,
    "status": "candidate",
    "label": "candidate checkpoint (never final)",
    "created_epoch": time.time(),
    "warm_start": {"policy": "arm_aware_v2", "iteration": 18965, "not_v1": True},
    "training": {"iterations_sized": int(iters), "max_minutes_sized": float(max_min), "run_dir": run_dir},
    "checkpoint_host": ckpt_host,
    "checkpoint_container": ckpt_cont,
    "exported_onnx_host": str(Path(run_dir) / "exported"),
    "sizing_json": sizing,
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
log "candidate bundle written: $CANDIDATE_DIR (checkpoint $(basename "$last_ckpt"))"

log "stage 4 baseline + p3b eval (256 eps both conditions)"
python3 "$REPO_ROOT/scripts/box_a/make_phase0_baseline.py" --out "$BASELINE_HOST" >>"$MAIN_LOG" 2>&1 || { log "ERROR: baseline generation failed"; upload_v21 baseline-failed; exit 5; }
EVAL_RC=0
run_container_cmd eval_p3b 14400 "$(p3b_inner "$LAST_CKPT_CONT")" || { log "ERROR: p3b eval failed"; EVAL_RC=5; }

log "stage 4 random-arm no-fall eval (4096 eps, Play-v2)"
run_container_cmd eval_4096 21600 "$(eval4096_inner "$LAST_CKPT_CONT" "$BASELINE_CONT" "$RANDOM_EVAL_JSON_CONT")" || { log "ERROR: 4096-episode eval failed"; EVAL_RC=5; }

python3 - "$WORK_DIR/v21_result.json" "$OUTPUT_NAME" "$CANDIDATE_DIR" "$last_ckpt" "$last_ckpt" "$EVAL_DIR" "$EVAL_RC" <<'PY'
import json, sys, time
from pathlib import Path
out, name, cand, ckpt, ckpt_cont, eval_dir, rc = sys.argv[1:8]
Path(out).write_text(json.dumps({
    "schema": "cerberus.box_k.v21_result/1",
    "name": name,
    "status": "completed" if int(rc) == 0 else "eval_failed",
    "created_epoch": time.time(),
    "candidate_dir": cand,
    "last_checkpoint_host": ckpt,
    "last_checkpoint_container": ckpt_cont,
    "eval_dir": eval_dir,
    "eval_rc": int(rc),
    "r2_prefix": "s20/box_k/v21",
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

log "final upload (check)"
upload_v21 end --check
log "done eval_rc=$EVAL_RC"
exit "$EVAL_RC"
