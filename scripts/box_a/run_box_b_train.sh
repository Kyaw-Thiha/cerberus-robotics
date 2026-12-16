#!/usr/bin/env bash
# Box B (arm-aware v2 JEPLO CTS) training launcher, run ON the box from $HOME/cerberus-robotics.
#
# Resolves every placeholder from the Box A projection JSON (step7_box_b_projection.json):
#   route (warm_start -> --resume-checkpoint; scratch -> no resume and requires coordinator approval)
#   --iterations  = box_b.updates_that_fit (NEW-iteration semantics of train_jeplo_lab3.py)
#   --max-minutes = box_b.train_max_minutes (cap minus setup 0.75 h and eval reserve 60 min)
# Refuses a scratch route unless explicitly approved with --approved-scratch (after the coordinator
# appends a top-up budget row). Run with --background to nohup + write a tail-able heartbeat file.
#
# Usage:
#   bash scripts/box_a/run_box_b_train.sh [--projection JSON] [--background]
#                                         [--approved-scratch] [--dry-run]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 2
PROJ="outputs/s18_status/box_a/step7_box_b_projection.json"
BACKGROUND=0
APPROVED_SCRATCH=0
DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --projection) PROJ="$2"; shift 2 ;;
    --background) BACKGROUND=1; shift ;;
    --approved-scratch) APPROVED_SCRATCH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "run_box_b_train: unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ -s "$PROJ" ]] || {
  echo "run_box_b_train: projection JSON missing: $PROJ" >&2
  echo "run_box_b_train: it is uploaded by Box A step 7 to R2 s18/leg/box_a/step7_box_b_projection.json;" >&2
  echo "run_box_b_train: fresh Box B fetches it via bootstrap_box.sh --box b, or run: python3 scripts/box_a/r2_transfer.py fetch s18/leg/box_a/step7_box_b_projection.json $PROJ --file" >&2
  exit 2
}

read -r ROUTE ITERS MAX_MIN STOP_REQ < <(python3 - "$PROJ" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
dec = d.get("decision", {})
b = d.get("box_b", {})
print(dec.get("route", ""), int(b.get("updates_that_fit", 0)), int(b.get("train_max_minutes", 0)),
      1 if dec.get("stop_and_report") else 0)
PY
)
[[ "$ROUTE" == "warm_start" || "$ROUTE" == "scratch" ]] || {
  echo "run_box_b_train: invalid/missing route '$ROUTE' in $PROJ" >&2; exit 3; }
[[ "$ITERS" -gt 0 && "$MAX_MIN" -gt 0 ]] || {
  echo "run_box_b_train: projection has non-positive iterations ($ITERS) or max_minutes ($MAX_MIN)" >&2; exit 3; }
if [[ "$ROUTE" == "scratch" && $APPROVED_SCRATCH -ne 1 ]]; then
  echo "run_box_b_train: REFUSED: route=scratch requires a coordinator top-up budget row + --approved-scratch (STOP and report)" >&2
  exit 4
fi

RESUME_ARGS=()
if [[ "$ROUTE" == "warm_start" ]]; then
  CKPT="${BOX_B_RESUME_CKPT:-/workspace/cerberus-data/s12b/jeplo/ckpt_model_16199.pt}"
  RESUME_ARGS=(--resume-checkpoint "$CKPT")
fi
STARTUP_WINDOW="${CERBERUS_STARTUP_WINDOW_S:-1500}"
OUT_DIR="$REPO_ROOT/outputs/s18_status/box_b"
LOG_PATH="$OUT_DIR/box_b_train.log"
HB_PATH="$OUT_DIR/box_b_train.heartbeat"
export CERBERUS_HOST_REPO="$REPO_ROOT"
export CERBERUS_HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
export CERBERUS_GPUS="${CERBERUS_GPUS:-device=0}"
export CERBERUS_CACHE_SUFFIX="${CERBERUS_CACHE_SUFFIX:--a}"
export CERBERUS_STARTUP_WINDOW_S="$STARTUP_WINDOW"
export CERBERUS_ALLOW_BAD_DRIVER_RENDER="${CERBERUS_ALLOW_BAD_DRIVER_RENDER:-1}"

INNER="cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=$STARTUP_WINDOW CERBERUS_STARTED_MARKER='[train_jeplo_lab3]' PYTHONUNBUFFERED=1 && exec bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --task Isaac-Go2-Arx5-JeploLab3-ArmAware-v2 --config policy/locomotion/plugins/jeplo_lab3/configs/jeplo_lab3_cts.yaml --num-envs 4096 --iterations $ITERS --max-minutes $MAX_MIN --seed 42 --run-name s18_box_b_v2 --throughput-json outputs/s18_status/box_b/box_b_throughput.json --headless ${RESUME_ARGS[*]}"

if [[ $DRY -eq 1 ]]; then
  echo "[run_box_b_train] dry-run route=$ROUTE iterations=$ITERS max_minutes=$MAX_MIN log=$LOG_PATH heartbeat=$HB_PATH"
  echo "bash scripts/host/vm_container.sh '$INNER'"
  exit 0
fi
mkdir -p "$OUT_DIR"

hb_loop() {
  local child_pid="$1"
  while kill -0 "$child_pid" 2>/dev/null; do
    {
      echo "utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
      echo "route=$ROUTE iterations=$ITERS max_minutes=$MAX_MIN child_pid=$child_pid"
      local newest
      newest="$(ls -t policy/locomotion/checkpoints/jeplo_lab3/*/*/events.out.tfevents* 2>/dev/null | head -1 || true)"
      if [[ -n "$newest" ]]; then
        echo "latest_tfevents=$newest mtime=$(stat -c %y "$newest" 2>/dev/null || echo '?')"
      else
        echo "latest_tfevents=none"
      fi
      echo "tail_hint=tail -f outputs/kit_launches/attempt_*.log (live Kit/child stdout) and outputs/s18_status/box_b/box_b_train.log (wrapper)"
    } > "${HB_PATH}.tmp" && mv "${HB_PATH}.tmp" "$HB_PATH"
    sleep 60
  done
}

run_foreground() {
  echo "[run_box_b_train] $(date -u +%FT%TZ) starting route=$ROUTE iterations=$ITERS max_minutes=$MAX_MIN" >> "$LOG_PATH"
  bash scripts/host/vm_container.sh "$INNER" >> "$LOG_PATH" 2>&1 &
  local child=$!
  hb_loop "$child" &
  local hb=$!
  wait "$child"; local rc=$?
  kill "$hb" 2>/dev/null || true
  echo "[run_box_b_train] $(date -u +%FT%TZ) container exited rc=$rc" >> "$LOG_PATH"
  return $rc
}

if [[ $BACKGROUND -eq 1 ]]; then
  BG_ARGS=(--projection "$PROJ")
  [[ $APPROVED_SCRATCH -eq 1 ]] && BG_ARGS+=(--approved-scratch)
  nohup bash "$0" "${BG_ARGS[@]}" > "$OUT_DIR/box_b_train_launcher.log" 2>&1 &
  echo $! > "$OUT_DIR/box_b_train.pid"
  echo "[run_box_b_train] started in background pid $(cat "$OUT_DIR/box_b_train.pid"); log=$LOG_PATH heartbeat=$HB_PATH"
  echo "tail -f outputs/kit_launches/attempt_*.log ; cat $HB_PATH"
  exit 0
fi
run_foreground
