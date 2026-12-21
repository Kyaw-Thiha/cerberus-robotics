#!/usr/bin/env bash
# Box G orchestrator (one L40S box): G1 fetch/convert/check, G2 ACT training + online evals, G5 evals.
# Resumable phases, detached mode, logs on disk, R2 upload every 30 min under s19/box_g/, GPU/CPU guard
# (memory used <60% and <3 heavy processes before starting another sim/training process).
# Usage: run_box_g.sh [--dry-run] [--detach] [--phase G1|G2|G5|all] [--data-dir DIR] [--work-dir DIR]
#                     [--force] [--steps N] [--upload-minutes N]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 2

DRY=0; DETACH=0; PHASE="all"; FORCE=0; STEPS_OVERRIDE=""
HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
WORK_DIR="$REPO_ROOT/outputs/s19_status/boxg"
UPLOAD_MINUTES="${BOX_G_UPLOAD_MINUTES:-30}"
ORIG_ARGS=("$@")
FILTERED=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --detach) DETACH=1; shift ;;
    --phase) PHASE="${2:-all}"; shift 2 ;;
    --data-dir) HOST_DATA="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --steps) STEPS_OVERRIDE="$2"; shift 2 ;;
    --upload-minutes) UPLOAD_MINUTES="$2"; shift 2 ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    *) echo "run_box_g: unknown argument $1" >&2; exit 2 ;;
  esac
done

BOX_DATA_HOST="$HOST_DATA/box_g"
BOX_DATA_CONTAINER="/workspace/cerberus-data/box_g"
IL_WORK_HOST="$BOX_DATA_HOST/il"
IL_WORK_CONTAINER="$BOX_DATA_CONTAINER/il"
R2_HELPER="$REPO_ROOT/scripts/box_a/r2_transfer.py"
HDF5_REMOTE="s18/box_d/demos/pick_place_scripted/pick_place_scripted.hdf5"
MANIFEST_REMOTE="s18/box_d/demos/pick_place_scripted/manifest.yaml"
HDF5_HOST="$BOX_DATA_HOST/demos/pick_place_scripted/pick_place_scripted.hdf5"
MANIFEST_HOST="$BOX_DATA_HOST/demos/pick_place_scripted/manifest.yaml"
STARTUP_WINDOW="${CERBERUS_STARTUP_WINDOW_S:-1500}"
GPU_MAX_FRACTION="${BOX_G_GPU_MAX_FRACTION:-0.60}"
HEAVY_MAX="${BOX_G_HEAVY_MAX:-3}"
HEAVY_TIMEOUT="${BOX_G_HEAVY_TIMEOUT_S:-14400}"
CONTAINER_ENV="cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=$STARTUP_WINDOW"

case "$PHASE" in G1|G2|G5|all) ;; *) echo "run_box_g: --phase must be G1|G2|G5|all" >&2; exit 2 ;; esac

if [[ $DRY -eq 1 ]]; then
  cat <<PLAN
[dry-run] Box G orchestrator (no commands executed; host python3 + container isaaclab.sh -p)
  data host=$BOX_DATA_HOST container=$BOX_DATA_CONTAINER work=$WORK_DIR r2 prefix=s19/box_g/
  detach=${DETACH} phase=$PHASE force=$FORCE steps_override=${STEPS_OVERRIDE:-auto} upload_interval=${UPLOAD_MINUTES}m
  protocol: before each heavy container process require nvidia-smi memory used < ${GPU_MAX_FRACTION} and heavy processes < ${HEAVY_MAX}
  G1: fetch r2:$HDF5_REMOTE + manifest -> $HDF5_HOST
      container: isaaclab.sh -p scripts/box_g/il_phase.py g1 --data-dir $BOX_DATA_CONTAINER --work-dir $IL_WORK_CONTAINER
        convert_pick_place_vision.py vision+privileged (repo-ids pick_place_scripted_vision/_privileged, subsets 25/50/100/200)
        dataset_check.py per variant -> contact_sheet/variation JSON
  G2: container: il_phase.py smoke (200-step J1 lerobot-train -> smoke.json steps/s)
      container: il_phase.py plan-steps -> choose 100000 steps unless projection > 4.5 h then fit 3.5 h min 40000 (deviation logged)
      for J1/J2: il_phase.py train --variant <j1|j2> --steps <N> (lerobot-train ACT using j1_vision/j2_privileged configs,
        online evals at 30k/60k steps, 16 episodes each, save_freq 10000)
  G5: container: il_phase.py g5 --steps <N>: scripted_expert 50-episode baseline (seed_base 1000) then J1/J2 final 50-episode evals
  upload: background loop every ${UPLOAD_MINUTES} min: r2_transfer.py upload $WORK_DIR s19/box_g/status (small results/logs only)
  phase state markers: $WORK_DIR/state/<phase>.json (resumable)
PLAN
  exit 0
fi

mkdir -p "$WORK_DIR/state" "$WORK_DIR/logs" "$BOX_DATA_HOST"
export CERBERUS_HOST_REPO="$REPO_ROOT"
export CERBERUS_HOST_DATA="$HOST_DATA"
export CERBERUS_GPUS="${CERBERUS_GPUS:-device=0}"
export CERBERUS_CACHE_SUFFIX="${CERBERUS_CACHE_SUFFIX:--g}"
export CERBERUS_STARTUP_WINDOW_S="$STARTUP_WINDOW"
export CERBERUS_ALLOW_BAD_DRIVER_RENDER="${CERBERUS_ALLOW_BAD_DRIVER_RENDER:-1}"

if [[ $DETACH -eq 1 && "${BOX_G_DETACHED:-}" != "1" ]]; then
  # Re-exec detached with logs on disk and a pid file.
  NEW_ARGS=()
  for a in "${ORIG_ARGS[@]}"; do [[ "$a" == "--detach" ]] || NEW_ARGS+=("$a"); done
  BOX_G_DETACHED=1 nohup bash "${BASH_SOURCE[0]}" "${NEW_ARGS[@]}" >>"$WORK_DIR/logs/run_box_g.log" 2>&1 &
  echo $! > "$WORK_DIR/run_box_g.pid"
  echo "[box_g] detached pid $(cat "$WORK_DIR/run_box_g.pid") log $WORK_DIR/logs/run_box_g.log"
  exit 0
fi

log() { echo "[box_g $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
write_state() {  # write_state PHASE STATUS RC LOG
  local phase="$1" status="$2" rc="$3" logf="$4"
  python3 - "$WORK_DIR/state/${phase}.json" "$phase" "$status" "$rc" "$logf" <<'PY'
import json, sys, time
from pathlib import Path
out, phase, status, rc, log = sys.argv[1:]
Path(out).write_text(json.dumps({
    "phase": phase, "status": status, "rc": int(rc), "log": log,
    "label": "MEASURED wrapper result from the GPU box; inspect the referenced log/artifact",
    "updated_epoch": time.time(),
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}
phase_done() {  # phase_done PHASE -> 0 if previous ok and not forced
  local f="$WORK_DIR/state/$1.json"
  [[ $FORCE -eq 0 && -s "$f" ]] || return 1
  python3 - "$f" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if d.get("status") == "ok" else 1)
PY
}
upload_results() {
  local label="${1:-periodic}"
  python3 "$R2_HELPER" upload "$WORK_DIR" "s19/box_g/status" >/dev/null 2>"$WORK_DIR/logs/r2_upload.err" \
    && log "uploaded results ($label) -> s19/box_g/status" \
    || log "WARNING: R2 upload failed ($label; see $WORK_DIR/logs/r2_upload.err, no secret printed)"
}
uploader_loop() {
  local interval=$(( UPLOAD_MINUTES * 60 ))
  while true; do
    sleep "$interval"
    upload_results "periodic ${UPLOAD_MINUTES}m"
  done
}

gpu_guard() {  # gpu_guard LOG [max_wait_s]
  local logf="$1" max_wait="${2:-3600}" waited=0
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[box_g] WARNING: nvidia-smi not found; GPU memory guard cannot run" >>"$logf"
    return 0
  fi
  while true; do
    local raw used total apps decision
    raw="$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    if [[ -z "$raw" ]]; then
      echo "[box_g] WARNING: nvidia-smi returned nothing; proceeding after log note" >>"$logf"
      return 0
    fi
    used="${raw%%,*}"; total="${raw##*,}"
    apps="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)"
    decision="$(python3 - "$used" "$total" "$apps" "$GPU_MAX_FRACTION" "$HEAVY_MAX" "$REPO_ROOT" <<'PY'
import sys
sys.path.insert(0, sys.argv[6])
from scripts.box_g import boxg_common as c
d = c.gpu_guard_decision(float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]),
                         max_used_fraction=float(sys.argv[4]), max_heavy=int(sys.argv[5]))
print("ok" if d["ok"] else "wait:" + d["reason"])
PY
)"
    if [[ "$decision" == "ok" ]]; then
      echo "[box_g] gpu_guard ok used=${used}/${total} MiB heavy_apps=${apps}" >>"$logf"
      return 0
    fi
    echo "[box_g] gpu_guard wait used=${used}/${total} MiB heavy_apps=${apps} reason=${decision}" >>"$logf"
    if (( waited >= max_wait )); then
      echo "[box_g] gpu_guard TIMEOUT after ${waited}s" >>"$logf"
      return 1
    fi
    sleep 30; waited=$(( waited + 30 ))
  done
}

container_exec() {  # container_exec LOG TIMEOUT_S INNER_CMD
  local logfile="$1" timeout_s="$2" cmd="$3"
  local start=0
  [[ -f "$logfile" ]] && start=$(stat -c %s "$logfile" 2>/dev/null || echo 0)
  local inner="$CONTAINER_ENV && export CERBERUS_ALLOW_BAD_DRIVER_RENDER=${CERBERUS_ALLOW_BAD_DRIVER_RENDER:-1} && timeout --kill-after=30s ${timeout_s}s bash -lc $(printf '%q' "$cmd")"
  timeout --kill-after=30s $((timeout_s + 120))s bash "$REPO_ROOT/scripts/host/vm_container.sh" "$inner" >>"$logfile" 2>&1
  local rc=$?
  if [[ $rc -eq 124 || $rc -eq 137 ]]; then
    echo "[box_g] inner timeout after ${timeout_s}s" >>"$logfile"
  fi
  if [[ $rc -eq 0 ]] && tail -c +$((start + 1)) "$logfile" | grep -q "Traceback (most recent call last)"; then
    echo "[box_g] traceback detected in this command's log output despite rc=0; treating as failure" >>"$logfile"
    rc=1
  fi
  return $rc
}

mirror_small() {  # mirror small result files from DATA work dir into repo work dir for R2 upload
  local src="$IL_WORK_HOST" dst="$WORK_DIR/il"
  [[ -d "$src" ]] || return 0
  mkdir -p "$dst"
  (cd "$src" && find . -type f \( -name '*.json' -o -name '*.csv' -o -name '*.png' -o -name '*.log' \) \
      -exec cp --parents -f {} "$dst/" \; 2>/dev/null) || true
}

phase_enabled() { [[ "$PHASE" == "all" || "$PHASE" == "$1" ]]; }

phase_g1() {
  local logf="$WORK_DIR/logs/G1.log" rc=0
  : > "$logf"
  if [[ $FORCE -eq 1 || ! -s "$HDF5_HOST" ]]; then
    mkdir -p "$(dirname "$HDF5_HOST")"
    log "G1 fetch HDF5 from R2 $HDF5_REMOTE -> $HDF5_HOST"
    python3 "$R2_HELPER" fetch "$HDF5_REMOTE" "$HDF5_HOST" --file >>"$logf" 2>&1 || rc=$?
    python3 "$R2_HELPER" fetch "$MANIFEST_REMOTE" "$MANIFEST_HOST" --file >>"$logf" 2>&1 || true
  else
    log "G1 HDF5 already present ($HDF5_HOST); skipping fetch (use --force to refetch)"
  fi
  if [[ $rc -eq 0 ]]; then
    local force_arg=""; [[ $FORCE -eq 1 ]] && force_arg="--force"
    container_exec "$logf" 5400 "/workspace/isaaclab/isaaclab.sh -p scripts/box_g/il_phase.py g1 --data-dir $BOX_DATA_CONTAINER --work-dir $IL_WORK_CONTAINER $force_arg" || rc=$?
  fi
  mirror_small
  write_state G1 "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$logf"
  return $rc
}

phase_g2() {
  local logf="$WORK_DIR/logs/G2.log" rc=0
  : > "$logf"
  gpu_guard "$logf" || { write_state G2 failed 1 "$logf"; return 1; }
  container_exec "$logf" 1800 "/workspace/isaaclab/isaaclab.sh -p scripts/box_g/il_phase.py smoke --data-dir $BOX_DATA_CONTAINER --work-dir $IL_WORK_CONTAINER" || rc=$?
  if [[ $rc -eq 0 ]]; then
    container_exec "$logf" 120 "/workspace/isaaclab/isaaclab.sh -p scripts/box_g/il_phase.py plan-steps --work-dir $IL_WORK_CONTAINER ${STEPS_OVERRIDE:+--steps $STEPS_OVERRIDE}" || rc=$?
  fi
  local steps=""
  if [[ -s "$IL_WORK_HOST/step_decision.json" ]]; then
    steps="$(python3 - "$IL_WORK_HOST/step_decision.json" <<'PY'
import json, sys
print(int(json.load(open(sys.argv[1], encoding="utf-8"))["steps"]))
PY
)"
  fi
  [[ -n "$steps" ]] || rc=1
  if [[ $rc -eq 0 ]]; then
    log "G2 training steps selected: $steps"
    for variant in j1 j2; do
      gpu_guard "$logf" || { rc=1; break; }
      local resume_arg=""; [[ -n "$(find "$IL_WORK_HOST/train" -name config.json 2>/dev/null | head -1)" ]] && resume_arg="--resume"
      container_exec "$logf" "$HEAVY_TIMEOUT" "/workspace/isaaclab/isaaclab.sh -p scripts/box_g/il_phase.py train --variant $variant --data-dir $BOX_DATA_CONTAINER --work-dir $IL_WORK_CONTAINER --steps $steps $resume_arg" || { rc=$?; break; }
      mirror_small
      [[ $rc -eq 0 ]] || break
    done
  fi
  mirror_small
  write_state G2 "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$logf"
  return $rc
}

phase_g5() {
  local logf="$WORK_DIR/logs/G5.log" rc=0
  : > "$logf"
  gpu_guard "$logf" || { write_state G5 failed 1 "$logf"; return 1; }
  local steps="0"
  if [[ -s "$IL_WORK_HOST/step_decision.json" ]]; then
    steps="$(python3 - "$IL_WORK_HOST/step_decision.json" <<'PY'
import json, sys
print(int(json.load(open(sys.argv[1], encoding="utf-8"))["steps"]))
PY
)"
  fi
  container_exec "$logf" "$HEAVY_TIMEOUT" "/workspace/isaaclab/isaaclab.sh -p scripts/box_g/il_phase.py g5 --data-dir $BOX_DATA_CONTAINER --work-dir $IL_WORK_CONTAINER --steps $steps $([[ $FORCE -eq 1 ]] && echo --force)" || rc=$?
  mirror_small
  write_state G5 "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$logf"
  return $rc
}

# Background periodic R2 upload every 30 min (killed on exit).
uploader_loop &
UPLOADER_PID=$!
trap 'kill $UPLOADER_PID 2>/dev/null || true' EXIT

FAILS=0
for p in G1 G2 G5; do
  phase_enabled "$p" || continue
  if phase_done "$p"; then
    log "$p already completed (state ok); skipping (use --force to rerun)"
    continue
  fi
  log "starting phase $p"
  t0=$(date +%s)
  case "$p" in
    G1) phase_g1; rc=$? ;;
    G2) phase_g2; rc=$? ;;
    G5) phase_g5; rc=$? ;;
  esac
  log "phase $p finished rc=$rc in $(( $(date +%s) - t0 ))s"
  [[ $rc -eq 0 ]] || FAILS=$((FAILS + 1))
  upload_results "end of $p"
done
upload_results "run end"
log "done: $FAILS failed phase(s); state under $WORK_DIR/state; results synced to s19/box_g/status"
exit "$(( FAILS > 0 ? 1 : 0 ))"
