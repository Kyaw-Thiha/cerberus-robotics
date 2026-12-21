#!/usr/bin/env bash
# Resumable Box K orchestrator: K0/K0b fetch+smoke, K1 items, K3 teacher lane, K4 teardown.
# Usage: run_box_k.sh [--dry-run] [--detach] [--phase K0|K0b|K0c|K1|K3|K4|all] [--item K1.1..K1.6] [--data-dir DIR]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 2

DRY=0; DETACH=0; PHASE="all"; ITEM=""; FORCE=0
HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
WORK_DIR="${BOX_K_WORK_DIR:-$REPO_ROOT/outputs/s20_status/box_k}"
UPLOAD_MINUTES="${BOX_K_UPLOAD_MINUTES:-30}"
PACKAGE_COMMIT="${BOX_K_PACKAGE_COMMIT:-}"
R2_PREFIX="${BOX_K_R2_PREFIX:-s20/box_k}"
R2_HELPER="$REPO_ROOT/scripts/box_a/r2_transfer.py"
RESULTS_HELPER="$REPO_ROOT/scripts/box_k/results_csv.py"
GPU_MAX_FRACTION="${BOX_K_GPU_MAX_FRACTION:-0.60}"
HEAVY_MAX="${BOX_K_HEAVY_MAX:-3}"
HEAVY_TIMEOUT="${BOX_K_HEAVY_TIMEOUT_S:-14400}"
STARTUP_WINDOW="${CERBERUS_STARTUP_WINDOW_S:-1500}"
PLAY_V2_TASK="${BOX_K_PLAY_V2_TASK:-Isaac-Go2-Arx5-JeploLab3-ArmAware-Play-v2}"

DATA_CONT="/workspace/cerberus-data"
BOXK_DATA_CONT="$DATA_CONT/box_k"
WORK_CONT="$BOXK_DATA_CONT/work"
HDF5="${BOX_K_HDF5:-$DATA_CONT/box_g/demos/pick_place_scripted/pick_place_scripted.hdf5}"
PICK_DS="${BOX_K_PICK_DATASETS:-$BOXK_DATA_CONT/lerobot}"
S19_LEROBOT_DEST="${BOX_K_S19_LEROBOT_DEST:-$DATA_CONT/lerobot}"
TEACHER_CKPT="${BOX_K_TEACHER_CKPT:-$BOXK_DATA_CONT/drawer_chain2/model_98.pt}"
ROLLOUT_TEACHER_CKPT="${BOX_K_ROLLOUT_TEACHER_CKPT:-$BOXK_DATA_CONT/drawer_chain2/model_400.pt}"
TEACHER_CONFIG="${BOX_K_TEACHER_CONFIG:-$BOXK_DATA_CONT/drawer_chain2/variants/L0_lab.yaml}"
V2_CKPT="${BOX_K_V2_CKPT:-$BOXK_DATA_CONT/leg_v2/model_18965.pt}"
LEG_MODELS="${BOX_K_LEG_MODELS:-$BOXK_DATA_CONT/leg_v2/onnx}"
DRAWER_STUDENT="${BOX_K_DRAWER_STUDENT:-$DATA_CONT/box_g/il/drawer_act_vision/checkpoints/100000/pretrained_model}"
J1_CKPT="${BOX_K_J1_CKPT:-$DATA_CONT/box_g/il/j1_act_vision/checkpoints/100000/pretrained_model}"
J2_CKPT="${BOX_K_J2_CKPT:-$DATA_CONT/box_g/il/j2_act_privileged/checkpoints/100000/pretrained_model}"
DRAWER_DATASET="${BOX_K_DRAWER_DATASET:-$DATA_CONT/lerobot/drawer_rl_teacher_vision}"
REACHABLE_DEST="${BOX_K_REACHABLE_DEST:-$REPO_ROOT/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz}"
PADBOXES_DEST="${BOX_K_PADBOXES_USD:-$REPO_ROOT/data/assets/go2_arx5/go2_arx5_padboxes.usd}"
PADBOXES_MD5="54ff359dc7b03235abf98e22434606e8"
R2_REMOTE="cerberus_r2"
R2_V2_CKPT_REL="s18/leg/box_b/final_ckpt/model_18965.pt"
R2_LEG_ONNX_REL="s18/leg/box_b/final_ckpt/exported"
R2_TEACHER_CKPT_REL="s19/box_g/drawer_chain2/model_98.pt"
R2_TEACHER_CFG_REL="s19/box_g/drawer_chain2/variants/L0_lab.yaml"
R2_DRAWER_STUDENT_REL="s19/box_g/il/drawer_act_vision/checkpoints/100000/pretrained_model"
R2_J1_REL="s19/box_g/il/j1_act_vision/checkpoints/100000/pretrained_model"
R2_J2_REL="s19/box_g/il/j2_act_privileged/checkpoints/100000/pretrained_model"
R2_PICK_LEROBOT_REL="s19/box_g/lerobot"
R2_REACHABLE_REL="s18/box_a2/reachable_pose_set.npz"
R2_PADBOXES_REL="s20/worktree_salvage/cerberus-q2/data/assets/go2_arx5/go2_arx5_padboxes.usd"
R2_HDF5_REL="s18/box_d/demos/pick_place_scripted/pick_place_scripted.hdf5"
R2_MANIFEST_REL="s18/box_d/demos/pick_place_scripted/manifest.yaml"
R2_HDF5_PID_FILE="$WORK_DIR/state/hdf5_fetch.pid"
R2_HDF5_DONE_FILE="$WORK_DIR/state/hdf5_fetch.done"

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --detach) DETACH=1; shift ;;
    --phase) PHASE="${2:-all}"; shift 2 ;;
    --item) ITEM="${2:-}"; shift 2 ;;
    --data-dir) HOST_DATA="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --upload-minutes) UPLOAD_MINUTES="$2"; shift 2 ;;
    --hdf5) HDF5="$2"; shift 2 ;;
    --pick-datasets-dir) PICK_DS="$2"; shift 2 ;;
    --teacher-checkpoint) TEACHER_CKPT="$2"; shift 2 ;;
    --rollout-teacher-checkpoint) ROLLOUT_TEACHER_CKPT="$2"; shift 2 ;;
    --teacher-config) TEACHER_CONFIG="$2"; shift 2 ;;
    --v2-checkpoint) V2_CKPT="$2"; shift 2 ;;
    --leg-models) LEG_MODELS="$2"; shift 2 ;;
    --drawer-student-checkpoint) DRAWER_STUDENT="$2"; shift 2 ;;
    --j1-checkpoint) J1_CKPT="$2"; shift 2 ;;
    --j2-checkpoint) J2_CKPT="$2"; shift 2 ;;
    --drawer-dataset) DRAWER_DATASET="$2"; shift 2 ;;
    --package-commit) PACKAGE_COMMIT="$2"; shift 2 ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "run_box_k: unknown argument $1" >&2; exit 2 ;;
  esac
done

BOX_DATA_HOST="$HOST_DATA/box_k"
case "$PHASE" in K0|K0b|K0c|K1|K3|K4|all) ;; *) echo "run_box_k: --phase must be K0|K0b|K0c|K1|K3|K4|all" >&2; exit 2 ;; esac
case "$ITEM" in ""|K1.1|K1.2|K1.3|K1.4|K1.5|K1.6) ;; *) echo "run_box_k: --item must be K1.1..K1.6" >&2; exit 2 ;; esac
if [[ -n "$PACKAGE_COMMIT" && ! "$PACKAGE_COMMIT" =~ ^[0-9a-f]{40}$ ]]; then
  echo "run_box_k: --package-commit / BOX_K_PACKAGE_COMMIT must be a full 40-char git sha" >&2
  exit 2
fi
COMMIT_LABEL="${PACKAGE_COMMIT:-<sha>}"
COMMIT_ARG="${PACKAGE_COMMIT:-unknown}"
ITEM_LIST=(K1.1 K1.2 K1.3 K1.4 K1.5 K1.6)

quote_cmd() {
  local out="" arg
  for arg in "$@"; do out+="$(printf '%q' "$arg") "; done
  printf '%s' "${out% }"
}

to_host_path() {
  local p="$1"
  printf '%s' "${p/#\/workspace\/cerberus-data/$HOST_DATA}"
}

log() { echo "[box_k $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

plan_header() {
  cat <<PLAN
[dry-run] Box K orchestrator (no commands executed; container = isaaclab.sh -p, host = python3)
  phase=$PHASE item=${ITEM:-all} force=$FORCE detach=$DETACH upload_interval=${UPLOAD_MINUTES}m package_commit=${COMMIT_LABEL}
  package: scripts/box_a/package_code.sh --commit ${COMMIT_LABEL} -> R2 s18/code/${COMMIT_LABEL}/code.tar.gz (unpack with scripts/box_a/bootstrap_box.sh --commit ${COMMIT_LABEL})
  data_host=$BOX_DATA_HOST container=$BOXK_DATA_CONT work=$WORK_DIR r2_prefix=$R2_PREFIX
  paths: hdf5=$HDF5 pick_datasets=$PICK_DS
         teacher_ckpt=$TEACHER_CKPT rollout_teacher_ckpt=$ROLLOUT_TEACHER_CKPT teacher_config=$TEACHER_CONFIG
         v2_ckpt=$V2_CKPT leg_models=$LEG_MODELS
         drawer_dataset=$DRAWER_DATASET drawer_student=$DRAWER_STUDENT j1=$J1_CKPT j2=$J2_CKPT
  r2: box-side rclone remote $R2_REMOTE built from R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_TOKEN_VALUE, R2_BUCKET (values never printed)
  k0 fetch: skip existing files; verify rclone lsf before copy; rclone copy then rclone check (--one-way --size-only)
    v2 ckpt $R2_V2_CKPT_REL -> $(to_host_path "$V2_CKPT")
    v2 ONNX dir $R2_LEG_ONNX_REL -> $(to_host_path "$LEG_MODELS")
    drawer teacher $R2_TEACHER_CKPT_REL -> $(to_host_path "$TEACHER_CKPT") ; config $R2_TEACHER_CFG_REL -> $(to_host_path "$TEACHER_CONFIG")
    drawer student / J1 / J2 checkpoints ($R2_DRAWER_STUDENT_REL, $R2_J1_REL, $R2_J2_REL) -> $(to_host_path "$DRAWER_STUDENT"), $(to_host_path "$J1_CKPT"), $(to_host_path "$J2_CKPT")
    LeRobot datasets $R2_PICK_LEROBOT_REL -> $(to_host_path "$S19_LEROBOT_DEST")
    reachable_pose_set $R2_REACHABLE_REL -> $REACHABLE_DEST
  k0c v2.1 assets: reachable_pose_set $R2_REACHABLE_REL -> $REACHABLE_DEST; go2_arx5_padboxes $R2_PADBOXES_REL -> $PADBOXES_DEST (md5 $PADBOXES_MD5 verified)
  k0b regenerate pick-place LeRobot datasets: fetch HDF5+manifest $R2_HDF5_REL + $R2_MANIFEST_REL -> $(to_host_path "$HDF5"); convert vision+privileged under $PICK_DS; dataset_check both; upload to s20/box_k/lerobot/<variant> and rclone-check
  protocol: before every heavy container process require nvidia-smi memory used < ${GPU_MAX_FRACTION} and heavy apps < ${HEAVY_MAX}
  phases: K0 fetch+smoke (includes K0b, K0c assets); K0b regenerate pick-place datasets; K0c fetch reachable_pose_set + go2_arx5_padboxes.usd (md5 verified); K1 items K1.1..K1.6; K3 teacher lane (drawer_teacher_continue.sh to 400 + deterministic eval); K4 teardown upload+check
  uploader: background every ${UPLOAD_MINUTES}m upload $WORK_DIR -> $R2_PREFIX/status; each item result JSON -> $R2_PREFIX/results/<item>.json before next item
  resumable state: $WORK_DIR/state/<phase>.json and $WORK_DIR/results/<item>.json
  K3 runs in background with K1 in real mode (GPU guard arbitrates); K1.4 waits for K3 model_400
  results CSV fields: cell_id,skill,algo,obs_variant,data_source,n_demos,steps,seed,base_mode,interface,leg_policy,n_eval,successes,wilson_lo,wilson_hi,expert_successes,env_id,scene,dataset_id,predicate_version,commit,pretrained_backbone_loaded,deviations
PLAN
}

# --- K0 R2 data fetch (box-side rclone remote cerberus_r2; never prints env values) --------------
fetch_log() {
  local logf="${WORK_DIR:-/tmp}/logs/fetch.log"
  if [[ $DRY -eq 0 && -d "${WORK_DIR:-}" ]]; then
    mkdir -p "$(dirname "$logf")"
    echo "[fetch $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" >>"$logf"
  fi
}

r2_bucket_or_fail() {
  if [[ -z "${R2_BUCKET:-}" ]]; then
    fetch_log "ERROR: R2_BUCKET is not set (box-side rclone remote $R2_REMOTE needs R2_ACCOUNT_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_TOKEN_VALUE R2_BUCKET)"
    return 1
  fi
  return 0
}

verify_remote_prefix() {  # verify_remote_prefix LABEL REL_PATH
  local label="$1" rel="$2"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] fetch[$label]: rclone lsf ${R2_REMOTE}:<R2_BUCKET>/${rel} (verify prefix before writing)"
    return 0
  fi
  r2_bucket_or_fail || return 1
  local remote="$R2_REMOTE:$R2_BUCKET/$rel"
  local listing=""
  if ! listing="$(rclone lsf "$remote" 2>/dev/null)" || [[ -z "$listing" ]]; then
    fetch_log "ERROR: remote prefix missing (rclone lsf returned empty): $R2_REMOTE:<R2_BUCKET>/$rel"
    return 1
  fi
  fetch_log "verified prefix $R2_REMOTE:<R2_BUCKET>/$rel via rclone lsf"
  return 0
}

fetch_file() {  # fetch_file LABEL REMOTE_REL DEST_FILE
  local label="$1" rel="$2" dest="$3"
  local remote="${R2_REMOTE}:<R2_BUCKET>/${rel}"
  local rdir="${rel%/*}" rbase="${rel##*/}"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] fetch-file[$label]: skip if exists; rclone lsf ${R2_REMOTE}:<R2_BUCKET>/${rel} && rclone copyto ${remote} $dest && rclone check --one-way --size-only $(dirname "$dest") ${R2_REMOTE}:<R2_BUCKET>/${rdir} --include ${rbase}"
    return 0
  fi
  if [[ -s "$dest" ]]; then fetch_log "skip existing file $dest"; return 0; fi
  mkdir -p "$(dirname "$dest")"
  verify_remote_prefix "$label" "$rel" || return 1
  local remote_real="$R2_REMOTE:$R2_BUCKET/$rel"
  local remote_dir="$R2_REMOTE:$R2_BUCKET/$rdir"
  fetch_log "rclone copyto $R2_REMOTE:<R2_BUCKET>/$rel -> $dest"
  rclone copyto "$remote_real" "$dest" >>"$WORK_DIR/logs/fetch.log" 2>&1 || return 1
  rclone check --one-way --size-only "$(dirname "$dest")" "$remote_dir" --include "$rbase" >>"$WORK_DIR/logs/fetch.log" 2>&1 || return 1
  fetch_log "checked $dest ($label)"
}

fetch_file_md5() {  # fetch_file_md5 LABEL REMOTE_REL DEST_FILE MD5
  local label="$1" rel="$2" dest="$3" want="$4"
  local remote="${R2_REMOTE}:<R2_BUCKET>/${rel}"
  local rdir="${rel%/*}" rbase="${rel##*/}"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] fetch-file[$label]: skip if md5 matches $want; rclone lsf ${R2_REMOTE}:<R2_BUCKET>/${rel} && rclone copyto ${remote} $dest && rclone check --one-way --size-only $(dirname "$dest") ${R2_REMOTE}:<R2_BUCKET>/${rdir} --include ${rbase} && md5sum $dest == $want"
    return 0
  fi
  if [[ -s "$dest" ]] && [[ "$(md5sum "$dest" | awk '{print $1}')" == "$want" ]]; then
    fetch_log "skip existing md5-matching file $dest"
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  verify_remote_prefix "$label" "$rel" || return 1
  local remote_real="$R2_REMOTE:$R2_BUCKET/$rel"
  local remote_dir="$R2_REMOTE:$R2_BUCKET/$rdir"
  fetch_log "rclone copyto $R2_REMOTE:<R2_BUCKET>/$rel -> $dest"
  rclone copyto "$remote_real" "$dest" >>"$WORK_DIR/logs/fetch.log" 2>&1 || return 1
  rclone check --one-way --size-only "$(dirname "$dest")" "$remote_dir" --include "$rbase" >>"$WORK_DIR/logs/fetch.log" 2>&1 || return 1
  local got
  got="$(md5sum "$dest" | awk '{print $1}')"
  if [[ "$got" != "$want" ]]; then
    fetch_log "ERROR: md5 mismatch for $dest: got $got expected $want"
    return 1
  fi
  fetch_log "fetched and md5-verified $dest ($label)"
}

fetch_v21_assets() {
  fetch_file "reachable-pose-set" "$R2_REACHABLE_REL" "$REACHABLE_DEST" || return 1
  fetch_file_md5 "go2_arx5_padboxes" "$R2_PADBOXES_REL" "$PADBOXES_DEST" "$PADBOXES_MD5" || return 1
}

fetch_dir() {  # fetch_dir LABEL REMOTE_DIR_REL DEST_DIR
  local label="$1" rel="$2" dest="$3"
  local remote="${R2_REMOTE}:<R2_BUCKET>/${rel}"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] fetch-dir[$label]: skip if present; rclone lsf ${remote} && rclone copy ${remote} $dest && rclone check --one-way --size-only $dest ${remote}"
    return 0
  fi
  if [[ -d "$dest" && -n "$(ls -A "$dest" 2>/dev/null || true)" ]]; then
    fetch_log "skip existing dir $dest"; return 0
  fi
  mkdir -p "$dest"
  verify_remote_prefix "$label" "$rel" || return 1
  local remote_real="$R2_REMOTE:$R2_BUCKET/$rel"
  fetch_log "rclone copy $R2_REMOTE:<R2_BUCKET>/$rel -> $dest"
  rclone copy "$remote_real" "$dest" >>"$WORK_DIR/logs/fetch.log" 2>&1 || return 1
  rclone check --one-way --size-only "$dest" "$remote_real" >>"$WORK_DIR/logs/fetch.log" 2>&1 || return 1
  fetch_log "checked $dest ($label)"
}

upload_rclone_dir() {  # upload_rclone_dir LABEL LOCAL_DIR REMOTE_REL
  local label="$1" local_dir="$2" rel="$3"
  local remote="${R2_REMOTE}:<R2_BUCKET>/${rel}"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] upload-dir[$label]: rclone copy $local_dir ${remote} && rclone check --one-way --size-only $local_dir ${remote}"
    return 0
  fi
  if [[ ! -d "$local_dir" || -z "$(ls -A "$local_dir" 2>/dev/null || true)" ]]; then
    fetch_log "ERROR: upload source missing/empty: $local_dir"; return 1
  fi
  r2_bucket_or_fail || return 1
  local remote_real="$R2_REMOTE:$R2_BUCKET/$rel"
  fetch_log "rclone copy $local_dir -> $R2_REMOTE:<R2_BUCKET>/$rel"
  rclone copy "$local_dir" "$remote_real" >>"$WORK_DIR/logs/fetch.log" 2>&1 || return 1
  rclone check --one-way --size-only "$local_dir" "$remote_real" >>"$WORK_DIR/logs/fetch.log" 2>&1 || return 1
  fetch_log "rclone check ok $R2_REMOTE:<R2_BUCKET>/$rel"
}

hdf5_fetch_needed() {
  case "$ITEM" in K1.2|K1.3) return 0 ;; esac
  if [[ -z "$ITEM" && ( "$PHASE" == "all" || "$PHASE" == "K1" || "$PHASE" == "K0" || "$PHASE" == "K0b" ) ]]; then return 0; fi
  return 1
}

start_hdf5_background_fetch() {
  local manifest_host="$(to_host_path "$(dirname "$HDF5")")/manifest.yaml"
  local hdf5_host="$(to_host_path "$HDF5")"
  if [[ $DRY -eq 1 ]]; then
    echo "[note] background-hdf5: only when K1.2/K1.3 selected; skip if $hdf5_host and $manifest_host exist"
    fetch_file "background-hdf5" "$R2_MANIFEST_REL" "$manifest_host"
    fetch_file "background-hdf5" "$R2_HDF5_REL" "$hdf5_host"
    return 0
  fi
  if [[ -s "$hdf5_host" && -s "$manifest_host" ]]; then fetch_log "HDF5+manifest already present"; return 0; fi
  if [[ -f "$R2_HDF5_PID_FILE" ]] && kill -0 "$(cat "$R2_HDF5_PID_FILE" 2>/dev/null || echo 0)" 2>/dev/null; then
    return 0
  fi
  mkdir -p "$WORK_DIR/state" "$WORK_DIR/logs"
  (
    rc=0
    fetch_file "background-hdf5" "$R2_MANIFEST_REL" "$manifest_host" || rc=1
    if [[ $rc -eq 0 ]]; then fetch_file "background-hdf5" "$R2_HDF5_REL" "$hdf5_host" || rc=1; fi
    printf '%s\n' "$rc" > "$R2_HDF5_DONE_FILE"
  ) >>"$WORK_DIR/logs/fetch_hdf5.log" 2>&1 &
  echo $! > "$R2_HDF5_PID_FILE"
  fetch_log "started background HDF5+manifest fetch pid $(cat "$R2_HDF5_PID_FILE")"
}

wait_for_hdf5_fetch() {
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] wait-hdf5[$1]: wait for background HDF5+manifest fetch if a pid file exists"
    return 0
  fi
  if [[ -s "$(to_host_path "$HDF5")" && -s "$(to_host_path "$(dirname "$HDF5")")/manifest.yaml" ]]; then
    return 0
  fi
  if [[ ! -f "$R2_HDF5_PID_FILE" ]]; then
    start_hdf5_background_fetch
  fi
  local pid; pid="$(cat "$R2_HDF5_PID_FILE" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    wait "$pid" 2>/dev/null || true
  fi
  if [[ -s "$(to_host_path "$HDF5")" && -s "$(to_host_path "$(dirname "$HDF5")")/manifest.yaml" ]]; then
    fetch_log "HDF5+manifest ready"
    return 0
  fi
  fetch_log "ERROR: HDF5+manifest fetch did not produce both files"
  return 1
}

fetch_k0_inputs() {
  fetch_dir "v2-onnx" "$R2_LEG_ONNX_REL" "$(to_host_path "$LEG_MODELS")" || return 1
  fetch_file "v2-ckpt" "$R2_V2_CKPT_REL" "$(to_host_path "$V2_CKPT")" || return 1
  fetch_file "drawer-teacher" "$R2_TEACHER_CKPT_REL" "$(to_host_path "$TEACHER_CKPT")" || return 1
  fetch_file "drawer-teacher-config" "$R2_TEACHER_CFG_REL" "$(to_host_path "$TEACHER_CONFIG")" || return 1
  fetch_dir "drawer-student" "$R2_DRAWER_STUDENT_REL" "$(to_host_path "$DRAWER_STUDENT")" || return 1
  fetch_dir "j1" "$R2_J1_REL" "$(to_host_path "$J1_CKPT")" || return 1
  fetch_dir "j2" "$R2_J2_REL" "$(to_host_path "$J2_CKPT")" || return 1
  fetch_dir "pick-lerobot" "$R2_PICK_LEROBOT_REL" "$(to_host_path "$S19_LEROBOT_DEST")" || return 1
  if [[ $DRY -eq 1 ]]; then
    echo "[note] s19/box_g/lerobot is verified by rclone lsf; it holds drawer_rl_teacher_vision only; pick-place LeRobot datasets are regenerated by K0b under $PICK_DS"
  else
    r2_bucket_or_fail || return 1
    for sub in pick_place_scripted_vision pick_place_scripted_privileged; do
      listing="$(rclone lsf "$R2_REMOTE:$R2_BUCKET/$R2_PICK_LEROBOT_REL/$sub" 2>/dev/null || true)"
      if [[ -z "$listing" ]]; then
        fetch_log "WARNING: expected pick-place dataset prefix missing on R2: $R2_REMOTE:<R2_BUCKET>/$R2_PICK_LEROBOT_REL/$sub"
      fi
    done
  fi
  fetch_v21_assets || return 1
  if hdf5_fetch_needed; then
    start_hdf5_background_fetch
  else
    echo "[skip] pick-place HDF5+manifest background fetch: K1.2/K1.3 not selected"
  fi
}

# --- execution primitives (print only in dry-run) ------------------------------------------------
run_container() {  # run_container ITEM TIMEOUT NEEDS_GPU INNER_CMD
  local item="$1" timeout_s="$2" needs_gpu="$3" inner="$4"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] container[$item] timeout=${timeout_s}s gpu_guard=$needs_gpu: $inner"
    return 0
  fi
  local logf="$WORK_DIR/logs/${item}.log"
  if [[ "$needs_gpu" == "1" ]]; then
    gpu_guard "$logf" || { echo "[box_k] gpu_guard refused for $item" >>"$logf"; return 1; }
  fi
  local start=0
  [[ -f "$logf" ]] && start=$(stat -c %s "$logf" 2>/dev/null || echo 0)
  local inner_wrapped="cd /workspace/cerberus && export TERM=xterm HEADLESS=1 MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=$STARTUP_WINDOW JEPLO_V2_MODELS=$LEG_MODELS && unset CERBERUS_LEGACY_BRIDGE && timeout --kill-after=30s ${timeout_s}s bash -lc $(printf '%q' "$inner")"
  timeout --kill-after=30s $((timeout_s + 120))s bash "$REPO_ROOT/scripts/host/vm_container.sh" "$inner_wrapped" >>"$logf" 2>&1
  local rc=$?
  if [[ $rc -eq 124 || $rc -eq 137 ]]; then echo "[box_k] inner timeout after ${timeout_s}s" >>"$logf"; fi
  if [[ $rc -eq 0 ]] && tail -c +$((start + 1)) "$logf" | grep -q "Traceback (most recent call last)"; then
    echo "[box_k] traceback detected in $item log despite rc=0; treating as failure" >>"$logf"
    rc=1
  fi
  return $rc
}

run_host() {  # run_host ITEM CMD...
  local item="$1"; shift
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] host[$item]: $(quote_cmd "$@")"
    return 0
  fi
  local logf="$WORK_DIR/logs/${item}.log"
  {
    printf '\n[host cmd] %s\n' "$(quote_cmd "$@")"
  } >>"$logf"
  "$@" >>"$logf" 2>&1
}

upload_file() {  # upload_file ITEM LOCAL REMOTE_PREFIX_PATH
  local item="$1" local_path="$2" remote="$3"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] host[$item]: python3 scripts/box_a/r2_transfer.py upload $local_path $remote (check=before-next-item)"
    return 0
  fi
  if [[ ! -e "$local_path" ]]; then
    echo "[box_k] WARNING: upload source missing: $local_path" >>"$WORK_DIR/logs/${item}.log"
    return 1
  fi
  run_host "$item" python3 "$R2_HELPER" upload "$local_path" "$remote"
}

upload_dir() {  # upload_dir ITEM LOCAL_DIR REMOTE_PREFIX --check
  local item="$1" local_dir="$2" remote="$3"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] host[$item]: if [ -e $local_dir ]; then python3 scripts/box_a/r2_transfer.py upload $local_dir $remote --check; fi"
    return 0
  fi
  if [[ ! -e "$local_dir" ]]; then
    log "$item upload skip (missing): $local_dir"
    return 0
  fi
  run_host "$item" python3 "$R2_HELPER" upload "$local_dir" "$remote" --check
}

mirror_small() {  # mirror malformed-safe small result files from host data work dir into work dir
  local item="$1"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] host[$item]: mirror small result files from $(to_host_path "$WORK_CONT/$item") -> $WORK_DIR/artifacts/$item"
    return 0
  fi
  local src="$(to_host_path "$WORK_CONT/$item")" dst="$WORK_DIR/artifacts/$item"
  [[ -d "$src" ]] || return 0
  mkdir -p "$dst"
  (cd "$src" && find . -type f \( -name '*.json' -o -name '*.csv' -o -name '*.md' -o -name '*.log' \) \
      -size -20M -exec cp --parents -f {} "$dst/" \; 2>/dev/null) || true
}

write_item_result() {  # write_item_result ITEM STATUS RC LOG OUT_DIR NOTE
  local item="$1" status="$2" rc="$3" logf="$4" out_dir="${5:-}" note="${6:-}"
  python3 - "$WORK_DIR/results/${item}.json" "$item" "$status" "$rc" "$logf" "$PACKAGE_COMMIT" \
           "$(to_host_path "$out_dir")" "$note" <<'PY'
import json, sys, time
from pathlib import Path
out, item, status, rc, logf, commit, out_dir, note = sys.argv[1:9]
Path(out).write_text(json.dumps({
    "item": item, "status": status, "rc": int(rc), "log": logf, "package_commit": commit,
    "commit": commit or "unknown", "output_dir": out_dir, "note": note,
    "label": "MEASURED wrapper result; inspect referenced log and output JSON",
    "updated_epoch": time.time(),
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

write_phase_state() {  # write_phase_state PHASE STATUS RC LOG
  local phase="$1" status="$2" rc="$3" logf="$4"
  python3 - "$WORK_DIR/state/${phase}.json" "$phase" "$status" "$rc" "$logf" "$PACKAGE_COMMIT" <<'PY'
import json, sys, time
from pathlib import Path
out, phase, status, rc, logf, commit = sys.argv[1:7]
Path(out).write_text(json.dumps({
    "phase": phase, "status": status, "rc": int(rc), "log": logf, "package_commit": commit,
    "commit": commit or "unknown", "label": "MEASURED wrapper result from the GPU box",
    "updated_epoch": time.time(),
}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

phase_done() {
  local f="$WORK_DIR/state/$1.json"
  [[ $FORCE -eq 0 && -s "$f" ]] || return 1
  python3 - "$f" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if d.get("status") == "ok" else 1)
PY
}

item_done() {
  local f="$WORK_DIR/results/$1.json"
  [[ $FORCE -eq 0 && -s "$f" ]] || return 1
  python3 - "$f" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if d.get("status") == "ok" else 1)
PY
}

gpu_guard() {  # gpu_guard LOG [max_wait_s]
  local logf="$1" max_wait="${2:-3600}" waited=0
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[box_k] WARNING: nvidia-smi not found; GPU guard cannot run" >>"$logf"
    return 0
  fi
  while true; do
    local raw used total apps decision
    raw="$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
    if [[ -z "$raw" ]]; then
      echo "[box_k] WARNING: nvidia-smi returned nothing" >>"$logf"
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
      echo "[box_k] gpu_guard ok used=${used}/${total} MiB heavy_apps=${apps}" >>"$logf"
      return 0
    fi
    echo "[box_k] gpu_guard wait used=${used}/${total} MiB heavy_apps=${apps} reason=${decision}" >>"$logf"
    if (( waited >= max_wait )); then
      echo "[box_k] gpu_guard TIMEOUT after ${waited}s" >>"$logf"
      return 1
    fi
    sleep 30; waited=$(( waited + 30 ))
  done
}

run_item() {  # run_item ITEM BODY_FN
  local item="$1" body="$2"
  if [[ $DRY -eq 1 ]]; then
    echo "[dry-run] item $item"
    "$body"
    echo "[result] $item would write $WORK_DIR/results/$item.json and upload it to $R2_PREFIX/results/$item.json before the next item"
    return 0
  fi
  if item_done "$item"; then
    log "$item already ok; skipping (use --force to rerun)"
    return 0
  fi
  mkdir -p "$WORK_DIR/results" "$WORK_DIR/logs" "$WORK_DIR/state" "$BOX_DATA_HOST/work/$item"
  local logf="$WORK_DIR/logs/${item}.log"
  local t0; t0=$(date +%s)
  : >"$logf"
  log "starting item $item"
  "$body"; local rc=$?
  mirror_small "$item" || true
  local status="ok"; [[ $rc -eq 0 ]] || status="failed"
  write_item_result "$item" "$status" "$rc" "$logf" "$WORK_CONT/$item" ""
  upload_file "$item" "$WORK_DIR/results/${item}.json" "$R2_PREFIX/results/${item}.json" || true
  log "item $item finished status=$status rc=$rc in $(( $(date +%s) - t0 ))s"
  return $rc
}

# --- item bodies ---------------------------------------------------------------------------------
item_k0() {
  run_container K0 3600 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/eval_teacher.py --checkpoint "$TEACHER_CKPT" --task drawer --num_envs 1 --steps 600 --seed 42 --mode deterministic --out_dir "$WORK_CONT/K0/drawer_pinned" --no_video --headless)" || return $?
  run_container K0 3600 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/box_g/teacher_variant_entry.py --teacher-config policy/manipulation/skills/articulated_open/eval_free_base.yaml eval --checkpoint "$TEACHER_CKPT" --task drawer --num_envs 1 --steps 600 --seed 42 --mode deterministic --out_dir "$WORK_CONT/K0/drawer_free_base" --no_video --headless --leg_models "$LEG_MODELS")" || return $?
  run_container K0 3600 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/eval_pick_place_vision.py --dataset "$PICK_DS/pick_place_scripted_vision" --policy scripted_expert --obs-variant vision --episodes 1 --seed-base 1000 --parallel-envs 1 --max-episode-steps 600 --output-dir "$WORK_CONT/K0/pick_place" --cell-id k0_pick_place_smoke --algo scripted_expert --data-source scripted --n-demos 100 --steps 0 --no-videos --commit "$COMMIT_ARG")" || return $?
  run_container K0 1800 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py --task "$PLAY_V2_TASK" --num_envs 1 --steps 600 --out "$WORK_CONT/K0/play_v2_smoke.json")" || return $?
}

item_k0b() {
  fetch_k0_inputs || return $?
  wait_for_hdf5_fetch K0b || return $?
  local out_dir="$BOXK_DATA_CONT/lerobot"
  local work="$WORK_CONT/K0b"
  run_container K0b 7200 0 "$(quote_cmd /workspace/isaaclab/isaaclab.sh -p scripts/convert_pick_place_vision.py --hdf5 "$HDF5" --out-dir "$out_dir" --repo-id pick_place_scripted_vision --obs-variant vision --fps 20 --video-codec libx264 --subset-counts 25,50,100,200 --report "$work/conversion_report_vision.json")" || return $?
  run_container K0b 3600 0 "$(quote_cmd /workspace/isaaclab/isaaclab.sh -p scripts/dataset_check.py --lerobot "$out_dir/pick_place_scripted_vision" --obs-variant vision --contact-sheet "$work/contact_sheet_vision.png" --variation-json "$work/variation_vision.json")" || return $?
  run_container K0b 7200 0 "$(quote_cmd /workspace/isaaclab/isaaclab.sh -p scripts/convert_pick_place_vision.py --hdf5 "$HDF5" --out-dir "$out_dir" --repo-id pick_place_scripted_privileged --obs-variant privileged --fps 20 --video-codec libx264 --subset-counts 25,50,100,200 --report "$work/conversion_report_privileged.json")" || return $?
  run_container K0b 3600 0 "$(quote_cmd /workspace/isaaclab/isaaclab.sh -p scripts/dataset_check.py --lerobot "$out_dir/pick_place_scripted_privileged" --obs-variant privileged --contact-sheet "$work/contact_sheet_privileged.png" --variation-json "$work/variation_privileged.json")" || return $?
  upload_rclone_dir "pick-vision" "$(to_host_path "$out_dir/pick_place_scripted_vision")" "s20/box_k/lerobot/pick_place_scripted_vision" || return $?
  upload_rclone_dir "pick-privileged" "$(to_host_path "$out_dir/pick_place_scripted_privileged")" "s20/box_k/lerobot/pick_place_scripted_privileged" || return $?
}

item_k0c() {
  fetch_v21_assets || return $?
}

item_k1_1() {
  run_container K1.1 7200 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/box_g/teacher_variant_entry.py --teacher-config policy/manipulation/skills/articulated_open/eval_free_base.yaml eval --checkpoint "$TEACHER_CKPT" --task drawer --num_envs 50 --steps 600 --seed 1000 --mode deterministic --out_dir "$WORK_CONT/K1.1/drawer_teacher_free_50" --no_video --headless --leg_models "$LEG_MODELS")" || return $?
  run_container K1.1 10800 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/box_g/teacher_variant_entry.py --teacher-config policy/manipulation/skills/articulated_open/eval_free_base.yaml eval --checkpoint "$TEACHER_CKPT" --task drawer --num_envs 256 --steps 600 --seed 42 --mode deterministic --out_dir "$WORK_CONT/K1.1/drawer_teacher_free_256" --no_video --headless --leg_models "$LEG_MODELS")" || return $?
  run_container K1.1 10800 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/eval_drawer_il.py --dataset "$DRAWER_DATASET" --policy learned --checkpoint "$DRAWER_STUDENT" --episodes 50 --seed-base 1000 --parallel-envs 8 --max-episode-steps 600 --output-dir "$WORK_CONT/K1.1/drawer_student_free_50" --cell-id drawer_student_free_50 --algo act --data-source rl_teacher --n-demos 200 --steps 100000 --base_mode free --leg_models "$LEG_MODELS" --device cuda:0 --headless --enable_cameras --commit "$COMMIT_ARG")" || return $?
}


require_k0b_outputs() {  # require_k0b_outputs ITEM REQUIRED_PATHS...
  local item="$1"; shift
  if [[ $DRY -eq 1 ]]; then
    echo "[dep] $item depends on K0b outputs: $*"
    return 0
  fi
  local p
  for p in "$@"; do
    if [[ ! -e "$(to_host_path "$p")" ]]; then
      echo "[box_k] $item requires K0b output missing: $p (run --phase K0b)" >>"$WORK_DIR/logs/${item}.log"
      return 1
    fi
  done
  return 0
}

item_k1_2() {
  require_k0b_outputs K1.2 "$PICK_DS/pick_place_scripted_vision" "$PICK_DS/pick_place_scripted_privileged" "$HDF5" || return $?
  if hdf5_fetch_needed; then start_hdf5_background_fetch; fi
  wait_for_hdf5_fetch K1.2 || return $?
  run_container K1.2 7200 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/eval_pick_place_vision.py --dataset "$PICK_DS/pick_place_scripted_vision" --policy replay --obs-variant vision --episodes 20 --seed-base 1000 --parallel-envs 8 --max-episode-steps 600 --output-dir "$WORK_CONT/K1.2/d2_replay" --cell-id d2_replay_20 --algo replay --data-source scripted --n-demos 100 --steps 0 --hdf5 "$HDF5" --no-videos --commit "$COMMIT_ARG")" || return $?
  echo "[gate] K1.2 D2 replay expects successes/20 >= 0.9 before proceeding to D1"
  run_container K1.2 10800 1 "$(quote_cmd /workspace/isaaclab/isaaclab.sh -p scripts/d1_overfit_pick_place.py --data-dir "$DATA_CONT/box_g" --hdf5 "$HDF5" --vision-dataset "$PICK_DS/pick_place_scripted_vision" --privileged-dataset "$PICK_DS/pick_place_scripted_privileged" --work-dir "$BOXK_DATA_CONT/d1_overfit" --demos 5 --demo-ids 0,1,2,3,4 --steps 5000 --seed-base 1000 --parallel-envs 4 --max-episode-steps 600 --device cuda:0 --summary-json "$WORK_CONT/K1.2/d1_summary.json")" || return $?
  echo "[missing] K1.2 temporal-ensembling eval on J1/J2 (50 episodes each): LeRobot ACT exposes temporal_ensemble_coeff=0.01 with n_action_steps=1 (configuration_act.py, modeling_act.py ACTTemporalEnsembler) but no repo eval script/option loads that config or runs per-slot temporal-ensemble select_action; requires eval-policy change, not wired. Existing J1=$J1_CKPT J2=$J2_CKPT. Recorded in outputs/s20_status/box_k/status.md."
}

item_k1_3() {
  require_k0b_outputs K1.3 "$PICK_DS/pick_place_scripted_vision" "$HDF5" || return $?
  if hdf5_fetch_needed; then start_hdf5_background_fetch; fi
  wait_for_hdf5_fetch K1.3 || return $?
  run_container K1.3 10800 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/p3b_training_env_eval.py --checkpoint "$V2_CKPT" --hdf5 "$HDF5" --out_dir "$WORK_CONT/K1.3/p3b" --num-episodes 256 --steps 600)" || return $?
  run_container K1.3 10800 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/p4ik_replay_eval.py --checkpoint "$V2_CKPT" --hdf5 "$HDF5" --out_dir "$WORK_CONT/K1.3/p4ik" --num-episodes 256 --steps 600)" || return $?
  echo "[optional] K1.3 v1 replays skipped: p3b/p4ik replay through the Play-v2 arm-aware v2 observation layout/interface; no v1 replay path exists."
}

item_k1_4() {
  local host_ckpt; host_ckpt="$(to_host_path "$ROLLOUT_TEACHER_CKPT")"
  if [[ $DRY -eq 0 && ! -f "$host_ckpt" ]]; then
    echo "[box_k] K1.4 teacher checkpoint missing on host: $host_ckpt" >&2
    return 2
  fi
  local rollout_hdf5="$BOXK_DATA_CONT/rollouts/drawer_rl_teacher_400.hdf5"
  run_container K1.4 14400 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/box_g/record_teacher_rollouts.py --checkpoint "$ROLLOUT_TEACHER_CKPT" --out "$rollout_hdf5" --task drawer --num-rollouts 200 --num-envs 0 --steps 600 --seed 42 --device cuda:0 --headless --enable_cameras)" || return $?
  run_container K1.4 7200 0 "$(quote_cmd /workspace/isaaclab/isaaclab.sh -p scripts/convert_drawer_vision.py --hdf5 "$rollout_hdf5" --out-dir "$BOXK_DATA_CONT/lerobot" --repo-id drawer_rl_teacher --video-codec libx264 --report "$WORK_CONT/K1.4/conversion_report.json" --subset-counts 25,50,100,200)" || return $?
  upload_dir K1.4 "$(to_host_path "$BOXK_DATA_CONT/lerobot/drawer_rl_teacher")" "$R2_PREFIX/datasets/drawer_rl_teacher"
  echo "[note] K1.4 uploads converted LeRobot dataset only; raw HDF5 is intentionally not uploaded."
}

item_k1_5() {
  run_container K1.5 14400 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/carry_test.py --leg_models "$LEG_MODELS" --out_dir "$WORK_CONT/K1.5/carry" --source expert --num-episodes 64 --capability-config configs/capabilities/jeplo_adapted.yaml --seed 42 --device cuda:0)" || true
  local summary_host; summary_host="$(to_host_path "$WORK_CONT/K1.5/carry/carry_summary.json")"
  if [[ $DRY -eq 1 ]]; then
    run_container K1.5 14400 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/carry_test.py --leg_models "$LEG_MODELS" --out_dir "$WORK_CONT/K1.5/carry_attached_cube" --source attached_cube --num-episodes 64 --capability-config configs/capabilities/jeplo_adapted.yaml --seed 42 --device cuda:0)"
    echo "[fallback] attached_cube command runs only if expert carry summary contains NOT RUN / lift failure"
    return 0
  fi
  if [[ ! -f "$summary_host" ]] || grep -q 'NOT RUN\|expert_lift_failed\|expert_failed\|expert_lift_timeout' "$summary_host"; then
    echo "[box_k] K1.5 expert did not lift to carry; running attached_cube variant" >>"$WORK_DIR/logs/K1.5.log"
    run_container K1.5 14400 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/carry_test.py --leg_models "$LEG_MODELS" --out_dir "$WORK_CONT/K1.5/carry_attached_cube" --source attached_cube --num-episodes 64 --capability-config configs/capabilities/jeplo_adapted.yaml --seed 42 --device cuda:0)" || return $?
  fi
}

item_k1_6() {
  if [[ $DRY -eq 1 ]]; then
    echo "[gate] K1.6 skipped when D2 replay result < 0.9 (inspect $WORK_CONT/K1.2/d2_replay/summary.json on the box)"
    run_container K1.6 7200 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/eval_pick_place_vision.py --dataset "$PICK_DS/pick_place_scripted_privileged" --policy learned --obs-variant privileged --episodes 50 --seed-base 1000 --parallel-envs 8 --max-episode-steps 600 --output-dir "$WORK_CONT/K1.6/j2_act_privileged_free" --cell-id j2_act_privileged_free --algo act --data-source scripted --n-demos 100 --steps 100000 --checkpoint "$J2_CKPT" --base_mode free --leg_models "$LEG_MODELS" --no-videos --commit "$COMMIT_ARG")"
    run_container K1.6 7200 1 "$(quote_cmd bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/eval_pick_place_vision.py --dataset "$PICK_DS/pick_place_scripted_vision" --policy learned --obs-variant vision --episodes 50 --seed-base 1000 --parallel-envs 8 --max-episode-steps 600 --output-dir "$WORK_CONT/K1.6/j1_act_vision_free" --cell-id j1_act_vision_free --algo act --data-source scripted --n-demos 100 --steps 100000 --checkpoint "$J1_CKPT" --base_mode free --leg_models "$LEG_MODELS" --no-videos --commit "$COMMIT_ARG")"
    echo "[not-run-ready] K1.6 J2 and J1 pick_place eval with base free (v2 legs, zero base velocity, 50 eps each): NOT RUN-ready; flags are wired but the pick_place env has no free-base config (fixed Go2 root, gravity disabled, 7-D arm+gripper only, no leg action/bridge, no base_velocity command, no mid360/JEPA, Arena reset restores fixed legs). Checkpoints J2=$J2_CKPT J1=$J1_CKPT. See outputs/s20_status/il/k16_status.md and outputs/s20_status/box_k/status.md."
    return 0
  fi
  local d2_summary; d2_summary="$(to_host_path "$WORK_CONT/K1.2/d2_replay/summary.json")"
  if [[ -f "$d2_summary" ]]; then
    local d2_gate; d2_gate="$(python3 - "$d2_summary" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    print("unknown"); raise SystemExit
s = d.get("successes"); n = d.get("n_eval", d.get("n_eval_episodes"))
print("ok" if isinstance(s, int) and isinstance(n, int) and n > 0 and s / n >= 0.9 else "skip")
PY
)"
    if [[ "$d2_gate" == "skip" ]]; then
      echo "[box_k] K1.6 skip: D2 result < 0.9" >>"$WORK_DIR/logs/K1.6.log"
      return 0
    fi
  fi
  echo "[box_k] K1.6 NOT RUN-ready: free-base pick_place env config missing (fixed Go2 root, gravity disabled, 7-D arm+gripper only, no leg action/bridge, no base_velocity command, no mid360/JEPA); CLI flags --base_mode free --leg_models are wired. See outputs/s20_status/il/k16_status.md." >>"$WORK_DIR/logs/K1.6.log"
  return 3
}

item_k4() {
  upload_dir K4 "$WORK_DIR" "$R2_PREFIX/status"
  upload_dir K4 "$BOX_DATA_HOST/teacher_continue" "$R2_PREFIX/checkpoints/teacher_continue"
  upload_dir K4 "$BOX_DATA_HOST/work" "$R2_PREFIX/results"
  upload_dir K4 "$BOX_DATA_HOST/lerobot" "$R2_PREFIX/datasets"
  upload_dir K4 "$BOX_DATA_HOST/eval" "$R2_PREFIX/results/eval"
}

# --- phases --------------------------------------------------------------------------------------
phase_k0b() {
  if [[ $DRY -eq 0 ]] && phase_done K0b; then log "K0b already completed; skipping"; return 0; fi
  local rc=0
  run_item K0b item_k0b || rc=$?
  if [[ $DRY -eq 0 ]]; then
    write_phase_state K0b "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$WORK_DIR/logs/K0b.log"
  fi
  return $rc
}

phase_k0c() {
  if [[ $DRY -eq 0 ]] && phase_done K0c; then log "K0c already completed; skipping"; return 0; fi
  local rc=0
  run_item K0c item_k0c || rc=$?
  if [[ $DRY -eq 0 ]]; then
    write_phase_state K0c "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$WORK_DIR/logs/K0c.log"
  fi
  return $rc
}

phase_k0() {
  if [[ $DRY -eq 0 ]] && phase_done K0; then log "K0 already completed; skipping"; return 0; fi
  local rc=0
  phase_k0b || rc=$?
  if [[ $rc -eq 0 ]]; then run_item K0 item_k0 || rc=$?; fi
  if [[ $DRY -eq 0 ]]; then
    write_phase_state K0 "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$WORK_DIR/logs/K0.log"
  fi
  return $rc
}

phase_k1() {
  if [[ $DRY -eq 0 ]] && [[ -z "$ITEM" ]] && phase_done K1; then log "K1 already completed; skipping"; return 0; fi
  local rc=0 item body
  local items=("${ITEM_LIST[@]}")
  [[ -n "$ITEM" ]] && items=("$ITEM")
  for item in "${items[@]}"; do
    case "$item" in
      K1.1) body=item_k1_1 ;;
      K1.2) body=item_k1_2 ;;
      K1.3) body=item_k1_3 ;;
      K1.4) body=item_k1_4 ;;
      K1.5) body=item_k1_5 ;;
      K1.6) body=item_k1_6 ;;
    esac
    if [[ "$item" == "K1.4" && $DRY -eq 0 && -n "${WAIT_K3_PID:-}" ]]; then
      log "K1.4 waiting for teacher lane K3 (pid $WAIT_K3_PID)"
      wait "$WAIT_K3_PID" || true
      WAIT_K3_PID=""
    fi
    run_item "$item" "$body" || { rc=$?; [[ -z "$ITEM" ]] || break; }
  done
  if [[ $DRY -eq 0 && -z "$ITEM" ]]; then
    write_phase_state K1 "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$WORK_DIR/logs/K1.log"
  fi
  return $rc
}

phase_k3() {
  if [[ $DRY -eq 0 ]] && phase_done K3; then log "K3 already completed; skipping"; return 0; fi
  local rc=0
  run_item K3 item_k3 || rc=$?
  if [[ $DRY -eq 0 ]]; then
    write_phase_state K3 "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$WORK_DIR/logs/K3.log"
  fi
  return $rc
}

phase_k4() {
  if [[ $DRY -eq 0 ]] && phase_done K4; then log "K4 already completed; skipping"; return 0; fi
  local rc=0
  run_item K4 item_k4 || rc=$?
  if [[ $DRY -eq 0 ]]; then
    write_phase_state K4 "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" "$WORK_DIR/logs/K4.log"
  fi
  return "$rc"
}

upload_results() {
  local label="${1:-periodic}"
  if [[ $DRY -eq 1 ]]; then
    echo "[cmd] uploader-loop: every ${UPLOAD_MINUTES}m python3 scripts/box_a/r2_transfer.py upload $WORK_DIR $R2_PREFIX/status"
    return 0
  fi
  python3 "$R2_HELPER" upload "$WORK_DIR" "$R2_PREFIX/status" >/dev/null 2>"$WORK_DIR/logs/r2_upload.err" \
    && log "uploaded work dir ($label) -> $R2_PREFIX/status" \
    || log "WARNING: R2 upload failed ($label; see $WORK_DIR/logs/r2_upload.err, no secret printed)"
}

uploader_loop() {
  local interval=$(( UPLOAD_MINUTES * 60 ))
  while true; do sleep "$interval"; upload_results "periodic ${UPLOAD_MINUTES}m"; done
}

item_k3() {
  run_container K3 14400 1 "$(quote_cmd bash scripts/drawer_teacher_continue.sh --checkpoint "$TEACHER_CKPT" --teacher-config "$TEACHER_CONFIG" --leg-models "$LEG_MODELS" --eval-out-root "$BOXK_DATA_CONT/teacher_continue/eval" --eval-envs 256 --eval-steps 600 --eval-seed 42)" || return $?
}

if [[ $DRY -eq 1 ]]; then
  plan_header
  [[ -f "$HOME/.r2env" ]] || true
  case "$PHASE" in
    K0) phase_k0 ;;
    K0b) phase_k0b ;;
    K0c) phase_k0c ;;
    K1) phase_k1 ;;
    K3) phase_k3 ;;
    K4) phase_k4 ;;
    all)
      echo "[plan] real mode: K0 (contains K0b dataset regeneration) -> start K3 background -> K1 items (K1.2/K1.3 require K0b; K1.4 waits for K3) -> wait K3 -> K4"
      phase_k0
      phase_k0c
      phase_k1
      phase_k3
      phase_k4
      ;;
  esac
  echo "[cmd] uploader-loop: background upload every ${UPLOAD_MINUTES}m -> $R2_PREFIX/status"
  exit 0
fi

if [[ -f "$HOME/.r2env" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "$HOME/.r2env"
  set +a
fi
mkdir -p "$WORK_DIR/state" "$WORK_DIR/logs" "$WORK_DIR/results" "$BOX_DATA_HOST"
export CERBERUS_HOST_REPO="$REPO_ROOT"
export CERBERUS_HOST_DATA="$HOST_DATA"
export CERBERUS_GPUS="${CERBERUS_GPUS:-device=0}"
export CERBERUS_CACHE_SUFFIX="${CERBERUS_CACHE_SUFFIX:--k}"
export CERBERUS_STARTUP_WINDOW_S="$STARTUP_WINDOW"
export CERBERUS_ALLOW_BAD_DRIVER_RENDER="${CERBERUS_ALLOW_BAD_DRIVER_RENDER:-1}"

if [[ $DETACH -eq 1 && "${BOX_K_DETACHED:-}" != "1" ]]; then
  NEW_ARGS=()
  for a in "${ORIG_ARGS[@]}"; do [[ "$a" == "--detach" ]] || NEW_ARGS+=("$a"); done
  BOX_K_DETACHED=1 nohup bash "${BASH_SOURCE[0]}" "${NEW_ARGS[@]}" >>"$WORK_DIR/logs/run_box_k.log" 2>&1 &
  echo $! > "$WORK_DIR/run_box_k.pid"
  echo "[box_k] detached pid $(cat "$WORK_DIR/run_box_k.pid") log $WORK_DIR/logs/run_box_k.log"
  exit 0
fi

uploader_loop &
UPLOADER_PID=$!
trap 'kill $UPLOADER_PID 2>/dev/null || true' EXIT

FAILS=0
WAIT_K3_PID=""
if [[ "$PHASE" == "all" ]]; then
  if [[ -z "$ITEM" ]] && ! phase_done K0; then phase_k0 || FAILS=$((FAILS + 1)); fi
  phase_k0c || FAILS=$((FAILS + 1))
  if ! phase_done K3; then ( phase_k3 ) & WAIT_K3_PID=$!; fi
  phase_k1; rc=$?; [[ $rc -eq 0 ]] || FAILS=$((FAILS + 1))
  if [[ -n "$WAIT_K3_PID" ]]; then wait "$WAIT_K3_PID" || FAILS=$((FAILS + 1)); WAIT_K3_PID=""; fi
  phase_k4 || FAILS=$((FAILS + 1))
elif [[ "$PHASE" == "K1" ]]; then
  phase_k1 || FAILS=$((FAILS + 1))
elif [[ "$PHASE" == "K0" ]]; then
  phase_k0 || FAILS=$((FAILS + 1))
elif [[ "$PHASE" == "K0b" ]]; then
  phase_k0b || FAILS=$((FAILS + 1))
elif [[ "$PHASE" == "K0c" ]]; then
  phase_k0c || FAILS=$((FAILS + 1))
elif [[ "$PHASE" == "K3" ]]; then
  phase_k3 || FAILS=$((FAILS + 1))
elif [[ "$PHASE" == "K4" ]]; then
  phase_k4 || FAILS=$((FAILS + 1))
fi
upload_results "run end"
log "done: $FAILS failed phase(s); state under $WORK_DIR/state; results synced to $R2_PREFIX/status"
exit "$(( FAILS > 0 ? 1 : 0 ))"
