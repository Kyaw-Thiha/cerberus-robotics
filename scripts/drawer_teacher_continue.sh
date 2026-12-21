#!/usr/bin/env bash
# Resume the drawer Lab-recipe teacher from model_98.pt to max_iterations 400 total, then run the
# pinned deterministic evals (256 envs, 600 steps, seed 42) at 200/300/400.
# CPU dry-run prints every command without starting the simulator. Uploads nothing itself.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/isaaclab}"
ISAACLAB="$ISAACLAB_PATH/isaaclab.sh"

CHECKPOINT=""
TEACHER_CONFIG="$REPO_ROOT/policy/manipulation/skills/articulated_open/teacher.yaml"
LEG_MODELS="${JEPLO_V2_MODELS:-}"
EVAL_OUT_ROOT=""
TASK="drawer"
NUM_ENVS=1024
MAX_ITERATIONS=400
EPOCH_ITERATIONS=50
SAVE_INTERVAL=50
SEED=42
EVAL_ENVS=256
EVAL_STEPS=600
EVAL_SEED=42
EVAL_AT=(200 300 400)
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") --checkpoint MODEL_98.pt [options]
Options:
  --checkpoint PATH          checkpoint to resume from (required; e.g. .../drawer_L0_lab/model_98.pt)
  --teacher-config PATH      recipe YAML (default: repo teacher.yaml = Lab baseline L0 recipe)
  --leg-models DIR           frozen v2 ONNX dir (only used when recipe.pin_base is false)
  --eval-out-root DIR        eval outputs root (default: <run_dir>/continue_eval)
  --num-envs N               training envs (default 1024)
  --max-iterations N         absolute total iterations (default 400)
  --epoch-iterations N       per-epoch result cadence (default 50)
  --save-interval N          checkpoint save cadence (default 50)
  --seed N                   training seed (default 42)
  --eval-envs N              eval envs (default 256)
  --eval-steps N             eval steps (default 600)
  --eval-seed N              eval seed (default 42)
  --dry-run                  print commands only; does not start the simulator
  -h, --help                 show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --teacher-config) TEACHER_CONFIG="$2"; shift 2 ;;
    --leg-models) LEG_MODELS="$2"; shift 2 ;;
    --eval-out-root) EVAL_OUT_ROOT="$2"; shift 2 ;;
    --num-envs) NUM_ENVS="$2"; shift 2 ;;
    --max-iterations) MAX_ITERATIONS="$2"; shift 2 ;;
    --epoch-iterations) EPOCH_ITERATIONS="$2"; shift 2 ;;
    --save-interval) SAVE_INTERVAL="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --eval-envs) EVAL_ENVS="$2"; shift 2 ;;
    --eval-steps) EVAL_STEPS="$2"; shift 2 ;;
    --eval-seed) EVAL_SEED="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$CHECKPOINT" ]]; then
  echo "--checkpoint is required" >&2
  usage >&2
  exit 2
fi

RUN_DIR="$(dirname "$CHECKPOINT")"
if [[ -z "$EVAL_OUT_ROOT" ]]; then
  EVAL_OUT_ROOT="$RUN_DIR/continue_eval"
fi

format_cmd() {
  local out="" arg
  for arg in "$@"; do
    out+="$(printf '%q' "$arg") "
  done
  printf '%s\n' "${out% }"
}

build_train_cmd() {
  TRAIN_CMD=(
    "$ISAACLAB" -p "$REPO_ROOT/scripts/drawer_teacher_continue.py"
    --resume_from "$CHECKPOINT"
    --task "$TASK"
    --num_envs "$NUM_ENVS"
    --max_iterations "$MAX_ITERATIONS"
    --epoch_iterations "$EPOCH_ITERATIONS"
    --save_interval "$SAVE_INTERVAL"
    --seed "$SEED"
    --teacher_config "$TEACHER_CONFIG"
    --run_name drawer_L0_lab_continue
  )
  if [[ -n "$LEG_MODELS" ]]; then
    TRAIN_CMD+=(--leg_models "$LEG_MODELS")
  fi
}

build_eval_cmd() {
  local it="$1"
  EVAL_CMD=(
    "$ISAACLAB" -p "$REPO_ROOT/scripts/eval_teacher.py"
    --checkpoint "$RUN_DIR/model_${it}.pt"
    --task "$TASK"
    --num_envs "$EVAL_ENVS"
    --steps "$EVAL_STEPS"
    --seed "$EVAL_SEED"
    --mode deterministic
    --out_dir "$EVAL_OUT_ROOT/it${it}"
    --no_video
    --headless
  )
}

build_train_cmd
if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '[train] '
  format_cmd "${TRAIN_CMD[@]}"
  for IT in "${EVAL_AT[@]}"; do
    build_eval_cmd "$IT"
    printf '[eval:%s] ' "$IT"
    format_cmd "${EVAL_CMD[@]}"
  done
  exit 0
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "checkpoint not found: $CHECKPOINT" >&2
  exit 2
fi
if [[ ! -f "$TEACHER_CONFIG" ]]; then
  echo "teacher config not found: $TEACHER_CONFIG" >&2
  exit 2
fi
mkdir -p "$EVAL_OUT_ROOT"

"${TRAIN_CMD[@]}"
TRAIN_RC=$?

EVAL_RC=0
for IT in "${EVAL_AT[@]}"; do
  CKPT="$RUN_DIR/model_${IT}.pt"
  if [[ -f "$CKPT" ]]; then
    build_eval_cmd "$IT"
    "${EVAL_CMD[@]}"
    RC=$?
    if [[ "$RC" -ne 0 && "$EVAL_RC" -eq 0 ]]; then
      EVAL_RC=$RC
    fi
  else
    echo "[eval:${IT}] skipping: checkpoint not found: $CKPT" >&2
    if [[ "$EVAL_RC" -eq 0 ]]; then
      EVAL_RC=1
    fi
  fi
done

if [[ "$TRAIN_RC" -ne 0 ]]; then
  exit "$TRAIN_RC"
fi
exit "$EVAL_RC"
