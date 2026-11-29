#!/usr/bin/env bash
# Session 14 items 4b + 7 step 2: evaluate the checkpoints in the authors' env, arm on and off, on BOTH command sets.
#
#   bash scripts/host/s14_jeplo_eval.sh <out-dir> [num-envs] [steps] [seeds]
#
# Checkpoints: the released model_15000, the adapted 15750 and 16199, and whatever the s14 slow fine-tune exported
# (found under the s14 run dir, newest model_*.pt). Command sets: the authors' 0.5-1.0 m/s step band and the session-14
# widened continuous [-1, 1]. Payload: arm off (0 kg) and arm on (1.624 kg), i.e. the deployment configuration.
set -uo pipefail
OUT="${1:?usage: s14_jeplo_eval.sh OUT [ENVS] [STEPS] [SEEDS]}"
ENVS="${2:-256}"
STEPS="${3:-500}"
SEEDS="${4:-1}"
DATA="${DATA:-/workspace/cerberus-data}"
VID="${JEPLO_VENV:-$DATA/venv-jeplo}/bin/python"
TRAIN=/workspace/cerberus/third_party/jeplo/training
mkdir -p "$OUT"
cd "$TRAIN" || exit 1
export OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=/workspace/cerberus PYTHONUNBUFFERED=1 WANDB_MODE=disabled

declare -A CKPTS=(
  [released15000]="$TRAIN/logs/rsl_rl/go2_loco/pretrained/model_15000.pt"
  [adapted15750]="$DATA/s12b/jeplo/adapted/model_15750.pt"
  [adapted16199]="$DATA/s12b/jeplo/adapted/model_16199.pt"
)
SLOW="$(ls -t "$TRAIN"/logs/rsl_rl/go2_loco/s14_jeplo_slow_*/model_*.pt 2>/dev/null | head -1 || true)"
[[ -n "$SLOW" ]] && CKPTS[slow]="$SLOW"

for name in "${!CKPTS[@]}"; do
    ckpt="${CKPTS[$name]}"
    [[ -f "$ckpt" ]] || { echo "[eval] MISSING $name at $ckpt"; continue; }
    for payload in 0.0 1.624; do
        for widened in no yes; do
            extra=(); [[ "$widened" == yes ]] && extra=(--widen-commands)
            for seed in $(echo "$SEEDS" | tr ',' ' '); do
                out="$OUT/${name}_p${payload}_${widened}_s${seed}.json"
                [[ -f "$out" ]] && { echo "[eval] skip $out"; continue; }
                echo "[eval] $name payload=$payload widened=$widened seed=$seed envs=$ENVS steps=$STEPS"
                "$VID" /workspace/cerberus/scripts/host/jeplo_mass_test.py \
                    --checkpoint-path "$ckpt" --payload "$payload" --num_envs "$ENVS" --steps "$STEPS" \
                    --seed "$seed" --label "${name} p${payload} ${widened}" "${extra[@]}" --out "$out" \
                    >> "$OUT/eval.log" 2>&1 || echo "[eval] FAILED $out (see eval.log)"
            done
        done
    done
done
echo "[eval] done: $(ls "$OUT"/*.json 2>/dev/null | wc -l) records"
