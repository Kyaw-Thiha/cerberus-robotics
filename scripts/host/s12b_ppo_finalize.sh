#!/usr/bin/env bash
# TRACK B, session 12 — B1 deliverable packaging, run INSIDE vm_container.sh after the PPO run finishes.
#
#   1. obs-spec JSON from the live env (play.py --dump-spec): joint names in policy order, obs term order,
#      scales/clip/history, action scale, default pose, command ranges, base mass read back from physics
#   2. ONNX export + the checkpoint sidecar (finalize_ga_checkpoint.py --no-cameras)
#   3. push-recovery sweeps WITHOUT and WITH the arm payload, same seed and cells
#
# Every step is judged by its ARTIFACT, not by an exit code: Kit exits 0 after a loader crash, and this image
# crashes at the loader roughly one launch in three (the same reason kit_retry exists). A step whose artifact is
# already there is skipped, so re-running this script is always safe.
#
# Usage (on the VM host):
#   CERBERUS_GPUS=device=0 bash scripts/host/vm_container.sh 'bash scripts/host/s12b_ppo_finalize.sh \
#       /workspace/cerberus/policy/locomotion/checkpoints/unitree_go2_rough/<run> <git-hash>'
set -uo pipefail
RUN_DIR="${1:?usage: s12b_ppo_finalize.sh RUN_DIR GIT_HASH}"
GIT_HASH="${2:-unknown}"
cd /workspace/cerberus || exit 1
export TERM=xterm ISAACLAB_PATH=/workspace/isaaclab PYTHONPATH=/workspace/cerberus PYTHONUNBUFFERED=1
OUT=/workspace/cerberus-data/s12b/ppo
mkdir -p "$OUT"
P="/workspace/isaaclab/isaaclab.sh -p"
CKPT="$(ls -1 "$RUN_DIR"/model_*.pt | sed -E 's/.*model_([0-9]+)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)"
NAME=go2_ppo_payload_v1_candidate
echo "[finalize] run dir $RUN_DIR"
echo "[finalize] checkpoint $CKPT"
printf '%s\n' "$GIT_HASH" > /workspace/cerberus/.sync_commit

ok_spec() { [[ -s "$OUT/obs_spec.json" ]] && python3 -c "import json,sys; d=json.load(open('$OUT/obs_spec.json')); sys.exit(0 if d.get('num_joints')==12 and any(t['name'] for t in d['obs_groups']['policy']['terms']) else 1)"; }
ok_onnx() { [[ -s "$OUT/$NAME.onnx" ]]; }
ok_eval() { [[ -s "$1" ]] && grep -q magnitude_n "$1"; }

attempt() {  # attempt <label> <artifact-check-fn> <attempts> <command...>
    local label="$1" check="$2" tries="$3"; shift 3
    local i
    for i in $(seq 1 "$tries"); do
        # the check is a COMMAND STRING (e.g. "ok_eval /path.csv"), so it is evaluated, not exec'd by name
        if eval "$check"; then echo "[finalize] $label: artifact present, skipping"; return 0; fi
        echo "[finalize] $label: attempt $i/$tries at $(date -u +%H:%M:%S)"
        "$@" > "/tmp/finalize_${label}_$i.log" 2>&1
        if eval "$check"; then echo "[finalize] $label: DONE"; return 0; fi
        echo "[finalize] $label: no artifact; tail:"; tail -5 "/tmp/finalize_${label}_$i.log" | cut -c1-160
        sleep 20
    done
    echo "[finalize] $label: FAILED after $tries attempts" >&2
    return 1
}

attempt spec ok_spec 4 $P policy/locomotion/play.py --platform go2 --terrain rough --num_envs 8 --seed 42 \
    --checkpoint "$CKPT" --arm-payload 1.2 2.2 --headless --dump-spec "$OUT/obs_spec.json"

attempt onnx ok_onnx 4 $P scripts/finalize_ga_checkpoint.py --run-dir "$RUN_DIR" --checkpoint "$CKPT" \
    --name "$NAME" --out-dir "$OUT" --git-hash "$GIT_HASH" --no-cameras --physics isaacsim_physx

attempt push_no_payload "ok_eval $OUT/push_recovery_no_payload.csv" 4 $P policy/locomotion/eval/push_recovery_eval.py \
    --platform go2 --terrain rough --terrain_levels 0,5,8 --magnitudes 0,80,160 --trials_per_cell 50 \
    --checkpoint "$CKPT" --headless --output "$OUT/push_recovery_no_payload.csv"

attempt push_with_payload "ok_eval $OUT/push_recovery_with_payload.csv" 4 $P policy/locomotion/eval/push_recovery_eval.py \
    --platform go2 --terrain rough --terrain_levels 0,5,8 --magnitudes 0,80,160 --trials_per_cell 50 \
    --checkpoint "$CKPT" --arm-payload 1.624 1.624 --headless --output "$OUT/push_recovery_with_payload.csv"

echo "[finalize] done; artifacts:"
ls -l "$OUT"
