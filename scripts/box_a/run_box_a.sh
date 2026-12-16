#!/usr/bin/env bash
# Thin Box A orchestrator for the JEPLO / Lab 3.0 route (R2). Runs steps (1)-(7) in order with the
# kit_retry launch wrapper, writes each step's result JSON under outputs/s18_status/box_a/, and
# uploads small result files after each step via scripts/box_a/r2_transfer.py (env R2_* only;
# never echoes values). --dry-run prints the plan without executing anything or requiring R2 vars.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 2
DRY=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "run_box_a: unknown argument $arg" >&2; exit 2 ;;
  esac
done

HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
OUT_DIR="$REPO_ROOT/outputs/s18_status/box_a"
STATUS_DIR="$REPO_ROOT/outputs/s18_status"
R2_HELPER="$REPO_ROOT/scripts/box_a/r2_transfer.py"
STARTUP_WINDOW="${CERBERUS_STARTUP_WINDOW_S:-1500}"
SCENE_ID="${BOX_A_SCENE_ID:-MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
# The caller may override the adapted checkpoint filename; missing file is recorded as a failed
# warm-start check (steps 1-6 still run).
WARM_CKPT="${BOX_A_WARM_CKPT:-/workspace/cerberus-data/s12b/jeplo/checkpoints/ckpt_model_16199.pt}"

if [[ $DRY -eq 1 ]]; then
  cat <<PLAN
[dry-run] Box A orchestrator (no commands executed; no R2 config created)
[dry-run] step 1: R2 smoke upload (s18/leg/box_a/smoke) + vm_container/kit_retry launch_probe --window ${STARTUP_WINDOW} -> step1_r2_launch.json
[dry-run] step 2: fetch s12/b/jeplo/adapted_onnx; vm_container/kit_retry policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py --stand-steps 50 --walk-steps 150 -> step2_v1_check.json
[dry-run] step 3: vm_container/kit_retry train_jeplo_lab3.py --task Isaac-Go2-Arx5-JeploLab3-v1 --reproduction-mode --num-envs 4096 --max-minutes 25 --throughput-json ... -> step3_repro_compare.json
[dry-run] step 4: vm_container/kit_retry export_untrained_v2.py -> untrained_v2_onnx; frozen_policy_in_skill_env.py --steps 100 --timeout-s 600 -> step4_frozen_policy.json
[dry-run] step 5: articulation audit GPU stage (docs/articulation_audit_runbook.md; scene ${SCENE_ID}) -> articulation_gpu_results
[dry-run] step 6: vm_container/kit_retry gpu_contact_check.py -> outputs/arm_aware_v2/reachable_pose_set
[dry-run] step 7: check_warm_start.py + box_b_projection.py -> step7_box_b_projection.json/.md + outputs/s18_status/box_a_box_b_projection.json/.md
[dry-run] every executed step writes a result JSON under outputs/s18_status/box_a/ and calls r2_transfer.py upload
PLAN
  exit 0
fi

mkdir -p "$OUT_DIR"
export CERBERUS_HOST_REPO="$REPO_ROOT"
export CERBERUS_HOST_DATA="$HOST_DATA"
export CERBERUS_GPUS="${CERBERUS_GPUS:-device=0}"
export CERBERUS_CACHE_SUFFIX="${CERBERUS_CACHE_SUFFIX:--a}"
export CERBERUS_STARTUP_WINDOW_S="$STARTUP_WINDOW"
export CERBERUS_ALLOW_BAD_DRIVER_RENDER="${CERBERUS_ALLOW_BAD_DRIVER_RENDER:-1}"

log() { echo "[box_a $(date -u +%H:%M:%S)] $*"; }
write_result() {  # write_result STEP NAME STATUS RC DURATION LOG [artifact ...]
  local step="$1" name="$2" status="$3" rc="$4" duration="$5" logfile="$6"; shift 6
  local out="$OUT_DIR/${name}.json"
  if [[ "$duration" == "0" && -n "${STEP_START:-}" ]]; then duration=$(( $(date +%s) - STEP_START )); fi
  python3 - "$out" "$step" "$name" "$status" "$rc" "$duration" "$logfile" "$@" <<'PY'
import json, os, sys
from pathlib import Path
out, step, name, status, rc, duration, logfile, *artifacts = sys.argv[1:]
payload = {
    "schema": "cerberus.box_a.step_result/1",
    "step": int(step), "name": name, "status": status, "ok": status == "ok",
    "rc": int(rc), "duration_s": float(duration), "log": logfile,
    "label": "MEASURED wrapper result from the GPU box; inspect the referenced log/artifact",
    "artifacts": [{"path": a, "exists": os.path.exists(a), "bytes": os.path.getsize(a) if os.path.exists(a) else 0} for a in artifacts],
}
Path(out).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
  upload_small "$out"
  for a in "$@"; do [[ -f "$a" ]] && upload_small "$a"; done
}
upload_small() {
  local f="$1"
  [[ -f "$f" ]] || return 0
  if python3 "$R2_HELPER" upload "$f" "s18/leg/box_a/$(basename "$f")" >/dev/null 2>"$OUT_DIR/r2_upload.err"; then
    log "uploaded $(basename "$f")"
  else
    log "WARNING: R2 upload failed for $(basename "$f") (see outputs/s18_status/box_a/r2_upload.err; no secret printed)"
  fi
}
container_run() {  # container_run LOG TIMEOUT_S MODE COMMAND
  local logfile="$1" timeout_s="$2" marker="$3" command="$4"
  local inner="cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=$STARTUP_WINDOW"
  if [[ -n "$marker" ]]; then inner="$inner CERBERUS_STARTED_MARKER=\"$marker\""; fi
  timeout --kill-after=30s "${timeout_s}s" bash "$REPO_ROOT/scripts/host/vm_container.sh" \
    "$inner && bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p $command" >>"$logfile" 2>&1
}
run_step() {  # run_step STEP NAME FUNCTION...
  local step="$1" name="$2" func="$3"; shift 3
  local start end dur rc status
  start="$(date +%s)"
  log "step $step ($name) starting"
  "$func" "$@"
  rc=$?
  end="$(date +%s)"; dur=$((end - start))
  if [[ $rc -eq 0 ]]; then status="ok"; else status="failed"; fi
  RESULT_MSG="step $step $status rc=$rc duration=${dur}s"
  log "$RESULT_MSG"
  last_rc=$rc; last_status=$status; last_duration=$dur; last_name="$name"
  return 0
}

# --- step 1: R2 smoke + launch wrapper ---------------------------------------------------------
step1() {
  local logf="$OUT_DIR/step1_launch.log" r2_rc=0 c_rc=0
  : > "$logf"
  python3 "$R2_HELPER" smoke --track leg >"$OUT_DIR/step1_r2_smoke.json" 2>"$OUT_DIR/step1_r2_smoke.err" || r2_rc=$?
  container_run "$logf" 1500 "" "scripts/host/launch_probe.py --window $STARTUP_WINDOW --max-launches 10" || c_rc=$?
  write_result 1 step1_r2_launch "$([[ $r2_rc -eq 0 && $c_rc -eq 0 ]] && echo ok || echo failed)" \
    "$([[ $r2_rc -eq 0 && $c_rc -eq 0 ]] && echo 0 || echo 1)" 0 "$logf" \
    "$OUT_DIR/step1_r2_smoke.json" "$logf"
  [[ $r2_rc -eq 0 && $c_rc -eq 0 ]]
}

# --- step 2: adapted v1 inference check --------------------------------------------------------
step2() {
  local logf="$OUT_DIR/step2_v1_check.log" fetch_rc=0 c_rc=0
  : > "$logf"
  python3 "$R2_HELPER" fetch s12/b/jeplo/adapted_onnx "$HOST_DATA/s12b/jeplo/adapted_onnx" >/dev/null 2>>"$logf" || fetch_rc=$?
  container_run "$logf" 1200 "" "policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py --headless --models /workspace/cerberus-data/s12b/jeplo/adapted_onnx --out outputs/s18_status/box_a/step2_v1_check.json --stand-steps 50 --walk-steps 150 --vx 0.6" || c_rc=$?
  # Information, not a gate: record failure but let Box A continue.
  write_result 2 step2_result "$([[ $fetch_rc -eq 0 && $c_rc -eq 0 ]] && echo ok || echo failed)" \
    "$c_rc" 0 "$logf" "$OUT_DIR/step2_v1_check.json" "$logf"
  return 0
}

# --- step 3: reproduction run + comparison -----------------------------------------------------
step3() {
  local logf="$OUT_DIR/step3_repro.log" run_rc=0 cmp_rc=0
  : > "$logf"
  container_run "$logf" 1800 "[train_jeplo_lab3]" "policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --task Isaac-Go2-Arx5-JeploLab3-v1 --reproduction-mode --num-envs 4096 --max-minutes 25 --seed 42 --run-name box_a_repro --throughput-json outputs/s18_status/box_a/step3_repro_throughput.json --headless" || run_rc=$?
  # Compare + sanity in the container (tensorboard/torch present there); never fail Box A on reference absence.
  timeout 300 bash "$REPO_ROOT/scripts/host/vm_container.sh" \
    'cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && python - <<'"'"'PY'"'"'
import glob, os, subprocess
ev = sorted(glob.glob("policy/locomotion/checkpoints/jeplo_lab3/**/events.out.tfevents*", recursive=True), key=os.path.getmtime)
if not ev:
    raise SystemExit("no tfevents found")
refs = sorted(glob.glob("outputs/scratch/s12/b/jeplo/**/events.out.tfevents*", recursive=True) + glob.glob("docs/reports/**/events.out.tfevents*", recursive=True), key=os.path.getmtime)
cmd = ["python", "scripts/box_a/repro_compare.py", "--current", ev[-1], "--out", "outputs/s18_status/box_a/step3_repro_compare.json"]
if refs:
    cmd += ["--reference", refs[-1], "--iteration", "50"]
raise SystemExit(subprocess.call(cmd))
PY' >>"$logf" 2>&1 || cmp_rc=$?
  write_result 3 step3_repro_result "$([[ $run_rc -eq 0 && $cmp_rc -eq 0 ]] && echo ok || echo failed)" \
    "$cmp_rc" 0 "$logf" "$OUT_DIR/step3_repro_compare.json" "$OUT_DIR/step3_repro_throughput.json" "$logf"
  return 0
}

# --- step 4: untrained v2 export + frozen policy skill-env smoke ------------------------------
step4() {
  local logf="$OUT_DIR/step4_frozen.log" exp_log="$OUT_DIR/step4_export.log" exp_rc=0 c_rc=0
  local export_script="policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py"
  : > "$logf"; : > "$exp_log"
  container_run "$exp_log" 1200 "" "$export_script --out-dir outputs/s18_status/box_a/untrained_v2_onnx" || exp_rc=$?
  container_run "$logf" 1200 "[frozen-skill] stage=imports" "scripts/box_a/frozen_policy_in_skill_env.py --headless --models outputs/s18_status/box_a/untrained_v2_onnx --steps 100 --timeout-s 600 --out outputs/s18_status/box_a/step4_frozen_policy.json" || c_rc=$?
  write_result 4 step4_frozen_result "$([[ $exp_rc -eq 0 && $c_rc -eq 0 ]] && echo ok || echo failed)" \
    "$c_rc" 0 "$logf" "$OUT_DIR/step4_frozen_policy.json" "$OUT_DIR/untrained_v2_onnx/policy.onnx" "$OUT_DIR/untrained_v2_onnx/sensor_estimator.onnx" "$logf" "$exp_log"
  return 0
}

# --- step 5: articulation audit GPU stage (reference: docs/articulation_audit_runbook.md) ------
step5() {
  local logf="$OUT_DIR/step5_articulation.log" rc=0
  : > "$logf"
  local scene_usd="/workspace/cerberus-data/scenes/grscenes/home/scenes/${SCENE_ID}_usd/start_result_interaction.usd"
  timeout --kill-after=30s 1200s bash "$REPO_ROOT/scripts/host/vm_container.sh" \
    "cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && python3 -m common.cerberus_worlds.compiler.articulation_audit.cli --usd $scene_usd --set-label 'GRScenes interaction $SCENE_ID' --out outputs/s18_status/box_a/step5_audit.json --overlay-out outputs/s18_status/box_a/step5_overlay_plan.json && timeout 900 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/host/articulation_gpu_audit.py --usd $scene_usd --audit outputs/s18_status/box_a/step5_audit.json --out-dir outputs/s18_status/box_a/articulation_gpu_results --headless" >"$logf" 2>&1 || rc=$?
  write_result 5 step5_articulation_result "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" 0 "$logf" \
    "$OUT_DIR/step5_audit.json" "$logf"
  return 0
}

# --- step 6: reachable pose set on GPU ---------------------------------------------------------
step6() {
  local logf="$OUT_DIR/step6_reachable.log" rc=0
  : > "$logf"
  container_run "$logf" 900 "" "policy/locomotion/tasks/arm_aware_v2/gpu_contact_check.py --headless --config policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml --out-dir outputs/arm_aware_v2/reachable_pose_set" || rc=$?
  write_result 6 step6_reachable_result "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" 0 "$logf" \
    "$REPO_ROOT/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.json" "$logf"
  return 0
}

# --- step 7: warm-start check + Box B projection -----------------------------------------------
step7() {
  local logf="$OUT_DIR/step7_projection.log" chk_rc=0 proj_rc=0
  : > "$logf"
  python3 "$R2_HELPER" fetch s12/b/jeplo/checkpoints "$HOST_DATA/s12b/jeplo/checkpoints" >>"$logf" 2>&1 || true
  timeout 300 bash "$REPO_ROOT/scripts/host/vm_container.sh" \
    "cd /workspace/cerberus && export TERM=xterm PYTHONPATH=/workspace/cerberus && python3 scripts/box_a/check_warm_start.py --checkpoint $WARM_CKPT --out outputs/s18_status/box_a/step7_warm_start_check.json" >>"$logf" 2>&1 || chk_rc=$?
  python3 "$REPO_ROOT/scripts/box_a/box_b_projection.py" \
    --throughput-json "$OUT_DIR/step3_repro_throughput.json" \
    --warm-start-json "$OUT_DIR/step7_warm_start_check.json" \
    --repro-compare-json "$OUT_DIR/step3_repro_compare.json" \
    --out-json "$OUT_DIR/step7_box_b_projection.json" \
    --out-md "$OUT_DIR/step7_box_b_projection.md" >>"$logf" 2>&1 || proj_rc=$?
  if [[ -f "$OUT_DIR/step7_box_b_projection.json" && -f "$OUT_DIR/step7_box_b_projection.md" ]]; then
    cp "$OUT_DIR/step7_box_b_projection.json" "$STATUS_DIR/box_a_box_b_projection.json"
    cp "$OUT_DIR/step7_box_b_projection.md" "$STATUS_DIR/box_a_box_b_projection.md"
  fi
  write_result 7 step7_projection_result "$([[ $proj_rc -eq 0 ]] && echo ok || echo failed)" "$proj_rc" 0 "$logf" \
    "$OUT_DIR/step7_box_b_projection.json" "$OUT_DIR/step7_box_b_projection.md" "$OUT_DIR/step7_warm_start_check.json" "$logf"
  return 0
}

declare -a STEPS=(1 2 3 4 5 6 7)
FAILS=0
for s in "${STEPS[@]}"; do
  STEP_START="$(date +%s)"
  case "$s" in
    1) step1; rc=$?; name="step1_r2_launch" ;;
    2) step2; rc=$?; name="step2_result" ;;
    3) step3; rc=$?; name="step3_repro_result" ;;
    4) step4; rc=$?; name="step4_frozen_result" ;;
    5) step5; rc=$?; name="step5_articulation_result" ;;
    6) step6; rc=$?; name="step6_reachable_result" ;;
    7) step7; rc=$?; name="step7_projection_result" ;;
  esac
  if [[ $rc -ne 0 ]]; then FAILS=$((FAILS + 1)); fi
done
log "done: $FAILS failed step(s); results under $OUT_DIR; uploaded small files to s18/leg/box_a/"
exit "$FAILS"
