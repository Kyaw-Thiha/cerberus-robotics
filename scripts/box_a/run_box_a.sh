#!/usr/bin/env bash
# Thin Box A orchestrator for the JEPLO / Lab 3.0 route (R2). Runs steps (1)-(7) (plus 3b/3c when
# present) with the interpreter/launch rules below, writes each step's result JSON under
# outputs/s18_status/box_a/, and uploads small result files after each step via
# scripts/box_a/r2_transfer.py (env R2_* only; never echoes values).
#
# Interpreter rule: every simulator-side Python command runs inside
#   scripts/host/vm_container.sh -> /workspace/isaaclab/isaaclab.sh -p
# wrapped in scripts/host/kit_retry.sh for Kit-launching steps. Pure helper Python runs with the
# container's isaaclab python (it has numpy/torch/yaml/pxr) too. Host-side pure Python (this
# orchestrator, box_b_projection.py, r2_transfer.py) runs with the VM's python3 (stdlib only for
# these two helpers; repro_compare runs in the container because it needs numpy).
#
# --dry-run prints the plan without executing anything or requiring R2 vars. Exits non-zero if
# any step failed, including a scratch route that needs coordinator approval.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT" || exit 2
DRY=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "run_box_a: unknown argument $arg" >&2; exit 2 ;;
  esac
done

HOST_DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
OUT_DIR="$REPO_ROOT/outputs/s18_status/box_a"
STATUS_DIR="$REPO_ROOT/outputs/s18_status"
R2_HELPER="$REPO_ROOT/scripts/box_a/r2_transfer.py"
STARTUP_WINDOW="${CERBERUS_STARTUP_WINDOW_S:-1500}"
SCENE_ID="${BOX_A_SCENE_ID:-MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
CAP_MINUTES="${BOX_A_CAP_MINUTES:-180}"
STOP_AT_MINUTES="${BOX_A_STOP_AT_MINUTES:-$((CAP_MINUTES * 80 / 100))}"
BOX_START_EPOCH="${BOX_A_START_EPOCH:-$(date +%s)}"
# Warm-start checkpoint shipped in the code package (box_data/s12b/jeplo -> $HOST_DATA/s12b/jeplo).
WARM_CKPT_HOST="${BOX_A_WARM_CKPT:-$HOST_DATA/s12b/jeplo/ckpt_model_16199.pt}"
case "$WARM_CKPT_HOST" in
  /workspace/cerberus-data/*) WARM_CKPT_CONTAINER="$WARM_CKPT_HOST"
    WARM_CKPT_HOST="$HOST_DATA/${WARM_CKPT_HOST#/workspace/cerberus-data/}" ;;
  *) WARM_CKPT_CONTAINER="/workspace/cerberus-data/${WARM_CKPT_HOST#"$HOST_DATA"/}" ;;
esac
# lejepa is pure python on PYTHONPATH; scipy lives in the persistent pydeps dir (bootstrap/runbook).
CONTAINER_ENV="cd /workspace/cerberus && export TERM=xterm MDL_SYSTEM_PATH=/workspace/cerberus-data/scenes/grscenes/home/Materials PYTHONPATH=/workspace/cerberus:/workspace/cerberus/third_party/jeplo/training/lejepa:/workspace/cerberus-data/pydeps ISAACLAB_PATH=/workspace/isaaclab CERBERUS_STARTUP_WINDOW_S=$STARTUP_WINDOW"

if [[ $DRY -eq 1 ]]; then
  cat <<PLAN
[dry-run] Box A orchestrator (no commands executed; no R2 config created; wrapper=vm_container.sh + kit_retry.sh/isaaclab.sh -p)
[dry-run] step 1: R2 smoke upload (s18/leg/box_a/smoke) + container python3 scripts/host/launch_probe.py --window ${STARTUP_WINDOW} --max-launches 10 -> step1_r2_launch.json; container python3 scripts/env_report.py -> stack_probe.json (recorded result)
[dry-run] step 2: use/fetch packaged s12/b/jeplo/adapted_onnx; container isaaclab.sh -p deploy/v1_inference_check.py --stand-steps 50 --walk-steps 150 -> step2_v1_check.json
[dry-run] step 3: container isaaclab.sh -p train_jeplo_lab3.py --task Isaac-Go2-Arx5-JeploLab3-v1 --reproduction-mode --num-envs 4096 --max-minutes 20 --throughput-json ... ; then isaaclab.sh -p repro_compare.py -> step3_repro_compare.json
[dry-run] step 6: container isaaclab.sh -p gpu_contact_check.py -> outputs/arm_aware_v2/reachable_pose_set (+ upload required npz)
[dry-run] step 3b: container isaaclab.sh -p env/smoke_arm_aware.py (via kit_retry; requires step 6 npz preflight) flat v1 / ArmAware-v2 / ArmAware-v2-JointTargets 16 envs x 200 steps + ArmAware-v2 256 envs -> step3b_*.json
[dry-run] step 3c: host check_env_sanity.py over the 3b reports (joint-stiffness/contact-slot/delta_mass sanity prints) -> step3c_env_sanity.json + step3b_env_overhead.json
[dry-run] step 4: container isaaclab.sh -p export_untrained_v2.py --output-dir outputs/s18_status/box_a/untrained_v2_onnx (no kit_retry); frozen_policy_in_skill_env.py with marker [frozen-skill] stage=register_and_cfg -> step4_frozen_policy.json
[dry-run] step 5: articulation audit CPU stage + GPU stage (scene ${SCENE_ID}; docs/articulation_audit_runbook.md) -> articulation_gpu_results
[dry-run] step 7: container isaaclab.sh -p check_warm_start.py + host make_phase0_baseline.py (recorded, uploaded) + host box_b_projection.py -> step7_box_b_projection.json/.md + outputs/s18_status/box_a_box_b_projection.json/.md (scratch route stops for approval)
[dry-run] wall-clock cap ${CAP_MINUTES} min; stop new steps at 80% (${STOP_AT_MINUTES} min) from BOX_A_START_EPOCH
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
    "step": int(step) if str(step).isdigit() else str(step), "name": name, "status": status, "ok": status == "ok",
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
upload_as() {  # upload_as FILE REMOTE_FULL_KEY -> 0 on success
  local f="$1" key="$2"
  [[ -f "$f" ]] || return 1
  if python3 "$R2_HELPER" upload "$f" "$key" >/dev/null 2>"$OUT_DIR/r2_upload.err"; then
    log "uploaded $(basename "$f") -> $key"
    return 0
  fi
  log "WARNING: R2 upload failed for $(basename "$f") -> $key (see outputs/s18_status/box_a/r2_upload.err)"
  return 1
}
container_exec() {  # container_exec LOG TIMEOUT_S INNER_SHELL_CMD
  # Timeout lives INSIDE the container (PID 1 exit tears down the container); outer timeout is a host guard.
  local logfile="$1" timeout_s="$2" cmd="$3"
  local start=0
  [[ -f "$logfile" ]] && start=$(stat -c %s "$logfile" 2>/dev/null || echo 0)
  local inner="$CONTAINER_ENV && export CERBERUS_ALLOW_BAD_DRIVER_RENDER=${CERBERUS_ALLOW_BAD_DRIVER_RENDER:-1} && timeout --kill-after=30s ${timeout_s}s bash -lc $(printf '%q' "$cmd")"
  timeout --kill-after=30s $((timeout_s + 120))s bash "$REPO_ROOT/scripts/host/vm_container.sh" "$inner" >>"$logfile" 2>&1
  local rc=$?
  if [[ $rc -eq 124 || $rc -eq 137 ]]; then
    echo "[box_a] inner timeout after ${timeout_s}s" >>"$logfile"
  fi
  if [[ $rc -eq 0 ]] && tail -c +$((start + 1)) "$logfile" | grep -q "Traceback (most recent call last)"; then
    echo "[box_a] traceback detected in this command's log output despite rc=0; treating as failure" >>"$logfile"
    rc=1
  fi
  return $rc
}
container_run() {  # container_run LOG TIMEOUT_S MARKER COMMAND (Kit-launching: kit_retry + isaaclab -p)
  local logfile="$1" timeout_s="$2" marker="$3" command="$4"
  local envpart=""
  if [[ -n "$marker" ]]; then envpart="export CERBERUS_STARTED_MARKER=$(printf '%q' "$marker") PYTHONUNBUFFERED=1 && "; fi
  container_exec "$logfile" "$timeout_s" "${envpart}bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p $command"
}
require_file() {  # require_file LOG PATH -> 0 if non-empty
  local logfile="$1" path="$2"
  if [[ ! -s "$path" ]]; then echo "[box_a] expected artifact missing/empty: $path" >>"$logfile"; return 1; fi
  return 0
}

# --- step 1: R2 smoke + launch wrapper ---------------------------------------------------------
step1() {
  local logf="$OUT_DIR/step1_launch.log" r2_rc=0 c_rc=0 stack_rc=0
  local stack_log="$OUT_DIR/stack_probe.log"
  : > "$logf"; : > "$stack_log"
  python3 "$R2_HELPER" smoke --track leg >"$OUT_DIR/step1_r2_smoke.json" 2>"$OUT_DIR/step1_r2_smoke.err" || r2_rc=$?
  # launch_probe.py is the launch wrapper itself (it invokes kit_retry + isaaclab -p); run it plainly
  # inside the container, never wrap it in a second kit_retry/isaaclab layer.
  container_exec "$logf" 1500 "python3 scripts/host/launch_probe.py --window $STARTUP_WINDOW --max-launches 10" || c_rc=$?
  grep -q "LAUNCH PROBE: OK" "$logf" || c_rc=1
  # Stack probe (runbook §1 item 8): recorded as its own result JSON so a failure is visible.
  container_exec "$stack_log" 120 "python3 scripts/env_report.py --output outputs/s18_status/box_a/stack_probe.json" || stack_rc=$?
  require_file "$stack_log" "$OUT_DIR/stack_probe.json" || stack_rc=1
  write_result 1 stack_probe "$([[ $stack_rc -eq 0 ]] && echo ok || echo failed)" "$stack_rc" 0 "$stack_log" \
    "$OUT_DIR/stack_probe.json" "$stack_log"
  local rc=0; [[ $r2_rc -eq 0 && $c_rc -eq 0 && $stack_rc -eq 0 ]] || rc=1
  write_result 1 step1_r2_launch "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" 0 "$logf" \
    "$OUT_DIR/step1_r2_smoke.json" "$OUT_DIR/stack_probe.json" "$logf"
  return $rc
}

# --- step 2: adapted v1 inference check --------------------------------------------------------
step2() {
  local logf="$OUT_DIR/step2_v1_check.log" fetch_rc=0 c_rc=0
  : > "$logf"
  local models_host="$HOST_DATA/s12b/jeplo/adapted_onnx"
  if [[ ! -f "$models_host/policy.onnx" || ! -f "$models_host/sensor_estimator.onnx" ]]; then
    mkdir -p "$models_host"
    python3 "$R2_HELPER" fetch s12/b/jeplo/adapted_onnx "$models_host" >/dev/null 2>>"$logf" || fetch_rc=$?
  fi
  container_run "$logf" 1200 "" "policy/locomotion/plugins/jeplo_lab3/deploy/v1_inference_check.py --headless --models /workspace/cerberus-data/s12b/jeplo/adapted_onnx --out outputs/s18_status/box_a/step2_v1_check.json --stand-steps 50 --walk-steps 150 --vx 0.6" || c_rc=$?
  require_file "$logf" "$OUT_DIR/step2_v1_check.json" || c_rc=1
  # Information, not a gate: record failure but let Box A continue.
  write_result 2 step2_result "$([[ $fetch_rc -eq 0 && $c_rc -eq 0 ]] && echo ok || echo failed)" \
    "$c_rc" 0 "$logf" "$OUT_DIR/step2_v1_check.json" "$logf"
  return 0
}

# --- step 3: reproduction run + comparison -----------------------------------------------------
step3() {
  local logf="$OUT_DIR/step3_repro.log" run_rc=0 cmp_rc=0
  : > "$logf"
  container_run "$logf" 2400 "[train_jeplo_lab3]" "policy/locomotion/plugins/jeplo_lab3/rl/train_jeplo_lab3.py --task Isaac-Go2-Arx5-JeploLab3-v1 --reproduction-mode --num-envs 4096 --max-minutes 20 --seed 42 --run-name box_a_repro --throughput-json outputs/s18_status/box_a/step3_repro_throughput.json --headless" || run_rc=$?
  grep -q "layout_arm_aware=False" "$logf" || run_rc=1
  # Compare/sanity in the container with the Isaac python (needs numpy); reference logs are optional
  # (none ship in the code package -> sanity-only on a fresh box; reference = any tfevents found).
  container_exec "$logf" 300 'set -uo pipefail; CUR=$(ls -t policy/locomotion/checkpoints/jeplo_lab3/*/*/events.out.tfevents* 2>/dev/null | head -1); [[ -n "$CUR" ]] || { echo "no tfevents found under checkpoints/jeplo_lab3"; exit 1; }; REF=$(find outputs/scratch docs/reports -name "events.out.tfevents*" 2>/dev/null | head -1 || true); ARGS=(--current "$CUR" --out outputs/s18_status/box_a/step3_repro_compare.json); [[ -n "$REF" ]] && ARGS+=(--reference "$REF" --iteration 50); /workspace/isaaclab/isaaclab.sh -p scripts/box_a/repro_compare.py "${ARGS[@]}"' || cmp_rc=$?
  require_file "$logf" "$OUT_DIR/step3_repro_compare.json" || cmp_rc=1
  local rc=0; [[ $run_rc -eq 0 && $cmp_rc -eq 0 ]] || rc=1
  write_result 3 step3_repro_result "$([[ $rc -eq 0 ]] && echo ok || echo failed)" \
    "$rc" 0 "$logf" "$OUT_DIR/step3_repro_compare.json" "$OUT_DIR/step3_repro_throughput.json" "$logf"
  return $rc
}

# --- step 3b: arm-aware env smoke (smoke_arm_aware.py) ----------------------------------------
step3b() {
  local logf="$OUT_DIR/step3b_env_smoke.log" rc=0
  : > "$logf"
  local smoke="policy/locomotion/plugins/jeplo_lab3/env/smoke_arm_aware.py"
  if [[ ! -f "$REPO_ROOT/$smoke" ]]; then
    echo "[box_a] $smoke missing (env-track merge not present); step 3b cannot run" >>"$logf"
    write_result 3b step3b_env_smoke failed 1 0 "$logf" "$logf"
    return 1
  fi
  # Step 6 must have produced the pose set: ArmAwareEnvCfg raises FileNotFoundError at cfg
  # construction without it, so fail before booting Kit for the three arm-aware smokes.
  local pose_npz="$REPO_ROOT/outputs/arm_aware_v2/reachable_pose_set/reachable_pose_set.npz"
  if [[ ! -s "$pose_npz" ]]; then
    echo "[box_a] preflight FAILED: required $pose_npz missing/empty (step 6 must run before step 3b)" >>"$logf"
    write_result 3b step3b_env_smoke failed 1 0 "$logf" "$logf"
    return 1
  fi
  local flat_json="$OUT_DIR/step3b_flat_v1.json"
  local arm_json="$OUT_DIR/step3b_arm_aware_v2.json"
  local jt_json="$OUT_DIR/step3b_joint_targets.json"
  local arm256_json="$OUT_DIR/step3b_arm_aware_v2_256.json"
  # Per-task time boxes sum to 30 min (300+300+300+900 s); a Kit failure in one task records rc=1
  # and continues with the remaining tasks so one bad task never skips the others.
  local specs=(
    "Isaac-Go2-Arx5-JeploLab3-v1|16|step3b_flat_v1.json|300"
    "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2|16|step3b_arm_aware_v2.json|300"
    "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2-JointTargets|16|step3b_joint_targets.json|300"
    "Isaac-Go2-Arx5-JeploLab3-ArmAware-v2|256|step3b_arm_aware_v2_256.json|900"
  )
  local spec task nenv outname tbox one_rc
  for spec in "${specs[@]}"; do
    IFS='|' read -r task nenv outname tbox <<< "$spec"
    one_rc=0
    echo "[box_a] step3b task=$task num_envs=$nenv time_box_s=$tbox out=$outname" >>"$logf"
    container_run "$logf" "$tbox" "" "$smoke --headless --task $task --num-envs $nenv --steps 200 --out outputs/s18_status/box_a/$outname" || one_rc=$?
    if [[ $one_rc -ne 0 ]]; then
      echo "[box_a] step3b task=$task num_envs=$nenv failed rc=$one_rc; continuing with remaining tasks" >>"$logf"
      rc=1
    fi
  done
  for f in "$flat_json" "$arm_json" "$jt_json" "$arm256_json"; do
    if [[ -s "$f" ]]; then
      python3 - "$f" <<'PY3B' || rc=1
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(1)
sys.exit(0 if d.get("ok") is True else 1)
PY3B
    else
      rc=1
    fi
  done
  write_result 3b step3b_env_smoke "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" 0 "$logf" \
    "$flat_json" "$arm_json" "$jt_json" "$arm256_json" "$logf"
  return $rc
}

# --- step 3c: env sanity prints + flat-vs-arm-aware overhead -----------------------------------
step3c() {
  local logf="$OUT_DIR/step3c_env_sanity.log" rc=0
  : > "$logf"
  python3 "$REPO_ROOT/scripts/box_a/check_env_sanity.py"     --flat "$OUT_DIR/step3b_flat_v1.json"     --arm-aware "$OUT_DIR/step3b_arm_aware_v2.json"     --joint-targets "$OUT_DIR/step3b_joint_targets.json"     --arm-aware-256 "$OUT_DIR/step3b_arm_aware_v2_256.json"     --out "$OUT_DIR/step3c_env_sanity.json"     --overhead-out "$OUT_DIR/step3b_env_overhead.json" >>"$logf" 2>&1 || rc=$?
  [[ -s "$OUT_DIR/step3c_env_sanity.json" ]] || rc=1
  write_result 3c step3c_env_sanity "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" 0 "$logf" \
    "$OUT_DIR/step3c_env_sanity.json" "$OUT_DIR/step3b_env_overhead.json" "$logf"
  return $rc
}

# --- step 4: untrained v2 export + frozen policy skill-env smoke ------------------------------
step4() {
  local logf="$OUT_DIR/step4_frozen.log" exp_log="$OUT_DIR/step4_export.log" exp_rc=0 c_rc=0
  local export_script="policy/locomotion/plugins/jeplo_lab3/rl/export_untrained_v2.py"
  : > "$logf"; : > "$exp_log"
  # CPU/torch-only export helper: a single plain isaaclab python invocation, NO kit_retry (a Kit launch
  # wrapper would treat an argparse/shape error as a launch failure and relaunch up to 10 times).
  container_exec "$exp_log" 1200 "/workspace/isaaclab/isaaclab.sh -p $export_script --output-dir outputs/s18_status/box_a/untrained_v2_onnx" || exp_rc=$?
  require_file "$exp_log" "$OUT_DIR/untrained_v2_onnx/policy.onnx" || exp_rc=1
  require_file "$exp_log" "$OUT_DIR/untrained_v2_onnx/sensor_estimator.onnx" || exp_rc=1
  container_run "$logf" 1200 "[frozen-skill] stage=register_and_cfg" "scripts/box_a/frozen_policy_in_skill_env.py --headless --models outputs/s18_status/box_a/untrained_v2_onnx --steps 100 --timeout-s 600 --out outputs/s18_status/box_a/step4_frozen_policy.json" || c_rc=$?
  if [[ -s "$OUT_DIR/step4_frozen_policy.json" ]]; then
    python3 - "$OUT_DIR/step4_frozen_policy.json" <<'PY' || c_rc=1
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(1)
sys.exit(0 if d.get("ok") is True and int(d.get("steps_completed", 0)) >= 100 else 1)
PY
  else c_rc=1; fi
  local rc=0; [[ $exp_rc -eq 0 && $c_rc -eq 0 ]] || rc=1
  write_result 4 step4_frozen_result "$([[ $rc -eq 0 ]] && echo ok || echo failed)" \
    "$rc" 0 "$logf" "$OUT_DIR/step4_frozen_policy.json" "$OUT_DIR/untrained_v2_onnx/policy.onnx" "$OUT_DIR/untrained_v2_onnx/sensor_estimator.onnx" "$logf" "$exp_log"
  return $rc
}

# --- step 5: articulation audit GPU stage (reference: docs/articulation_audit_runbook.md) ------
step5() {
  local logf="$OUT_DIR/step5_articulation.log" rc=0
  : > "$logf"
  # SCENE_ID already ends in _usd: .../scenes/<id>_usd/start_result_interaction.usd (no extra _usd).
  local scene_usd="/workspace/cerberus-data/scenes/grscenes/home/scenes/${SCENE_ID}/start_result_interaction.usd"
  local cmd="/workspace/isaaclab/isaaclab.sh -p -m common.cerberus_worlds.compiler.articulation_audit.cli --usd '$scene_usd' --set-label 'GRScenes interaction $SCENE_ID' --out outputs/s18_status/box_a/step5_audit.json --overlay-out outputs/s18_status/box_a/step5_overlay_plan.json && timeout 900 bash scripts/host/kit_retry.sh -- /workspace/isaaclab/isaaclab.sh -p scripts/host/articulation_gpu_audit.py --usd '$scene_usd' --audit outputs/s18_status/box_a/step5_audit.json --out-dir outputs/s18_status/box_a/articulation_gpu_results --headless"
  container_exec "$logf" 1500 "$cmd" || rc=$?
  require_file "$logf" "$OUT_DIR/step5_audit.json" || rc=1
  write_result 5 step5_articulation_result "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" 0 "$logf" \
    "$OUT_DIR/step5_audit.json" "$logf"
  return $rc
}

# --- step 6: reachable pose set on GPU ---------------------------------------------------------
step6() {
  local logf="$OUT_DIR/step6_reachable.log" rc=0
  : > "$logf"
  local set_dir="$REPO_ROOT/outputs/arm_aware_v2/reachable_pose_set"
  local npz="$set_dir/reachable_pose_set.npz" manifest="$set_dir/reachable_pose_set.json"
  container_run "$logf" 1200 "" "policy/locomotion/tasks/arm_aware_v2/gpu_contact_check.py --headless --config policy/locomotion/tasks/arm_aware_v2/configs/arm_aware_v2.yaml --out-dir outputs/arm_aware_v2/reachable_pose_set" || rc=$?
  require_file "$logf" "$npz" || rc=1
  require_file "$logf" "$manifest" || rc=1
  if [[ -s "$manifest" ]]; then
    python3 - "$manifest" <<'PYCHK' || rc=1
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(1)
if d.get("contact_check") != "RUN":
    print(f"[box_a] reachable pose set manifest contact_check={d.get('contact_check')!r}, expected 'RUN'")
    sys.exit(1)
sys.exit(0)
PYCHK
  fi
  # Required for Box B: upload the npz under the fixed key bootstrap_box.sh --box b fetches.
  if [[ $rc -eq 0 ]]; then
    upload_as "$npz" "s18/leg/box_a/step6_reachable_pose_set.npz" || rc=1
    upload_as "$manifest" "s18/leg/box_a/step6_reachable_pose_set.json" || true
  fi
  write_result 6 step6_reachable_result "$([[ $rc -eq 0 ]] && echo ok || echo failed)" "$rc" 0 "$logf" \
    "$manifest" "$npz" "$logf"
  return $rc
}

# --- step 7: warm-start check + Box B projection -----------------------------------------------
step7() {
  local logf="$OUT_DIR/step7_projection.log" chk_rc=0 proj_rc=0
  : > "$logf"
  # The checkpoint ships in the code package (bootstrap unpacks box_data -> $HOST_DATA/s12b/jeplo).
  # If absent, try the documented R2 keys in order and fail loudly listing what was tried.
  if [[ ! -s "$WARM_CKPT_HOST" ]]; then
    mkdir -p "$(dirname "$WARM_CKPT_HOST")"
    local tried=("$WARM_CKPT_HOST (packaged, absent)")
    for key in s12/b/jeplo/ckpt_model_16199.pt s12/b/jeplo/checkpoints/ckpt_model_16199.pt; do
      tried+=("$key")
      if python3 "$R2_HELPER" fetch "$key" "$WARM_CKPT_HOST" --file >>"$logf" 2>&1 && [[ -s "$WARM_CKPT_HOST" ]]; then
        break
      fi
    done
    if [[ ! -s "$WARM_CKPT_HOST" ]]; then
      log "ERROR: v1 checkpoint missing; tried: ${tried[*]}" | tee -a "$logf"
    fi
  fi
  # CPU torch check: runs with the container's isaaclab python (no Kit launch, no policy import).
  container_exec "$logf" 300 "/workspace/isaaclab/isaaclab.sh -p scripts/box_a/check_warm_start.py --checkpoint $WARM_CKPT_CONTAINER --out outputs/s18_status/box_a/step7_warm_start_check.json" || chk_rc=$?
  [[ -s "$OUT_DIR/step7_warm_start_check.json" ]] || chk_rc=1
  python3 "$REPO_ROOT/scripts/box_a/box_b_projection.py" \
    --throughput-json "$OUT_DIR/step3_repro_throughput.json" \
    --warm-start-json "$OUT_DIR/step7_warm_start_check.json" \
    --repro-compare-json "$OUT_DIR/step3_repro_compare.json" \
    --env-overhead-json "$OUT_DIR/step3b_env_overhead.json" \
    --out-json "$OUT_DIR/step7_box_b_projection.json" \
    --out-md "$OUT_DIR/step7_box_b_projection.md" >>"$logf" 2>&1 || proj_rc=$?
  if [[ -f "$OUT_DIR/step7_box_b_projection.json" && -f "$OUT_DIR/step7_box_b_projection.md" ]]; then
    cp "$OUT_DIR/step7_box_b_projection.json" "$STATUS_DIR/box_a_box_b_projection.json"
    cp "$OUT_DIR/step7_box_b_projection.md" "$STATUS_DIR/box_a_box_b_projection.md"
  fi
  local route="" status="ok" rc=0
  if [[ -s "$OUT_DIR/step7_box_b_projection.json" ]]; then
    route="$(python3 - "$OUT_DIR/step7_box_b_projection.json" <<'PY'
import json, sys
try: print(json.load(open(sys.argv[1], encoding="utf-8"))["decision"]["route"])
except Exception: print("")
PY
)"
  fi
  local base_rc=0 base_log="$OUT_DIR/phase0_baseline.log"
  : > "$base_log"
  python3 "$REPO_ROOT/scripts/box_a/make_phase0_baseline.py" --out "$OUT_DIR/phase0_baseline.json" >>"$base_log" 2>&1 || base_rc=$?
  require_file "$base_log" "$OUT_DIR/phase0_baseline.json" || base_rc=1
  if [[ $base_rc -eq 0 ]]; then
    upload_as "$OUT_DIR/phase0_baseline.json" "s18/leg/box_a/phase0_baseline.json" || base_rc=1
  fi
  if [[ $chk_rc -ne 0 ]]; then
    status="failed"; rc=1
    log "warm-start check failed (rc=$chk_rc): this is an ERROR, not a silent scratch decision; STOP and inspect" | tee -a "$logf"
  elif [[ $proj_rc -ne 0 || -z "$route" || $base_rc -ne 0 ]]; then
    status="failed"; rc=1
    [[ $base_rc -ne 0 ]] && log "phase0 baseline generation/upload failed (rc=$base_rc)" | tee -a "$logf"
  elif [[ "$route" == "scratch" ]]; then
    status="needs_approval"; rc=1
    log "projection route=scratch: STOP and request a coordinator top-up row before creating Box B" | tee -a "$logf"
  fi
  write_result 7 step7_projection_result "$status" "$rc" 0 "$logf" \
    "$OUT_DIR/step7_box_b_projection.json" "$OUT_DIR/step7_box_b_projection.md" "$OUT_DIR/step7_warm_start_check.json" "$OUT_DIR/phase0_baseline.json" "$logf"
  return $rc
}

declare -a STEPS=(1 2 3 6 3b 3c 4 5 7)
FAILS=0
for s in "${STEPS[@]}"; do
  ELAPSED_MIN=$(( ( $(date +%s) - BOX_START_EPOCH ) / 60 ))
  if (( ELAPSED_MIN >= STOP_AT_MINUTES )); then
    log "STOP: elapsed ${ELAPSED_MIN} min >= 80% of cap (${STOP_AT_MINUTES} min); not starting step $s"
    FAILS=$((FAILS + 1))
    break
  fi
  STEP_START="$(date +%s)"
  case "$s" in
    1) step1; rc=$? ;;
    2) step2; rc=$? ;;
    3) step3; rc=$? ;;
    3b) step3b; rc=$? ;;
    3c) step3c; rc=$? ;;
    4) step4; rc=$? ;;
    5) step5; rc=$? ;;
    6) step6; rc=$? ;;
    7) step7; rc=$? ;;
  esac
  log "step $s finished rc=$rc"
  if [[ $rc -ne 0 ]]; then FAILS=$((FAILS + 1)); fi
done
log "done: $FAILS failed step(s); results under $OUT_DIR; uploaded small files to s18/leg/box_a/"
exit "$(( FAILS > 0 ? 1 : 0 ))"
