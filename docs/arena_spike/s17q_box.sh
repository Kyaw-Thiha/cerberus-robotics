#!/usr/bin/env bash
# Host-side runner for the Track Q W2 spike. Runs ON THE VM (not the laptop, not inside the container):
# every step goes through scripts/host/vm_container.sh, so the GPU image, the mounts and the persisted Warp
# cache are the ones the repo's host scripts set up.
#
#   bash docs/arena_spike/s17q_box.sh [step ...]
#   steps: env arena kitchen control draft record diagnose annotate generate lerobot teardown
#   default order: env arena kitchen control draft record   (record is the go/no-go; the rest needs it to pass)
#
# The W2 brief's stop rule is encoded here: if `record` fails, run `diagnose` and stop. No Option C switch.
set -uo pipefail
REPO="${REPO:-$HOME/cerberus-robotics}"
cd "$REPO" || { echo "no repo at $REPO" >&2; exit 2; }
LOG="${LOG:-$HOME/cerberus-data/s17/q}"
mkdir -p "$LOG"
CONTAINER=(scripts/host/vm_container.sh)
say() { echo "[box $(date -u +%H:%M:%S)] $*" | tee -a "$LOG/session.log"; }

# R2 access uses a SCOPED rclone config mounted into the container; the repo .env is never copied to a VM.
run_container() {  # run one spike step inside the image
  local step="$1"
  : "${RCLONE_CONFIG:?s17q_box: set RCLONE_CONFIG to the scoped rclone config path}"
  : "${Q3_R2_TARGET:?s17q_box: set Q3_R2_TARGET=CR2:<bucket>/s17/q3}"
  export RCLONE_CONFIG Q3_R2_TARGET
  export R2_REMOTE="${Q3_R2_TARGET}"
  timeout --signal=KILL "${STEP_TIMEOUT:-5400}" "${CONTAINER[@]}" \
    "export R2_REMOTE='$R2_REMOTE' PICK_KIND='${PICK_KIND:-box}' PICK_BOX_SIZE_M='${PICK_BOX_SIZE_M:-0.05}' PICK_OBJECT='${PICK_OBJECT:-sweet_potato}' CAPTURE='${CAPTURE:-1}' \
       RCLONE_CONFIG Q3_R2_TARGET \
       LW_API_ENDPOINT='${LW_API_ENDPOINT:-https://api-dev.lightwheel.net}'; \
     bash docs/arena_spike/spike_w2_commands.sh $step" 2>&1 | tee -a "$LOG/$step.log"
  return "${PIPESTATUS[0]}"
}

step_env()     { say "env";     run_container env; }
step_arena()   { say "arena";   run_container arena; }
step_kitchen() { say "kitchen"; STEP_TIMEOUT=1800 run_container kitchen; }
step_control() { say "control"; STEP_TIMEOUT=2400 run_container control; }
step_draft()   { say "draft";   STEP_TIMEOUT=2400 run_container draft; }
step_record()  {  # optional arg: box | sdk
  local kind="${1:-box}"
  say "record pick_kind=$kind (time-boxed 60 min inside the step)"
  PICK_KIND="$kind" STEP_TIMEOUT=4200 run_container record
  local rc=$?
  say "record pick_kind=$kind rc=$rc"
  return $rc
}
step_diagnose() {
  say "diagnose: gather the two hypotheses' evidence (no new spend beyond this)"
  # IK tracking error, grasp pose, mount height/yaw, gripper closing are all in record.json's per-attempt
  # `diagnostics` block. Pull them into one summary so the report does not depend on reading JSON by hand.
  # (no credentials needed: this step only reads the local record.json)
  "${CONTAINER[@]}" "python3 - <<'PY'
import json, pathlib
p = pathlib.Path('/workspace/cerberus-data/s17/q/record.json')
if not p.exists():
    print('no record.json')
    raise SystemExit(1)
r = json.loads(p.read_text())
att = r.get('progress', {}).get('attempts', [])
print('attempts', len(att))
from collections import Counter
print('statuses', dict(Counter(a.get('status') for a in att)))
for a in att[:8]:
    d = a.get('diagnostics') or {}
    print(a['index'], a.get('status'), 'phase', a.get('phase'), 'steps', a.get('steps'),
          'reason', str(a.get('failure_reason'))[:120])
    print('   diag', json.dumps(d)[:600])
PY" 2>&1 | tee -a "$LOG/diagnose.log"
}
step_annotate() { say "annotate"; STEP_TIMEOUT=3600 run_container annotate; }
step_generate() { say "generate"; STEP_TIMEOUT=7200 run_container generate; }
step_lerobot()  { say "lerobot";  STEP_TIMEOUT=3600 run_container lerobot; }
step_teardown() { say "teardown"; STEP_TIMEOUT=1800 run_container teardown; }

main() {
  local steps=("$@")
  if [[ ${#steps[@]} -eq 0 ]]; then
    say "start default sequence"
    for s in env arena kitchen control draft; do "step_$s" || { say "$s failed"; exit 1; }; done
    if step_record box; then
      say "record PASSED (box): annotate, generate, lerobot next"
      step_annotate && step_generate && step_lerobot
    elif step_record sdk; then
      say "record PASSED on the second object (sdk sweet potato): annotate, generate, lerobot next"
      step_annotate && step_generate && step_lerobot
    else
      say "record FAILED on both objects: per the brief, stop steps 8-10 and diagnose"
      step_diagnose
      exit 3
    fi
    exit 0
  fi
  for s in "${steps[@]}"; do
    say "=== $s ==="
    if [[ "$s" == record:* ]]; then "step_record" "${s#record:}" || say "$s returned nonzero"
    else "step_$s" || say "$s returned nonzero"; fi
  done
}
main "$@"
