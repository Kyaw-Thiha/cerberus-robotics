#!/usr/bin/env bash
# Session 13 detached queue, run ON the scene VM under nohup/tmux. The laptop is only needed to start it.
#
#   nohup scripts/host/s14_queue.sh --vm-id 12345 > ~/queue.log 2>&1 &
#
# It runs the jobs in order inside the Isaac container, uploads after EVERY job, mirrors $DATA/s14 to R2 every 10
# minutes in the background, and writes a status file a laptop can read. A job that already has a done marker is
# skipped, so a re-run resumes instead of repeating GPU work.
#
# The dead-man (rule 2/4) does NOT watch the laptop's heartbeat: the laptop being away must not end the run. When the
# VM reaches DEAD_HOURS (default 5.5 h) it uploads $DATA/s14 (rclone, --max-transfer 3G) and then deletes this VM
# through the Hyperstack API -- unless the queue is still running a job, in which case it waits for it.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DATA="${DATA:-$HOME/cerberus-data}"
OUT="${OUT:-$DATA/s14}"
QUEUE="${QUEUE:-$OUT/queue}"
VM_ID=""
DEAD_HOURS="${DEAD_HOURS:-5.4}"
DRY_RUN="${DRY_RUN:-0}"
JOBS="${JOBS:-prep probe routes tour:adapted compose gate:02_adapted_chase_map gate:03_adapted_chase_lidar}"
mkdir -p "$QUEUE"
STATUS="$QUEUE/status.jsonl"
say() { echo "[s14-queue $(date -u +%FT%TZ)] $*"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --vm-id) VM_ID="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --hours) DEAD_HOURS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) say "unknown argument $1"; exit 2 ;;
    esac
done

# one queue per VM: a second start is a resume request, not a second pipeline
exec 9>"$QUEUE/lock"
if ! flock -n 9; then say "another queue process holds the lock; this start is a no-op"; exit 0; fi

record() { python3 - "$STATUS" "$@" <<'PYREC'
import json, sys, time
path, job, state = sys.argv[1], sys.argv[2], sys.argv[3]
row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": job, "state": state}
with open(path, "a") as fh:
    fh.write(json.dumps(row) + "\n")
print(row)
PYREC
}

sync_out() {  # sync_out [extra rclone args...]
    [[ -d "$OUT" ]] || return 0
    if [[ $DRY_RUN == "1" ]]; then say "DRY_RUN: would rclone copy $OUT -> s14/a/data"; return 0; fi
    # the queue's own status/log files are written while rclone reads them (and R2 answers 501 for that copy), so
    # they stay local; every run artifact under $OUT is mirrored
    REPO="$REPO" bash "$REPO/scripts/host/s14_r2.sh" "$OUT" "data" --exclude 'queue/**' "$@" \
        >>"$QUEUE/sync.log" 2>&1 \
        && say "synced $OUT to R2 s14/a/data" || say "sync failed (see $QUEUE/sync.log)"
}

# background mirror every 10 minutes (rule 2)
mirror_loop() {
    exec 9>&-   # never hold the queue lock in a long-lived child
    while true; do
        sleep 600
        sync_out
    done
}
mirror_loop &
MIRROR_PID=$!

deadman_loop() {
    exec 9>&-
    local started; started="$(date +%s)"
    while true; do
        sleep 60
        local age_s=$(( $(date +%s) - started ))
        if python3 -c "import sys; sys.exit(0 if $age_s > float('$DEAD_HOURS')*3600 else 1)"; then
            say "DEAD-MAN: VM age $(( age_s / 60 )) min > ${DEAD_HOURS} h"
            if [[ -f "$QUEUE/current" ]]; then say "DEAD-MAN: a job is still running ($(cat "$QUEUE/current")); waiting"; continue; fi
            sync_out
            if [[ $DRY_RUN == "1" ]]; then say "DRY_RUN: would delete VM ${VM_ID:-unknown} after the copy"; exit 0; fi
            if [[ -n "$VM_ID" ]]; then
                set -a
                # shellcheck disable=SC1090
                source "$REPO/.env" >/dev/null 2>&1
                set +a
                code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE \
                    -H "api_key: ${HYPERSTACK_API_KEY:-}" \
                    "https://infrahub-api.nexgencloud.com/v1/core/virtual-machines/${VM_ID}")
                say "DEAD-MAN: delete returned HTTP $code"
            fi
            exit 0
        fi
    done
}
deadman_loop &
DEADMAN_PID=$!
trap 'kill $MIRROR_PID $DEADMAN_PID 2>/dev/null || true' EXIT

run_job() {  # run_job <job spec>
    local spec="$1" marker="$QUEUE/done_$(echo "$1" | tr ': /' '___').txt"
    if [[ -f "$marker" ]]; then say "skip $spec (done)"; return 0; fi
    echo "$spec" > "$QUEUE/current"
    record "$spec" started
    local rc=0
    # compose / gate / rawgate need ffmpeg+ffprobe+PIL, which the Isaac image does NOT ship and cannot install (no
    # apt in the container). They run on the HOST with a small venv, against the same $OUT tree.
    HOSTPY="${COMPOSE_PY:-$HOME/.venvs/s14compose/bin/python}"
    case "$spec" in
        compose|gate:*|rawgate:*)
            local py_flag=()
            [[ -x "$HOSTPY" ]] && py_flag=(PY="$HOSTPY" ISAAC_PY="$HOSTPY")
            local job_args=("$spec")
            [[ "$spec" == gate:* ]] && job_args=(gate "${spec#gate:}")
            [[ "$spec" == rawgate:* ]] && job_args=(rawgate "${spec#rawgate:}")
            timeout 1800 env REPO="$HOME/cerberus-robotics" DATA="$DATA" OUT="$OUT" FFMPEG=/usr/bin/ffmpeg \
                PYTHONPATH="$HOME/cerberus-robotics" \
                SCENE_DIR="$DATA/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd" "${py_flag[@]}" \
                bash "$REPO/scripts/host/s14_jobs.sh" "${job_args[@]}" || rc=$?
            ;;
        prep|probe|floor_ab|limiter|parity|slam06|pickplace|routes|sweep|ppo_diag)
            timeout 5400 bash "$REPO/scripts/host/vm_container.sh" \
                "cd /workspace/cerberus && bash scripts/host/s14_jobs.sh $spec" || rc=$?
            ;;
        tour:*) timeout 5400 bash "$REPO/scripts/host/vm_container.sh" \
                "cd /workspace/cerberus && bash scripts/host/s14_jobs.sh tour ${spec#tour:}" || rc=$? ;;
        gate_host_removed:) : ;;
        *) say "unknown job $spec"; rc=2 ;;
    esac
    rm -f "$QUEUE/current"
    # the container runs as root: its files are 600/root and neither rclone nor rsync as ubuntu could read them
    sudo -n chown -R ubuntu:ubuntu "$OUT" 2>/dev/null || true
    if [[ $rc -eq 0 ]]; then
        echo "$(date -u +%FT%TZ) rc=0" > "$marker"
        record "$spec" done
    else
        echo "$(date -u +%FT%TZ) rc=$rc" > "$QUEUE/failed_$spec.txt"
        record "$spec" "failed rc=$rc"
    fi
    sync_out
    return $rc
}

sudo -n chown -R ubuntu:ubuntu "$OUT" 2>/dev/null || true
say "queue start on $(hostname), vm id ${VM_ID:-unknown}; jobs: $JOBS"
for job in $JOBS; do
    run_job "$job" || say "continuing after a failed job: $job"
done
say "queue finished"
record ALL finished
sync_out
