#!/usr/bin/env bash
# Session 15 detached queue, run ON the scene VM under nohup/tmux. The laptop only needs to start it and read status.
#
#   nohup scripts/host/s15_queue.sh --vm-id 12345 > ~/queue.log 2>&1 &
#
# Differences from session 14 (which lost three job outputs to an empty-directory failure nobody could read):
#   * every job writes its own stdout+stderr to queue/logs/<job>.log, so a failure has a cause on disk;
#   * a job is DONE only when its expected artifacts exist and are non-empty -- Isaac exits 0 whatever happened, and
#     "an empty output directory" is a FAILURE, never a pass (rule 1);
#   * the verdict line prints every artifact with its size, so a smoke test and a real run read the same way.
# It still uploads after every job, mirrors $DATA/s15 to R2 every 10 minutes, and arms a dead-man that copies then
# deletes this VM at DEAD_HOURS.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DATA="${DATA:-$HOME/cerberus-data}"
OUT="${OUT:-$DATA/s15}"
QUEUE="${QUEUE:-$OUT/queue}"
LOGS="$QUEUE/logs"
VM_ID=""
DEAD_HOURS="${DEAD_HOURS:-5.4}"
DRY_RUN="${DRY_RUN:-0}"
JOBS="${JOBS:-smokepath sweep ppo_diag pickplace routes tour:r1 tour:r2 tour:r3 compose gate:02_adapted_chase_map gate:03_adapted_chase_lidar}"
mkdir -p "$QUEUE" "$LOGS"
STATUS="$QUEUE/status.jsonl"
say() { echo "[s15-queue $(date -u +%FT%TZ)] $*"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --vm-id) VM_ID="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --hours) DEAD_HOURS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) say "unknown argument $1"; exit 2 ;;
    esac
done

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

sync_out() {
    [[ -d "$OUT" ]] || return 0
    if [[ $DRY_RUN == "1" ]]; then say "DRY_RUN: would copy $OUT -> R2 s15/a/data"; return 0; fi
    S14_PREFIX="${S15_PREFIX:-s15/a}" REPO="$REPO" bash "$REPO/scripts/host/s14_r2.sh" "$OUT" data --exclude 'queue/**' \
        >>"$QUEUE/sync.log" 2>&1 && say "synced $OUT to R2 ${S15_PREFIX:-s15/a}/data" \
        || say "sync failed (see $QUEUE/sync.log)"
}

mirror_loop() {
    exec 9>&-
    while true; do sleep 600; sync_out; done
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
            if [[ $DRY_RUN == "1" ]]; then say "DRY_RUN: would delete VM ${VM_ID:-unknown}"; exit 0; fi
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

# ---- what a finished job must have left behind ---------------------------------------------------------------
expect_for() {  # expect_for <job>  -> newline-separated paths
    case "$1" in
        prep) printf '%s\n' "$OUT/materials.json" "$OUT/footprint.json" ;;
        smokepath) printf '%s\n' "$OUT/smoke/adapted/smoke.json" "$OUT/smoke/ppo/smoke.json" \
                    "$OUT/smoke/flat/smoke.json" ;;
        colliders) printf '%s\n' "$OUT/wall_colliders.json" "$OUT/collider_audit.json" ;;
        probe) printf '%s\n' "$OUT/probe/probe.mp4" "$OUT/probe/probe_still.json" ;;
        routes) printf '%s\n' "$OUT/route_r1.json" "$OUT/route_r2.json" "$OUT/route_r3.json" \
                    "$OUT/route_r4.json" "$OUT/route_r5.json" ;;
        tour:*)
            local k="${1#tour:}"
            printf '%s\n' "$OUT/tour_$k/tour_$k.mp4" "$OUT/tour_$k/tour.npz" "$OUT/tour_$k/tour_$k.json" ;;
        sweep) printf '%s\n' "$OUT/sweep_adapted/sweep.json" "$OUT/sweep_released/sweep.json" \
                    "$OUT/sweep_slow/sweep.json" ;;
        rot) printf '%s\n' "$OUT/rot/adapted/rotation_adapted.json" "$OUT/rot/released/rotation_released.json" \
                    "$OUT/rot/slow/rotation_slow.json" ;;
        push) printf '%s\n' "$OUT/push/push.json" "$OUT/push/push.npz" ;;
        pickplace_n) printf '%s\n' "$OUT/pickplace/success.json" ;;
        slam_both) printf '%s\n' "$OUT/slam/slam_both.json" ;;
        clips_s16) printf '%s\n' "$OUT/08_dollhouse_cutaway.mp4" ;;
        penlink) printf '%s\n' "$OUT/tour_s16/link_penetration.json" "$OUT/tour_s16/link_penetration.md" ;;
        ppo_diag) printf '%s\n' "$OUT/ppo_diag/dump.json" ;;
        pickplace) printf '%s\n' "$OUT/10_pick_and_place_in_house.mp4" ;;
        compose:r1) printf '%s\n' "$OUT/02_route_r1_chase_map.mp4" "$OUT/03_route_r1_chase_lidar.mp4" ;;
        compose:r2) printf '%s\n' "$OUT/04_route_r2_chase_map.mp4" "$OUT/05_route_r2_chase_lidar.mp4" ;;
        compose:r3) printf '%s\n' "$OUT/07_route_r3_chase_map.mp4" ;;
        compose) printf '%s\n' "$OUT/02_adapted_chase_map.mp4" "$OUT/03_adapted_chase_lidar.mp4" ;;
        gate:*) printf '%s\n' "$OUT/${1#gate:}.qa.json" ;;
        rawgate:*) printf '%s\n' "$OUT/${1#rawgate:}/gate.json" ;;
        slam06|slam06:*) printf '%s\n' "$OUT/06_slam_map_building.mp4" ;;
        hero) printf '%s\n' "$OUT/00_title_hero.mp4" ;;
        parity) printf '%s\n' "$OUT/obs_parity.json" ;;
        *) printf '' ;;
    esac
}

verify() {  # verify <job>  -> rc 0 only when every expected artifact exists and is non-empty
    local job="$1" p missing=0
    while IFS= read -r p; do
        [[ -n "$p" ]] || continue
        if [[ -s "$p" ]]; then
            say "artifact $(stat -c %s "$p") bytes  $p"
        else
            say "MISSING/EMPTY artifact: $p"
            missing=$((missing + 1))
        fi
    done < <(expect_for "$job")
    return $((missing > 0 ? 1 : 0))
}

run_job() {
    local spec="$1" safe marker log
    safe="$(echo "$spec" | tr ': /' '___')"
    marker="$QUEUE/done_$safe.txt"
    log="$LOGS/$safe.log"
    if [[ -f "$marker" ]]; then say "skip $spec (done)"; return 0; fi
    echo "$spec" > "$QUEUE/current"
    record "$spec" started
    local rc=0
    HOSTPY="${COMPOSE_PY:-$HOME/.venvs/s14compose/bin/python}"
    local cout="/workspace/cerberus-data${OUT#"$DATA"}"
    # per-job environment: which route is composed, where the slow policy runs, which tour feeds the SLAM panel
    local extra=""
    case "$spec" in
        compose:*) extra="COMPOSE_KIND=${spec#compose:}" ;;
        # the slow policy is a METRIC comparison (rule 3), not a film chapter: no video, so it costs a few minutes
        tour:slow) extra="NO_VIDEO=1 ROUTE_SLOW=$cout/route_r1.json SLOW_MAX_S=120" ;;
        hero) extra="ROUTE_HERO=$cout/route_hero.json" ;;
        # the sweep is ~0.2x real time on this host, so two seeds x 6 s per cell instead of three x 20 s (NOTES.md
        # says how the sweep was run)
        sweep) extra="SWEEP_SEEDS=0,1 SWEEP_SECONDS=6" ;;
    esac
    case "$spec" in
        compose|compose:*|gate:*|rawgate:*|slam06|slam06:*|slam_both)
            local py_flag=()
            [[ -x "$HOSTPY" ]] && py_flag=(PY="$HOSTPY" ISAAC_PY="$HOSTPY")
            local job_args=("$spec") kind_env=()
            [[ "$spec" == compose:* ]] && job_args=(compose) && kind_env=(COMPOSE_KIND="${spec#compose:}")
            [[ "$spec" == gate:* ]] && job_args=(gate "${spec#gate:}")
            [[ "$spec" == rawgate:* ]] && job_args=(rawgate "${spec#rawgate:}")
            [[ "$spec" == slam06* ]] && job_args=(slam06)
            [[ "$spec" == slam_both ]] && job_args=(slam_both)
            # slam06 is CPU-only (the SLAM venv + ffmpeg live on the host): point it at the route's own recording
            [[ "$spec" == slam06:* ]] && kind_env=(SLAM_TOUR="$OUT/tour_${spec#slam06:}")
            timeout 2400 env REPO="$HOME/cerberus-robotics" DATA="$DATA" OUT="$OUT" FFMPEG=/usr/bin/ffmpeg \
                PYTHONPATH="$HOME/cerberus-robotics" "${kind_env[@]}" \
                SCENE_DIR="$DATA/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd" "${py_flag[@]}" \
                bash "$REPO/scripts/host/s14_jobs.sh" "${job_args[@]}" 2>&1 | tee -a "$log"
            rc=${PIPESTATUS[0]}
            ;;
        prep|colliders|penlink|clips_s16|probe|floor_ab|limiter|parity|pickplace|pickplace_n|routes|sweep|rot|push|ppo_diag|hero)
            local mode="${spec%%:*}"
            # session 16: the container does NOT inherit the host's exports, so the knobs this run sets (route files,
            # time caps, sweep/rotation grids) have to be forwarded or the job silently uses the defaults
            local passthru=""
            for name in $(compgen -e | grep -E '^(ROUTE_|TOUR_|LOOP_|SWEEP_|ROT_|LONG_|S16_|PENLINK_|SLAM_|PICK_|PPO_|VIDEO_|MAX_VX_|CAP_|HULL_|CROSS_|DEAD_)'); do
                passthru+=" $name=$(printf '%q' "${!name}")"
            done
            timeout 7200 bash "$REPO/scripts/host/vm_container.sh" \
                "cd /workspace/cerberus && OUT=$cout $extra $passthru bash scripts/host/s14_jobs.sh $mode" 2>&1 | tee -a "$log"
            rc=${PIPESTATUS[0]}
            ;;
        tour:*)
            local passthru=""
            for name in $(compgen -e | grep -E '^(ROUTE_|TOUR_|LOOP_|LONG_|S16_|VIDEO_|MAX_VX_|CAP_|HULL_|CROSS_)'); do
                passthru+=" $name=$(printf '%q' "${!name}")"
            done
            timeout 7200 bash "$REPO/scripts/host/vm_container.sh" \
                "cd /workspace/cerberus && OUT=$cout $extra $passthru bash scripts/host/s14_jobs.sh tour ${spec#tour:}" 2>&1 | tee -a "$log"
            rc=${PIPESTATUS[0]}
            ;;
        *) say "unknown job $spec"; rc=2 ;;
    esac
    rm -f "$QUEUE/current"
    sudo -n chown -R ubuntu:ubuntu "$OUT" 2>/dev/null || true
    # an exit code is not the verdict: a job that leaves no files FAILED, whatever Isaac returned (rule 1)
    if ! verify "$spec"; then
        [[ $rc -eq 0 ]] && rc=97
    fi
    if [[ $rc -eq 0 ]]; then
        echo "$(date -u +%FT%TZ) rc=0" > "$marker"
        record "$spec" done
    else
        echo "$(date -u +%FT%TZ) rc=$rc" > "$QUEUE/failed_$safe.txt"
        record "$spec" "failed rc=$rc"
        say "FAILED $spec (rc=$rc); last 30 log lines:"
        tail -30 "$log" 2>/dev/null || true
    fi
    sync_out
    return $rc
}

# compose/gate run on the HOST (the Isaac image has no ffmpeg); their panel renderer needs numpy + Pillow
ensure_host_venv() {
    local venv="${COMPOSE_PY:-$HOME/.venvs/s14compose}"
    local py="$venv/bin/python"
    [[ -x "$py" ]] || { say "creating the compose venv ($venv)"; python3 -m venv "$venv" >/dev/null 2>&1 || true; }
    "$py" -c 'import numpy, PIL' >/dev/null 2>&1 || {
        say "installing numpy + Pillow into the compose venv"
        "$venv/bin/pip" install --quiet --upgrade pip >/dev/null 2>&1 || true
        "$venv/bin/pip" install --quiet numpy pillow >/dev/null 2>&1 || say "compose venv install failed (compose will use system python)"
    }
}
ensure_host_venv

sudo -n chown -R ubuntu:ubuntu "$OUT" 2>/dev/null || true
say "queue start on $(hostname), vm id ${VM_ID:-unknown}; jobs: $JOBS"
for job in $JOBS; do
    run_job "$job" || say "continuing after a failed job: $job"
done
say "queue finished"
record ALL finished
sync_out
