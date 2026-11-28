#!/usr/bin/env bash
# Session 15 rule 1: prove EVERY job type produces its files BEFORE a long run is queued.
#
#   scripts/host/s15_smoke.sh [job ...]        (default: prep render sweep ppo_diag pickplace tour)
#
# All job types share ONE output root ($DATA/s15/smoke) exactly the way the real queue shares $DATA/s15: prep writes
# the footprint and materials the render and the tours read, and every job keeps its own subdirectory/log. Each type is
# run for 30-60 s of work, and the check is the files it must leave behind -- not its exit code (Isaac's
# SimulationApp exits 0 whatever happened). A job that leaves a missing or empty artifact is a FAILURE: the log tail is
# printed and this script exits non-zero, so the cause is fixed before any long run. Sizes are printed for each file.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
DATA="${DATA:-$HOME/cerberus-data}"
ROOT="${ROOT:-$DATA/s15/smoke}"
LOG_DIR="${LOG_DIR:-$DATA/s15/queue/logs}"
TIMEOUT_S="${SMOKE_TIMEOUT_S:-1800}"
JOBS="${*:-prep render sweep ppo_diag pickplace tour}"
mkdir -p "$ROOT" "$LOG_DIR"
say() { echo "[s15-smoke $(date -u +%H:%M:%S)] $*"; }

run_in_container() {  # run_in_container <log> <extra-env> <jobs.sh args...>
    local log="$1" extra="$2"; shift 2
    local cout="/workspace/cerberus-data${ROOT#"$DATA"}"
    say "container: OUT=$cout $extra s14_jobs.sh $*"
    timeout "$TIMEOUT_S" bash "$REPO/scripts/host/vm_container.sh" \
        "cd /workspace/cerberus && OUT=$cout $extra bash scripts/host/s14_jobs.sh $*" 2>&1 | tee "$log"
    return "${PIPESTATUS[0]}"
}

check() {  # check <label> <path...>   -- every path must exist and be non-empty
    local label="$1"; shift
    local missing=0 p size
    for p in "$@"; do
        if [[ ! -s "$p" ]]; then
            say "MISSING/EMPTY $label: $p"
            missing=$((missing + 1))
        else
            size="$(stat -c %s "$p")"
            say "ok $label: $p ($size bytes)"
        fi
    done
    return $((missing > 0 ? 1 : 0))
}

check_any() {  # check_any <label> <path...>  -- at least one non-empty path
    local label="$1"; shift
    local p
    for p in "$@"; do
        if [[ -s "$p" ]]; then
            say "ok $label: $p ($(stat -c %s "$p") bytes)"
            return 0
        fi
    done
    say "MISSING/EMPTY $label: none of $*"
    return 1
}

FAILED=0
for job in $JOBS; do
    log="$LOG_DIR/smoke_$job.log"
    rc=0
    case "$job" in
        prep)
            say "prep: materials, doors, occupancy, proxies, footprint"
            run_in_container "$log" "" prep || rc=$?
            check prep "$ROOT/materials.json" "$ROOT/footprint.json" || rc=1
            ;;
        render)
            say "render: Kit launch probe + a 4 s house clip + the frame check (the render gate)"
            run_in_container "$log" "ROUTE_SMOKE=/workspace/cerberus-data/s15/route_r1.json" probe || rc=$?
            check render "$ROOT/probe/probe.mp4" "$ROOT/probe/probe_still.json" || rc=1
            ;;
        sweep)
            say "sweep: one policy, one speed, one seed, 3 s steps (the command-speed sweep)"
            run_in_container "$log" \
                "SWEEP_POLICIES=adapted SWEEP_SPEEDS=0.5 SWEEP_SEEDS=0 SWEEP_SECONDS=3" sweep || rc=$?
            check sweep "$ROOT/sweep_adapted/sweep.json" || rc=1
            check_any sweep_npz "$ROOT"/sweep_adapted/*.npz || rc=1
            ;;
        ppo_diag)
            say "ppo_diag: one mode, 20 steps (the closed-loop dump)"
            run_in_container "$log" "PPO_STEPS=20 PPO_MODES=dump" ppo_diag || rc=$?
            check ppo_diag "$ROOT/ppo_diag/dump.json" || rc=1
            ;;
        pickplace)
            say "pickplace: a 3 s grasp attempt (headless, camera on)"
            run_in_container "$log" "PICK_SECONDS=3" pickplace || rc=$?
            check pickplace "$ROOT/10_pick_and_place_in_house.mp4" || rc=1
            ;;
        tour)
            say "tour: a 12 s physics tour with the chase render (the tour + render path)"
            run_in_container "$log" \
                "TOUR_SMOKE_MAX_S=12 ROUTE_SMOKE=/workspace/cerberus-data/s15/route_r1.json" tour smoke || rc=$?
            check tour "$ROOT/tour_smoke/tour_smoke.mp4" "$ROOT/tour_smoke/tour.npz" \
                "$ROOT/tour_smoke/tour_smoke.json" || rc=1
            ;;
        *)
            say "unknown job type $job"; rc=2 ;;
    esac
    if [[ $rc -ne 0 ]]; then
        FAILED=$((FAILED + 1))
        say "FAILED $job (rc=$rc); last 40 log lines:"
        tail -40 "$log" 2>/dev/null || true
    else
        say "PASSED $job"
    fi
done
sudo -n chown -R ubuntu:ubuntu "$ROOT" 2>/dev/null || true
if [[ $FAILED -gt 0 ]]; then
    say "$FAILED job type(s) failed; fix the cause before queueing the long runs"
    exit 1
fi
say "all smoke tests passed; artifacts under $ROOT"
