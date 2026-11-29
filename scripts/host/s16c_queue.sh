#!/usr/bin/env bash
# Session 16 track C queue: the session-15 queue machinery (one log per job, artifacts verified non-empty, R2 sync
# after every job, dead-man) with this track's output tree, job list and R2 prefix.
#
#   nohup scripts/host/s16c_queue.sh --vm-id 1189000 > ~/queue_s16c.log 2>&1 &
#
# OUT is a NEW directory for this run (never an earlier session's tree), and R2 uploads go under s16/c/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="${OUT:-$HOME/cerberus-data/s16out}"
JOBS="${JOBS:-prep colliders smoke s16 baseline rot sweep}"
export OUT S15_PREFIX="${S15_PREFIX:-s16/c}" DEAD_HOURS="${DEAD_HOURS:-6.2}"
# walls and door jambs get exact mesh colliders for every job of this run (item 3)
export S16_COLLIDERS="${S16_COLLIDERS:-1}"
mkdir -p "$OUT"
exec bash "$REPO/scripts/host/s15_queue.sh" --vm-id "${VM_ID:-}" --jobs "$JOBS" --hours "$DEAD_HOURS" "$@"
