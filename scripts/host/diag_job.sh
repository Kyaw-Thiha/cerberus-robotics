#!/usr/bin/env bash
# Run ONE job on the scene VM with the diagnosis that session 16 never had, and leave nothing to guess.
#
#   scripts/host/diag_job.sh <tag> "<container command>"      # on the VM; OUT=$HOME/cerberus-data/s17/diag
#
# What it records, all in $OUT:
#   <tag>.log      the job's stdout+stderr, unbuffered (PYTHONUNBUFFERED) with faulthandler on
#   <tag>.rc       the exit code (137 = killed, 139 = segfault, 124 = timeout; 0 with no artifact is a failure too)
#   dmesg_before_<tag>.txt / dmesg_after_<tag>.txt   the kernel log around the job (OOM kills live here)
#   mem_<tag>.txt  GPU memory and host RAM every 5 s, so "it ran out" is a measurement, not a guess
#
# Why this exists: a killed child and a healthy slow run leave the same log, and Isaac's `close()` exits 0 with an
# eaten traceback (see scripts/tests/test_app_close_guard.py). The exit code plus the kernel log plus a memory trace is
# the smallest set that separates "crashed", "killed" and "slow".
#
# Env: REPO (default ~/cerberus-robotics), OUT (default ~/cerberus-data/s17/diag), MEM_EVERY_S (default 5).
set -uo pipefail
TAG="${1:?usage: diag_job.sh <tag> \"<container command>\"}"
shift
OUT="${OUT:-$HOME/cerberus-data/s17/diag}"
mkdir -p "$OUT"
cd "${REPO:-$HOME/cerberus-robotics}" || exit 2
sudo -n dmesg -T > "$OUT/dmesg_before_$TAG.txt" 2>&1 || true
(
    while true; do
        echo "== $(date -u +%H:%M:%S)"
        nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null || echo "no-gpu"
        free -m | sed -n 2p
        sleep "${MEM_EVERY_S:-5}"
    done
) > "$OUT/mem_$TAG.txt" 2>&1 &
MON=$!
PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 scripts/host/vm_container.sh \
    "PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 $*" > "$OUT/$TAG.log" 2>&1
RC=$?
kill $MON 2>/dev/null
wait $MON 2>/dev/null
echo "$RC" > "$OUT/$TAG.rc"
sudo -n dmesg -T > "$OUT/dmesg_after_$TAG.txt" 2>&1 || true
echo "[diag] $TAG exit=$RC log=$OUT/$TAG.log"
