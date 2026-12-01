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
# Env: REPO (default ~/cerberus-robotics), OUT (default ~/cerberus-data/s17/diag), MEM_EVERY_S (default 5),
#      OPENBLAS_NUM_THREADS / OMP_NUM_THREADS / MKL_NUM_THREADS (default 1).
#
# The single-threaded BLAS default is a measured mitigation, not a proof: a 6-vs-6 A/B on the scene host gave 2
# pre-startup segfaults with the default thread pools and 0 with single-threaded BLAS (p=0.17 per launch, so n=6 cannot
# separate "fixed" from "luck"). The crash is Kit's platform-info plugin forking while OpenBLAS's atfork handler tries
# to tear down a thread pool that does not exist in the child; with one thread there is no pool to tear down. The
# variables have to be set INSIDE the container command - vm_container.sh only forwards the -e list it declares, so
# exporting them on the host does nothing (that mistake cost this session five pick-and-place attempts).
set -uo pipefail
TAG="${1:?usage: diag_job.sh <tag> \"<container command>\"}"
shift
OUT="${OUT:-$HOME/cerberus-data/s17/diag}"
mkdir -p "$OUT"
cd "${REPO:-$HOME/cerberus-robotics}" || exit 2
# A crashed Kit can leave a container holding the GPU: the next job then dies with "CUDA-capable device(s) is/are busy
# or unavailable" (measured session 17). Clear leftovers and wait for the device to go idle before starting.
docker kill $(docker ps -q) >/dev/null 2>&1 || true
for _ in $(seq 1 30); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [[ -z "$used" || "$used" -lt 200 ]] && break
    sleep 4
done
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
# A killed Kit can leave `docker run` holding a dead container forever (measured: a crashed python left the entrypoint
# alive and the queue's wait never returned), so every job is time-bounded and the container is removed afterwards.
timeout --signal=KILL "${JOB_TIMEOUT_S:-2700}" \
    env PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 scripts/host/vm_container.sh \
    "PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} \
     OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} $*" > "$OUT/$TAG.log" 2>&1
RC=$?
docker kill $(docker ps -q) >/dev/null 2>&1 || true
kill $MON 2>/dev/null
wait $MON 2>/dev/null
echo "$RC" > "$OUT/$TAG.rc"
sudo -n dmesg -T > "$OUT/dmesg_after_$TAG.txt" 2>&1 || true
echo "[diag] $TAG exit=$RC log=$OUT/$TAG.log"
