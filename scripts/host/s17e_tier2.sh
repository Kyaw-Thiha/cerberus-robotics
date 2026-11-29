#!/usr/bin/env bash
# Session 17 track E: Tier 2 (lighting + smoke) on a shortlist, one scene at a time, inside the Isaac container.
#
#   nohup bash scripts/host/s17e_tier2.sh > ~/s17e_tier2.log 2>&1 &
#
# Tier 1 must already have run for the scene (the Tier-2 stages read the compiled grid and the render layer). Each scene
# is bounded: a stuck Kit launch does not own the VM.
set -uo pipefail
REPO="${REPO:-$HOME/cerberus-robotics}"
OUT="${OUT:-$HOME/cerberus-data/s17e}"
LIMIT="${LIMIT:-600}"
# The smallest complete homes first: a Kit launch + a 200-step stand + a still costs minutes on a large scene, and the
# smoke result is about the PACKAGE being drivable, not about the biggest scene.
SCENES="${SCENES:-MVUCSQAKTKJ5EAABAAAAACI8_usd:home MWAX5JYKTKJZ2AABAAAAABI8_usd:home MVUCSQAKTKJ5EAABAAAAAEI8_usd:home}"
cd "$REPO" || exit 1
say() { echo "[s17e-tier2 $(date -u +%FT%TZ)] $*"; }

for entry in $SCENES; do
    scene="${entry%%:*}"
    category="${entry##*:}"
    for stage in lighting smoke; do
        say "=== $scene $stage"
        # -k: Kit ignores TERM; without a hard kill the batch waits on a container that will never exit (measured).
        timeout -k 30 "$LIMIT" bash scripts/host/vm_container.sh "cd /workspace/cerberus && export CERBERUS_ON_POD=1 \
            CERBERUS_SKIP_MDL_PATH=1 CERBERUS_STARTUP_WINDOW_S=1500 \
            CERBERUS_COMPILED_DIR=/workspace/cerberus-data/s17e/compiled && \
            /workspace/isaaclab/isaaclab.sh -p -m common.cerberus_worlds.compiler.cli compile grscenes:$scene --category $category \
            --tier 2 --only $stage --force $stage --scenes-root /workspace/cerberus-data/scenes \
            --compiled /workspace/cerberus-data/s17e/compiled" > "$OUT/tier2_${scene}_${stage}.log" 2>&1
        rc=$?
        say "$scene $stage rc=$rc"
        grep -E "\[${scene}\] .*(ok|failed|BUDGET|skipped|lighting:|smoke:)" "$OUT/tier2_${scene}_${stage}.log" | tail -4
        if [[ $rc -eq 124 || $rc -eq 137 ]]; then
            say "$scene $stage hit the ${LIMIT}s limit; killing its container"
        fi
        sudo docker ps -q | xargs -r sudo docker kill >/dev/null 2>&1
        sleep 5
    done
done
say "TIER2_DONE"
