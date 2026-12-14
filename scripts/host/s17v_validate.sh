#!/usr/bin/env bash
# Run E's validation script (scripts/host/s17e_gpu_validate.sh) once per scene and make its two side effects safe.
#
# Why one scene per invocation: E's script derives the first-frame timing from `grep -m1 "\[stills\] <camera> frame"`
# over an APPENDED log, so with several scenes in one run every scene after the first reports the first scene's number,
# and `pkg=$(ls -d ... | head -1)` can disagree with the precondition's newest-by-mtime choice. One scene per run makes
# both well defined (fresh log each time, one candidate package per scene).
#
# Why the restore: the A/B step rewrites lidar_proxy.usd in place (`purpose=default`) and never restores it, so a second
# run of the same package would validate a package that no longer ships the proxies as they were published. This script
# snapshots the package, runs, and restores the touched file.
#
# Usage (on the box, inside the host that runs docker):
#   scripts/host/s17v_validate.sh --compiled "$HOME/cerberus-data/scenes_compiled" --scenes A,B,C --out "$HOME/s17v/validate"
#
# Each scene gets: $OUT/<scene>/log.txt, summary.json (E's), e_rc.txt, guide/ and forced/ PNGs, and a restored package.
set -uo pipefail

COMPILED="${CERBERUS_COMPILED_DIR:-$HOME/cerberus-data/scenes_compiled}"
SCENES=""
OUT="$HOME/s17v/validate"
MINUTES="${CERBERUS_MINUTES:-15}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --compiled) COMPILED="$2"; shift 2 ;;
        --scenes) SCENES="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --minutes) MINUTES="$2"; shift 2 ;;
        *) echo "s17v_validate: unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "$SCENES" ]] || { echo "s17v_validate: --scenes is required" >&2; exit 2; }

REPO="${CERBERUS_HOST_REPO:-$HOME/cerberus-robotics}"
DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
mkdir -p "$OUT"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.txt"; }

for s in ${SCENES//,/ }; do
    dir="$OUT/$s"
    mkdir -p "$dir"
    pkg=$(ls -d "$COMPILED"/grscenes/"$s"/*/ 2>/dev/null | head -1)
    [[ -n "$pkg" ]] || { say "$s: no package under $COMPILED/grscenes/$s"; echo "no-package" > "$dir/e_rc.txt"; continue; }
    prune="$dir/pristine_lidar_proxy.usd"
    cp -a "$pkg/lidar_proxy.usd" "$prune" 2>/dev/null || true

    say "=== $s: E's validation (one scene, fresh log)"
    CERBERUS_VALIDATE_SCENES="$s" \
    CERBERUS_VALIDATE_LOG="$dir/log.txt" \
    CERBERUS_MINUTES="$MINUTES" \
    CERBERUS_HOST_REPO="$REPO" \
    bash "$REPO/scripts/host/s17e_gpu_validate.sh" --compiled "$COMPILED" --scenes "$s" --minutes "$MINUTES" \
        > "$dir/e_stdout.txt" 2>&1
    echo "$?" > "$dir/e_rc.txt"
    cp -a "$HOME/s17e_gpu_validate.json" "$dir/summary.json" 2>/dev/null || true
    for kind in guide forced; do
        cp -a "$DATA/stills_${kind}_$s" "$dir/" 2>/dev/null || true
    done
    # restore the package exactly as published (the A/B step flips the proxy purpose in place)
    if [[ -f "$prune" ]]; then cp -a "$prune" "$pkg/lidar_proxy.usd"; fi
    say "$s: e_rc=$(cat "$dir/e_rc.txt") pngs=$(find "$dir" -name '*.png' | wc -l)"
done
say "done; per-scene results under $OUT"
