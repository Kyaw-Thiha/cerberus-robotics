#!/usr/bin/env bash
# Session 17 track E: everything the scene compiler needs from the data host, in one restartable script.
#
#   nohup bash scripts/host/s17e_vm_run.sh --stage tier1 > ~/s17e.log 2>&1 &
#
# Stages, each idempotent (the compiler caches per stage):
#   ids        list every GRScenes-100 scene id from both archives (central directory only) -> $OUT/scene_ids.txt
#   extract    fetch the scene folders this host is missing (a few MB each; the shared trees came from R2)
#   tier1      compile every listed scene, CPU only (fetch_check .. validate + tour_candidates)
#   catalogue  build catalogue.csv + docs/scene_catalogue.md from the packages
#   upload     push the packages' small files + the catalogue to R2 s17/e/
# It never fetches `models/` or `Materials/` here: those came from R2, and a scene whose references do not resolve is
# the compiler's "assets missing" verdict to make, with its counts.
set -uo pipefail
REPO="${REPO:-$HOME/cerberus-robotics}"
DATA="${DATA:-$HOME/cerberus-data}"
OUT="${OUT:-$DATA/s17e}"
STAGE_LIST="${STAGE_LIST:-ids extract tier1 catalogue upload}"
PY="${PY:-$HOME/venv/bin/python}"
export CERBERUS_ON_POD=1
export CERBERUS_SCENES_DIR="$DATA/scenes"
mkdir -p "$OUT"
cd "$REPO" || exit 1
say() { echo "[s17e $(date -u +%FT%TZ)] $*"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage) STAGE_LIST="$2"; shift 2 ;;
        *) echo "s17e_vm_run: unknown argument $1" >&2; exit 2 ;;
    esac
done

r2() {  # r2 <local path> <key>  -- same env-var rclone remote the other sessions use
    set -a; . "$REPO/.env" >/dev/null 2>&1; set +a
    S14_PREFIX=s17/e bash scripts/host/s14_r2.sh "$1" "$2" >> "$OUT/upload.log" 2>&1 \
        && say "uploaded $1 -> s17/e/$2" || say "UPLOAD FAILED $1"
}

ids() {
    if [[ -s "$OUT/scene_ids.txt" ]]; then say "ids: already listed ($(wc -l < "$OUT/scene_ids.txt") scenes)"; return 0; fi
    : > "$OUT/scene_ids.txt"
    for category in home commercial; do
        "$PY" scripts/host/grscenes_list_and_extract.py --category "$category" --list >> "$OUT/scene_ids.txt" \
            || say "ids: listing $category failed"
    done
    say "ids: $(wc -l < "$OUT/scene_ids.txt") scene(s) in the dataset"
}

extract() {
    local category ids_file present missing
    for category in home commercial; do
        grep "^${category}," "$OUT/scene_ids.txt" 2>/dev/null | cut -d, -f2 > "$OUT/ids_${category}.txt" || true
        [[ -s "$OUT/ids_${category}.txt" ]] || continue
        "$PY" scripts/host/grscenes_list_and_extract.py --category "$category" --extract-missing \
            --dest "$DATA/scenes/grscenes/$category" --ids-file "$OUT/ids_${category}.txt" \
            >> "$OUT/extract_${category}.log" 2>&1 \
            && say "extract: $category done" || say "extract: $category FAILED (see extract_${category}.log)"
    done
}

tier1() {
    local scenes_file="$OUT/scene_ids.txt"
    local limit="${LIMIT:-}"
    local args=(--scenes-file "$scenes_file" --tier 1 --scenes-root "$DATA/scenes" --compiled "$OUT/compiled")
    [[ -n "$limit" ]] && args+=(--limit "$limit")
    "$PY" -m common.cerberus_worlds.compiler.cli compile-all "${args[@]}" 2>&1 | tee -a "$OUT/tier1.log"
    say "tier1: done"
}

catalogue() {
    "$PY" -m common.cerberus_worlds.compiler.cli catalogue --compiled "$OUT/compiled" \
        --scenes-root "$DATA/scenes" --csv "$OUT/catalogue.csv" --doc "$OUT/scene_catalogue.md" \
        2>&1 | tee -a "$OUT/catalogue.log"
    say "catalogue: $(python3 -c "import json;print(json.load(open('$OUT/compiled/catalogue_summary.json'))['summary'])" 2>/dev/null || echo built)"
}

upload() {
    r2 "$OUT/catalogue.csv" data/catalogue.csv
    r2 "$OUT/scene_catalogue.md" data/scene_catalogue.md
    r2 "$OUT/compiled/catalogue_summary.json" data/catalogue_summary.json
    r2 "$OUT/tier1.log" logs/tier1.log
    r2 "$OUT/scene_ids.txt" data/scene_ids.txt
    # per-scene packages: the small files only (the raw scene and the band mesh never leave the host)
    local manifest
    while IFS= read -r manifest; do
        local dir; dir="$(dirname "$manifest")"
        local id; id="$(basename "$(dirname "$dir")")"
        r2 "$dir/manifest.json" "packages/$id/manifest.json"
        r2 "$dir/report.json" "packages/$id/report.json"
        r2 "$dir/report.md" "packages/$id/report.md"
        [[ -f "$dir/occupancy.npz" ]] && r2 "$dir/occupancy.npz" "packages/$id/occupancy.npz"
        [[ -f "$dir/occupancy.meta.yaml" ]] && r2 "$dir/occupancy.meta.yaml" "packages/$id/occupancy.meta.yaml"
        [[ -f "$dir/doors.yaml" ]] && r2 "$dir/doors.yaml" "packages/$id/doors.yaml"
        [[ -f "$dir/rooms.yaml" ]] && r2 "$dir/rooms.yaml" "packages/$id/rooms.yaml"
        [[ -f "$dir/tour_candidates.yaml" ]] && r2 "$dir/tour_candidates.yaml" "packages/$id/tour_candidates.yaml"
        [[ -f "$dir/lighting.yaml" ]] && r2 "$dir/lighting.yaml" "packages/$id/lighting.yaml"
        [[ -f "$dir/lidar_proxy.usd" ]] && r2 "$dir/lidar_proxy.usd" "packages/$id/lidar_proxy.usd"
        [[ -f "$dir/floor_proxy.usd" ]] && r2 "$dir/floor_proxy.usd" "packages/$id/floor_proxy.usd"
        [[ -f "$dir/collision_proxy.usd" ]] && r2 "$dir/collision_proxy.usd" "packages/$id/collision_proxy.usd"
        [[ -f "$dir/work/smoke/smoke.json" ]] && r2 "$dir/work/smoke/smoke.json" "packages/$id/smoke.json"
        [[ -d "$dir/stills" ]] && r2 "$dir/stills" "packages/$id/stills"
    done < <(find "$OUT/compiled" -name manifest.json | sort)
    say "upload: done"
}

for stage in $STAGE_LIST; do
    say "=== $stage"
    "$stage"
done
say "ALL STAGES DONE ($STAGE_LIST)"
