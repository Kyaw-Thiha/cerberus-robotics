#!/usr/bin/env bash
# Session 17 track E round 11 (CPU box, 3.50 USD): recompile the five scenes lost with round 10's box and PUBLISH each
# one the moment it reports complete - from the box, detached - then verify the uploaded copy before anyone deletes it.
#
#   nohup bash scripts/host/s17e_round11.sh > ~/round11.log 2>&1 &
#
# Restartable by markers. Credentials come from the repo's .env, mapped to RCLONE_CONFIG_CR2_* inside the process.
set -uo pipefail
REPO="${REPO:-$HOME/cerberus-robotics}"
DATA="${DATA:-$HOME/cerberus-data}"
OUT="${OUT:-$DATA/s17e}"
COMPILED="${COMPILED:-$OUT/compiled}"
PY="${PY:-$HOME/venv/bin/python}"
R2ROOT="worlds/grscenes"
HOMES=(MV7J6NIKTKJZ2AABAAAAADQ8_usd MVUCSQAKTKJ5EAABAAAAACI8_usd MVUHLWYKTKJ5EAABAAAAACY8_usd MWAX5JYKTKJZ2AABAAAAABI8_usd)
STORE=MWF4WLIKTIFZIAABAAAAACY8_usd
PUBLISHED="render_layer.usd collision_proxy.usd lidar_proxy.usd floor_proxy.usd occupancy.npz doors.yaml rooms.yaml manifest.json report.json"
LOG="${LOG:-$HOME/round11.log}"
mkdir -p "$OUT/steps" "$OUT/logs" "$COMPILED"
cd "$REPO" || exit 1
export CERBERUS_ON_POD=1
export CERBERUS_SCENES_DIR="$DATA/scenes"
say() { echo "[r11 $(date -u +%FT%TZ)] $*"; }
step() {  # 0 = run it, 1 = already done
    if [[ -f "$OUT/steps/$1.done" ]]; then say "step $1 already done"; return 1; fi
    return 0
}
mark() { touch "$OUT/steps/$1.done"; }

r2env() {
    set -a
    # shellcheck disable=SC1091
    . "$REPO/.env" >/dev/null 2>&1
    set +a
    export RCLONE_CONFIG_CR2_TYPE=s3 RCLONE_CONFIG_CR2_PROVIDER=Cloudflare \
        RCLONE_CONFIG_CR2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
        RCLONE_CONFIG_CR2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" \
        RCLONE_CONFIG_CR2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com" \
        RCLONE_CONFIG_CR2_ACL=private RCLONE_CONFIG_CR2_NO_CHECK_BUCKET=true
    CR2="CR2:${R2_BUCKET}"
}

heartbeat() {  # upload the log tail every 2 minutes while the queue runs
    while :; do
        rclone copyto --s3-no-check-bucket "$LOG" "$CR2/s17/e/r11/round11.log" >/dev/null 2>&1
        sleep 120
    done
}

setup() {
    step setup || return 0
    say "installing packages"
    export DEBIAN_FRONTEND=noninteractive
    sudo apt-get update -qq >/dev/null 2>&1
    sudo apt-get install -y -qq rclone python3-venv >/dev/null 2>&1 || true
    command -v rclone >/dev/null || { say "rclone missing"; return 1; }
    VENV="$(dirname "$(dirname "$PY")")"
    if [[ ! -x "$PY" ]]; then python3 -m venv "$VENV" || exit 1; fi
    "$PY" -m pip install -q --upgrade pip >/dev/null 2>&1
    "$PY" -m pip install -q usd-core numpy pyyaml pillow opencv-python-headless >"$OUT/logs/pip.log" 2>&1 \
        || { say "pip install failed (see logs/pip.log)"; return 1; }
    "$PY" -c "import pxr, numpy, yaml, PIL, cv2; print('deps ok')" || return 1
    mark setup
}

smoke_publish() {
    step smoke_publish || return 0
    local tmp="$OUT/smoke_pkg"
    rm -rf "$tmp"; mkdir -p "$tmp"
    for f in $PUBLISHED; do echo "smoke" > "$tmp/$f"; done
    say "smoke publish"
    if ! "$PY" -m common.cerberus_worlds.compiler.cli publish "$tmp" --remote "$CR2/s17/e/r11/smoke_pkg" \
            --extra=--s3-no-check-bucket >>"$OUT/logs/smoke_publish.log" 2>&1; then
        say "SMOKE PUBLISH FAILED"; tail -3 "$OUT/logs/smoke_publish.log"; return 1
    fi
    say "smoke publish OK: $(tail -1 "$OUT/logs/smoke_publish.log")"
    mark smoke_publish
}

fetch_shared() {
    step fetch_shared || return 0
    mkdir -p "$DATA/scenes/grscenes/home" "$DATA/scenes/grscenes/commercial"
    say "fetching home/Materials"
    rclone copy --transfers 8 --stats-one-line --stats 30s "$CR2/$R2ROOT/home/Materials" \
        "$DATA/scenes/grscenes/home/Materials" >>"$OUT/logs/fetch_home_materials.log" 2>&1 || return 1
    say "fetching commercial/Materials"
    rclone copy --transfers 8 --stats-one-line --stats 30s "$CR2/$R2ROOT/commercial/Materials" \
        "$DATA/scenes/grscenes/commercial/Materials" >>"$OUT/logs/fetch_commercial_materials.log" 2>&1 || return 1
    mark fetch_shared
}

fetch_home_scenes() {
    step fetch_home_scenes || return 0
    for s in "${HOMES[@]}"; do
        rclone copy --transfers 8 "$CR2/$R2ROOT/home/scenes/$s" "$DATA/scenes/grscenes/home/scenes/$s" \
            >>"$OUT/logs/fetch_scene_folders.log" 2>&1 || return 1
    done
    mark fetch_home_scenes
}

fetch_home_models() {
    step fetch_home_models || return 0
    for s in "${HOMES[@]}"; do
        "$PY" scripts/host/fetch_scene_assets_r2.py --scene "grscenes:$s" --category home \
            --remote "$CR2/$R2ROOT/home" --dest "$DATA/scenes/grscenes/home" \
            >>"$OUT/logs/fetch_models_$s.log" 2>&1 || { say "model fetch $s failed"; tail -3 "$OUT/logs/fetch_models_$s.log"; }
        n=$("$PY" - "$DATA/scenes/grscenes/home/models" <<'PY'
import sys
from pathlib import Path
print(sum(1 for _ in Path(sys.argv[1]).rglob('instance.usd')))
PY
)
        say "$s: instance.usd on disk = $n"
        (( n > 0 )) || { say "no model files after fetching $s"; return 1; }
    done
    mark fetch_home_models
}

fetch_store_folder() {
    step fetch_store_folder || return 0
    echo "$STORE" > "$OUT/store_ids.txt"
    "$PY" scripts/host/grscenes_list_and_extract.py --category commercial --extract-missing \
        --dest "$DATA/scenes/grscenes/commercial" --ids-file "$OUT/store_ids.txt" \
        >>"$OUT/logs/fetch_store_folder.log" 2>&1 || return 1
    [[ -f "$DATA/scenes/grscenes/commercial/scenes/$STORE/start_result_navigation.usd" ]] || return 1
    mark fetch_store_folder
}

fetch_store_assets() {
    step fetch_store_assets || return 0
    for pass in 1 2 3; do
        say "store asset pass $pass"
        "$PY" scripts/host/grscenes_list_and_extract.py --category commercial --extract-missing-assets \
            --dest "$DATA/scenes/grscenes/commercial" --ids-file "$OUT/store_ids.txt" \
            >>"$OUT/logs/fetch_store_assets_$pass.log" 2>&1 || say "pass $pass exited non-zero"
        "$PY" scripts/host/fetch_scene_assets_r2.py --scene "grscenes:$STORE" --category commercial \
            --remote "$CR2/$R2ROOT/commercial" --dest "$DATA/scenes/grscenes/commercial" --check \
            >>"$OUT/logs/store_check_$pass.log" 2>&1
        grep -E "unresolved" "$OUT/logs/store_check_$pass.log" | tail -1 || true
    done
    mark fetch_store_assets
}

package_ok() {  # package_ok <pkg>: exit 0 only when all loader files are present and non-empty
    "$PY" - "$1" <<'PY'
import sys
sys.path.insert(0, ".")
from common.cerberus_worlds.compiler.types import CompiledScene
p = CompiledScene.open(sys.argv[1])
print(",".join(p.missing_files) or "complete")
sys.exit(0 if p.complete else 1)
PY
}

publish_scene() {  # publish_scene <id> <pkg> -- upload then verify the uploaded copy, then one-way rclone check
    local id="$1" pkg="$2" log="$OUT/logs/publish_$1.log"
    if ! package_ok "$pkg" >>"$log" 2>&1; then
        say "publish $id SKIPPED: incomplete package"
        return 1
    fi
    say "publish $id"
    if ! "$PY" -m common.cerberus_worlds.compiler.cli publish "$pkg" --remote "$CR2/s17/e/packages/$id" \
            --extra=--s3-no-check-bucket >>"$log" 2>&1; then
        say "publish $id FAILED (see logs/publish_$id.log)"; tail -2 "$log"; return 1
    fi
    printf '%s\n' $PUBLISHED > "$OUT/logs/files_$id.txt"
    if ! rclone check --one-way --files-from-raw "$OUT/logs/files_$id.txt" "$pkg" \
            "$CR2/s17/e/packages/$id" >>"$log" 2>&1; then
        say "rclone check $id FAILED"; return 1
    fi
    echo "$id $(date -u +%FT%TZ)" >> "$OUT/publish_verified.txt"
    say "publish+verify $id OK: $(tail -1 "$log")"
}

compile_and_publish() {  # compile_and_publish <id> <category>
    local id="$1" cat="$2" pkg
    if step "compile_$id"; then
        say "compile $id ($cat)"
        "$PY" -m common.cerberus_worlds.compiler.cli compile "grscenes:$id" --category "$cat" --tier 1 \
            --scenes-root "$DATA/scenes" --compiled "$COMPILED" >>"$OUT/logs/compile_$id.log" 2>&1
        say "compile $id rc=$?"
        tail -14 "$OUT/logs/compile_$id.log"
        mark "compile_$id"
    fi
    pkg="$(ls -d "$COMPILED"/grscenes/"$id"/*/ 2>/dev/null | head -1)"
    [[ -n "$pkg" ]] || { say "no package for $id"; return 1; }
    if [[ -f "$OUT/verified_$id.done" ]]; then say "already verified $id"; return 0; fi
    if publish_scene "$id" "$pkg"; then
        touch "$OUT/verified_$id.done"
    else
        say "NOT VERIFIED: $id"
    fi
}

setup || { say "setup failed"; exit 1; }
r2env
heartbeat &
SMOKE=0
smoke_publish || SMOKE=1
say "smoke_publish rc=$SMOKE"
for stage in fetch_shared fetch_home_scenes fetch_home_models fetch_store_folder fetch_store_assets; do
    "$stage" || say "$stage failed"
done
for s in "${HOMES[@]}"; do compile_and_publish "$s" home; done
compile_and_publish "$STORE" commercial

$PY - "$COMPILED" "${HOMES[@]}" "$STORE" > "$OUT/completeness.json" <<'PYCHECK' 2>/dev/null || true
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from common.cerberus_worlds.compiler.types import CompiledScene
root = Path(sys.argv[1]); out = {}
for scene_id in sys.argv[2:]:
    pkg = next((p for p in (root / "grscenes" / scene_id).glob("*/") if p.is_dir()), None)
    if pkg is None:
        out[scene_id] = {"complete": False, "missing": ["no package"]}; continue
    scene = CompiledScene.open(pkg)
    out[scene_id] = {"complete": scene.complete, "missing": scene.missing_files, "status": scene.status}
print(json.dumps(out, indent=2))
PYCHECK
say "=== verified list"; cat "$OUT/publish_verified.txt" 2>/dev/null || true
cache_up() { rclone copyto --s3-no-check-bucket "$1" "$CR2/s17/e/r11/$2" >/dev/null 2>&1; }
cache_up "$LOG" round11.log || true
cache_up "$OUT/publish_verified.txt" publish_verified.txt || true
cache_up "$OUT/completeness.json" completeness.json || true
say "DONE"
