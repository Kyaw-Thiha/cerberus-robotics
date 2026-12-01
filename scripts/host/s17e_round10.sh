#!/usr/bin/env bash
# Session 17 track E round 10 (CPU box): fetch the selected scenes' assets, compile them, verify, publish.
#
#   nohup bash scripts/host/s17e_round10.sh > ~/round10.log 2>&1 &
#
# Restartable: every step drops a marker under $OUT/steps/ and is skipped on a re-run. Credentials are read from the
# repo's .env inside the process (mapped to RCLONE_CONFIG_CR2_*); nothing is printed.
#
# The scenes are the four homes E selected by measurement (film home + three that differ in size/layout) and the retail
# store, whose 906 unresolved model references were verified to exist in the commercial archive (member listing, no
# download). All three USD variants and interactive_obj_list.json are fetched for every scene.
set -uo pipefail
REPO="${REPO:-$HOME/cerberus-robotics}"
DATA="${DATA:-$HOME/cerberus-data}"
OUT="${OUT:-$DATA/s17e}"
COMPILED="${COMPILED:-$OUT/compiled}"
PY="${PY:-$HOME/venv/bin/python}"
R2ROOT="worlds/grscenes"
HOMES=(MV7J6NIKTKJZ2AABAAAAADQ8_usd MVUCSQAKTKJ5EAABAAAAACI8_usd MVUHLWYKTKJ5EAABAAAAACY8_usd MWAX5JYKTKJZ2AABAAAAABI8_usd)
STORE=MWF4WLIKTIFZIAABAAAAACY8_usd
mkdir -p "$OUT/steps" "$OUT/logs" "$COMPILED"
cd "$REPO" || exit 1
export CERBERUS_ON_POD=1
export CERBERUS_SCENES_DIR="$DATA/scenes"
say() { echo "[r10 $(date -u +%FT%TZ)] $*"; }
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

cache_up() {  # cache_up <local path> <key>  -- push one small file (status/log)
    rclone copyto --s3-no-check-bucket "$1" "$CR2/s17/e/r10/$2" >>"$OUT/upload.log" 2>&1 \
        && say "uploaded $2" || say "UPLOAD FAILED $2"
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
    say "deps: $("$PY" -c 'import pxr,numpy;print(numpy.__version__)')"
    mark setup
}

fetch_shared() {
    # The shared trees are per category and shared by every scene of that category.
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
        say "fetching home scene folder $s"
        rclone copy --transfers 8 "$CR2/$R2ROOT/home/scenes/$s" "$DATA/scenes/grscenes/home/scenes/$s" \
            >>"$OUT/logs/fetch_scene_folders.log" 2>&1 || return 1
    done
    mark fetch_home_scenes
}

fetch_home_models() {
    step fetch_home_models || return 0
    for s in "${HOMES[@]}"; do
        say "fetching model closure $s"
        "$PY" scripts/host/fetch_scene_assets_r2.py --scene "grscenes:$s" --category home \
            --remote "$CR2/$R2ROOT/home" --dest "$DATA/scenes/grscenes/home" \
            >>"$OUT/logs/fetch_models_$s.log" 2>&1 || { say "model fetch $s failed"; tail -3 "$OUT/logs/fetch_models_$s.log"; }
        # the proof the job asks for: model files must EXIST before the next home is accepted
        n=$("$PY" - "$DATA/scenes/grscenes/home/models" <<'PY'
import sys
from pathlib import Path
print(sum(1 for _ in Path(sys.argv[1]).rglob('instance.usd')))
PY
)
        say "$s: instance.usd on disk = $n"
        (( n > 0 )) || { say "no model files after fetching $s; stopping (path bug not fixed)"; return 1; }
    done
    mark fetch_home_models
}

fetch_store_folder() {
    step fetch_store_folder || return 0
    echo "$STORE" > "$OUT/store_ids.txt"
    say "fetching store scene folder from the release archive"
    "$PY" scripts/host/grscenes_list_and_extract.py --category commercial --extract-missing \
        --dest "$DATA/scenes/grscenes/commercial" --ids-file "$OUT/store_ids.txt" \
        >>"$OUT/logs/fetch_store_folder.log" 2>&1 || return 1
    [[ -f "$DATA/scenes/grscenes/commercial/scenes/$STORE/start_result_navigation.usd" ]] || {
        say "store scene folder still missing"; return 1; }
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

compile_scene() {  # compile_scene <id> <category>
    local id="$1" cat="$2"
    step "compile_$id" || return 0
    say "compile $id ($cat)"
    "$PY" -m common.cerberus_worlds.compiler.cli compile "grscenes:$id" --category "$cat" --tier 1 \
        --scenes-root "$DATA/scenes" --compiled "$COMPILED" >>"$OUT/logs/compile_$id.log" 2>&1
    rc=$?
    say "compile $id rc=$rc"
    tail -20 "$OUT/logs/compile_$id.log"
    mark "compile_$id"
}

check_packages() {
    step check_packages || return 0
    "$PY" - "$COMPILED" "${HOMES[@]}" "$STORE" <<'PY' | tee "$OUT/completeness.json"
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from common.cerberus_worlds.compiler.types import CompiledScene
root = Path(sys.argv[1])
out = {}
for scene_id in sys.argv[2:]:
    pkg = next((p for p in (root / "grscenes" / scene_id).glob("*/") if p.is_dir()), None)
    if pkg is None:
        out[scene_id] = {"complete": False, "missing": ["no package"]}
        continue
    scene = CompiledScene.open(pkg)
    out[scene_id] = {"complete": scene.complete, "missing": scene.missing_files,
                     "status": scene.status, "path": str(pkg)}
print(json.dumps(out, indent=2))
PY
    mark check_packages
}

publish_packages() {
    step publish_packages || return 0
    for entry in "${HOMES[@]/%/:home}" "$STORE:commercial"; do
        local id="${entry%%:*}"
        local pkg
        pkg="$(ls -d "$COMPILED"/grscenes/"$id"/*/ 2>/dev/null | head -1)"
        [[ -n "$pkg" ]] || { say "no package dir for $id; not published"; continue; }
        if ! "$PY" -c "import sys; from common.cerberus_worlds.compiler.types import CompiledScene as C; p=C.open(sys.argv[1]); print(','.join(p.missing_files) or 'complete'); sys.exit(0 if p.complete else 1)" "$pkg" >/dev/null; then
            say "publish $id: package incomplete, not published"
            continue
        fi
        say "publish $id"
        "$PY" -m common.cerberus_worlds.compiler.cli publish "$pkg" --remote "$CR2/s17/e/packages/$id" \
            --extra --s3-no-check-bucket >>"$OUT/logs/publish_$id.log" 2>&1
        say "publish $id rc=$? -- $(tail -1 "$OUT/logs/publish_$id.log")"
    done
    mark publish_packages
}

setup || { say "setup failed"; exit 1; }
r2env
cache_up "$REPO/docs/scene_catalogue.md" status/scene_catalogue_before.md || true
for stage in fetch_shared fetch_home_scenes fetch_home_models fetch_store_folder fetch_store_assets; do
    "$stage" || { say "$stage failed"; }
done
for s in "${HOMES[@]}"; do compile_scene "$s" home; done
compile_scene "$STORE" commercial
check_packages
publish_packages
cache_up "$OUT/completeness.json" completeness.json || true
say "DONE"
