#!/usr/bin/env bash
# Track V's box-side driver. One subcommand per stage so a stage can be re-run without repeating the expensive ones.
#
#   scripts/host/s17v_box.sh setup            # dirs, rclone check, disk
#   scripts/host/s17v_box.sh assets-home      # home scene + only its referenced models (HF range requests)
#   scripts/host/s17v_box.sh assets-commercial# restaurant + office scenes + only their referenced models
#   scripts/host/s17v_box.sh packages         # the three compiled packages from R2
#   scripts/host/s17v_box.sh abs-scenes       # materialise the absolute /data/scenes path the render layer names
#   scripts/host/s17v_box.sh validate         # E's validation per scene + the verdict table
#   scripts/host/s17v_box.sh drop-home        # P's drop test, home MWAX5JYK...
#   scripts/host/s17v_box.sh drop-restaurant  # P's drop test, restaurant MWF4...
#   scripts/host/s17v_box.sh pose             # stand pose: package checks + geometry checks
#   scripts/host/s17v_box.sh upload           # everything under ~/s17v to r2:s17/v/
#
# Scene assets come from the Hugging Face release through range requests (the repository's own reader), never the whole
# 23.79 GB commercial archive: only the members a scene's USD closure names are fetched. They stay on the box.
set -uo pipefail

REPO="${CERBERUS_HOST_REPO:-$HOME/cerberus-robotics}"
DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
OUT="$HOME/s17v"
SCENES_DIR="$DATA/scenes/grscenes"
COMPILED="$DATA/compiled"   # matches the container path E's script hardcodes (/workspace/cerberus-data/compiled)
LOG_DIR="$OUT/logs"
HOME_SCENE="MV7J6NIKTKJZ2AABAAAAADQ8_usd"      # validation home (complete package)
HOME_PHYS="MWAX5JYKTKJZ2AABAAAAACA8_usd"        # P's physics home (interaction variant)
RESTAURANT="MWF4WLIKTIFZIAABAAAAAEI8_usd"
OFFICE="MVSYCXYKTKJ66AABAAAAADI8_usd"
ENV_FILE="${CERBERUS_ENV_FILE:-$HOME/.env}"

mkdir -p "$LOG_DIR" "$OUT"
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG_DIR/stages.txt"; }
run() { local name="$1"; shift; say "START $name: $*"; "$@" >> "$LOG_DIR/$name.log" 2>&1; local rc=$?; say "END $name rc=$rc"; return $rc; }

rclone_env() {
    set -a; . "$ENV_FILE" >/dev/null 2>&1; set +a
    export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare
    export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID"
    export RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
    export RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
    export RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
}

hf_extract() {  # hf_extract <category> <scene-id>
    local category="$1" sid="$2"
    cd "$REPO" || return 2
    CERBERUS_ON_POD=1 python3 scripts/fetch_grscenes_to_r2.py \
        --category "$category" --scene-id "$sid" --scenes 1 \
        --stage "$HOME/grscenes-$category" --extract-only \
        --link-to "$SCENES_DIR/$category"
}

stage_setup() {
    mkdir -p "$DATA"/{scenes/scenes,scenes_compiled,cache/{kit,shader,pip,hf,warp},results}
    df -h "$DATA" | tail -1
    free -m | head -2
    command -v rclone && rclone version | head -1
    command -v ffprobe && ffprobe -version | head -1
    ( rclone_env; rclone lsf "r2:$R2_BUCKET/s17/e/packages/" >/dev/null && echo "r2 ok" ) || echo "r2 FAILED"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
}

stage_packages() {
    ( rclone_env
      for sid in "$HOME_SCENE" "$RESTAURANT" "$OFFICE"; do
          mkdir -p "$COMPILED/grscenes/$sid/pkg"
          rclone copy "r2:$R2_BUCKET/s17/e/packages/$sid/" "$COMPILED/grscenes/$sid/pkg/" --transfers 8 -q
          echo "$sid: $(ls "$COMPILED/grscenes/$sid/pkg" | wc -l) files"
      done )
}

stage_assets_home() {
    # both home scenes come from the same split archive; extract-only links the whole tree into scenes/grscenes/home
    hf_extract home "$HOME_SCENE" || return $?
    if [[ ! -d "$SCENES_DIR/home/scenes/$HOME_PHYS" ]]; then
        hf_extract home "$HOME_PHYS" || return $?
    fi
    ls "$SCENES_DIR/home/scenes" | head -20
}

stage_assets_commercial() {
    for sid in "$RESTAURANT" "$OFFICE"; do
        if [[ ! -d "$SCENES_DIR/commercial/scenes/$sid" ]]; then
            hf_extract commercial "$sid" || return $?
        fi
    done
    ls "$SCENES_DIR/commercial/scenes"
}

stage_abs_scenes() {
    # render_layer.usd references ../../../../../../../data/scenes/grscenes/<cat>/scenes/<id>_usd/scene_preview_metric.usd
    # (a relative path that climbs out of the package), so the compile host's absolute tree has to exist here.
    sudo mkdir -p /data/scenes/grscenes/home/scenes /data/scenes/grscenes/commercial/scenes
    for sid in "$HOME_SCENE" "$HOME_PHYS"; do
        sudo ln -sfn "$SCENES_DIR/home/scenes/$sid" "/data/scenes/grscenes/home/scenes/$sid"
        sudo ln -sfn "$SCENES_DIR/home/models" "/data/scenes/grscenes/home/models"
        sudo ln -sfn "$SCENES_DIR/home/Materials" "/data/scenes/grscenes/home/Materials"
    done
    for sid in "$RESTAURANT" "$OFFICE"; do
        sudo ln -sfn "$SCENES_DIR/commercial/scenes/$sid" "/data/scenes/grscenes/commercial/scenes/$sid"
        sudo ln -sfn "$SCENES_DIR/commercial/models" "/data/scenes/grscenes/commercial/models"
        sudo ln -sfn "$SCENES_DIR/commercial/Materials" "/data/scenes/grscenes/commercial/Materials"
    done
    ls -l /data/scenes/grscenes/*/scenes/ | head -20
}

stage_validate() {
    cd "$REPO" || return 2
    # E's script calls `python`; Ubuntu 24.04 ships only python3. A shim, not an edit to E's file.
    mkdir -p "$HOME/bin" && ln -sfn "$(command -v python3)" "$HOME/bin/python"
    export PATH="$HOME/bin:$PATH"
    CERBERUS_HOST_REPO="$REPO" CERBERUS_HOST_DATA="$DATA" \
        bash scripts/host/s17v_validate.sh --compiled "$COMPILED" \
            --scenes "$HOME_SCENE,$RESTAURANT,$OFFICE" --out "$OUT/validate" --minutes 20
    python3 scripts/host/s17v_validate_report.py --root "$OUT/validate" --out "$OUT/validate"
}

# host path -> the path the container sees (the container mounts $DATA at /workspace/cerberus-data and $REPO at
# /workspace/cerberus). Output goes under $DATA because ~/s17v is not mounted: a drop test that writes there loses its
# own table with the container.
container_path() { printf '%s' "${1/#$HOME\/cerberus-data//workspace/cerberus-data}"; }

drop_one() {  # drop_one <scene-id> <interaction-usd> <overlay> <interactive-json> <label> [extra args...]
    local sid="$1" scene="$2" overlay="$3" interactive="$4" label="$5"; shift 5
    local c_scene c_overlay c_interactive
    c_scene="$(container_path "$scene")"
    c_overlay="$(container_path "$overlay")"
    c_interactive="$(container_path "$interactive")"
    mkdir -p "$DATA/drop_$label"
    cd "$REPO" || return 2
    sudo env CERBERUS_HOST_REPO="$REPO" CERBERUS_HOST_DATA="$DATA" bash scripts/host/vm_container.sh \
        "cd /workspace/cerberus && /workspace/isaaclab/isaaclab.sh -p common/cerberus_worlds/physics/drop_test.py \
         --scene '$c_scene' --overlay '$c_overlay' --interactive '$c_interactive' \
         --out '/workspace/cerberus-data/drop_$label' \
         --samples-per-category 2 --settle 2.0 --height 0.2 --headless $*"
    cp -a "$DATA/drop_$label" "$OUT/" 2>/dev/null || true
}

stage_drop_home() {
    ( rclone_env
      rclone copy "r2:$R2_BUCKET/s17/p/followup/mass/home/" "$DATA/mass/home/" -q )
    local scene="$SCENES_DIR/home/scenes/$HOME_PHYS/start_result_interaction.usd"
    drop_one "$HOME_PHYS" "$scene" "$DATA/mass/home/physics_mass_overlay.usda" \
        "$SCENES_DIR/home/scenes/$HOME_PHYS/interactive_obj_list.json" home
}

stage_drop_restaurant() {
    ( rclone_env
      rclone copy "r2:$R2_BUCKET/s17/p/followup/mass/restaurant/" "$DATA/mass/restaurant/" -q )
    local scene="$SCENES_DIR/commercial/scenes/$RESTAURANT/start_result_interaction.usd"
    # the published package also ships the interaction stage + interactive list, so prefer the package's copies
    [[ -f "$COMPILED/grscenes/$RESTAURANT/pkg/start_result_interaction.usd" ]] && \
        scene="$COMPILED/grscenes/$RESTAURANT/pkg/start_result_interaction.usd"
    local interactive="$SCENES_DIR/commercial/scenes/$RESTAURANT/interactive_obj_list.json"
    [[ -f "$COMPILED/grscenes/$RESTAURANT/pkg/interactive_obj_list.json" ]] && \
        interactive="$COMPILED/grscenes/$RESTAURANT/pkg/interactive_obj_list.json"
    drop_one "$RESTAURANT" "$scene" "$DATA/mass/restaurant/physics_mass_overlay.usda" "$interactive" restaurant \
        --extra-prim /Root/Meshes/Furnitures/bottle/model_b353b28fb7ecb03072e03470ed6aeb8f_0 \
        --extra-prim /Root/Meshes/Furnitures/keyboard/model_fe66858444e457244bfaa327c15e0c6e_0
}

stage_pose() {
    cd "$REPO" || return 2
    python3 scripts/host/s17v_stand_pose.py \
        --recipe configs/scenes/manip_MWF4WLIKTIFZIAABAAAAAEI8_usd.yaml \
        --package "$COMPILED/grscenes/$RESTAURANT/pkg" --stage package \
        --out "$OUT/pose/restaurant_package.json" || return $?
    python3 scripts/host/s17v_stand_pose.py \
        --recipe configs/scenes/manip_MWF4WLIKTIFZIAABAAAAAEI8_usd.yaml \
        --scene "$SCENES_DIR/commercial/scenes/$RESTAURANT/start_result_interaction.usd" --stage geometry \
        --out "$OUT/pose/restaurant_geometry.json"
}

stage_upload() {
    ( rclone_env
      rclone copy "$OUT" "r2:$R2_BUCKET/s17/v/" --transfers 8 --exclude '*/grscenes-*/**' \
          --exclude '*.z01' --exclude '*.z02' --exclude '*.zip' --stats-one-line -v
      rclone check "$OUT" "r2:$R2_BUCKET/s17/v/" --one-way --size-only | tail -5 )
}

cmd="${1:-}"
case "$cmd" in
    setup) stage_setup ;;
    assets-home) run assets-home stage_assets_home ;;
    assets-commercial) run assets-commercial stage_assets_commercial ;;
    packages) run packages stage_packages ;;
    abs-scenes) run abs-scenes stage_abs_scenes ;;
    validate) run validate stage_validate ;;
    drop-home) run drop-home stage_drop_home ;;
    drop-restaurant) run drop-restaurant stage_drop_restaurant ;;
    pose) run pose stage_pose ;;
    upload) run upload stage_upload ;;
    *) sed -n '2,22p' "$0"; exit 2 ;;
esac
