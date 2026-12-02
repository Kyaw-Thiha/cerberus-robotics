#!/usr/bin/env bash
# Track V, second GPU session. One subcommand per stage so an expensive stage is never repeated by accident.
#
#   s17v2_box.sh provision   # 570 out (including libnvidia-extra-570), 580 in, rclone/ffmpeg, sysctl, reboot
#   s17v2_box.sh setup       # dirs, rclone check, repo pull
#   s17v2_box.sh assets      # home + commercial scene trees by HF range requests (only the referenced members)
#   s17v2_box.sh packages    # the three compiled packages from R2
#   s17v2_box.sh occupancy   # compile the occupancy stage so restaurant/office gain occupancy.meta.yaml
#   s17v2_box.sh links       # relative scenes symlinks + /data/scenes for the render layer
#   s17v2_box.sh validate    # E's validation for restaurant + office (300 s start window)
#   s17v2_box.sh drop-home   # home drop test with the mass anomalies forced in
#   s17v2_box.sh drop-rest   # restaurant drop test
#   s17v2_box.sh upload      # ~/s17v and the drop outputs to r2:s17/v/
#
# The driver's own traps (measured session 17): the container sees only the two mounts, so every path handed to it is
# translated; the stills go under the mounted data dir; and the drop test writes under the data dir too.
set -uo pipefail

REPO="${CERBERUS_HOST_REPO:-$HOME/cerberus-robotics}"
DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
OUT="$HOME/s17v"
SCENES_DIR="$DATA/scenes/grscenes"
COMPILED="$DATA/compiled"
FRESH="$DATA/compiled_fresh"
HOME_SCENE="MV7J6NIKTKJZ2AABAAAAADQ8_usd"
HOME_PHYS="MWAX5JYKTKJZ2AABAAAAACA8_usd"
RESTAURANT="MWF4WLIKTIFZIAABAAAAAEI8_usd"
OFFICE="MVSYCXYKTKJ66AABAAAAADI8_usd"
LOG_DIR="$OUT/logs"
ENV_FILE="${CERBERUS_ENV_FILE:-$HOME/.env}"

mkdir -p "$LOG_DIR" "$OUT" "$HOME/bin"
ln -sfn "$(command -v python3)" "$HOME/bin/python"   # E's script calls `python`
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG_DIR/stages.txt"; }
run() { local name="$1"; shift; say "START $name"; "$@" >> "$LOG_DIR/$name.log" 2>&1; local rc=$?; say "END $name rc=$rc"; return $rc; }

rclone_env() {
    set -a; . "$ENV_FILE" >/dev/null 2>&1; set +a
    export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare
    export RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID"
    export RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
    export RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
    export RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
}

container_path() { printf '%s' "${1/#$HOME\/cerberus-data//workspace/cerberus-data}"; }

hf_extract() {  # hf_extract <category> <scene-id>
    cd "$REPO" || return 2
    CERBERUS_ON_POD=1 python3 scripts/fetch_grscenes_to_r2.py \
        --category "$1" --scene-id "$2" --scenes 1 \
        --stage "$HOME/grscenes-$1" --extract-only --link-to "$SCENES_DIR/$1"
}

stage_provision() {
    sudo systemctl disable --now s17v-poweroff.timer 2>/dev/null || true
    sudo rm -f /etc/systemd/system/s17v-poweroff.timer /etc/systemd/system/s17v-poweroff.service
    sudo systemctl daemon-reload
    sudo rm -f /var/lib/systemd/timers/stamp-s17v-poweroff.timer
    echo "vm.max_map_count=262144" | sudo tee /etc/sysctl.d/99-cerberus.conf >/dev/null
    sudo sysctl -p /etc/sysctl.d/99-cerberus.conf 2>&1 | tail -1
    sudo apt-get update -qq 2>&1 | tail -1
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rclone ffmpeg 2>&1 | tail -2
    # ORDER MATTERS: libnvidia-extra-570 owns gbm/nvidia-drm_gbm.so and blocks libnvidia-gl-580, which is what provides
    # the Vulkan ICD. Purge it FIRST, then install both 580 halves.
    for pkg in $(dpkg -l | awk '/^ii|^iU/ && /570/ {print $2}'); do
        sudo dpkg -r --force-depends "$pkg" >> "$LOG_DIR/provision.log" 2>&1 || sudo apt-get purge -y "$pkg" >> "$LOG_DIR/provision.log" 2>&1
    done
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        nvidia-driver-580 libnvidia-gl-580 libnvidia-extra-580 >> "$LOG_DIR/provision.log" 2>&1
    ls /usr/share/vulkan/icd.d/ 2>&1 | tail -2
    dpkg -l | grep -E '^ii +libnvidia-gl-580|^ii +nvidia-driver-580' | awk '{print $2, $3}'
    python3 -m pip install --quiet --break-system-packages numpy pillow 2>&1 | tail -1
    echo "provision done; reboot"
    sudo reboot
}

stage_setup() {
    mkdir -p "$DATA"/{scenes,compiled,compiled_fresh,cache/{kit,shader,pip,hf,warp}}
    cd "$REPO" && git pull -q --ff-only && git log --oneline -1
    df -h "$DATA" | tail -1
    ( rclone_env; rclone lsf "r2:$R2_BUCKET/s17/e/packages/" >/dev/null && echo "r2 ok" ) || echo "r2 FAILED"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
    python3 -c "import numpy, PIL; print('host np/pil ok')"
}

stage_assets() {
    hf_extract home "$HOME_SCENE" || return $?
    [[ -d "$SCENES_DIR/home/scenes/$HOME_PHYS" ]] || hf_extract home "$HOME_PHYS" || return $?
    for sid in "$RESTAURANT" "$OFFICE"; do
        [[ -d "$SCENES_DIR/commercial/scenes/$sid" ]] || hf_extract commercial "$sid" || return $?
    done
    find "$SCENES_DIR/home/models" -name instance.usd | wc -l
    find "$SCENES_DIR/commercial/models" -name instance.usd | wc -l
}

stage_links() {
    mkdir -p "$SCENES_DIR"
    ln -sfn ../../assets/home "$SCENES_DIR/home"
    ln -sfn ../../assets/commercial "$SCENES_DIR/commercial"
    # the HF extractor links its own tree; move it inside the mount so the container sees it
    if [[ -d "$HOME/grscenes-home/extract/home_scenes" ]]; then
        mkdir -p "$DATA/assets"; mv "$HOME/grscenes-home/extract/home_scenes" "$DATA/assets/home" 2>/dev/null || true
    fi
    if [[ -d "$HOME/grscenes-commercial/extract/commercial_scenes" ]]; then
        mkdir -p "$DATA/assets"; mv "$HOME/grscenes-commercial/extract/commercial_scenes" "$DATA/assets/commercial" 2>/dev/null || true
    fi
    ln -sfn ../../assets/home "$SCENES_DIR/home"
    ln -sfn ../../assets/commercial "$SCENES_DIR/commercial"
    sudo mkdir -p /data/scenes/grscenes/home/scenes /data/scenes/grscenes/commercial/scenes
    for sid in "$HOME_SCENE" "$HOME_PHYS"; do sudo ln -sfn "$SCENES_DIR/home/scenes/$sid" "/data/scenes/grscenes/home/scenes/$sid"; done
    for sid in "$RESTAURANT" "$OFFICE"; do sudo ln -sfn "$SCENES_DIR/commercial/scenes/$sid" "/data/scenes/grscenes/commercial/scenes/$sid"; done
    sudo ln -sfn "$SCENES_DIR/home/models" /data/scenes/grscenes/home/models
    sudo ln -sfn "$SCENES_DIR/commercial/models" /data/scenes/grscenes/commercial/models
    sudo ln -sfn "$SCENES_DIR/home/Materials" /data/scenes/grscenes/home/Materials
    sudo ln -sfn "$SCENES_DIR/commercial/Materials" /data/scenes/grscenes/commercial/Materials
    ls -l "$SCENES_DIR"
}

stage_packages() {
    ( rclone_env
      for sid in "$HOME_SCENE" "$RESTAURANT" "$OFFICE"; do
          mkdir -p "$COMPILED/grscenes/$sid/pkg"
          rclone copy "r2:$R2_BUCKET/s17/e/packages/$sid/" "$COMPILED/grscenes/$sid/pkg/" --transfers 8 -q
      done )
    ls "$COMPILED/grscenes/"*/pkg/manifest.json
}

stage_occupancy() {
    # The published package is complete for the loader but has no occupancy.meta.yaml (a publish-set gap), which is the
    # one file compiler_smoke refuses to run without. Compile the occupancy stage for the two scenes into a separate
    # root, then copy only that file into the published package: the package's own files stay as published.
    cd "$REPO" || return 2
    for sid in "$RESTAURANT" "$OFFICE"; do
        python3 -m common.cerberus_worlds.compiler.cli compile "grscenes:$sid" \
            --compiled "$FRESH" --scenes-root "$DATA/scenes" \
            > "$LOG_DIR/compile_$sid.log" 2>&1
        echo "$sid compile rc=$?"
        found=$(find "$FRESH/grscenes/$sid" -name occupancy.meta.yaml 2>/dev/null | head -1)
        if [[ -n "$found" ]]; then
            cp -a "$found" "$COMPILED/grscenes/$sid/pkg/occupancy.meta.yaml"
            echo "$sid: copied $(basename "$(dirname "$found")")/occupancy.meta.yaml"
        else
            echo "$sid: NO occupancy.meta.yaml produced"
        fi
    done
}

stage_validate() {
    cd "$REPO" || return 2
    export PATH="$HOME/bin:$PATH"
    CERBERUS_STARTUP_WINDOW_S=300 CERBERUS_HOST_REPO="$REPO" CERBERUS_HOST_DATA="$DATA" \
        bash scripts/host/s17v_validate.sh --compiled "$COMPILED" \
        --scenes "$RESTAURANT,$OFFICE" --out "$OUT/validate" --minutes 18
    python3 scripts/host/s17v_validate_report.py --root "$OUT/validate" --out "$OUT/validate"
}

kitrun() {  # kitrun <label> <container command>
    local label="$1"; shift
    sudo env CERBERUS_HOST_REPO="$REPO" CERBERUS_HOST_DATA="$DATA" \
        python3 "$REPO/scripts/host/s17v_kit_run.py" --log "$LOG_DIR/kit_$label.log" --append \
        --crash-dir "$OUT/crash/$label" --startup-window "${CERBERUS_STARTUP_WINDOW_S:-300}" --attempts "${CERBERUS_KIT_ATTEMPTS:-5}" -- \
        bash "$REPO/scripts/host/vm_container.sh" "$1"
}

drop_one() {  # drop_one <label> <interaction-usd> <overlay> <interactive-json> [extra args...]
    local label="$1" scene="$2" overlay="$3" interactive="$4"; shift 4
    mkdir -p "$DATA/drop_$label"
    local c_scene c_overlay c_inter c_out
    c_scene="$(container_path "$scene")"; c_overlay="$(container_path "$overlay")"
    c_inter="$(container_path "$interactive")"; c_out="/workspace/cerberus-data/drop_$label"
    kitrun "drop_$label" "cd /workspace/cerberus && timeout 1200 /workspace/isaaclab/isaaclab.sh -p \
        common/cerberus_worlds/physics/drop_test.py --scene '$c_scene' --overlay '$c_overlay' \
        --interactive '$c_inter' --out '$c_out' --samples-per-category 1 --settle 1.5 --height 0.2 --headless $*"
    cp -a "$DATA/drop_$label" "$OUT/" 2>/dev/null || true
}

stage_drop_home() {
    ( rclone_env; rclone copy "r2:$R2_BUCKET/s17/p/followup/mass/home/" "$DATA/mass/home/" -q )
    drop_one home "$SCENES_DIR/home/scenes/$HOME_PHYS/start_result_interaction.usd" \
        "$DATA/mass/home/physics_mass_overlay.usda" \
        "$SCENES_DIR/home/scenes/$HOME_PHYS/interactive_obj_list.json" \
        --extra-prim /Root/Meshes/Furnitures/lamp/model_4cc924ee8392604615d947fc2852730b_0
}

stage_drop_rest() {
    ( rclone_env; rclone copy "r2:$R2_BUCKET/s17/p/followup/mass/restaurant/" "$DATA/mass/restaurant/" -q )
    drop_one restaurant "$COMPILED/grscenes/$RESTAURANT/pkg/start_result_interaction.usd" \
        "$DATA/mass/restaurant/physics_mass_overlay.usda" \
        "$COMPILED/grscenes/$RESTAURANT/pkg/interactive_obj_list.json" \
        --extra-prim /Root/Meshes/Furnitures/bottle/model_b353b28fb7ecb03072e03470ed6aeb8f_0 \
        --extra-prim /Root/Meshes/Furnitures/keyboard/model_fe66858444e457244bfaa327c15e0c6e_0 \
        --extra-prim /Root/Meshes/Furnitures/keyboard/model_b2d9f63b8a52e9d17fcdc913dfa8fb57_0
}

stage_pose() {
    cd "$REPO" || return 2
    python3 scripts/host/s17v_stand_pose.py --recipe configs/scenes/manip_MWF4WLIKTIFZIAABAAAAAEI8_usd.yaml \
        --package "$COMPILED/grscenes/$RESTAURANT/pkg" --stage package --out "$OUT/pose/restaurant_package.json"
    sudo docker run --rm --network host -v "$REPO":/workspace/cerberus -v "$DATA":/workspace/cerberus-data \
        -e CERBERUS_SCENES_DIR=/workspace/cerberus-data/scenes -e PYTHONPATH=/workspace/cerberus -w /workspace/cerberus \
        --entrypoint /isaac-sim/python.sh kevinkyawthiha/cerberus-remote-v6:v6-ga \
        scripts/host/s17v_stand_pose.py --recipe configs/scenes/manip_MWF4WLIKTIFZIAABAAAAAEI8_usd.yaml \
            --scene "/workspace/cerberus-data/scenes/grscenes/commercial/scenes/$RESTAURANT/start_result_interaction.usd" \
            --interactive "/workspace/cerberus-data/scenes/grscenes/commercial/scenes/$RESTAURANT/interactive_obj_list.json" \
            --stage geometry --out /workspace/cerberus-data/pose_geometry.json
    cp -a "$DATA/pose_geometry.json" "$OUT/pose/" 2>/dev/null || true
}

stage_upload() {
    cp -a "$DATA"/drop_* "$OUT/" 2>/dev/null || true
    ( rclone_env
      rclone copy "$OUT" "r2:$R2_BUCKET/s17/v/" --transfers 8 -q 2>&1 | tail -2
      rclone check "$OUT" "r2:$R2_BUCKET/s17/v/" --one-way --size-only 2>&1 | tail -3 )
}

cmd="${1:-}"
case "$cmd" in
    provision) stage_provision ;;
    setup) stage_setup ;;
    assets) run assets stage_assets ;;
    links) run links stage_links ;;
    packages) run packages stage_packages ;;
    occupancy) run occupancy stage_occupancy ;;
    validate) run validate stage_validate ;;
    drop-home) run drop-home stage_drop_home ;;
    drop-rest) run drop-rest stage_drop_rest ;;
    pose) run pose stage_pose ;;
    upload) run upload stage_upload ;;
    *) sed -n '2,20p' "$0"; exit 2 ;;
esac
