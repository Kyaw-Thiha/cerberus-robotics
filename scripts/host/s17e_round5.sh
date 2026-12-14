#!/usr/bin/env bash
# Session 17 Track E, round 5: the one scoped run that answers the still question, with the collision-off fix in place.
#
# scripts/host/s17e_round5.sh [--packages URL_OR_PATH] [--scenes MV5M25...,MWF4W...] [--minutes N] [--dry-run]
#
# What it does, in value order, and why in this order:
#   1. provision (driver 580 pair + dkms, rclone, python deps, docker image, data/assets)
#   2. assets: Materials from R2, then the two scenes' models from the dataset
#   3. compile the lightest scene -> still with --compiled-dir (the fixed loader) and time-to-first-frame
#   4. smoke with --out (the flag round 4 forgot) -> lidar_ok + peak VRAM
#   5. the store, same two steps, only if the budget of minutes allows
#   6. after every step: upload the log (round 4's lesson: a dead box must still leave evidence)
#
# Every step is wrapped so a failure is written down and the run continues to the next value item, never aborts the queue.
#
# Measured costs to plan with (L40, 1.0866 USD/h): provisioning 20-25 min, 22 GB of assets 12-15 min, a compile 1-2 min,
# a still 5-10 min, a smoke 5-8 min. 50 minutes buys steps 1-4 on the lightest scene with no slack; 90 minutes adds the store.
set -uo pipefail

# The VM keeps the repo at ~/cerberus-robotics; a laptop checkout is wherever this script lives.
_default_repo="$(cd "$(dirname "$0")/../.." && pwd)"
[[ -n "${CERBERUS_HOST_REPO:-}" ]] || { [ -d "$HOME/cerberus-robotics" ] && _default_repo="$HOME/cerberus-robotics"; }
REPO="${CERBERUS_HOST_REPO:-$_default_repo}"
DATA="${CERBERUS_HOST_DATA:-$HOME/cerberus-data}"
PACKAGES="${CERBERUS_PACKAGES:-s17/e/data/compiled_scene_packages_r3.tar.gz}"
SCENES="MV5M25QKTKJZ2AABAAAAAAI8_usd,MWF4WLIKTIFZIAABAAAAACY8_usd"
MINUTES="${CERBERUS_MINUTES:-50}"
DRY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --packages) PACKAGES="$2"; shift 2 ;;
        --scenes) SCENES="$2"; shift 2 ;;
        --minutes) MINUTES="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        *) echo "s17e_round5: unknown argument $1" >&2; exit 2 ;;
    esac
done

LOG="$HOME/s17e_round5.log"
exec >>"$LOG" 2>&1
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
DEADLINE=$(( $(date -u +%s) + MINUTES * 60 ))
left() { echo $(( DEADLINE - $(date -u +%s) )); }
enough() { local need="$1" name="$2"; if [ "$(left)" -lt "$need" ]; then say "SKIP $name: $(left) s left, needs $need"; return 1; fi; return 0; }

# The evidence rule: the log leaves the box while it is still alive, not only at the end.
up_log() {
    [ "$DRY" -eq 1 ] && return 0
    S14_PREFIX=s17/e bash "$REPO/scripts/host/s14_r2.sh" "$LOG" "r5/s17e_round5.log" >/dev/null 2>&1 \
        && say "log uploaded"
}
up() {
    [ "$DRY" -eq 1 ] && return 0
    local src="$1" key="$2"
    [ -e "$src" ] || { say "nothing to upload for $key"; return 0; }
    S14_PREFIX=s17/e bash "$REPO/scripts/host/s14_r2.sh" "$src" "$key" >/dev/null 2>&1 && say "uploaded $key"
}
trap 'say "exit at $(date -u +%H:%M), $(left) s left"; up_log' EXIT

say "round5 start: scenes=$SCENES minutes=$MINUTES packages=$PACKAGES dry=$DRY"
cd "$REPO" || { say "no repo at $REPO"; exit 1; }

# ---- 1. provisioning --------------------------------------------------------------------------------------------
if [ "$DRY" -eq 0 ]; then
    if ! nvidia-smi >/dev/null 2>&1; then
        say "driver: dpkg configure + dkms 580 (the pair must go in together: xserver-video needs libnvidia-gl-580)"
        sudo dpkg --configure -a >/dev/null 2>&1
        sudo apt-get update -qq >/dev/null 2>&1   # round 5 skipped this and the pair never installed
        sudo apt-get -f install -y >/dev/null 2>&1
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-downgrades --fix-missing \
            libnvidia-gl-580 nvidia-driver-580 >/dev/null 2>&1
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --reinstall nvidia-dkms-580 >/dev/null 2>&1
        sudo modprobe nvidia >/dev/null 2>&1
    fi
    say "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1 | tail -1)"
    # THE GATE THAT ROUND 5 NEEDED: the image's torch is built for CUDA 13 (driver >= 580). A host on 570 looks fine
    # (`nvidia-smi` answers) and fails inside the container 20 minutes later with "driver is too old (found 12080)".
    # 30 seconds here decides it. Also checks the GL library whose absence breaks the container runtime outright
    # (`nvidia-container-cli: open failed: libnvoptix.so.1`), which is what an interrupted libnvidia-gl-580 install
    # leaves behind.
    cuda_ok=0
    # --entrypoint /isaac-sim/python.sh: the image has NO `python3` on PATH and its default entrypoint is Kit, so the
    # obvious invocation hangs for minutes instead of failing (measured round 6: a 3-minute stall, then this form in 8.6 s).
    if sudo docker run --rm --gpus all --entrypoint /isaac-sim/python.sh kevinkyawthiha/cerberus-remote-v6:v6-ga \
         -c 'import torch; torch.zeros(1).cuda(); print("cuda ok")' 2>&1 | grep -q "cuda ok"; then
        cuda_ok=1
    fi
    say "container CUDA gate: $cuda_ok"
    if [ "$cuda_ok" -ne 1 ]; then
        say "FATAL: the container cannot use the GPU (driver/CUDA mismatch or a broken GL library)."
        say "Fix before spending any more: apt-get update; apt-get -f install; apt-get install -y libnvidia-gl-580 nvidia-driver-580;"
        say "dpkg --configure -a (must report nothing); reboot. Then re-run this script."
        exit 4
    fi
    command -v rclone >/dev/null || ( cd /tmp && curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.deb -o r.deb \
        && sudo dpkg -i r.deb >/dev/null 2>&1 )
    python3 -c "import pxr, cv2, numpy, yaml" 2>/dev/null || python3 -m pip install -q --user --break-system-packages \
        usd-core numpy pyyaml opencv-python-headless >/dev/null 2>&1
    say "python deps: $(python3 -c 'import pxr, cv2; print("ok")' 2>&1 | tail -1)"
    sudo docker images --format '{{.Repository}}' | grep -q cerberus-remote-v6 \
        || sudo docker pull kevinkyawthiha/cerberus-remote-v6:v6-ga >/dev/null 2>&1
    say "docker image: $(sudo docker images --format '{{.Repository}}' | grep -c cerberus)"
    [ -f "$REPO/data/assets/go2_arx5/go2_arx5.usd" ] || say "WARNING: robot asset missing at $REPO/data/assets (rsync it from the laptop)"
fi
up_log

# ---- 2. assets --------------------------------------------------------------------------------------------------
C="$DATA/scenes/grscenes/commercial"
if [ "$DRY" -eq 0 ]; then
    mkdir -p "$C"
    [ -d "$C/Materials/Textures" ] || S14_PREFIX=s17/e/fetch_cache/commercial \
        bash scripts/host/s14_r2.sh "$C/Materials" Materials --down --max-transfer 20G >/dev/null 2>&1
    say "materials: $(du -sh "$C/Materials" 2>/dev/null | cut -f1)"
    printf '%s\n' ${SCENES//,/ } | tr ' ' '\n' > "$HOME/round5_scenes.txt"
    [ -d "$C/models" ] || python3 scripts/host/grscenes_list_and_extract.py --category commercial \
        --extract-missing --dest "$C" --ids-file "$HOME/round5_scenes.txt" >/dev/null 2>&1
    python3 scripts/host/grscenes_list_and_extract.py --category commercial --extract-missing-assets \
        --dest "$C" --ids-file "$HOME/round5_scenes.txt" >/dev/null 2>&1
    [ -d "$C/commercial_scenes/models" ] && mv "$C/commercial_scenes/models" "$C/models" 2>/dev/null
    # Nullglob, and only real directories: with no match the glob above stayed literal and `ln -sfn ../../models
    # .../*//models` created a symlink whose NAME was "*" (D's log: two ln warnings). Same fix everywhere this idiom
    # appears in this script.
    shopt -s nullglob
    for d in "$C"/scenes/*/; do
        [ -d "$d" ] || continue
        ln -sfn ../../models "$d/models"
        ln -sfn ../../Materials "$d/Materials"
    done
    shopt -u nullglob
    say "assets: $(du -sh "$C/models" "$C/scenes" 2>/dev/null | tr '\n' ' ')"
fi
up_log

# ---- 3/4. per scene: compile, still (fixed loader + collision-off), smoke with --out ---------------------------
ENV_DIR="$DATA/s17e5/compiled"
export CERBERUS_COMPILED_DIR="$ENV_DIR"
export CERBERUS_SCENES_DIR="$DATA/scenes"

container() {  # container "CMD..."  (--repo/--data, never sudo without them: sudo resets $HOME to /root)
    sudo env CERBERUS_HOST_REPO="$REPO" CERBERUS_HOST_DATA="$DATA" bash scripts/host/vm_container.sh "$1"
}

for s in ${SCENES//,/ }; do
    if [ "$DRY" -eq 1 ]; then say "dry: would compile/still/smoke $s"; continue; fi
    enough 600 "compile $s" || continue
    say "=== $s compile"
    python3 -m common.cerberus_worlds.compiler.cli compile "grscenes:$s" --category commercial --tier 1 \
        --scenes-root "$DATA/scenes" --compiled "$ENV_DIR" 2>&1 | tail -4
    pkg=$(ls -d "$ENV_DIR"/grscenes/"$s"/*/ 2>/dev/null | head -1)
    [ -n "$pkg" ] || { say "$s: no package, skipping"; continue; }
    up "$pkg/report.json" "r5/report_$s.json"

    enough 420 "still $s" || continue
    say "=== $s still (loader: physics = collision_proxy, visual layer collisions OFF)"
    t0=$(date -u +%s)
    container "cd /workspace/cerberus && export CERBERUS_COMPILED_DIR=/workspace/cerberus-data/s17e5/compiled && \
        /workspace/isaaclab/isaaclab.sh -p scripts/scene_stills.py --scene grscenes:$s \
          --compiled-dir /workspace/cerberus-data/s17e5/compiled \
          --checkpoint policy/locomotion/checkpoints/jeplo_slow_16698.pt \
          --spawn=-6.38,-0.76,0.0 --views 2 --steps 20 --resolution 960x540 --out-dir=/workspace/stills_$s" 2>&1 | tail -8
    say "$s still took $(( $(date -u +%s) - t0 )) s; pngs: $(ls "$HOME"/stills_"$s"/*.png 2>/dev/null | wc -l)"
    up "$HOME/stills_$s" "r5/stills_$s"
    up_log

    enough 420 "smoke $s" || continue
    say "=== $s smoke (--out: round 4 forgot it)"
    container "cd /workspace/cerberus && export CERBERUS_COMPILED_DIR=/workspace/cerberus-data/s17e5/compiled && \
        /workspace/isaaclab/isaaclab.sh -p scripts/host/compiler_smoke.py --package $(basename "$pkg") \
          --scene grscenes:$s --out /workspace/smoke_$s.json" 2>&1 | tail -10
    up "$HOME/smoke_$s.json" "r5/smoke_$s.json"
    up_log
done

say "round5 done at $(date -u +%H:%M), $(left) s left"
up_log
