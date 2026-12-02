#!/usr/bin/env bash
# Job Q3 (2), as amended: commanded-vs-achieved TCP plus joint limits for dz=-0.069 (condition 0), then the
# same correction at two raised object heights (0.424, 0.574 m) that put the 6.9 cm correction inside the
# arm's envelope. ONE container; three recorder invocations; every run labelled 'patched asset'.
#   usage: q4_riser_dz.sh [run]        --dry-run prints the commands and exits.
set -uo pipefail
MODE=${1:-run}
BOX=${BOX:-$HOME/cerberus-robotics}
DATA=${DATA:-/workspace/cerberus-data/s17/q}
IMG=kevinkyawthiha/cerberus-remote-v6:v6-ga
DZ=-0.069
inner() {
  cd "${BOX:-/workspace/cerberus}" || exit 2
  export CERBERUS_DRIVER=warp PYTHONPATH=. PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES
  export CERBERUS_FUSED_USD="${BOX:-/workspace/cerberus}/data/assets/go2_arx5/go2_arx5.usd"
  run() { # tag cube_z
    python3 scripts/arena_mimic_go2_arx5.py record --asset patch_franka_kitchen --embodiment trigger_file \
      --grasp_forward_offset_m 0.0 --pick_center_dz "$DZ" ${2:+--cube_z_override "$2"} \
      --attempts 4 --videos 0 --out "$DATA/record_q4_$1.json" --trace "$DATA/trace_q4_$1.jsonl" \
      > "$DATA/record_q4_$1.log" 2>&1
    echo "cond $1 exit $?"
  }
  run base                # (1) dz=-0.069 at the counter height: commanded-vs-achieved + joint limits
  run z0424 0.424         # (2) same correction with the object 10 cm higher
  run z0574 0.574         # (2) and 25 cm higher
}
if [ "$MODE" = "--dry-run" ]; then
  echo "docker run --rm --gpus all --ipc=host --entrypoint bash -v $BOX:/workspace/cerberus \\"
  echo "  -v $HOME/cerberus-data:/workspace/cerberus-data $IMG -lc '<inner: base, z0424 0.424, z0574 0.574; dz=$DZ; 4 attempts each>'"
  exit 0
fi
docker run --rm --gpus all --ipc=host --entrypoint bash -v "$BOX":"/workspace/cerberus" -v "$HOME/cerberus-data":"/workspace/cerberus-data" \
  "$IMG" bash -lc "$(declare -f inner); inner" 2>&1 | tail -40
