#!/usr/bin/env bash
# Job Q3 (2), as amended: commanded-vs-achieved TCP plus joint limits for dz=-0.069 (condition 0), then the
# same correction at two raised object heights (0.424, 0.574 m) that put the 6.9 cm correction inside the
# arm's envelope. ONE container; three recorder invocations; every run labelled 'patched asset'.
#   usage: q4_riser_dz.sh [run]        --dry-run prints the commands and exits.
set -uo pipefail
MODE=${1:-run}
BOX=${BOX:-$HOME/cerberus-robotics}
DATA=${DATA:-/workspace/cerberus-data/s17/q}
DZ=${DZ:-0.0}
IMG=kevinkyawthiha/cerberus-remote-v6:v6-ga
DZ=${DZ:-0.0}
inner() {
  cd /workspace/cerberus || exit 2
  export CERBERUS_DRIVER=warp PYTHONPATH=. PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES
  # production api.lightwheel.net returned 504 on 2026-12-02; Arena's own Dockerfile sets the dev endpoint
  export LW_API_ENDPOINT="${LW_API_ENDPOINT:-https://api-dev.lightwheel.net}"
  export CERBERUS_FUSED_USD="${BOX:-/workspace/cerberus}/data/assets/go2_arx5/go2_arx5.usd"
  run() { # tag [cube_z] [dz]
    local dz=${3:-$DZ}
    /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --pick_kind arena --pick_object dex_cube \
      --grasp_forward_offset_m 0.0 --pick_center_dz "$dz" ${2:+--cube_z_override "$2"} \
      --num_demos 1 --max_attempts 4 --report "$DATA/record_q4_$1.json" \
      --output "$DATA/hdf5_q4_$1.hdf5" --trace "$DATA/trace_q4_$1.jsonl" --trace-attempts 4 \
      > "$DATA/record_q4_$1.log" 2>&1
    echo "cond $1 exit $?"
  }
  run base                # baseline: offset 0, dz 0, on the counter (the descent that already works)
  run z0574 0.574         # riser: the same attempt 25 cm higher, clear of the counter
  DZ=-0.069 run z0574dz -0.069 0.574  # and with the old correction, for comparison
}
if [ "$MODE" = "--dry-run" ]; then
  echo "docker run --rm --gpus all --ipc=host --entrypoint bash -v $BOX:/workspace/cerberus \\"
  echo "  -v $HOME/cerberus-data:/workspace/cerberus-data $IMG -lc '<inner: base, z0424 0.424, z0574 0.574; dz=$DZ; 4 attempts each>'"
  exit 0
fi
export BOX DATA DZ
docker run --rm --gpus all --ipc=host --entrypoint bash -e DATA -e DZ \
  -v "$BOX":"/workspace/cerberus" -v "$HOME/cerberus-data":"/workspace/cerberus-data" \
  "$IMG" -lc "$(declare -f inner); inner" 2>&1 | tail -40
