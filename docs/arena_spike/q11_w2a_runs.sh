#!/usr/bin/env bash
# Job Q3: the W2a-pins control, identical to the GA runner except the image tag.
#   Kit start smoke (marker) -> parse smoke -> Lab lift 10 -> Franka (a) 10 -> Go2 10.
set -uo pipefail
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:w2a-local}
DATA=${DATA:-/workspace/cerberus-data/s17/q/q11}
BOX=${BOX:-$HOME/cerberus-robotics}
mkdir -p "$HOME/cerberus-data/s17/q/q11"
run() { # name command
  docker run --rm --gpus all --ipc=host --entrypoint bash -e DATA -e CERBERUS_DRIVER -e LW_API_ENDPOINT \
    -e OMNI_KIT_ACCEPT_EULA -e CERBERUS_FUSED_USD \
    -v "$BOX":/workspace/cerberus -v "$HOME/cerberus-data":/workspace/cerberus-data "$IMG" -lc "$2" \
    > "$HOME/cerberus-data/s17/q/q11/$1.log" 2>&1
  echo "$1 exit $?"
}
export CERBERUS_DRIVER=warp OMNI_KIT_ACCEPT_EULA=YES LW_API_ENDPOINT=https://api-dev.lightwheel.net
export CERBERUS_FUSED_USD=/workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd
# 0) Kit start smoke: prints a marker and exits
run kit_smoke 'cd /workspace/cerberus && /isaac-sim/python.sh -c "import isaacsim, torch; print(\"KIT_SMOKE_OK\", torch.cuda.is_available())"'
# 1) parse smoke + versions
run versions '/isaac-sim/python.sh -m pip show isaacsim isaaclab 2>/dev/null | grep -E "^(Name|Version|Location)"; cat /tmp/isaaclab_sha /tmp/arena_sha 2>/dev/null; /isaac-sim/python.sh -c "import isaacsim;print(\"Kit\", isaacsim.__file__)" 2>&1 | tail -1'
run pilot 'cd /workspace/cerberus && PYTHONPATH=/workspace/cerberus:/workspace/isaaclab /isaac-sim/python.sh docs/arena_spike/q8_hold_ab.py --pilot --configs baseline --outdir "$DATA"'
# 2) Lab's own lift, 10 runs
run lab_lift 'cd /workspace/cerberus && PYTHONPATH=/workspace/cerberus:/workspace/isaaclab /isaac-sim/python.sh docs/arena_spike/q8_hold_ab.py --configs baseline --runs 10 --steps 300 --outdir "$DATA"'
# 3) Franka control (a) in our kitchen
run franka 'cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh docs/arena_spike/control_a_franka.py --attempts 10 --report "$DATA/franka.json"'
# 4) Go2 patched asset, 200-frame hold close
run go2 'cd /workspace/cerberus && PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --overwrite --pick_kind arena --pick_object dex_cube --grasp_forward_offset_m 0.0 --pick_center_dz 0.0 --close_pause_steps 200 --num_demos 1 --max_attempts 10 --report "$DATA/go2.json" --trace "$DATA/trace_go2.jsonl" --trace-attempts 10'
