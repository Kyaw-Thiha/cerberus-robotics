#!/usr/bin/env bash
# Job Q3 (A): the W2a-pins rebuild validation, on ONE box, after the image `w2a-local` exists.
# Order: versions + parse smoke -> (ii) Lab lift 10 runs -> (iii) Franka control (a) 10 -> (iv) Go2 10 -> (v) probe.
set -uo pipefail
IMG=${IMG:-kevinkyawthiha/cerberus-remote-v6:w2a-local}
DATA=${DATA:-/workspace/cerberus-data/s17/q/q9}
BOX=${BOX:-$HOME/cerberus-robotics}
mkdir -p "$HOME/cerberus-data/s17/q/q9"
run() { # name  command-inside-container
  docker run --rm --gpus all --ipc=host --entrypoint bash -e DATA \
    -v "$BOX":/workspace/cerberus -v "$HOME/cerberus-data":/workspace/cerberus-data "$IMG" -lc "$2" \
    > "$HOME/cerberus-data/s17/q/q9/$1.log" 2>&1
  echo "$1 exit $?"
}
# versions of record: image build metadata + installed packages
run versions 'cat /tmp/isaaclab_sha /tmp/arena_sha 2>/dev/null; echo "---"; /isaac-sim/python.sh -m pip list 2>/dev/null | grep -Ei "^(isaacsim|isaaclab|isaaclab_arena|lightwheel) " ; echo "--- sim"; /isaac-sim/python.sh -c "import isaacsim;print(getattr(isaacsim,\"__version__\",\"?\"))" 2>&1 | tail -1'
# (ii) parse smoke, then Lab's own lift 10 runs
run pilot 'cd /workspace/cerberus && PYTHONPATH=/workspace/cerberus:/workspace/isaaclab /isaac-sim/python.sh docs/arena_spike/q8_hold_ab.py --pilot --configs baseline --outdir "$DATA"'
run lab_lift 'cd /workspace/cerberus && PYTHONPATH=/workspace/cerberus:/workspace/isaaclab /isaac-sim/python.sh docs/arena_spike/q8_hold_ab.py --configs baseline --runs 10 --steps 300 --outdir "$DATA"'
# (iii) control (a) Franka in our kitchen
run franka 'cd /workspace/cerberus && LW_API_ENDPOINT=https://api-dev.lightwheel.net PYTHONPATH=. /isaac-sim/python.sh docs/arena_spike/control_a_franka.py --attempts 10 --report "$DATA/franka.json"'
# (iv) Go2 patched asset, 200-frame hold close
run go2 'cd /workspace/cerberus && LW_API_ENDPOINT=https://api-dev.lightwheel.net CERBERUS_FUSED_USD=/workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --overwrite --pick_kind arena --pick_object dex_cube --grasp_forward_offset_m 0.0 --pick_center_dz 0.0 --close_pause_steps 200 --num_demos 1 --max_attempts 10 --report "$DATA/go2.json" --trace "$DATA/trace_go2.jsonl" --trace-attempts 10'
# (v) cube readout (bbox, approximation, mass, material, contact) once
run probe 'cd /workspace/cerberus && LW_API_ENDPOINT=https://api-dev.lightwheel.net CERBERUS_FUSED_USD=/workspace/cerberus/data/assets/go2_arx5/go2_arx5.usd PYTHONPATH=. /isaac-sim/python.sh scripts/arena_mimic_go2_arx5.py record --headless --overwrite --probe_object --pick_kind arena --pick_object dex_cube --report "$DATA/probe.json"'
