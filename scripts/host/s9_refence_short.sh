#!/usr/bin/env bash
set -uo pipefail
S=/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd
P="/workspace/isaaclab/isaaclab.sh -p"
export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1
cd /workspace/cerberus
$P scripts/host/build_wall_fence.py --grid $S/occupancy.npz --out-dir $S --height 1.2
bash scripts/host/s9_tour.sh short
