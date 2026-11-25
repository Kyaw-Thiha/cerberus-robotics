#!/usr/bin/env bash
# Build the grid-derived wall collider fence and settle-test it (floor + fence both present).
set -uo pipefail
S=/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd
P="/workspace/isaaclab/isaaclab.sh -p"
export CERBERUS_ON_POD=1 CERBERUS_SKIP_MDL_PATH=1
cd /workspace/cerberus
$P scripts/host/build_wall_fence.py --grid $S/occupancy.npz --out-dir $S --height 1.2
echo "=== settle with fence ==="
CERBERUS_SCENE_USD_OVERRIDE=$S/scene_fence.usd $P scripts/host/settle_check.py --steps 40
