#!/usr/bin/env bash
# Provision (if needed) then run the short tour with video and its offline analyses, in one container session.
set -uo pipefail
S=/workspace/cerberus-data/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd
if [ ! -f "$S/scene_fence.usd" ] || [ ! -f "$S/occupancy.npz" ]; then
  bash scripts/host/s9_provision.sh || exit 1
fi
bash scripts/host/s9_tour.sh short
