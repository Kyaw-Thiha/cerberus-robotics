#!/usr/bin/env bash
# Local post-processing for the session 9 clip: gate, contact sheet, map/LiDAR panels, half-splits.
set -euo pipefail
D=${1:-outputs/scratch/s9/final}
mkdir -p "$D"
CLIP="$D/02_house_tour_jeplo.mp4"
LOG="$D/tour.npz"
POSES="$D/02_house_tour_jeplo.poses.json"
ASSEMBLY="$D/02_house_tour_jeplo.assembly.json"
RUN="$D/tour.json"
pixi run python scripts/host/clip_qa.py "$CLIP" --camera chase --poses "$POSES" --log "$LOG" \
    --assembly "$ASSEMBLY" --run-json "$RUN" --long --json "$D/02_house_tour_jeplo.qa.json" || true
pixi run python scripts/host/contact_sheet.py --clip "$CLIP" --out "$D/02_house_tour_jeplo.contact.png" --frames 12
pixi run python scripts/render_data_panel.py --log "$LOG" --panel map --fps 15 --width 960 --height 1080 \
    --caption "Ground truth grid, A* path, trail, stops" --out "$D/panel_map.mp4"
pixi run python scripts/render_data_panel.py --log "$LOG" --panel lidar --fps 15 --width 960 --height 1080 \
    --caption "The 25x60 depth image JEPLO sees (m)" --out "$D/panel_lidar.mp4"
pixi run python scripts/compose_half_split.py --left "$CLIP" --right "$D/panel_map.mp4" \
    --out "$D/03_chase_map.mp4" --left-text "Chase camera (live render)" --right-text "Planner map (ground truth)"
pixi run python scripts/compose_half_split.py --left "$CLIP" --right "$D/panel_lidar.mp4" \
    --out "$D/05_chase_lidar.mp4" --left-text "Chase camera (live render)" --right-text "JEPLO LiDAR (25x60) + hits"
echo "[post] done -> $D"
