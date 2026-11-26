#!/usr/bin/env bash
# TRACK A: build the chase|map half-split clip (03) from a recorded tour, GPU-free.
#
#   scripts/host/s12a_compose_map.sh TOUR_NPZ CHASE_MP4 OUT_MP4 [ROUTE_JSON] [CAPTION]
#
# Left half  = the live chase render, letterboxed into 960x1080 (the render is captured 16:9).
# Right half = the planner map panel drawn from the tour log (occupancy grid, A* path, trail, stops, robot arrow),
#              natively 960x1080, same fps and frame count.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TOUR="${1:?usage: s12a_compose_map.sh TOUR_NPZ CHASE_MP4 OUT_MP4 [ROUTE_JSON] [CAPTION]}"
CHASE="${2:?}"
OUT="${3:?}"
ROUTE="${4:-}"
CAPTION="${5:-JEPLO released checkpoint, zero-shot, our LiDAR simulation | map: ground truth}"
PY="${PY:-python3}"
FFMPEG="${FFMPEG:-ffmpeg}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

fps="${FPS:-25}"          # the capture rate; --video-fps 25 in the tour
echo "[compose] tour fps $fps"

"$PY" "$REPO/scripts/render_data_panel.py" --log "$TOUR" --panel map --width 960 --height 1080 \
    --fps "$fps" --caption "$CAPTION" ${ROUTE:+--rooms "$ROUTE"} --out "$WORK/map_half.mp4"

# the chase half: keep the aspect, pad into 960x1080 (no crop: a cropped chase would hide the legs)
"$FFMPEG" -y -loglevel error -i "$CHASE" \
    -vf "scale=960:540:force_original_aspect_ratio=decrease,pad=960:1080:0:(oh-ih)/2:black,fps=$fps" \
    -c:v libx264 -crf 20 -pix_fmt yuv420p "$WORK/chase_half.mp4"

"$PY" "$REPO/scripts/compose_half_split.py" --left "$WORK/chase_half.mp4" --right "$WORK/map_half.mp4" \
    --left-text "Chase camera (render)" --right-text "Map (ground truth, planner occupancy)" --out "$OUT"
echo "[compose] wrote $OUT"
