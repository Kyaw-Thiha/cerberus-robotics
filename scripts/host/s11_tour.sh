#!/usr/bin/env bash
# Session 11 tours: physics-only preview first, then the full live-rendered clip with the SLAM streams recorded in the
# SAME run, then the audits and the tiered gate. One command per step so nothing is edited while the GPU idles.
#
# usage: s11_tour.sh prep|preview|clip|ppo|adapted|streams
#
# Everything the VM needs is in this file. Override with env vars:
#   SCENE (scene id), SCENE_DIR (usd dir), START (x,y[,yaw]), ROUTE (json), OUT (run dir), DATA (persistent root)
set -uo pipefail
P="${ISAAC_PY:-/workspace/isaaclab/isaaclab.sh -p}"
DATA="${DATA:-/workspace/cerberus-data}"
REPO="${REPO:-/workspace/cerberus}"
SCENE="${SCENE:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
SCENE_DIR="${SCENE_DIR:-$DATA/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
START="${START:--3.75,0.73}"
OUT="${OUT:-$DATA/s11}"
ROUTE="${ROUTE:-$OUT/route.json}"
JEPLO="${JEPLO:-third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported}"
JEPLO_ADAPTED="${JEPLO_ADAPTED:-$DATA/s11/adapted/exported}"
PPO_CKPT="${PPO_CKPT:-policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt}"
export CERBERUS_ON_POD=1 CERBERUS_ALLOW_BAD_DRIVER_RENDER=1 CERBERUS_SKIP_MDL_PATH=1
# The cuboid wall layer (session 10) replaces the triangle fence that ejected the robot at 315 m/s.
export CERBERUS_SCENE_USD_OVERRIDE="${CERBERUS_SCENE_USD_OVERRIDE:-$SCENE_DIR/scene_cuboids.usd}"
cd "$REPO" || exit 1
MODE="${1:-preview}"
mkdir -p "$OUT"
# The planner radius is the footprint the planner reserves. 0.25 m is the largest that keeps every doorway on the
# session-9 grid, but the measured hull is 0.60 x 0.32 m (radius 0.44 m with the margin), so a 0.25 m plan lets the
# body graze walls: measured 12.7 % of steps with a 0.22 m worst depth on the 3-stop route. PLANNING_RADIUS overrides
# it for a calmer run; --max-vx 0.6 and a bounded 1 s dwell are the session-8 speed profile, not 0.3 m/s.
PLAN=(--footprint "$OUT/footprint.json" --planning-radius "${PLANNING_RADIUS:-0.25}" --cost-weight 2.0)
SPEED=(--max-vx "${MAX_VX:-0.6}" --stop-s 1.0)

run_tour() {  # run_tour <policy> <out-dir> <models> <extra args...>
    # Kit segfaults at startup on a fraction of launches on this host class; kit_retry relaunches until one starts.
    local policy="$1" dir="$2" models="$3"; shift 3
    mkdir -p "$dir"
    CERBERUS_MAX_LAUNCHES="${CERBERUS_MAX_LAUNCHES:-8}" bash scripts/host/kit_retry.sh -- \
        $P scripts/house_tour.py --scene "$SCENE" --start="$START" --route "$ROUTE" \
        --embodiment go2_arx5 --policy "$policy" --models "$models" --checkpoint "$PPO_CKPT" \
        "${PLAN[@]}" "${SPEED[@]}" --out "$dir" "$@"
}

audit() {  # audit <out-dir>: the numbers the report needs, from the log alone
    local dir="$1"
    $P scripts/host/penetration_audit.py --tour "$dir/tour.npz" --footprint "$OUT/footprint.json" \
        --out "$dir/penetration_audit.json"
    $P scripts/host/arm_stowed_check.py --tour "$dir/tour.npz" --out "$dir/arm.json"
    $P scripts/host/standing_audit.py --tour "$dir/tour.npz" --out "$dir/standing.json"
    $P scripts/host/thrash_analysis.py --tour "$dir/tour.npz" --audit "$dir/penetration_audit.json" \
        --out "$dir/thrash.json"
}

gate() {  # gate <out-dir> <clip>
    local dir="$1" clip="$2"
    # ffprobe is not in the Isaac image; clip_qa needs it for the media checks. Install once per container.
    command -v ffprobe >/dev/null 2>&1 || apt-get install -y -qq ffmpeg >/dev/null 2>&1 || true
    $P scripts/host/clip_qa.py "$clip" --camera chase --poses "${clip%.mp4}.poses.json" \
        --log "$dir/tour.npz" --assembly "${clip%.mp4}.assembly.json" --run-json "$dir/tour.json" \
        --long --json "${clip%.mp4}.qa.json"
}

case "$MODE" in
prep)
    bash scripts/host/s11_scene_prep.sh
    ;;
preview)
    # physics only, no video: answers "does it walk the route and what is the standing share" in ~2 min
    run_tour jeplo "$OUT/prev_jeplo" "$JEPLO" --max-total-time 60 --min-net 3 --no-streams
    audit "$OUT/prev_jeplo"
    ;;
clip)
    # the deliverable run: 60-90 s, 25 fps capture, streams (LiDAR + 200 Hz IMU + GT) in the same process
    run_tour jeplo "$OUT/tour_jeplo" "$JEPLO" --max-total-time 110 --min-net 6 \
        --video "$OUT/02_house_tour_jeplo.mp4" --video-fps 25 --video-resolution 960x1080
    audit "$OUT/tour_jeplo"
    gate "$OUT/tour_jeplo" "$OUT/02_house_tour_jeplo.mp4"
    ;;
ppo)
    run_tour ppo "$OUT/tour_ppo" "$JEPLO" --max-total-time 110 --min-net 6 \
        --video "$OUT/01_house_tour_ppo.mp4" --video-fps 25 --video-resolution 960x1080
    audit "$OUT/tour_ppo"
    gate "$OUT/tour_ppo" "$OUT/01_house_tour_ppo.mp4"
    ;;
adapted)
    run_tour jeplo "$OUT/tour_adapted" "$JEPLO_ADAPTED" --max-total-time 110 --min-net 6 \
        --video "$OUT/08_jeplo_adapted_tour.mp4" --video-fps 25 --video-resolution 960x1080
    audit "$OUT/tour_adapted"
    gate "$OUT/tour_adapted" "$OUT/08_jeplo_adapted_tour.mp4"
    ;;
streams)
    # a second physics-only pass, only if the render run's streams are short: same route and seed, no video
    run_tour jeplo "$OUT/tour_streams" "$JEPLO" --max-total-time 120 --min-net 6
    audit "$OUT/tour_streams"
    ;;
*)
    echo "usage: s11_tour.sh prep|preview|clip|ppo|adapted|streams" >&2
    exit 2
    ;;
esac
