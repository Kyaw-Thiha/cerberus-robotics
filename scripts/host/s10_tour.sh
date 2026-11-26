#!/usr/bin/env bash
# Session 10 tours: one command per step, physics-only previews first, then the full live-rendered clip with the
# SLAM streams recorded in the SAME run (session 10 item 4d), and the audits + gate immediately after.
#
# usage: s10_tour.sh preview|clip|ppo|streams|ab
#
# Everything the VM needs is in this file so the agent is not editing while the GPU idles. Override with env vars:
#   SCENE (scene id), SCENE_DIR (usd dir), START (x,y[,yaw]), ROUTE (json), OUT (run dir), DATA (persistent root)
set -uo pipefail
P="${ISAAC_PY:-/workspace/isaaclab/isaaclab.sh -p}"
DATA="${DATA:-/workspace/cerberus-data}"
REPO="${REPO:-/workspace/cerberus}"
SCENE="${SCENE:-grscenes:MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
SCENE_DIR="${SCENE_DIR:-$DATA/scenes/grscenes/home/scenes/MV7J6NIKTKJZ2AABAAAAADQ8_usd}"
START="${START:--7.6,1.4}"
OUT="${OUT:-$DATA/s10}"
ROUTE="${ROUTE:-$DATA/s9/route_s9_short.json}"
ROUTE_AB="${ROUTE_AB:-$DATA/s9/route_corners_s9.json}"
JEPLO="${JEPLO:-third_party/jeplo/training/logs/rsl_rl/go2_loco/pretrained/exported}"
PPO_CKPT="${PPO_CKPT:-policy/locomotion/checkpoints/go2_arx5_locomotion_ga_v1_candidate.pt}"
export CERBERUS_ON_POD=1 CERBERUS_ALLOW_BAD_DRIVER_RENDER=1 CERBERUS_SKIP_MDL_PATH=1
# Session 9's fence is retired (it ejects the robot at 315 m/s); the doors-open scene is the one that walks.
export CERBERUS_SCENE_USD_OVERRIDE="${CERBERUS_SCENE_USD_OVERRIDE:-$SCENE_DIR/scene_doors_open.usd}"
cd "$REPO" || exit 1
MODE="${1:-preview}"
mkdir -p "$OUT"
# 0.25 m is the largest planner radius that keeps every doorway (measured, session 9); the audit keeps the
# full oriented footprint.
PLAN=(--footprint "$OUT/footprint.json" --planning-radius 0.25 --cost-weight 2.0)
SPEED=(--max-vx 0.6 --stop-s 0.8)

run_tour() {  # run_tour <policy> <out-dir> <extra args...>
    local policy="$1" dir="$2"; shift 2
    $P scripts/house_tour.py --scene "$SCENE" --start="$START" --route "$ROUTE" \
        --embodiment go2_arx5 --policy "$policy" --models "$JEPLO" --checkpoint "$PPO_CKPT" \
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
    $P scripts/host/clip_qa.py "$clip" --camera chase --poses "${clip%.mp4}.poses.json" \
        --log "$dir/tour.npz" --assembly "${clip%.mp4}.assembly.json" --run-json "$dir/tour.json" \
        --long --json "${clip%.mp4}.qa.json"
}

case "$MODE" in
preview)
    # physics only, no video: answers "does it walk the route and what is the standing share" in ~2 min
    run_tour jeplo "$OUT/prev_jeplo" --max-total-time 50 --min-net 3 --no-streams
    audit "$OUT/prev_jeplo"
    ;;
clip)
    # the deliverable run: 60-90 s, 25 fps capture, streams (LiDAR + 200 Hz IMU + GT) in the same process
    run_tour jeplo "$OUT/tour_jeplo" --max-total-time 100 --min-net 6 \
        --video "$OUT/02_house_tour_jeplo.mp4" --video-fps 25 --video-resolution 960x1080
    audit "$OUT/tour_jeplo"
    gate "$OUT/tour_jeplo" "$OUT/02_house_tour_jeplo.mp4"
    ;;
ppo)
    run_tour ppo "$OUT/tour_ppo" --max-total-time 100 --min-net 6 \
        --video "$OUT/01_house_tour_ppo.mp4" --video-fps 25 --video-resolution 960x1080
    audit "$OUT/tour_ppo"
    gate "$OUT/tour_ppo" "$OUT/01_house_tour_ppo.mp4"
    ;;
streams)
    # a second physics-only pass, only if the render run's streams are short: same route and seed, no video
    run_tour jeplo "$OUT/tour_streams" --max-total-time 120 --min-net 6
    audit "$OUT/tour_streams"
    ;;
ab)
    # item 9: N seeds on the corner-heavy route with and without the limiter, camera-less, resumable
    N="${AB_N:-10}"
    for mode in off on; do
        extra=()
        [[ "$mode" == "on" ]] && extra=(--safety-limiter)
        for seed in $(seq 0 $((N - 1))); do
            run="$OUT/ab/${mode}_seed${seed}"
            if [[ -f "$run/tour.npz" ]]; then echo "[ab] skip $run"; continue; fi
            ROUTE="$ROUTE_AB" run_tour jeplo "$run" --max-total-time 120 --min-net 6 --no-streams \
                --no-live-video --seed "$seed" "${extra[@]}"
            $P scripts/host/penetration_audit.py --tour "$run/tour.npz" --footprint "$OUT/footprint.json" \
                --out "$run/penetration_audit.json" || true
        done
    done
    $P scripts/host/limiter_ab_summary.py --root "$OUT/ab" --json "$OUT/ab/summary.json"
    ;;
*)
    echo "usage: $0 preview|clip|ppo|streams|ab" >&2
    exit 2
    ;;
esac

status=$?
echo "[s10_tour] $MODE finished with $status; artefacts in $OUT"
exit $status
